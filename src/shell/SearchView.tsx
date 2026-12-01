import { useEffect, useMemo, useRef, useState } from "react";
import { addSmartFolder, baseName, errorMessage, formatBytes, formatDate, Hit, Kind, search } from "../api";
import { FileIcon } from "../icons";
import { useContextMenu } from "./ContextMenu";
import { fileMenu } from "./menus";
import { useProject } from "./project";

const EXAMPLES = ["permno ret", "kind:data var:gvkey", "reads:crsp", "def:lev*", "comment:todo", "in:code winsor*"];

type GroupBy = "none" | "kind" | "folder" | "type" | "root";
type SortBy = "relevance" | "name" | "modified" | "size" | "path";

const KIND_NAMES: Record<string, string> = {
  data: "Datasets",
  code: "Scripts",
  paper: "Papers",
  text: "Text and notes",
  other: "Other files",
  dir: "Folders",
};
const KIND_ORDER = ["data", "code", "paper", "text", "other", "dir"];

function load<T extends string>(key: string, fallback: T): T {
  try {
    return (localStorage.getItem(key) as T) ?? fallback;
  } catch {
    return fallback;
  }
}

function save(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Remembering the choice is a convenience only.
  }
}

/** Marked words in a snippet («like this») as highlighted text. */
function Snippet({ text }: { text: string }) {
  const parts = text.split(/«|»/);
  return (
    <>
      {parts.map((p, i) => (i % 2 ? <mark key={i}>{p}</mark> : <span key={i}>{p}</span>))}
    </>
  );
}

interface Props {
  query: string;
  onQuery: (q: string) => void;
}

/**
 * Search across every file the index knows: names, variables, labels, the
 * text of scripts, notes and papers, ranked by BM25.
 */
export default function SearchView({ query, onQuery }: Props) {
  const ctx = useProject();
  const { indexVersion, notesVersion, bumpNotes, openFile, show, settings, folders } = ctx;
  const menu = useContextMenu();
  const [draft, setDraft] = useState(query);
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [took, setTook] = useState<number | null>(null);
  const [saved, setSaved] = useState(false);
  const [groupBy, setGroupBy] = useState<GroupBy>(() => load("frds.searchGroup", "none"));
  const [sortBy, setSortBy] = useState<SortBy>(() => load("frds.searchSort", "relevance"));
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const input = useRef<HTMLInputElement>(null);

  // The tab keeps the last query searched, so it survives switching tabs. Take
  // it into the box only when it comes from elsewhere (a smart folder, the
  // toolbar): echoing back our own report would undo what was typed since,
  // and drop the space after a word.
  const reported = useRef(query);
  useEffect(() => {
    if (query === reported.current) return;
    reported.current = query;
    setDraft(query);
  }, [query]);
  useEffect(() => input.current?.focus(), []);

  // Search as the person types, a moment after they stop.
  useEffect(() => {
    const q = draft.trim();
    if (!q) {
      setHits(null);
      if (reported.current) {
        reported.current = "";
        onQuery("");
      }
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      const start = performance.now();
      search(q)
        .then((h) => {
          if (!live) return;
          setHits(h);
          setError(null);
          setTook(performance.now() - start);
          reported.current = q;
          onQuery(q);
        })
        .catch((e) => live && setError(errorMessage(e)));
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, indexVersion, notesVersion, settings.searchComments]);

  useEffect(() => setSaved(false), [draft]);

  const groups = useMemo(() => {
    if (!hits) return [];
    const rank = new Map(hits.map((h, i) => [h.path, i]));
    const sorted = [...hits].sort((a, b) => {
      switch (sortBy) {
        case "name":
          return a.name.localeCompare(b.name, undefined, { numeric: true });
        case "modified":
          return b.modified - a.modified;
        case "size":
          return b.size - a.size;
        case "path":
          return a.path.localeCompare(b.path, undefined, { numeric: true });
        default:
          return rank.get(a.path)! - rank.get(b.path)!;
      }
    });
    if (groupBy === "none") return [{ key: "", title: "", hits: sorted }];
    const keyOf = (h: Hit): string => {
      if (groupBy === "kind") return h.kind;
      if (groupBy === "type") return h.ext ? `.${h.ext}` : "(no extension)";
      if (groupBy === "root") return baseName(h.folder);
      const rel = show(h.path);
      const i = Math.max(rel.lastIndexOf("/"), rel.lastIndexOf("\\"));
      return i > 0 ? rel.slice(0, i) : folders.length > 1 ? baseName(h.folder) : "(top level)";
    };
    const map = new Map<string, Hit[]>();
    for (const h of sorted) map.set(keyOf(h), [...(map.get(keyOf(h)) ?? []), h]);
    const keys = [...map.keys()];
    if (groupBy === "kind") keys.sort((a, b) => KIND_ORDER.indexOf(a) - KIND_ORDER.indexOf(b));
    else if (sortBy === "relevance") keys.sort((a, b) => rank.get(map.get(a)![0].path)! - rank.get(map.get(b)![0].path)!);
    else keys.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    return keys.map((k) => ({ key: k, title: groupBy === "kind" ? (KIND_NAMES[k] ?? k) : k, hits: map.get(k)! }));
  }, [hits, groupBy, sortBy, show, folders.length]);

  const save_ = async () => {
    const name = draft.trim();
    if (!name) return;
    await addSmartFolder(name, name);
    setSaved(true);
    bumpNotes();
  };

  const open = (h: Hit, opts: { line?: number | null; preview?: boolean; side?: boolean } = {}) =>
    openFile(h.path, { line: opts.line ?? h.lines[0]?.[0] ?? null, preview: opts.preview, side: opts.side, find: draft.trim() });

  return (
    <div className="search-view">
      <div className="search-bar">
        <input
          ref={input}
          className="search big"
          placeholder="Search names, variables, labels, code, notes and papers"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          spellCheck={false}
        />
        {draft.trim() && (
          <button onClick={save_} disabled={saved} title="Keep this search in the side bar">
            {saved ? "Saved" : "Save as smart folder"}
          </button>
        )}
      </div>
      {!draft.trim() && (
        <div className="search-help">
          <p>
            Words match file names, variable names and labels, and the text of scripts, notes, papers and text files.
            Every word must match; the last one may be the start of a word. <code>*</code> matches any ending.
          </p>
          <p>
            Narrow it with <code>kind:</code> (data, code, paper, text), <code>ext:</code>, <code>in:</code> (a folder),{" "}
            <code>name:</code>, <code>var:</code>, <code>tag:</code>, <code>reads:</code>, <code>writes:</code>,{" "}
            <code>uses:</code> (code that mentions a variable), <code>def:</code> (where a function, program, table or
            column is defined or set) and <code>comment:</code> (words in comments). Put names with spaces in quotes.
          </p>
          <div className="examples">
            {EXAMPLES.map((e) => (
              <button key={e} className="tag" onClick={() => setDraft(e)}>
                {e}
              </button>
            ))}
          </div>
          {!settings.indexContents && (
            <p className="muted">Searching inside files is turned off in Settings, so only names and variables match.</p>
          )}
        </div>
      )}
      {error && <div className="message error">{error}</div>}
      {hits && (
        <div className="hits">
          <div className="hits-head">
            <span className="muted">
              {hits.length === 200 ? "200+" : hits.length} result{hits.length === 1 ? "" : "s"}
              {took !== null && ` · ${Math.max(1, Math.round(took))} ms`}
            </span>
            <span className="spacer" />
            <label>
              Group by{" "}
              <select
                value={groupBy}
                onChange={(e) => {
                  setGroupBy(e.target.value as GroupBy);
                  save("frds.searchGroup", e.target.value);
                  setCollapsed(new Set());
                }}
              >
                <option value="none">Nothing</option>
                <option value="kind">Kind</option>
                <option value="folder">Folder</option>
                <option value="type">File type</option>
                {folders.length > 1 && <option value="root">Project folder</option>}
              </select>
            </label>
            <label>
              Sort by{" "}
              <select
                value={sortBy}
                onChange={(e) => {
                  setSortBy(e.target.value as SortBy);
                  save("frds.searchSort", e.target.value);
                }}
              >
                <option value="relevance">Relevance</option>
                <option value="name">Name</option>
                <option value="modified">Date modified</option>
                <option value="size">Size</option>
                <option value="path">Path</option>
              </select>
            </label>
          </div>
          {hits.length === 0 && <div className="message">Nothing matches every word of “{draft.trim()}”.</div>}
          {groups.map((g) => (
            <div key={g.key} className="hit-group">
              {g.title && (
                <div
                  className="hit-group-title"
                  onClick={() =>
                    setCollapsed((c) => {
                      const n = new Set(c);
                      if (n.has(g.key)) n.delete(g.key);
                      else n.add(g.key);
                      return n;
                    })
                  }
                >
                  <span className="tree-caret">{collapsed.has(g.key) ? "▸" : "▾"}</span>
                  {g.title} <span className="muted">{g.hits.length}</span>
                </div>
              )}
              {!collapsed.has(g.key) &&
                g.hits.map((h) => (
                  <div
                    key={h.path}
                    className="hit"
                    onClick={() => open(h, { preview: true })}
                    onDoubleClick={() => open(h)}
                    onContextMenu={(e) => menu.show(e, fileMenu(ctx, h.path, h.kind as Kind))}
                    title={h.path}
                  >
                    <div className="hit-path">
                      {settings.fileIcons && <FileIcon name={h.name} cloud={h.cloud} />}
                      <strong>{h.name}</strong>
                      <span className="muted hit-folder">{show(h.path).replace(/[^\\/]*$/, "")}</span>
                      {h.exact && <span className="badge badge-data">variable</span>}
                      <span className="spacer" />
                      <span className="muted hit-facts">
                        {sortBy === "size" ? formatBytes(h.size) : formatDate(h.modified)}
                      </span>
                    </div>
                    {(h.title || h.format) && (
                      <div className="hit-meta muted">
                        {h.title ?? h.format}
                        {h.rows !== null && ` · ${h.rows.toLocaleString()} rows`}
                      </div>
                    )}
                    {h.matches.length > 0 && (
                      <div className="hit-vars">
                        {h.matches.slice(0, 10).map((v) => (
                          <span key={v.name} className="chip" title={v.label ?? undefined}>
                            {v.name}
                            {v.label && <span className="chip-label"> {v.label}</span>}
                          </span>
                        ))}
                        {h.matches.length > 10 && <span className="muted">+{h.matches.length - 10} more</span>}
                      </div>
                    )}
                    {h.lines.slice(0, 5).map(([n, text]) => (
                      <div
                        key={n}
                        className="hit-snippet mono"
                        onClick={(e) => {
                          e.stopPropagation();
                          open(h, { line: n });
                        }}
                      >
                        <span className="muted">{n}: </span>
                        {text}
                      </div>
                    ))}
                    {h.snippet && h.lines.length === 0 && (
                      <div className="hit-snippet">
                        <Snippet text={h.snippet} />
                      </div>
                    )}
                  </div>
                ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
