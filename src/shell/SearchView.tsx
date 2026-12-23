import { useEffect, useMemo, useRef, useState } from "react";
import { addSmartFolder, baseName, Count, errorMessage, Facets, formatBytes, formatDate, Hit, Kind, search } from "../api";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { useContextMenu } from "./ContextMenu";
import { fileMenu } from "./menus";
import { useProject } from "./project";

const FILTERS = ["kind:", "ext:", "in:", "name:", "var:", "tag:", "reads:", "writes:", "uses:", "def:", "comment:", "found:"]; // i18n-ignore: filters, typed as they are
const EXAMPLES = ["permno ret", "kind:data var:gvkey", "reads:crsp", "def:lev*", "comment:todo", "in:code winsor*"]; // i18n-ignore: search queries, typed as they are

type GroupBy = "none" | "kind" | "folder" | "type" | "root";
type SortBy = "relevance" | "name" | "modified" | "size" | "path";

const KIND_NAMES = {
  data: "search.kind.data",
  code: "search.kind.code",
  paper: "search.kind.paper",
  text: "search.kind.text", // i18n-ignore: a message key
  other: "search.kind.other",
  dir: "search.kind.dir",
} as const;
const KIND_ORDER = ["data", "code", "paper", "text", "other", "dir"];

const PLACE_NAMES = {
  name: "search.place.name",
  variables: "search.place.variables",
  definitions: "search.place.definitions",
  contents: "search.place.contents",
  comments: "search.place.comments",
  notes: "search.place.notes",
} as const;

/** The name of a kind of file, in the person's language. */
const kindName = (k: string) => (k in KIND_NAMES ? t(KIND_NAMES[k as keyof typeof KIND_NAMES]) : k);
/** The name of a place a result matched, in the person's language. */
const placeName = (p: string) => (p in PLACE_NAMES ? t(PLACE_NAMES[p as keyof typeof PLACE_NAMES]) : p);

// Group keys for results with no extension, or at the top of the project.
const NO_EXTENSION = "\u0000noext";
const TOP_LEVEL = "\u0000top";

/** Choices that narrow the results, one per kind of choice. */
type Refine = Partial<Record<"kind" | "found" | "ext" | "in", string>>;

/** The choices as filters, the same ones the search box understands. */
function refineQuery(r: Refine): string {
  return Object.entries(r)
    .filter(([, v]) => v)
    .map(([k, v]) => (/[\s,"]/.test(v!) ? `${k}:"${v!.replace(/"/g, "")}"` : `${k}:${v}`))
    .join(" ");
}

/** A row of choices with counts; clicking the chosen one again clears it. */
function Chips({
  label,
  counts,
  chosen,
  name,
  onChoose,
}: {
  label: string;
  counts: Count[];
  chosen: string | undefined;
  name: (v: string) => string;
  onChoose: (v: string | undefined) => void;
}) {
  // Keep the chosen value visible even when nothing has it any more.
  const shown = chosen && !counts.some((c) => c.value === chosen) ? [...counts, { value: chosen, count: 0 }] : counts;
  if (shown.length < 2 && !chosen) return null;
  return (
    <div className="chips">
      <span className="chips-label muted">{label}</span>
      {shown.map((c) => (
        <button
          key={c.value}
          className={`chip-choice${c.value === chosen ? " active" : ""}`}
          onClick={() => onChoose(c.value === chosen ? undefined : c.value)}
          title={c.value}
        >
          {name(c.value)} <span className="muted">{c.count}</span>
        </button>
      ))}
    </div>
  );
}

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
  /** Bumped when search is asked for again: the box takes the caret. */
  nonce: number;
}

/**
 * Search across every file the index knows: names, variables, labels, the
 * text of scripts, notes and papers, ranked by BM25.
 */
export default function SearchView({ query, onQuery, nonce }: Props) {
  const ctx = useProject();
  const { indexVersion, notesVersion, bumpNotes, openFile, show, settings, folders } = ctx;
  const menu = useContextMenu();
  const [draft, setDraft] = useState(query);
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [total, setTotal] = useState(0);
  const [facets, setFacets] = useState<Facets | null>(null);
  const [refine, setRefine] = useState<Refine>({});
  const refined = refineQuery(refine);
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
  useEffect(() => input.current?.focus(), [nonce]);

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
    const timer = setTimeout(() => {
      const start = performance.now();
      search(q, refined)
        .then((r) => {
          if (!live) return;
          setHits(r.hits);
          setTotal(r.total);
          setFacets(r.facets);
          setError(null);
          setTook(performance.now() - start);
          reported.current = q;
          onQuery(q);
        })
        .catch((e) => live && setError(errorMessage(e)));
    }, 150);
    return () => {
      live = false;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, refined, indexVersion, notesVersion, settings.searchComments]);

  useEffect(() => setSaved(false), [draft, refined]);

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
      if (groupBy === "type") return h.ext ? `.${h.ext}` : NO_EXTENSION;
      if (groupBy === "root") return baseName(h.folder);
      const rel = show(h.path);
      const i = Math.max(rel.lastIndexOf("/"), rel.lastIndexOf("\\"));
      return i > 0 ? rel.slice(0, i) : folders.length > 1 ? baseName(h.folder) : TOP_LEVEL;
    };
    const map = new Map<string, Hit[]>();
    for (const h of sorted) map.set(keyOf(h), [...(map.get(keyOf(h)) ?? []), h]);
    const keys = [...map.keys()];
    if (groupBy === "kind") keys.sort((a, b) => KIND_ORDER.indexOf(a) - KIND_ORDER.indexOf(b));
    else if (sortBy === "relevance") keys.sort((a, b) => rank.get(map.get(a)![0].path)! - rank.get(map.get(b)![0].path)!);
    else keys.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    const title = (k: string) =>
      groupBy === "kind" ? kindName(k) : k === NO_EXTENSION ? t("search.noExtension") : k === TOP_LEVEL ? t("search.topLevel") : k;
    return keys.map((k) => ({ key: k, title: title(k), hits: map.get(k)! }));
  }, [hits, groupBy, sortBy, show, folders.length]);

  const save_ = async () => {
    const name = draft.trim();
    if (!name) return;
    await addSmartFolder(name, [name, refined].filter(Boolean).join(" "));
    setSaved(true);
    bumpNotes();
  };

  const open = (h: Hit, opts: { line?: number | null; preview?: boolean; side?: boolean } = {}) =>
    openFile(h.path, { line: opts.line ?? h.lines[0]?.line ?? null, preview: opts.preview, side: opts.side, find: draft.trim() });

  return (
    <div className="search-view">
      <div className="search-bar">
        <input
          ref={input}
          className="search big"
          placeholder={t("search.placeholder")}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          spellCheck={false}
        />
        {draft.trim() && (
          <button onClick={save_} disabled={saved} title={t("search.saveTitle")}>
            {saved ? t("search.saved") : t("search.save")}
          </button>
        )}
      </div>
      {!draft.trim() && (
        <div className="search-help">
          {/* What can be typed, shown by doing: filters to start with, searches to try. */}
          <div className="examples">
            {FILTERS.map((f) => (
              <button key={f} className="tag" onClick={() => (setDraft(f), input.current?.focus())}>
                {f}
              </button>
            ))}
          </div>
          <div className="examples">
            {EXAMPLES.map((e) => (
              <button key={e} className="tag muted-tag" onClick={() => setDraft(e)}>
                {e}
              </button>
            ))}
          </div>
          {!settings.indexContents && <p className="muted">{t("search.contentsOff")}</p>}
        </div>
      )}
      {error && <div className="message error">{error}</div>}
      {hits && (
        <div className="hits">
          {facets && (
            <div className="refine">
              <Chips
                label={t("search.chips.kind")}
                counts={facets.kinds}
                chosen={refine.kind}
                name={kindName}
                onChoose={(v) => setRefine({ ...refine, kind: v })}
              />
              <Chips
                label={t("search.chips.found")}
                counts={facets.foundIn}
                chosen={refine.found}
                name={placeName}
                onChoose={(v) => setRefine({ ...refine, found: v })}
              />
              <Chips
                label={t("search.chips.type")}
                counts={facets.exts.slice(0, 8)}
                chosen={refine.ext}
                name={(v) => `.${v}`}
                onChoose={(v) => setRefine({ ...refine, ext: v })}
              />
              {folders.length > 1 && (
                <Chips
                  label={t("search.chips.folder")}
                  counts={facets.folders}
                  chosen={refine.in}
                  name={baseName}
                  onChoose={(v) => setRefine({ ...refine, in: v })}
                />
              )}
              {refined && (
                <button className="link" onClick={() => setRefine({})}>
                  {t("search.clearChoices")}
                </button>
              )}
            </div>
          )}
          <div className="hits-head">
            <span className="muted">
              {t("search.results", total, formatNumber(total))}
              {total > hits.length && t("search.showingFirst", formatNumber(hits.length))}
              {took !== null && t("search.took", formatNumber(Math.max(1, Math.round(took))))}
            </span>
            <span className="spacer" />
            <label>
              {t("search.groupBy")}{" "}
              <select
                value={groupBy}
                onChange={(e) => {
                  setGroupBy(e.target.value as GroupBy);
                  save("frds.searchGroup", e.target.value);
                  setCollapsed(new Set());
                }}
              >
                <option value="none">{t("search.group.none")}</option>
                <option value="kind">{t("search.group.kind")}</option>
                <option value="folder">{t("search.group.folder")}</option>
                <option value="type">{t("search.group.type")}</option>
                {folders.length > 1 && <option value="root">{t("search.group.root")}</option>}
              </select>
            </label>
            <label>
              {t("search.sortBy")}{" "}
              <select
                value={sortBy}
                onChange={(e) => {
                  setSortBy(e.target.value as SortBy);
                  save("frds.searchSort", e.target.value);
                }}
              >
                <option value="relevance">{t("search.sort.relevance")}</option>
                <option value="name">{t("search.sort.name")}</option>
                <option value="modified">{t("search.sort.modified")}</option>
                <option value="size">{t("search.sort.size")}</option>
                <option value="path">{t("search.sort.path")}</option>
              </select>
            </label>
          </div>
          {hits.length === 0 && (
            <div className="message">
              {refined ? t("search.noneWithChoices") : t("search.noneForQuery", draft.trim())}
            </div>
          )}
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
                      {h.exact && <span className="badge badge-data">{t("search.variableBadge")}</span>}
                      {h.foundIn.length > 0 && (
                        <span className="muted hit-found">{t("search.foundIn", h.foundIn.map(placeName))}</span>
                      )}
                      <span className="spacer" />
                      <span className="muted hit-facts">
                        {sortBy === "size" ? formatBytes(h.size) : formatDate(h.modified)}
                      </span>
                    </div>
                    {(h.title || h.format) && (
                      <div className="hit-meta muted">
                        {h.title ?? h.format}
                        {h.rows !== null && t("search.rows", formatNumber(h.rows))}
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
                        {h.matches.length > 10 && <span className="muted">{t("search.moreMatches", formatNumber(h.matches.length - 10))}</span>}
                      </div>
                    )}
                    {h.lines.slice(0, 5).map((l) => (
                      <div
                        key={`${l.line}-${l.text}`}
                        className="hit-snippet mono"
                        onClick={(e) => {
                          e.stopPropagation();
                          open(h, { line: l.line });
                        }}
                      >
                        <span className="muted">{l.line}: </span>
                        {l.def ? t("common.def", l.def, l.text) : l.text}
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
