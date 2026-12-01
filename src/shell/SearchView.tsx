import { useEffect, useRef, useState } from "react";
import { addSmartFolder, errorMessage, Hit, search } from "../api";
import { FileIcon } from "../icons";
import { useProject } from "./project";

const EXAMPLES = ["permno ret", "kind:data var:gvkey", "reads:crsp", "tag:draft", "ext:do merge", "in:code winsor*"];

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
  const { indexVersion, notesVersion, bumpNotes, openFile, show, settings } = useProject();
  const [draft, setDraft] = useState(query);
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [took, setTook] = useState<number | null>(null);
  const [saved, setSaved] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => setDraft(query), [query]);
  useEffect(() => input.current?.focus(), []);

  // Search as the person types, a moment after they stop.
  useEffect(() => {
    const q = draft.trim();
    if (!q) {
      setHits(null);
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
          onQuery(q);
        })
        .catch((e) => live && setError(errorMessage(e)));
    }, 150);
    return () => {
      live = false;
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [draft, indexVersion, notesVersion]);

  useEffect(() => setSaved(false), [draft]);

  const save = async () => {
    const name = draft.trim();
    if (!name) return;
    await addSmartFolder(name, name);
    setSaved(true);
    bumpNotes();
  };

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
          <button onClick={save} disabled={saved} title="Keep this search in the side bar">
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
            <code>name:</code>, <code>var:</code>, <code>tag:</code>, <code>reads:</code>, <code>writes:</code> and{" "}
            <code>uses:</code>.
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
          <div className="hits-count muted">
            {hits.length === 200 ? "200+" : hits.length} result{hits.length === 1 ? "" : "s"}
            {took !== null && ` · ${Math.max(1, Math.round(took))} ms`}
          </div>
          {hits.length === 0 && (
            <div className="message">Nothing matches every word of “{draft.trim()}”.</div>
          )}
          {hits.map((h) => (
            <div
              key={h.path}
              className="hit"
              onClick={() => openFile(h.path, { line: h.lines[0]?.[0] ?? null, preview: true })}
              onDoubleClick={() => openFile(h.path, { line: h.lines[0]?.[0] ?? null })}
              title={h.path}
            >
              <div className="hit-path">
                {settings.fileIcons && <FileIcon name={h.name} cloud={h.cloud} />}
                <strong>{h.name}</strong>
                <span className="muted hit-folder">{show(h.path).replace(/[^\\/]*$/, "")}</span>
                {h.exact && <span className="badge badge-data">variable</span>}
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
                    openFile(h.path, { line: n });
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
      )}
    </div>
  );
}
