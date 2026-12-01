import { useEffect, useState } from "react";
import { errorMessage, FileHit, findFiles, relativePath } from "../api";

interface Props {
  root: string;
  query: string;
  /** Changes whenever the index is updated, so results are refreshed. */
  indexVersion: number;
  selected: string | null;
  onOpen: (hit: FileHit) => void;
}

/** Files matching a search: variable names plus tag:, reads:, writes: and text: terms. */
export default function VariableSearch({ root, query, indexVersion, selected, onOpen }: Props) {
  const [hits, setHits] = useState<FileHit[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    const timer = setTimeout(() => {
      findFiles(root, query)
        .then((h) => {
          if (!live) return;
          setHits(h);
          setError(null);
        })
        .catch((e) => live && setError(errorMessage(e)));
    }, 120);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [root, query, indexVersion]);

  if (error) return <div className="tree-note">{error}</div>;
  if (!hits) return <div className="tree-note">Searching…</div>;
  if (hits.length === 0)
    return (
      <div className="tree-note">
        Nothing matches every term of “{query}”. Plain words match variable names and labels (<code>ret*</code> for
        patterns). Also try <code>tag:</code>, <code>reads:</code>, <code>writes:</code> and <code>text:</code>.
      </div>
    );

  return (
    <div className="hits">
      <div className="hits-count muted">
        {hits.length === 500 ? "500+" : hits.length} file{hits.length === 1 ? "" : "s"}
      </div>
      {hits.map((h) => (
        <div
          key={h.path}
          className={`hit${selected === h.path ? " selected" : ""}`}
          onClick={() => onOpen(h)}
          title={h.path}
        >
          <div className="hit-path">
            {relativePath(root, h.path)}
            {h.kind !== "file" && (
              <span className={`badge badge-${h.kind === "dataset" ? "data" : h.kind === "paper" ? "paper" : "code"}`}>
                {h.kind === "dataset" ? "data" : h.kind === "paper" ? "paper" : "code"}
              </span>
            )}
          </div>
          {h.kind === "paper" && h.format && <div className="hit-meta muted">{h.format}</div>}
          {h.kind === "dataset" && (
            <div className="hit-meta muted">
              {h.format}
              {h.rows !== null && ` · ${h.rows.toLocaleString()} rows`}
              {h.variableCount !== null && ` · ${h.variableCount} variables`}
            </div>
          )}
          {h.matches.length > 0 && (
            <div className="hit-vars">
              {h.matches.slice(0, 8).map((v) => (
                <span key={v.name} className="chip" title={v.label ?? undefined}>
                  {v.name}
                  {v.label && <span className="chip-label"> {v.label}</span>}
                </span>
              ))}
              {h.matches.length > 8 && <span className="muted">+{h.matches.length - 8} more</span>}
            </div>
          )}
          {h.snippets.map((s, i) => (
            <div key={i} className="hit-snippet mono">
              {s.line !== null && <span className="muted">{s.line}: </span>}
              {s.text}
            </div>
          ))}
          {h.tags.length > 0 && (
            <div className="hit-vars">
              {h.tags.map((t) => (
                <span key={t} className="tag">
                  #{t}
                </span>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
