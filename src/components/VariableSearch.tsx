import { useEffect, useState } from "react";
import { DatasetHit, errorMessage, relativePath, searchVariables } from "../api";

interface Props {
  root: string;
  query: string;
  /** Changes whenever the index is updated, so results are refreshed. */
  indexVersion: number;
  selected: string | null;
  onOpen: (path: string) => void;
}

export default function VariableSearch({ root, query, indexVersion, selected, onOpen }: Props) {
  const [hits, setHits] = useState<DatasetHit[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    const timer = setTimeout(() => {
      searchVariables(root, query)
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
        No dataset has every variable in “{query}”. Use <code>*</code> for patterns, e.g. <code>ret*</code>.
      </div>
    );

  return (
    <div className="hits">
      <div className="hits-count muted">
        {hits.length === 500 ? "500+" : hits.length} dataset{hits.length === 1 ? "" : "s"}
      </div>
      {hits.map((h) => (
        <div
          key={h.path}
          className={`hit${selected === h.path ? " selected" : ""}`}
          onClick={() => onOpen(h.path)}
          title={h.path}
        >
          <div className="hit-path">{relativePath(root, h.path)}</div>
          <div className="hit-meta muted">
            {h.format}
            {h.rows !== null && ` · ${h.rows.toLocaleString()} rows`} · {h.variableCount} variables
          </div>
          <div className="hit-vars">
            {h.matches.slice(0, 8).map((v) => (
              <span key={v.name} className="chip" title={v.label ?? undefined}>
                {v.name}
                {v.label && <span className="chip-label"> {v.label}</span>}
              </span>
            ))}
            {h.matches.length > 8 && <span className="muted">+{h.matches.length - 8} more</span>}
          </div>
        </div>
      ))}
    </div>
  );
}
