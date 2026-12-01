import { ReactNode, useEffect, useState } from "react";
import { Entry, errorMessage, Paper, paperInfo } from "../api";

/** A paper's title, authors, journal and DOI, with the start of its text. */
export default function PaperView({ entry, extra }: { entry: Entry; extra?: ReactNode }) {
  const [paper, setPaper] = useState<Paper | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setPaper(null);
    setError(null);
    paperInfo(entry.path)
      .then((p) => live && setPaper(p))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [entry.path]);

  if (error) return <div className="message error">{error}</div>;
  if (!paper) return <div className="message">Reading {entry.name}…</div>;
  return (
    <div className="data-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          <span className="muted">
            PDF · {paper.pages} page{paper.pages === 1 ? "" : "s"}
          </span>
        </div>
      </div>
      {extra}
      <div className="paper">
        <h2 className="paper-title">{paper.title ?? entry.name}</h2>
        {paper.authors.length > 0 && <div className="paper-authors">{paper.authors.join(", ")}</div>}
        <div className="muted">
          {[paper.journal, paper.year].filter(Boolean).join(", ")}
          {paper.doi && (
            <>
              {paper.journal || paper.year ? " · " : ""}
              DOI <span className="mono selectable">{paper.doi}</span>
            </>
          )}
        </div>
        {paper.excerpt && <p className="paper-excerpt">{paper.excerpt.slice(0, 1500)}…</p>}
      </div>
    </div>
  );
}
