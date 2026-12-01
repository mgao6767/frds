import { useEffect, useRef, useState } from "react";
import { Entry, errorMessage, readText, TextPreview } from "../api";

interface Props {
  entry: Entry;
  /** Lines to mark, e.g. where a script reads or writes a file. */
  marks?: Map<number, "read" | "write">;
  /** A line to scroll to and highlight. */
  focusLine?: number | null;
}

export default function TextView({ entry, marks, focusLine }: Props) {
  const [preview, setPreview] = useState<TextPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const container = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let live = true;
    setPreview(null);
    setError(null);
    readText(entry.path)
      .then((p) => live && setPreview(p))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [entry.path]);

  useEffect(() => {
    if (!preview || !focusLine) return;
    const el = container.current?.querySelector(`[data-line="${focusLine}"]`);
    el?.scrollIntoView({ block: "center" });
  }, [preview, focusLine]);

  if (error) return <div className="message error">{error}</div>;
  if (!preview) return <div className="message">Loading…</div>;
  const lines = preview.text.split("\n");
  return (
    <div className="text-view" ref={container}>
      <pre>
        {lines.map((line, i) => {
          const n = i + 1;
          const mark = marks?.get(n);
          const cls = ["line", mark ? `mark-${mark}` : "", focusLine === n ? "focus" : ""].join(" ");
          return (
            <div key={i} className={cls} data-line={n}>
              <span className="lineno">{n}</span>
              <span>{line}</span>
            </div>
          );
        })}
      </pre>
      {preview.truncated && <div className="message">Showing the first 512 KB of this file.</div>}
    </div>
  );
}
