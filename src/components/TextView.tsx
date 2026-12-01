import { useEffect, useState } from "react";
import { Entry, errorMessage, readText, TextPreview } from "../api";

export default function TextView({ entry }: { entry: Entry }) {
  const [preview, setPreview] = useState<TextPreview | null>(null);
  const [error, setError] = useState<string | null>(null);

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

  if (error) return <div className="message error">{error}</div>;
  if (!preview) return <div className="message">Loading…</div>;
  const lines = preview.text.split("\n");
  return (
    <div className="text-view">
      <pre>
        {lines.map((line, i) => (
          <div key={i} className="line">
            <span className="lineno">{i + 1}</span>
            <span>{line}</span>
          </div>
        ))}
      </pre>
      {preview.truncated && <div className="message">Showing the first 512 KB of this file.</div>}
    </div>
  );
}
