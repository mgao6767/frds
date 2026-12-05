// The replication manifest: the project's data, code and outputs as Markdown
// for a README, shown formatted, to copy. frds writes no file.

import { useEffect, useState } from "react";
import DOMPurify from "dompurify";
import { marked } from "marked";
import { errorMessage, replicationManifest } from "../api";
import { t } from "../i18n";

export default function ManifestView({ indexVersion }: { indexVersion: number }) {
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [asText, setAsText] = useState(false);
  const [copied, setCopied] = useState(false);
  const [again, setAgain] = useState(0);

  useEffect(() => {
    let live = true;
    setError(null);
    replicationManifest()
      .then((m) => live && setText(m))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [indexVersion, again]);

  const copy = () =>
    text !== null &&
    navigator.clipboard.writeText(text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });

  return (
    <div className="manifest-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{t("manifest.title")}</strong>
          <span className="muted">{t("manifest.hint")}</span>
        </div>
        <div className="manifest-actions">
          <button onClick={copy} disabled={text === null}>
            {copied ? t("manifest.copied") : t("manifest.copy")}
          </button>
          <button onClick={() => setAsText((v) => !v)}>{asText ? t("manifest.showFormatted") : t("manifest.showMarkdown")}</button>
          <button onClick={() => setAgain((n) => n + 1)}>{t("manifest.refresh")}</button>
        </div>
      </div>
      {error && <div className="message error">{error}</div>}
      {text === null && !error && <div className="message">{t("manifest.making")}</div>}
      {text !== null &&
        (asText ? (
          <pre className="manifest-body manifest-source selectable">{text}</pre>
        ) : (
          <div
            className="manifest-body manifest-prose selectable"
            // The Markdown is frds's own, from file names in the project; it is sanitised all the same.
            dangerouslySetInnerHTML={{ __html: DOMPurify.sanitize(marked.parse(text, { async: false }) as string) }}
          />
        ))}
    </div>
  );
}
