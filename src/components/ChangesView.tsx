// Changes: what changed in the project since it was marked (when an AI agent connected, or by hand):
// scripts, data and other files added, removed or changed, and outputs out of date since then, each
// newest first, with a comparison against the copy kept at the mark.

import { useCallback, useEffect, useState } from "react";
import { baseName, errorMessage, formatBytes, formatDate, MarkChange, markChanges, MarkState, markNow, onMarkDone, onMarkStarted } from "../api";
import { FileIcon } from "../icons";
import { formatNumber, t } from "../i18n";
import { filePage, openFilePage } from "../plugins/host";
import { useProject } from "../shell/project";

const GROUPS = ["scripts", "data", "outputs", "documents", "stale", "other"] as const;

const n = (x: number | null | undefined) => (x === null || x === undefined ? "?" : formatNumber(x));

/** What happened to a file, in a few words. */
function details(c: MarkChange): string[] {
  const out: string[] = [];
  if (c.lines) out.push(t("changes.lines", formatNumber(c.lines[0]), formatNumber(c.lines[1])));
  if (c.rows) out.push(c.rows[0] === null ? t("changes.rowsNow", n(c.rows[1])) : t("changes.rows", n(c.rows[0]), n(c.rows[1])));
  if (c.what !== "added" && c.columnsAdded?.length) out.push(t("changes.columnsAdded", c.columnsAdded.join(", ")));
  if (c.columnsDropped?.length) out.push(t("changes.columnsDropped", c.columnsDropped.join(", ")));
  if (c.columnsRetyped?.length) out.push(t("changes.columnsRetyped", c.columnsRetyped.map(([name, a, b]) => `${name} (${a} → ${b})`).join(", ")));
  if (c.what === "changed" && c.notKept) out.push(t(`changes.notKept.${c.notKept}` as "changes.notKept.large"));
  return out;
}

function Row({ c, onCompare }: { c: MarkChange; onCompare: ((c: MarkChange) => void) | null }) {
  const { openFile, show } = useProject();
  const shown = show(c.path);
  const cut = Math.max(shown.lastIndexOf("/"), shown.lastIndexOf("\\"));
  const folder = cut > 0 ? shown.slice(0, cut) : "";
  const what = c.what === "stale" ? (c.upstream ? t("changes.becauseUpstream", show(c.because ?? "")) : t("changes.because", show(c.because ?? ""))) : t(`changes.${c.what}`);
  const more = details(c);
  return (
    <li className="changes-row">
      <FileIcon name={c.path} />
      <div className="changes-file">
        <div className="changes-name">
          <span className="changes-base" title={shown}>
            {baseName(c.path)}
          </span>
          {folder && <span className="muted changes-folder">{folder}</span>}
        </div>
        <div className="changes-what">
          <span className={`changes-tag changes-${c.what}`}>{what}</span>
          {more.length > 0 && <span className="muted">{more.join(" · ")}</span>}
        </div>
      </div>
      <span className="muted changes-when">{formatDate(c.time / 1000)}</span>
      <div className="changes-actions">
        {onCompare && c.what === "changed" && c.kept && (
          <button title={t("changes.compareHint")} onClick={() => onCompare(c)}>
            {t("changes.compare")}
          </button>
        )}
        {c.what !== "removed" && <button onClick={() => openFile(c.path)}>{t("changes.open")}</button>}
      </div>
    </li>
  );
}

export default function ChangesView({ indexVersion }: { indexVersion: number }) {
  const [state, setState] = useState<MarkState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [marking, setMarking] = useState(false);
  const [again, setAgain] = useState(0);

  useEffect(() => {
    let live = true;
    markChanges()
      .then((s) => {
        if (!live) return;
        setState(s);
        setMarking(s.marking);
      })
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [indexVersion, again]);

  useEffect(() => {
    const started = onMarkStarted(() => setMarking(true));
    const done = onMarkDone((why) => {
      setMarking(false);
      setError(why ? t("changes.failed", why) : null);
      setAgain((x) => x + 1);
    });
    return () => {
      started.then((f) => f());
      done.then((f) => f());
    };
  }, []);

  const mark = useCallback(() => {
    setMarking(true);
    setError(null);
    markNow().catch((e) => {
      setMarking(false);
      setError(t("changes.failed", errorMessage(e)));
    });
  }, []);

  // Compare is frds Pro's: offered only when it is there.
  const compare = filePage("frds.pro.compare", "compare") ? (c: MarkChange) => openFilePage(c.path, "frds.pro.compare", "compare", JSON.stringify({ with: c.kept })) : null;
  const ch = state?.changes ?? null;
  const since = ch ? (ch.why ? t("changes.sinceAgent", formatDate(ch.taken / 1000), ch.why) : t("changes.sinceYou", formatDate(ch.taken / 1000))) : null;

  return (
    <div className="changes-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{t("changes.title")}</strong>
          {since && <span className="muted">{since}</span>}
        </div>
        <div className="changes-head-actions">
          {marking && <span className="muted">{t("changes.marking")}</span>}
          <button title={t("changes.markNowHint")} onClick={mark} disabled={marking}>
            {t("changes.markNow")}
          </button>
        </div>
      </div>
      {error && <div className="message error">{error}</div>}
      {!state && !error && <div className="message">{t("changes.loading")}</div>}
      {state && !ch && (
        <div className="changes-empty">
          <strong>{t("changes.emptyTitle")}</strong>
          <p>{t("changes.emptyText")}</p>
        </div>
      )}
      {ch && (
        <div className="changes-body">
          {ch.changes.length === 0 && <p className="changes-nothing">{t("changes.nothing")}</p>}
          {GROUPS.map((g) => {
            const items = ch.changes.filter((c) => c.group === g);
            if (items.length === 0) return null;
            return (
              <section key={g} className="changes-group" data-group={g}>
                <h3>
                  {t(`changes.group.${g}`)} <span className="muted">{formatNumber(items.length)}</span>
                </h3>
                <ul>
                  {items.map((c) => (
                    <Row key={`${c.group}:${c.path}`} c={c} onCompare={compare} />
                  ))}
                </ul>
              </section>
            );
          })}
          {ch.keptBytes > 0 && <p className="muted changes-kept">{t("changes.kept", formatBytes(ch.keptBytes))}</p>}
        </div>
      )}
    </div>
  );
}
