// Changes: what changed in the project since it was marked (when an AI agent connected, or by hand):
// scripts, data and other files added, removed or changed, and outputs out of date since then, each
// newest first: lines added and removed against the copy kept of a script; a dataset's rows added, dropped and changed
// and its columns' summaries against what was read of it at the mark (when Settings ask frds to read datasets, which
// it does quietly after the mark, saying so here); and, with frds Pro, a comparison against a copy where one was kept.

import { useCallback, useEffect, useState } from "react";
import { baseName, errorMessage, formatBytes, formatDate, MarkChange, markChanges, MarkState, markNow, markStop, onMarkDone, onMarkProgress, onMarkStarted } from "../api";
import { FileIcon } from "../icons";
import { formatNumber, t } from "../i18n";
import { filePage, openFilePage } from "../plugins/host";
import { useProject } from "../shell/project";

const GROUPS = ["scripts", "data", "outputs", "documents", "stale", "other"] as const;

const n = (x: number | null | undefined) => (x === null || x === undefined ? "?" : formatNumber(x));

const openSettings = () => window.dispatchEvent(new CustomEvent("frds:open-settings", { detail: { section: "changes" } }));

/** What happened to a file, in a few words. */
function details(c: MarkChange): string[] {
  const out: string[] = [];
  // A notebook's code is compared: none of it changed, so only its outputs did.
  if (c.lines && c.lines[0] === 0 && c.lines[1] === 0 && /\.ipynb$/i.test(c.path)) out.push(t("changes.outputsOnly"));
  else if (c.lines) out.push(t("changes.lines", formatNumber(c.lines[0]), formatNumber(c.lines[1])));
  if (c.rows) out.push(c.rows[0] === null ? t("changes.rowsNow", n(c.rows[1])) : c.rows[1] === null ? t("changes.rowsThen", n(c.rows[0])) : t("changes.rows", n(c.rows[0]), n(c.rows[1])));
  if (c.what !== "added" && c.columnsAdded?.length) out.push(t("changes.columnsAdded", c.columnsAdded.join(", ")));
  if (c.columnsDropped?.length) out.push(t("changes.columnsDropped", c.columnsDropped.join(", ")));
  if (c.columnsRetyped?.length) out.push(t("changes.columnsRetyped", c.columnsRetyped.map(([name, a, b]) => `${name} (${a} → ${b})`).join(", ")));
  const r = c.rowShift;
  if (r) out.push(r.changed !== undefined && r.key?.length ? t("changes.rowShiftKey", formatNumber(r.added), formatNumber(r.dropped), formatNumber(r.changed), r.key.join(", ")) : t("changes.rowShift", formatNumber(r.added), formatNumber(r.dropped)));
  if (r?.repeated) out.push(r.key?.length ? t("changes.repeatedKey", formatNumber(r.repeated)) : t("changes.repeated", formatNumber(r.repeated)));
  if (c.counting) out.push(t("changes.counting"));
  if (c.what === "changed" && c.notRead) out.push(t(`changes.notRead.${c.notRead}` as "changes.notRead.large"));
  if (c.what === "changed" && c.notKept && c.group !== "data") out.push(t(`changes.notKept.${c.notKept}` as "changes.notKept.large"));
  return out;
}

const SHOWN_COLUMNS = 4;
const v = (x: string | number | null | undefined) => (x === null || x === undefined ? "–" : typeof x === "number" ? (Number.isInteger(x) ? formatNumber(x) : x.toPrecision(4)) : x);

/** How each column's summary changed, the first few. */
function columnLines(c: MarkChange): string[] {
  const cols = c.columnsChanged ?? [];
  const out = cols.slice(0, SHOWN_COLUMNS).map((s) => {
    const parts: string[] = [];
    if (s.missing) parts.push(t("changes.col.missing", v(s.missing[0]), v(s.missing[1])));
    if (s.min) parts.push(t("changes.col.min", v(s.min[0]), v(s.min[1])));
    if (s.max) parts.push(t("changes.col.max", v(s.max[0]), v(s.max[1])));
    if (s.mean) parts.push(t("changes.col.mean", v(s.mean[0]), v(s.mean[1])));
    if (s.distinct) parts.push(t("changes.col.distinct", v(s.distinct[0]), v(s.distinct[1])));
    return `${s.name}: ${parts.join(", ")}`;
  });
  if (cols.length > SHOWN_COLUMNS) out.push(t("changes.colMore", formatNumber(cols.length - SHOWN_COLUMNS)));
  return out;
}

function Row({ c, onCompare }: { c: MarkChange; onCompare: ((c: MarkChange) => void) | null }) {
  const { openFile, show } = useProject();
  const shown = show(c.path);
  const cut = Math.max(shown.lastIndexOf("/"), shown.lastIndexOf("\\"));
  const folder = cut > 0 ? shown.slice(0, cut) : "";
  const what = c.what === "stale" ? (c.upstream ? t("changes.becauseUpstream", show(c.because ?? "")) : t("changes.because", show(c.because ?? ""))) : t(`changes.${c.what}`);
  const more = details(c);
  const columns = columnLines(c);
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
        {columns.length > 0 && (
          <ul className="changes-columns muted">
            {columns.map((l) => (
              <li key={l}>{l}</li>
            ))}
          </ul>
        )}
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
    // More is known of the mark (a dataset read, a change counted): asked again, a moment later at most once.
    let soon: ReturnType<typeof setTimeout> | null = null;
    const progress = onMarkProgress(() => {
      if (soon) return;
      soon = setTimeout(() => {
        soon = null;
        setAgain((x) => x + 1);
      }, 300);
    });
    return () => {
      started.then((f) => f());
      done.then((f) => f());
      progress.then((f) => f());
      if (soon) clearTimeout(soon);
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
  const dataChanged = ch?.changes.some((c) => c.group === "data" && c.what === "changed") ?? false;

  return (
    <div className="changes-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{t("changes.title")}</strong>
          {since && <span className="muted">{since}</span>}
        </div>
        <div className="changes-head-actions">
          {marking && <span className="muted">{t("changes.marking")}</span>}
          {!marking && ch?.reading && (
            <>
              <span className="muted changes-reading" title={t("changes.readingHint")}>
                {t("changes.reading", formatNumber(ch.reading[0]), formatNumber(ch.reading[1]))}
              </span>
              <button title={t("changes.stopHint")} onClick={() => void markStop().then(() => setAgain((x) => x + 1))}>
                {t("changes.stop")}
              </button>
            </>
          )}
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
          <p>
            <button className="link" onClick={openSettings}>
              {t("changes.settings")}
            </button>
          </p>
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
          <p className="muted changes-kept">
            {ch.keptBytes > 0 && <>{t("changes.kept", formatBytes(ch.keptBytes))} · </>}
            {dataChanged && ch.printed === 0 && !ch.reading && <>{t("changes.sizesOnly")} </>}
            <button className="link" onClick={openSettings}>
              {t("changes.settings")}
            </button>
          </p>
        </div>
      )}
    </div>
  );
}
