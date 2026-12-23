import { useEffect, useState } from "react";
import { Column, formatBytes, labelOf, stopWork, valueCounts } from "../api";
import { formatNumber, t } from "../i18n";
import { shortValue } from "./Grid";

interface Props {
  path: string;
  column: Column;
  /** How many rows the counts are of. */
  rows: number;
  onRequest?: boolean;
  /** The column's value labels: a value that has one is shown as its label. */
  labels?: Map<string, string>;
  /** How much picking a value reads, for a large file. */
  pickReads?: number;
  /** Told the value clicked, not its label; null is missing. */
  onPick?: (value: string | null) => void;
}

/** The most common values of a column, as a small bar list. Values
 * counted before show at once. With `onRequest`, for a file too large to
 * load, others are counted only when asked, since that reads the whole
 * file. Closing the column stops a count still running. */
export default function ValueCounts({ path, column: { name: column, dtype }, rows, onRequest = false, labels, pickReads, onPick }: Props) {
  const [counts, setCounts] = useState<[string | null, number][] | null>(null);
  // Whether to count: at once for a loaded file; for a large one, when
  // nothing was kept and the button is pressed.
  const [asked, setAsked] = useState(!onRequest);
  const [kept, setKept] = useState<boolean | null>(onRequest ? null : false);

  useEffect(() => {
    let live = true;
    setCounts(null);
    setAsked(!onRequest);
    setKept(onRequest ? null : false);
    if (onRequest)
      valueCounts(path, column, true)
        .then((c) => {
          if (!live) return;
          setKept(c !== null);
          if (c) setCounts(c);
        })
        .catch(() => live && setKept(false));
    return () => {
      live = false;
    };
  }, [path, column, onRequest]);

  useEffect(() => {
    if (!asked) return;
    let live = true;
    let done = false;
    valueCounts(path, column)
      .then((c) => live && setCounts(c ?? []))
      .catch(() => live && setCounts([]))
      .finally(() => (done = true));
    return () => {
      live = false;
      if (!done) stopWork(path, "counts").catch(() => {});
    };
  }, [path, column, asked]);

  if (!asked && kept === null) return null;
  if (!asked && !kept)
    return (
      <div className="uses" onClick={(e) => e.stopPropagation()}>
        <button className="link" title={t("data.mostCommonLargeHint")} onClick={() => setAsked(true)}>
          {t("data.showMostCommon")}
        </button>
        <span className="muted"> · {t("data.mostCommonLargeHint")}</span>
      </div>
    );
  if (!counts) return <div className="muted uses">{t("data.countingValues")}</div>;
  if (counts.length === 0) return null;
  const top = counts[0][1] || 1;
  return (
    <div className="counts" onClick={(e) => e.stopPropagation()}>
      <div className="muted">{t("data.mostCommon")}</div>
      {counts.map(([v, n], i) => {
        const share = t("data.countTitle", formatNumber(n), formatNumber((100 * n) / Math.max(rows, 1), { minimumFractionDigits: 1, maximumFractionDigits: 1 }));
        const label = v === null ? undefined : labelOf(labels, dtype, v);
        const row = (
          <>
            <span className="count-bar" style={{ width: `${(100 * n) / top}%` }} />
            <span className={`count-value mono${v === null ? " muted" : ""}`}>{v === null ? t("data.missingValue") : v === "" ? t("data.emptyValue") : (label ?? v)}</span>
            <span className="count-n muted">{formatNumber(n)}</span>
          </>
        );
        if (!onPick)
          return (
            <div key={i} className="count-row" title={share}>
              {row}
            </div>
          );
        return (
          <button key={i} type="button" className="count-row" data-count-value={v ?? ""} title={`${t("data.onlyRows", column, v === null ? null : shortValue(v))}${pickReads ? ` (${t("data.reads", formatBytes(pickReads))})` : ""}\n${share}`} onClick={() => onPick(v)}>
            {row}
          </button>
        );
      })}
    </div>
  );
}
