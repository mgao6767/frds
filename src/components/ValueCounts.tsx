import { useEffect, useState } from "react";
import { valueCounts } from "../api";
import { formatNumber, t } from "../i18n";

/** The most common values of a column, as a small bar list. With
 * `onRequest`, for a file too large to load, only when asked: counting
 * reads the whole file. */
export default function ValueCounts({ path, column, rows, onRequest = false }: { path: string; column: string; rows: number; onRequest?: boolean }) {
  const [counts, setCounts] = useState<[string | null, number][] | null>(null);
  const [asked, setAsked] = useState(!onRequest);

  useEffect(() => {
    setAsked(!onRequest);
  }, [path, column, onRequest]);

  useEffect(() => {
    let live = true;
    setCounts(null);
    if (!asked) return;
    valueCounts(path, column)
      .then((c) => live && setCounts(c))
      .catch(() => live && setCounts([]));
    return () => {
      live = false;
    };
  }, [path, column, asked]);

  if (!asked)
    return (
      <div className="uses" onClick={(e) => e.stopPropagation()}>
        <button className="link" onClick={() => setAsked(true)}>
          {t("data.countValuesLarge")}
        </button>
      </div>
    );
  if (!counts) return <div className="muted uses">{t("data.countingValues")}</div>;
  if (counts.length === 0) return null;
  const top = counts[0][1] || 1;
  return (
    <div className="counts" onClick={(e) => e.stopPropagation()}>
      <div className="muted">{t("data.mostCommon")}</div>
      {counts.map(([v, n], i) => (
        <div key={i} className="count-row" title={t(
            "data.countTitle",
            formatNumber(n),
            formatNumber((100 * n) / Math.max(rows, 1), { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
          )}>
          <span className="count-bar" style={{ width: `${(100 * n) / top}%` }} />
          <span className={`count-value mono${v === null ? " muted" : ""}`}>{v === null ? t("data.missingValue") : v === "" ? t("data.emptyValue") : v}</span>
          <span className="count-n muted">{formatNumber(n)}</span>
        </div>
      ))}
    </div>
  );
}
