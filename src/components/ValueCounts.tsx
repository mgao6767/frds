import { useEffect, useState } from "react";
import { valueCounts } from "../api";
import { formatNumber, t } from "../i18n";

/** The most common values of a column, as a small bar list. */
export default function ValueCounts({ path, column, rows }: { path: string; column: string; rows: number }) {
  const [counts, setCounts] = useState<[string | null, number][] | null>(null);

  useEffect(() => {
    let live = true;
    setCounts(null);
    valueCounts(path, column)
      .then((c) => live && setCounts(c))
      .catch(() => live && setCounts([]));
    return () => {
      live = false;
    };
  }, [path, column]);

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
