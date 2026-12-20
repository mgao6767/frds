import { ReactNode, useEffect, useRef, useState } from "react";
import { ColumnStats, columnStats, DatasetInfo, errorMessage, matchesFind, onStatsReady } from "../api";
import { formatNumber, t } from "../i18n";
import VariableUses from "./VariableUses";
import ValueCounts from "./ValueCounts";
import SidePanel from "./SidePanel";


function trimNumber(v: string | null): string {
  if (v === null) return "";
  const n = Number(v);
  if (v.trim() === "" || Number.isNaN(n)) return v;
  if (Number.isInteger(n)) return v;
  return Math.abs(n) >= 1e6 || Math.abs(n) < 1e-3 ? n.toPrecision(4) : n.toFixed(4).replace(/0+$/, "");
}

interface Props {
  info: DatasetInfo;
  /** With these, an expanded column also lists the scripts that mention it. */
  onOpenScript?: (path: string, line: number) => void;
  /** Words whose columns to highlight, e.g. from a search. */
  find?: string[];
  /** Tabs for the panels plugins add, shown above the schema. */
  tabs?: ReactNode;
  /** Told the column to bring into view in the rows: one opened here, or the first the filter finds when Enter is pressed. */
  onShowColumn?: (name: string) => void;
}

export default function SchemaPanel({ info, onOpenScript, find = [], tabs, onShowColumn }: Props) {
  const list = useRef<HTMLDivElement>(null);
  const findKey = find.join(" ");
  useEffect(() => {
    list.current?.querySelector(".schema-item.found")?.scrollIntoView({ block: "center" });
  }, [findKey, info.path]);
  const [stats, setStats] = useState<Record<string, ColumnStats> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [expanded, setExpanded] = useState<string | null>(null);
  const current = useRef(info.path);
  current.current = info.path;

  // Statistics are worked out by a quiet background job and kept, so they
  // are either here at once or arrive when the job is done.
  const fetchStats = () => {
    const path = info.path;
    columnStats(path)
      .then((s) => {
        if (path !== current.current) return;
        setLoading(s === null);
        if (s) setStats(Object.fromEntries(s.map((c) => [c.name, c])));
      })
      .catch((e) => {
        if (path !== current.current) return;
        setLoading(false);
        setError(errorMessage(e));
      });
  };

  useEffect(() => {
    setStats(null);
    setError(null);
    setLoading(false);
    fetchStats();
    const stop = onStatsReady((p) => p === info.path && fetchStats());
    return () => {
      stop.then((f) => f());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [info]);

  useEffect(() => setExpanded(null), [info.path]);

  const f = filter.trim().toLowerCase();
  const cols = info.columns.filter(
    (c) => !f || c.name.toLowerCase().includes(f) || (c.label ?? "").toLowerCase().includes(f),
  );

  return (
    <SidePanel className="schema" name="dataset" width={300}>
      {tabs}
      <div className="schema-head">
        <input
          className="search"
          placeholder={t("data.filterColumns", info.columns.length)}
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && cols.length) onShowColumn?.(cols[0].name);
          }}
          title={onShowColumn ? t("data.filterColumnsHint") : undefined}
        />
        {loading && <span className="muted stats-pending">{t("data.computingStats")}</span>}
        {error && <span className="error">{error}</span>}
      </div>
      <div className="schema-list" ref={list}>
        {cols.map((c) => {
          const s = stats?.[c.name];
          const missing = s?.nullPercentage ? Number(s.nullPercentage) : null;
          const open = expanded === c.name;
          return (
            <div
              key={c.name}
              className={`schema-item${open ? " open" : ""}${matchesFind(find, c.name, c.label) ? " found" : ""}`} onClick={() => {
                setExpanded(open ? null : c.name);
                if (!open) onShowColumn?.(c.name);
              }}>
              <div className="schema-row">
                <span className="col-name" title={c.name}>{c.name}</span>
                <span className="col-type">{c.dtype}</span>
              </div>
              {c.label && <div className="schema-label">{c.label}</div>}
              {s && (
                <div className="schema-sub muted">
                  {missing !== null && missing > 0
                    ? t("data.missingPercent", formatNumber(missing, { minimumFractionDigits: 1, maximumFractionDigits: 1 }))
                    : t("data.noMissing")}
                  {s.approxUnique !== null && ` · ${t("data.unique", formatNumber(Number(s.approxUnique)))}`}
                </div>
              )}
              {s && open && (
                <table className="stats">
                  <tbody>
                    {(
                      [
                        ["min", s.min],
                        ["max", s.max],
                        ["mean", s.mean],
                        ["std", s.std],
                        ["p25", s.q25],
                        ["median", s.q50],
                        ["p75", s.q75],
                      ] as const
                    )
                      .filter(([, v]) => v !== null)
                      .map(([k, v]) => (
                        <tr key={k}>
                          <th>{t("data.stat", k)}</th>
                          <td>{trimNumber(v)}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              )}
              {open && <ValueCounts path={info.path} column={c.name} rows={info.rowCount} onRequest={info.large} />}
              {open && onOpenScript && (
                <VariableUses name={c.name} dataset={info.path} onOpenScript={onOpenScript} />
              )}
            </div>
          );
        })}
      </div>
    </SidePanel>
  );
}
