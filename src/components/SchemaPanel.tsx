import { useEffect, useRef, useState } from "react";
import { ColumnStats, columnStats, DatasetInfo, errorMessage, matchesFind } from "../api";
import { formatNumber, t } from "../i18n";
import { useProject } from "../shell/project";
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
}

export default function SchemaPanel({ info, onOpenScript, find = [] }: Props) {
  const list = useRef<HTMLDivElement>(null);
  const findKey = find.join(" ");
  useEffect(() => {
    list.current?.querySelector(".schema-item.found")?.scrollIntoView({ block: "center" });
  }, [findKey, info.path]);
  const { settings } = useProject();
  const [stats, setStats] = useState<Record<string, ColumnStats> | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [expanded, setExpanded] = useState<string | null>(null);
  const current = useRef(info.path);
  current.current = info.path;

  const compute = () => {
    const path = info.path;
    setLoading(true);
    setError(null);
    columnStats(path)
      .then((s) => {
        if (path !== current.current) return;
        setStats(Object.fromEntries(s.map((c) => [c.name, c])));
      })
      .catch((e) => path === current.current && setError(errorMessage(e)))
      .finally(() => path === current.current && setLoading(false));
  };

  useEffect(() => {
    setStats(null);
    setError(null);
    setExpanded(null);
    setLoading(false);
    // Statistics read every row: never by themselves for a file too large
    // to load, and otherwise only once the first rows are on screen.
    if (info.large || info.rowCount > settings.autoStatsRows) return;
    const timer = setTimeout(compute, 300);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [info.path]);

  const f = filter.trim().toLowerCase();
  const cols = info.columns.filter(
    (c) => !f || c.name.toLowerCase().includes(f) || (c.label ?? "").toLowerCase().includes(f),
  );

  return (
    <SidePanel className="schema" name="dataset" width={300}>
      <div className="schema-head">
        <input
          className="search"
          placeholder={t("data.filterColumns", info.columns.length)}
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
        {!stats && !loading && (
          <button className="link" onClick={compute}>
            {info.large ? t("data.computeStatsLarge") : t("data.computeStats")}
          </button>
        )}
        {loading && <span className="muted">{t("data.computingStats")}</span>}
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
              className={`schema-item${open ? " open" : ""}${matchesFind(find, c.name, c.label) ? " found" : ""}`} onClick={() => setExpanded(open ? null : c.name)}>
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
