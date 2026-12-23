import { ReactNode, useEffect, useRef, useState } from "react";
import { Column, ColumnStats, columnStats, DatasetInfo, errorMessage, matchesFind, onStatsReady } from "../api";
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
  /** The rows `filter` leaves, when one is applied: the statistics are of them unless the whole file's are asked for. */
  view?: DatasetInfo | null;
  filter?: string;
  /** Another filter or sort is running, which will take the place of `view`. */
  busy?: boolean;
  /** How much a filter reads, for a large file. */
  filterReads?: number;
  /** Value labels by column name: a common value that has one is shown as its label. */
  valueLabels?: Record<string, Map<string, string>> | null;
  /** Told a common value clicked: the value itself, not its label; null is missing. */
  onFilterValue?: (column: Column, value: string | null) => void;
  /** With these, an expanded column also lists the scripts that mention it. */
  onOpenScript?: (path: string, line: number) => void;
  /** Words whose columns to highlight, e.g. from a search. */
  find?: string[];
  /** Tabs for the panels plugins add, shown above the schema. */
  tabs?: ReactNode;
  /** Told the column to bring into view in the rows: one opened here, or the first the filter finds when Enter is pressed. */
  onShowColumn?: (name: string) => void;
}

export default function SchemaPanel({ info, view = null, filter: applied = "", busy = false, filterReads, valueLabels = null, onOpenScript, find = [], tabs, onShowColumn, onFilterValue }: Props) {
  const list = useRef<HTMLDivElement>(null);
  const findKey = find.join(" ");
  useEffect(() => {
    list.current?.querySelector(".schema-item.found")?.scrollIntoView({ block: "center" });
  }, [findKey, info.path]);
  // Whether the whole file is described though a filter is on, until the filter is cleared.
  const [whole, setWhole] = useState(false);
  const filtered = !!view;
  useEffect(() => {
    if (!filtered) setWhole(false);
  }, [filtered]);
  // What is described, and a name for its rows: the same filter sorted another way leaves the same rows.
  const of = view && !whole ? view : info;
  const rows = of === info ? "file" : `view:${applied}`; // i18n-ignore: a key
  const [stats, setStats] = useState<{ rows: string; columns: Record<string, ColumnStats> } | null>(null);
  // The filtered rows' statistics, which nothing else keeps, for coming back to them from the whole file's.
  const kept = useRef<typeof stats>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [expanded, setExpanded] = useState<string | null>(null);
  const current = useRef(of.path);
  current.current = of.path;

  // A common value picked goes with the counts it is in: the keyboard then moves to what the panel describes, just
  // before the new counts, rather than back to the top of the window.
  const picked = useRef(false);
  const describes = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!picked.current || !describes.current) return;
    picked.current = false;
    if (document.activeElement === document.body) describes.current.focus({ preventScroll: true });
  }, [of.path]);

  // Statistics are worked out by a quiet background job and kept, so they
  // are either here at once or arrive when the job is done. Those of filtered
  // rows are worked out when asked, once a sort still running is through.
  const fetchStats = () => {
    const path = of.path;
    columnStats(path)
      .then((s) => {
        if (path !== current.current) return;
        setLoading(s === null);
        if (!s) return;
        const got = { rows, columns: Object.fromEntries(s.map((c) => [c.name, c])) };
        if (of !== info) kept.current = got;
        setStats(got);
      })
      .catch((e) => {
        if (path !== current.current) return;
        setLoading(false);
        setError(errorMessage(e));
      });
  };

  useEffect(() => {
    setError(null);
    setLoading(false);
    if (of !== info && kept.current?.rows === rows) {
      setStats(kept.current);
      return;
    }
    setLoading(of !== info);
    fetchStats();
    const stop = onStatsReady((p) => p === of.path && fetchStats());
    return () => {
      stop.then((f) => f());
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [info, of.path]);

  useEffect(() => setExpanded(null), [info.path]);

  const f = filter.trim().toLowerCase();
  const cols = info.columns.filter(
    (c) => !f || c.name.toLowerCase().includes(f) || (c.label ?? "").toLowerCase().includes(f),
  );

  return (
    <SidePanel className="schema" name="dataset" width={300}>
      {tabs}
      <div className="schema-stats-of" data-stats-of={of === info ? "file" : "view"}>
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
        {view && (
          <span className="schema-describes">
            <span className="muted">{of === info ? t("data.statsOfFile") : t("data.statsOfView", formatNumber(view.rowCount))} ·</span>{" "}
            <button ref={describes} type="button" className="link" data-stats-toggle="" onClick={() => setWhole((w) => !w)}>
              {of === info ? t("data.describeView") : t("data.describeFile")}
            </button>
          </span>
        )}
        {loading && <span className="muted stats-pending">{t("data.computingStats")}</span>}
        {/* A new filter or sort ends the wait for the statistics of the rows it replaces: nothing went wrong. */}
        {error && !(busy && of !== info) && <span className="error">{error}</span>}
      </div>
      <div className="schema-list" ref={list}>
        {cols.map((c) => {
          // No rows, no statistics: a share of none says nothing.
          const s = of !== info && of.rowCount === 0 ? undefined : stats?.columns[c.name];
          const outdated = stats?.rows === rows ? "" : " outdated";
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
                <div className={`schema-sub muted${outdated}`}>
                  {missing !== null && missing > 0
                    ? t("data.missingPercent", formatNumber(missing, { minimumFractionDigits: 1, maximumFractionDigits: 1 }))
                    : t("data.noMissing")}
                  {s.approxUnique !== null && ` · ${t("data.unique", formatNumber(Number(s.approxUnique)))}`}
                </div>
              )}
              {s && open && (
                <table className={`stats${outdated}`}>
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
              {open && (
                <ValueCounts
                  key={of.path}
                  path={of.path}
                  column={c}
                  rows={of.rowCount}
                  onRequest={of.large}
                  labels={valueLabels?.[c.name]}
                  pickReads={filterReads}
                  onPick={
                    onFilterValue &&
                    ((value) => {
                      picked.current = true;
                      onFilterValue(c, value);
                    })
                  }
                />
              )}
              {open && onOpenScript && (
                <VariableUses name={c.name} dataset={info.path} onOpenScript={onOpenScript} />
              )}
            </div>
          );
        })}
      </div>
      </div>
    </SidePanel>
  );
}
