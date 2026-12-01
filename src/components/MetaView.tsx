import { ReactNode, useEffect, useState } from "react";
import { DataMeta, datasetMeta, Entry, errorMessage } from "../api";

/** The variables of a dataset whose rows frds cannot show yet (Stata, SPSS, Excel). */
export default function MetaView({ entry, extra }: { entry: Entry; extra?: ReactNode }) {
  const [meta, setMeta] = useState<DataMeta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");

  useEffect(() => {
    let live = true;
    setMeta(null);
    setError(null);
    datasetMeta(entry.path)
      .then((m) => live && setMeta(m))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [entry.path]);

  if (error) return <div className="message error">{error}</div>;
  if (!meta) return <div className="message">Reading {entry.name}…</div>;

  const f = filter.trim().toLowerCase();
  const vars = meta.variables
    .map((v, i) => ({ ...v, position: i + 1 }))
    .filter((v) => !f || v.name.toLowerCase().includes(f) || (v.label ?? "").toLowerCase().includes(f));
  const hasTypes = meta.variables.some((v) => v.dtype);
  const isExcel = meta.format === "Excel";

  return (
    <div className="data-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          <span className="muted">
            {meta.format}
            {meta.rows !== null && ` · ${meta.rows.toLocaleString()} rows`} · {meta.variables.length} variables
            {meta.label && ` · ${meta.label}`}
          </span>
        </div>
      </div>
      {extra}
      {meta.error && <div className="banner">Showing the last indexed variables. {meta.error}</div>}
      <div className="meta-body">
        <input
          className="search"
          placeholder="Filter variables by name or label"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
        <table className="vars">
          <thead>
            <tr>
              <th className="num">#</th>
              <th>Variable</th>
              {hasTypes && <th>Type</th>}
              <th>{isExcel ? "Sheet" : "Label"}</th>
            </tr>
          </thead>
          <tbody>
            {vars.map((v) => (
              <tr key={v.position}>
                <td className="num muted">{v.position}</td>
                <td className="mono">{v.name}</td>
                {hasTypes && <td className="mono muted">{v.dtype}</td>}
                <td>{v.label}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">Row preview for {meta.format.split(" ")[0]} files is not available yet.</p>
      </div>
    </div>
  );
}
