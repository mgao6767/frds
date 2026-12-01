import { Fragment, ReactNode, useEffect, useState } from "react";
import { DataMeta, datasetMeta, Entry, errorMessage, matchesFind } from "../api";
import { formatNumber, t } from "../i18n";
import VariableUses from "./VariableUses";

/** The variables of a dataset whose rows frds cannot show yet (Stata, SPSS, Excel). */
interface Props {
  /** Words whose variables to highlight, e.g. from a search. */
  find?: string[];
  entry: Entry;
  extra?: ReactNode;
  onOpenScript?: (path: string, line: number) => void;
}

export default function MetaView({ entry, extra, onOpenScript, find = [] }: Props) {
  const [meta, setMeta] = useState<DataMeta | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [expanded, setExpanded] = useState<string | null>(null);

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
  if (!meta) return <div className="message">{t("data.reading", entry.name)}</div>;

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
            {meta.rows !== null && ` · ${t("data.rows", formatNumber(meta.rows))}`} · {t("data.variables", meta.variables.length)}
            {meta.label && ` · ${meta.label}`}
          </span>
        </div>
      </div>
      {extra}
      <div className="meta-body">
        <input
          className="search"
          placeholder={t("data.filterVariables")}
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
        <table className="vars">
          <thead>
            <tr>
              <th className="num">#</th>
              <th>{t("data.variable")}</th>
              {hasTypes && <th>{t("data.type")}</th>}
              <th>{isExcel ? t("data.sheet") : t("data.label")}</th>
            </tr>
          </thead>
          <tbody>
            {vars.map((v) => (
              <Fragment key={v.position}>
                <tr className={`var-row${matchesFind(find, v.name, v.label) ? " found" : ""}`} onClick={() => setExpanded(expanded === v.name ? null : v.name)}>
                  <td className="num muted">{v.position}</td>
                  <td className="mono">{v.name}</td>
                  {hasTypes && <td className="mono muted">{v.dtype}</td>}
                  <td>{v.label}</td>
                </tr>
                {expanded === v.name && onOpenScript && (
                  <tr>
                    <td />
                    <td colSpan={hasTypes ? 3 : 2}>
                      <VariableUses name={v.name} dataset={entry.path} onOpenScript={onOpenScript} />
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
        <p className="muted">{t("data.noPreview", meta.format.split(" ")[0])}</p>
      </div>
    </div>
  );
}
