import { ReactNode, useEffect, useRef, useState } from "react";
import { closeDataset, DatasetInfo, Entry, errorMessage, formatBytes, onDatasetCounted, openDataset, viewDataset } from "../api";
import { formatNumber, t } from "../i18n";
import Grid, { Sort } from "./Grid";
import SchemaPanel from "./SchemaPanel";

interface Props {
  entry: Entry;
  extra?: ReactNode;
  /** Changes when the file changes on disk. */
  diskVersion?: number;
  onOpenScript?: (path: string, line: number) => void;
  /** Words whose columns to highlight, e.g. from a search. */
  find?: string[];
}

/** A dataset in a read-only grid, with filtering, sorting and its schema. */
export default function DataView({ entry, extra, diskVersion = 0, onOpenScript, find }: Props) {
  const [info, setInfo] = useState<DatasetInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showSchema, setShowSchema] = useState(true);
  // The filtered or sorted rows, when a filter or sort is applied.
  const [view, setView] = useState<DatasetInfo | null>(null);
  const [filter, setFilter] = useState("");
  const [applied, setApplied] = useState("");
  const [sort, setSort] = useState<Sort | null>(null);
  const [viewError, setViewError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const viewKey = useRef<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);
  const path = entry.path;

  useEffect(() => {
    let live = true;
    setInfo(null);
    setError(null);
    openDataset(path)
      .then((i) => live && setInfo(i))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [path, reloadTick]);

  // A large file's rows are counted after it opens.
  useEffect(() => {
    const stop = onDatasetCounted((p, rows) => {
      if (p === path) setInfo((i) => i && { ...i, rowCount: rows, counting: false, atLeast: false });
    });
    return () => {
      stop.then((f) => f());
    };
  }, [path]);

  // View ▸ Toggle Schema Panel.
  useEffect(() => {
    const toggle = () => setShowSchema((v) => !v);
    window.addEventListener("frds:toggle-schema", toggle);
    return () => window.removeEventListener("frds:toggle-schema", toggle);
  }, []);

  // When the file changes on disk, show the new contents.
  const firstDisk = useRef(true);
  useEffect(() => {
    if (firstDisk.current) {
      firstDisk.current = false;
      return;
    }
    if (viewKey.current) closeDataset(viewKey.current).catch(() => {});
    viewKey.current = null;
    setView(null);
    setApplied("");
    setSort(null);
    setReloadTick((t) => t + 1);
  }, [diskVersion]);

  // Free the last filtered view when leaving.
  useEffect(
    () => () => {
      if (viewKey.current) closeDataset(viewKey.current).catch(() => {});
    },
    [],
  );

  const apply = async (nextFilter: string, nextSort: Sort | null) => {
    setViewError(null);
    const old = viewKey.current;
    if (!nextFilter.trim() && !nextSort) {
      setView(null);
      setApplied("");
      setSort(null);
      viewKey.current = null;
      if (old) closeDataset(old).catch(() => {});
      return;
    }
    setBusy(true);
    try {
      const v = await viewDataset(path, nextFilter.trim() || null, nextSort?.column ?? null, nextSort?.descending ?? false);
      viewKey.current = v.path;
      setView(v);
      setApplied(nextFilter.trim());
      setSort(nextSort);
      if (old) closeDataset(old).catch(() => {});
    } catch (e) {
      setViewError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const onHeaderClick = (column: string) => {
    // Ascending, then descending, then unsorted.
    const next: Sort | null =
      sort?.column !== column ? { column, descending: false } : !sort.descending ? { column, descending: true } : null;
    apply(applied, next);
  };

  if (error) return <div className="message error">{error}</div>;
  if (!info) return <div className="message">{t("data.opening", entry.name)}</div>;

  const shown = view ?? info;
  return (
    <div className="data-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          <span className="muted">
            {info.format.toUpperCase()} ·{" "}
            <span title={info.large ? t("data.largeHint") : undefined}>
              {view && applied
                ? t("data.rowsOf", formatNumber(view.rowCount), formatNumber(info.rowCount))
                : info.counting
                  ? t(info.atLeast ? "data.rowsCountingAtLeast" : "data.rowsCounting", formatNumber(info.rowCount))
                  : t("data.rows", formatNumber(info.rowCount))}
            </span>{" "}
            · {t("data.columns", info.columns.length)} · {formatBytes(info.fileSize)}
          </span>
        </div>
        <div className="header-actions">
          <button className="link" onClick={() => setShowSchema((s) => !s)}>
            {showSchema ? t("data.hideSchema") : t("data.showSchema")}
          </button>
        </div>
      </div>
      {extra}
      {info.note && <div className="banner">{info.note}</div>}
      <form
        className="filter-bar"
        onSubmit={(e) => {
          e.preventDefault();
          apply(filter, sort);
        }}
      >
        <input
          className="search mono"
          placeholder={t(info.large ? "data.filterPlaceholderLarge" : "data.filterPlaceholder")}
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          spellCheck={false}
        />
        <button type="submit" disabled={busy}>
          {busy ? t("data.filtering") : t("data.filter")}
        </button>
        {(applied || sort) && (
          <button
            type="button"
            className="link"
            onClick={() => {
              setFilter("");
              apply("", null);
            }}
          >
            {t("data.clear")}
          </button>
        )}
      </form>
      {viewError && <div className="banner error">{viewError}</div>}
      <div className="data-body">
        <Grid key={shown.path} info={shown} sort={sort} onHeaderClick={onHeaderClick} find={find} />
        {showSchema && <SchemaPanel info={info} onOpenScript={onOpenScript} find={find} />}
      </div>
    </div>
  );
}
