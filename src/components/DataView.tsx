import { lazy, ReactNode, Suspense, useEffect, useRef, useState } from "react";
import { chooseSheet, closeDataset, Column, DatasetInfo, datasetIsOpen, datasetValueLabels, readRows, Entry, errorMessage, filterCondition, formatBytes, getSettings, isNumeric, onDatasetCounted, onDatasetSorted, openDataset, stopWork, viewDataset, workbookSheets, WorkbookSheets } from "../api";
import { formatNumber, locale, t } from "../i18n";
import Grid, { Sort } from "./Grid";
import SchemaPanel from "./SchemaPanel";
import Waited from "./Waited";
import DatasetPanelHost from "./DatasetPanelHost";
import { ALONE, useProject } from "../shell/project";
import { datasetPanelList, loadPlugins, onPluginsChanged, takePendingCell, takePendingFilter } from "../plugins/host";

// Loaded when a dataset's overview is first asked for.
const OverviewView = lazy(() => import("./OverviewView"));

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
/** A condition over a dataset's own columns, for the filter box's hint: a measure above a
 * value it takes and, if there is one, a short label equal to one, as in its first rows. */
export function filterExample(columns: { name: string; dtype: string }[], rows: (string | null)[][]): string {
  const name = (n: string) => (/^[A-Za-z_][A-Za-z0-9_]*$/.test(n) ? n : `"${n.replace(/"/g, '""')}"`);
  const first = (i: number) => rows.map((r) => r[i]).find((v) => v !== null && v !== undefined && v.trim() !== "") ?? null;
  const pick = (ok: (dtype: string) => boolean) => {
    for (let i = 0; i < columns.length; i++) {
      const v = ok(columns[i].dtype) ? first(i) : null;
      if (v !== null) return { column: columns[i].name, value: v };
    }
    return null;
  };
  // A measure (a fraction more than a count, which is often a code) and a label.
  const measure = pick((d) => /^(DOUBLE|FLOAT|REAL|DECIMAL)/i.test(d)) ?? pick((d) => /INT/i.test(d));
  const label = pick((d) => /^VARCHAR/i.test(d));
  const when = pick((d) => /^(DATE|TIMESTAMP)/i.test(d));
  const parts: string[] = [];
  if (measure && Number.isFinite(Number(measure.value))) parts.push(`${name(measure.column)} > ${measure.value}`);
  if (label && label.value.length <= 24) parts.push(`${name(label.column)} = '${label.value.replace(/'/g, "''")}'`);
  else if (when) parts.push(`${name(when.column)} >= '${when.value.slice(0, 10)}'`);
  return parts.join(" AND ");
}

export default function DataView({ entry, extra, diskVersion = 0, onOpenScript, find }: Props) {
  const { project } = useProject();
  const [info, setInfo] = useState<DatasetInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showSchema, setShowSchema] = useState(true);
  // The file's value labels (Stata and SPSS files carry them), and whether values are shown as their
  // labels or as the codes they are: a choice kept for every dataset.
  const [valueLabels, setValueLabels] = useState<Record<string, Map<string, string>> | null>(null);
  const [asLabels, setAsLabels] = useState(() => localStorage.getItem("frds-value-labels") !== "codes");
  // Whether what is known about the file (who writes and reads it, its tags and notes) is shown above
  // its rows, or the rows alone: a choice kept for every dataset.
  const [details, setDetails] = useState(() => localStorage.getItem("frds-data-details") !== "hidden");
  // The rows in the grid, or the dataset at a glance.
  const [mode, setMode] = useState<"rows" | "overview">("rows");
  // The panels plugins add beside the schema, and the one shown ("" is the schema).
  const [panels, setPanels] = useState(datasetPanelList);
  const [side, setSide] = useState("");
  const [goTo, setGoTo] = useState<{ row: number; column?: string; nonce: number } | null>(null);
  const [showColumn, setShowColumn] = useState<{ name: string; nonce: number } | null>(null);
  // The filtered or sorted rows, when a filter or sort is applied.
  const [view, setView] = useState<DatasetInfo | null>(null);
  const [filter, setFilter] = useState("");
  const [applied, setApplied] = useState("");
  const [sort, setSort] = useState<Sort | null>(null);
  const [viewError, setViewError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // The rest of a sorted view being sorted in the background, its first rows shown.
  const [rest, setRest] = useState(false);
  // Said for a moment when a sort is asked for while one runs.
  const [refused, setRefused] = useState(false);
  const refusedTimer = useRef<number | undefined>(undefined);
  // The latest filter and sort asked for, which may still be running: a
  // second click on a header goes on from it, and replaces it.
  const asked = useRef(0);
  const wanted = useRef<{ filter: string; sort: Sort | null } | null>(null);
  // From this size a filter or sort is said to read the whole file: a Parquet file is read in place whatever its size.
  const [largeFrom, setLargeFrom] = useState(1024 * 1024 * 1024);
  useEffect(() => {
    getSettings()
      .then((s) => setLargeFrom(s.largeFileMb * 1024 * 1024))
      .catch(() => {});
  }, []);
  // When it began.
  const since = useRef(0);
  // What the filter box held before the value clicked whose condition is being applied, to go back to if that is stopped.
  const before = useRef<string | null>(null);
  const viewKey = useRef<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);
  const lostAt = useRef(0);
  // A filter or sort to apply again once the file is open again.
  const again = useRef<{ filter: string; sort: Sort | null } | null>(null);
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

  // Value labels are asked for once the file is open, so its rows wait for nothing; other formats have none.
  const opened = !!info;
  useEffect(() => {
    setValueLabels(null);
    if (!opened || !/\.(dta|sav|zsav)$/i.test(path)) return;
    let live = true;
    datasetValueLabels(path)
      .then((sets) => {
        if (live && sets.length) setValueLabels(Object.fromEntries(sets.map(([name, pairs]) => [name, new Map(pairs)])));
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [path, opened, reloadTick]);

  // A large file's rows are counted after it opens.
  useEffect(() => {
    const stop = onDatasetCounted((p, rows) => {
      if (p === path) setInfo((i) => i && { ...i, rowCount: rows, counting: false, atLeast: false });
    });
    return () => {
      stop.then((f) => f());
    };
  }, [path]);

  // A sort shows its first rows at once and sorts the rest in the background. Once it has,
  // the rows on screen are read again: rows that tie may come in another order.
  const [sorted, setSorted] = useState(0);
  // Views sorted through, kept in case one is before its view is shown.
  const sortedKeys = useRef(new Set<string>());
  useEffect(() => {
    const stop = onDatasetSorted((p) => {
      sortedKeys.current.add(p);
      if (p === viewKey.current) {
        setRest(false);
        setSorted((n) => n + 1);
      }
    });
    return () => {
      stop.then((f) => f());
    };
  }, []);

  useEffect(() => {
    loadPlugins().then(() => setPanels(datasetPanelList()));
    return onPluginsChanged(() => setPanels(datasetPanelList()));
  }, []);

  // A cell asked for from a dataset page: now, if this tab is open, or when it opens.
  const takeCell = useRef<() => void>(() => {});
  takeCell.current = () => {
    const c = takePendingCell(path);
    if (!c) return;
    // The rows it is in, with no filter over them nor its words left in the box as if it still held.
    setMode("rows");
    if (viewKey.current) {
      setFilter("");
      apply("", null);
    }
    setGoTo({ ...c, nonce: Date.now() });
  };
  // A filter asked for by a plugin: typed into the filter box and applied.
  const takeFilter = useRef<() => void>(() => {});
  takeFilter.current = () => {
    // Once the dataset is open: the filter runs on it.
    if (!info) return;
    const f = takePendingFilter(path);
    if (f === null) return;
    // Its rows are what was asked for, not the overview, which is of the whole file.
    setMode("rows");
    setFilter(f);
    apply(f, sort);
  };
  useEffect(() => {
    takeCell.current();
    const mine = (e: Event) => (e as CustomEvent<{ path: string }>).detail.path.toLowerCase() === path.toLowerCase();
    const cell = (e: Event) => mine(e) && takeCell.current();
    const filtered = (e: Event) => mine(e) && takeFilter.current();
    window.addEventListener("frds:show-cell", cell);
    window.addEventListener("frds:filter", filtered);
    return () => {
      window.removeEventListener("frds:show-cell", cell);
      window.removeEventListener("frds:filter", filtered);
    };
  }, [path]);

  useEffect(() => {
    if (info) takeFilter.current();
  }, [info]);

  // The filter box's example, made of this dataset's own columns and its first rows' values.
  const [example, setExample] = useState("");
  // The columns are the same list until the file is opened again; the row count settling does not change them.
  const columns = info?.columns;
  useEffect(() => {
    setExample("");
    if (!columns) return;
    let live = true;
    readRows(path, 0, 20)
      .then((rows) => live && setExample(filterExample(columns, rows)))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [columns, path]);

  // Open the file again, keeping the filter and sort shown.
  const reopen = () => {
    again.current = applied || sort ? { filter: applied, sort } : null;
    if (viewKey.current) closeDataset(viewKey.current).catch(() => {});
    viewKey.current = null;
    setView(null);
    setReloadTick((n) => n + 1);
  };
  useEffect(() => {
    const a = again.current;
    if (!info || !a) return;
    again.current = null;
    apply(a.filter, a.sort);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [info]);

  // A workbook's sheets, once it is open; the row of them shows only for more than one.
  const [sheets, setSheets] = useState<WorkbookSheets | null>(null);
  const picking = useRef(0);
  useEffect(() => {
    if (!info) return;
    if (info.format !== "excel") {
      setSheets(null);
      return;
    }
    let live = true;
    workbookSheets(path)
      .then((s) => live && setSheets(s))
      .catch(() => live && setSheets(null));
    return () => {
      live = false;
    };
  }, [info, path]);

  // The sheet whose rows are shown: as the file was opened, else as last listed.
  const shownSheet = info?.sheet ?? sheets?.current ?? null;

  // What was shown is let go, for another sheet or the file as it is now: a filter or sort of its columns, one
  // still running too, and the grid, which goes before the file is let go so that it does not read rows that
  // are no longer there.
  const letGoOfRows = () => {
    asked.current++;
    if (busy) stopWork(path, "view").catch(() => {});
    if (viewKey.current) closeDataset(viewKey.current).catch(() => {});
    viewKey.current = null;
    wanted.current = null;
    again.current = null;
    setView(null);
    setFilter("");
    setApplied("");
    setSort(null);
    setGoTo(null);
    setBusy(false);
    setRest(false);
    setViewError(null);
    setInfo(null);
  };
  const letGo = useRef(letGoOfRows);
  letGo.current = letGoOfRows;

  // Another sheet chosen, here or in another view of the same file (a split's other side): the
  // file open is now that sheet's, so every view of it shows that sheet, as when the file changes on disk.
  useEffect(() => {
    const mine = (e: Event) => (e as CustomEvent<{ path: string }>).detail.path.toLowerCase() === path.toLowerCase();
    const choosing = (e: Event) => mine(e) && letGo.current();
    const chosen = (e: Event) => {
      if (!mine(e)) return;
      letGo.current();
      setReloadTick((n) => n + 1);
    };
    window.addEventListener("frds:sheet-choosing", choosing);
    window.addEventListener("frds:sheet-chosen", chosen);
    return () => {
      window.removeEventListener("frds:sheet-choosing", choosing);
      window.removeEventListener("frds:sheet-chosen", chosen);
    };
  }, [path]);

  // Show another sheet: its rows, columns and statistics replace the shown sheet's. The view opens
  // it again when the choice is told (above), with every other view of the file.
  const pickSheet = async (name: string) => {
    if (!sheets || name === shownSheet) return;
    const mine = ++picking.current;
    setSheets({ ...sheets, current: name });
    try {
      await chooseSheet(path, name);
    } catch (e) {
      if (mine === picking.current) setError(errorMessage(e));
    }
  };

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
    letGo.current();
    setReloadTick((t) => t + 1);
  }, [diskVersion]);

  // Free the last filtered view when leaving.
  useEffect(
    () => () => {
      // A view still being made is let go when it comes.
      asked.current++;
      if (viewKey.current) closeDataset(viewKey.current).catch(() => {});
    },
    [],
  );

  // Only the latest request counts: the backend stops one still running
  // when the next begins, and an earlier result, if it comes, is dropped.
  const apply = async (nextFilter: string, nextSort: Sort | null) => {
    const mine = ++asked.current;
    before.current = null;
    // A cell shown for a panel is a row of the file, not of the new view.
    setGoTo(null);
    // Nor is a column picked in the schema gone back to: the new view's grid would scroll to it again.
    setShowColumn(null);
    setViewError(null);
    setRest(false);
    const old = viewKey.current;
    if (!nextFilter.trim() && !nextSort) {
      if (busy) stopWork(path, "view").catch(() => {});
      wanted.current = null;
      setBusy(false);
      setView(null);
      setApplied("");
      setSort(null);
      viewKey.current = null;
      if (old) closeDataset(old).catch(() => {});
      return;
    }
    wanted.current = { filter: nextFilter.trim(), sort: nextSort };
    since.current = Date.now();
    setBusy(true);
    try {
      const v = await viewDataset(path, nextFilter.trim() || null, nextSort?.column ?? null, nextSort?.descending ?? false);
      if (mine !== asked.current) {
        closeDataset(v.path).catch(() => {});
        return;
      }
      viewKey.current = v.path;
      setRest(v.firstSorted !== undefined && !sortedKeys.current.has(v.path));
      setView(v);
      setApplied(nextFilter.trim());
      setSort(nextSort);
      if (old) closeDataset(old).catch(() => {});
    } catch (e) {
      if (mine === asked.current) setViewError(errorMessage(e));
    } finally {
      if (mine === asked.current) {
        wanted.current = null;
        before.current = null;
        setBusy(false);
      }
    }
  };

  const stop = () => {
    asked.current++;
    wanted.current = null;
    setBusy(false);
    // The rows stay as they were, and so does the box, unless its words were typed.
    if (before.current !== null) setFilter(before.current);
    before.current = null;
    stopWork(path, "view").catch(() => {});
  };

  // A sort runs to its end or is stopped before another can begin.
  const refuse = () => {
    setRefused(true);
    window.clearTimeout(refusedTimer.current);
    refusedTimer.current = window.setTimeout(() => setRefused(false), 4000);
  };
  useEffect(() => () => window.clearTimeout(refusedTimer.current), []);

  // Stopping the rest of a sort gives up the sort: the rows go back to the file's order.
  const stopRest = () => apply(applied, null);

  // A value clicked: the condition for it is added to what the filter box holds and applied, the sort kept.
  const filterByValue = async (column: Column, value: string | null, exclude: boolean) => {
    if (busy || rest) return refuse();
    const mine = asked.current;
    try {
      const text = await filterCondition(filter, column.name, column.dtype, value, exclude);
      // Another filter or sort was asked for meanwhile, or the tab closed.
      if (mine !== asked.current) return;
      setFilter(text);
      if (text.trim() === applied) return;
      const applying = apply(text, sort);
      before.current = filter;
      await applying;
      // The rows come in a new grid, which would begin at the first column.
      if (mine + 1 === asked.current) setShowColumn({ name: column.name, nonce: Date.now() });
    } catch (e) {
      if (mine === asked.current) setViewError(errorMessage(e));
    }
  };

  const follow = (column: Column, value: string, label?: string) =>
    window.dispatchEvent(new CustomEvent("frds:follow", { detail: { column: column.name, value, numeric: isNumeric(column.dtype), label } }));

  const onHeaderClick = (column: string) => {
    if (busy || rest) return refuse();
    // Ascending, then descending, then unsorted, going on from a sort still
    // running if there is one.
    const current = wanted.current ? wanted.current.sort : sort;
    const next: Sort | null =
      current?.column !== column ? { column, descending: false } : !current.descending ? { column, descending: true } : null;
    apply(wanted.current ? wanted.current.filter : applied, next);
  };

  if (error)
    return (
      <div className="message error">
        {error}{" "}
        <button className="link" onClick={() => setReloadTick((n) => n + 1)}>
          {t("data.openAgain")}
        </button>
      </div>
    );
  if (!info) return <div className="message">{t("data.opening", entry.name)}</div>;

  const shown = view ?? info;
  // What a filter or sort reads, when that is much.
  const reads = info.large || (info.format === "parquet" && info.fileSize >= largeFrom) ? info.fileSize : undefined;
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
          <span className="segmented-control" role="radiogroup" aria-label={t("data.mode")} data-mode={mode}>
            <button type="button" role="radio" aria-checked={mode === "rows"} className={mode === "rows" ? "on" : ""} onClick={() => setMode("rows")}>
              {t("data.modeRows")}
            </button>
            <button type="button" role="radio" aria-checked={mode === "overview"} className={mode === "overview" ? "on" : ""} onClick={() => setMode("overview")}>
              {t("data.modeOverview")}
            </button>
          </span>
          {mode === "rows" && valueLabels && (
            <button
              className="link"
              data-value-labels={asLabels ? "labels" : "codes"}
              onClick={() =>
                setAsLabels((on) => {
                  localStorage.setItem("frds-value-labels", on ? "codes" : "labels");
                  return !on;
                })
              }
            >
              {asLabels ? t("data.showCodes") : t("data.showLabels")}
            </button>
          )}
          {extra && (
            <button
              className="link"
              data-details={details ? "shown" : "hidden"}
              onClick={() =>
                setDetails((on) => {
                  localStorage.setItem("frds-data-details", on ? "hidden" : "shown");
                  return !on;
                })
              }
            >
              {details ? t("data.hideDetails") : t("data.showDetails")}
            </button>
          )}
          {mode === "rows" && (
            <button className="link" onClick={() => setShowSchema((s) => !s)}>
              {showSchema ? t("data.hideSchema") : t("data.showSchema")}
            </button>
          )}
        </div>
      </div>
      {details && extra}
      {info.note && <div className="banner">{info.note}</div>}
      {mode === "overview" && (
        <Suspense fallback={<div className="message">{t("ov.working")}</div>}>
          <OverviewView key={`${info.path}:${reloadTick}`} info={info} />
        </Suspense>
      )}
      {mode === "rows" && (<>
      <form
        className="filter-bar"
        onSubmit={(e) => {
          e.preventDefault();
          if (busy || rest) return refuse();
          apply(filter, sort);
        }}
      >
        <input
          className="search mono"
          placeholder={example ? t(reads ? "data.filterPlaceholderLarge" : "data.filterPlaceholder", example) : t("data.filterPlaceholderPlain")}
          value={filter}
          onChange={(e) => {
            before.current = null;
            setFilter(e.target.value);
          }}
          spellCheck={false}
        />
        <button type="submit" disabled={busy || rest}>
          {t("data.filter")}
        </button>
        {(applied || sort || filter) && (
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
      {(busy || rest) && (
        <div className={refused ? "sort-status refused" : "sort-status"} role="status">
          <span className="sort-progress" aria-hidden="true" />
          <span className="sort-text">
            {refused
              ? t("data.sortRefused")
              : busy
                ? wanted.current?.sort
                  ? t(wanted.current.sort.descending ? "data.sortingDesc" : "data.sortingAsc", wanted.current.sort.column)
                  : t("data.filtering")
                : sort && view
                  ? t("data.sortingRest", formatNumber(view.firstSorted ?? 0), sort.column, formatNumber(Math.max(0, view.rowCount - (view.firstSorted ?? 0))))
                  : t("data.sorting")}
            {!refused && reads && ` ${t("data.readsWhole", formatBytes(reads))}`}
          </span>
          <Waited since={since.current} />
          <button type="button" onClick={busy ? stop : stopRest}>
            {t("data.stop")}
          </button>
        </div>
      )}
      {viewError && <div className="banner error">{viewError}</div>}
      <div className={busy ? "data-body working" : "data-body"}>
        <Grid
          key={shown.path}
          info={shown}
          version={sorted}
          sort={busy ? (wanted.current?.sort ?? null) : sort}
          onHeaderClick={onHeaderClick}
          find={find}
          goTo={goTo}
          valueLabels={asLabels ? valueLabels : null}
          showColumn={showColumn}
          onFilterValue={filterByValue}
          filterReads={reads}
          onFollow={project.id === ALONE ? undefined : follow}
          onRetry={reopen}
          onLost={async (p) => {
            // The tab's own file let go under it is opened again, silently, once in a while.
            if (p !== path || (await datasetIsOpen(p).catch(() => true))) return "failed";
            if (Date.now() - lostAt.current < 30_000) return "closed";
            lostAt.current = Date.now();
            reopen();
            return "reopened";
          }}
        />
        {showSchema && (() => {
          const tabs = panels.length > 0 && (
            <div className="side-tabs" role="tablist">
              {[
                { id: "", title: t("data.schema") },
                ...panels.map((p) => ({
                  id: `${p.plugin}/${p.panel.id}`,
                  title: p.panel.titles?.[locale()] ?? p.panel.titles?.[locale().split("-")[0]] ?? p.panel.title,
                })),
              ].map((tab) => (
                <button key={tab.id} role="tab" aria-selected={side === tab.id} className={side === tab.id ? "active" : ""} onClick={() => setSide(tab.id)}>
                  {tab.title}
                </button>
              ))}
            </div>
          );
          const chosen = panels.find((p) => `${p.plugin}/${p.panel.id}` === side);
          if (!chosen) return (
            <SchemaPanel
              info={info}
              view={view && applied ? view : null}
              filter={applied}
              busy={busy}
              filterReads={reads}
              valueLabels={asLabels ? valueLabels : null}
              onOpenScript={onOpenScript}
              find={find}
              tabs={tabs}
              onShowColumn={(name) => setShowColumn({ name, nonce: Date.now() })}
              onFilterValue={(column, value) => filterByValue(column, value, false)}
            />
          );
          return (
            <DatasetPanelHost
              plugin={chosen.plugin}
              panel={chosen.panel}
              info={info}
              name={entry.name}
              tabs={tabs}
              showCell={(row, column) => {
                // Rows are counted in the file; a filtered or sorted view is cleared first.
                if (view) {
                  setFilter("");
                  apply("", null);
                }
                setGoTo({ row, column, nonce: Date.now() });
              }}
            />
          );
        })()}
      </div>
      {sheets && sheets.names.length > 1 && (
        <div className="sheet-tabs" role="tablist" aria-label={t("data.sheets")} data-sheet-tabs="">
          {sheets.names.map((name) => (
            <button
              key={name}
              type="button"
              role="tab"
              data-sheet={name}
              aria-selected={name === shownSheet}
              className={name === shownSheet ? "active" : ""}
              onClick={() => pickSheet(name)}
            >
              {name}
            </button>
          ))}
        </div>
      )}
      </>)}
    </div>
  );
}
