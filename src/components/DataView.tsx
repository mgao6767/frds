import { ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import DataEditor, {
  DataEditorRef,
  GridCell,
  GridCellKind,
  GridColumn,
  Item,
  Rectangle,
  Theme,
} from "@glideapps/glide-data-grid";
import { DatasetInfo, Entry, errorMessage, formatBytes, isNumeric, openDataset, readRows, Row } from "../api";
import SchemaPanel from "./SchemaPanel";

const PAGE = 500;

const textWidth = (chars: number) => Math.min(Math.max(64, chars * 8 + 28), 360);

function useDarkMode(): boolean {
  const query = "(prefers-color-scheme: dark)";
  const [dark, setDark] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const m = window.matchMedia(query);
    const on = (e: MediaQueryListEvent) => setDark(e.matches);
    m.addEventListener("change", on);
    return () => m.removeEventListener("change", on);
  }, []);
  return dark;
}

const darkTheme: Partial<Theme> = {
  accentColor: "#5b8def",
  accentLight: "rgba(91, 141, 239, 0.2)",
  textDark: "#e6e6e6",
  textMedium: "#b0b0b0",
  textLight: "#8a8a8a",
  textBubble: "#ffffff",
  bgIconHeader: "#b0b0b0",
  fgIconHeader: "#1e1e1e",
  textHeader: "#c8c8c8",
  textHeaderSelected: "#000000",
  bgCell: "#1e1e1e",
  bgCellMedium: "#262626",
  bgHeader: "#252526",
  bgHeaderHasFocus: "#333333",
  bgHeaderHovered: "#2d2d2d",
  bgBubble: "#333333",
  bgBubbleSelected: "#444444",
  bgSearchResult: "#423c24",
  borderColor: "rgba(255, 255, 255, 0.08)",
  drilldownBorder: "rgba(255, 255, 255, 0.2)",
  linkColor: "#5b8def",
  headerBottomBorderColor: "rgba(255, 255, 255, 0.15)",
};

export default function DataView({ entry, extra }: { entry: Entry; extra?: ReactNode }) {
  const [info, setInfo] = useState<DatasetInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showSchema, setShowSchema] = useState(true);
  const [widths, setWidths] = useState<Record<string, number>>({});
  const [autoWidths, setAutoWidths] = useState<number[]>([]);
  const pages = useRef(new Map<number, Row[]>());
  const pending = useRef(new Set<number>());
  const grid = useRef<DataEditorRef>(null);
  const dark = useDarkMode();
  const path = entry.path;

  useEffect(() => {
    let live = true;
    setInfo(null);
    setError(null);
    setWidths({});
    setAutoWidths([]);
    pages.current = new Map();
    pending.current = new Set();
    const started = performance.now();
    openDataset(path)
      .then((i) => {
        if (!live) return;
        console.debug(`opened ${path} in ${Math.round(performance.now() - started)} ms`);
        setInfo(i);
      })
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [path]);

  const columns: GridColumn[] = useMemo(
    () =>
      (info?.columns ?? []).map((c, i) => ({
        id: c.name,
        title: c.name,
        width: widths[c.name] ?? autoWidths[i] ?? textWidth(c.name.length),
      })),
    [info, widths, autoWidths],
  );

  const fetchPage = useCallback(
    async (page: number) => {
      // Hold on to this dataset's cache so a late reply cannot land in another file's.
      const store = pages.current;
      const inflight = pending.current;
      if (store.has(page) || inflight.has(page)) return;
      inflight.add(page);
      try {
        const rows = await readRows(path, page * PAGE, PAGE);
        if (store !== pages.current) return;
        store.set(page, rows);
        if (page === 0 && info) {
          // Size columns to fit the header and the first rows of data.
          setAutoWidths(
            info.columns.map((c, i) =>
              textWidth(Math.max(c.name.length, ...rows.slice(0, 200).map((r) => r[i]?.length ?? 0))),
            ),
          );
        }
        const ncol = info?.columns.length ?? 0;
        const cells: { cell: Item }[] = [];
        for (let r = 0; r < rows.length; r++)
          for (let c = 0; c < ncol; c++) cells.push({ cell: [c, page * PAGE + r] });
        grid.current?.updateCells(cells);
      } catch (e) {
        if (store === pages.current) setError(errorMessage(e));
      } finally {
        inflight.delete(page);
      }
    },
    [path, info],
  );

  // Load the first page as soon as the dataset is open.
  useEffect(() => {
    if (info) fetchPage(0);
  }, [info, fetchPage]);

  const onVisibleRegionChanged = useCallback(
    (r: Rectangle) => {
      const first = Math.floor(r.y / PAGE);
      const last = Math.floor((r.y + r.height) / PAGE);
      for (let p = first; p <= last; p++) fetchPage(p);
      // Keep memory bounded on very long scrolls.
      if (pages.current.size > 40) {
        for (const p of pages.current.keys()) if (Math.abs(p - first) > 10) pages.current.delete(p);
      }
    },
    [fetchPage],
  );

  const numeric = useMemo(() => (info?.columns ?? []).map((c) => isNumeric(c.dtype)), [info]);

  const getCellContent = useCallback(
    ([col, row]: Item): GridCell => {
      const page = pages.current.get(Math.floor(row / PAGE));
      if (!page) return { kind: GridCellKind.Loading, allowOverlay: false };
      const value = page[row % PAGE]?.[col];
      if (value === null || value === undefined)
        return {
          kind: GridCellKind.Text,
          data: "",
          displayData: "·",
          allowOverlay: false,
          themeOverride: { textDark: dark ? "#666" : "#bbb" },
          contentAlign: "center",
        };
      return {
        kind: GridCellKind.Text,
        data: value,
        displayData: value,
        allowOverlay: true,
        readonly: true,
        contentAlign: numeric[col] ? "right" : "left",
      };
    },
    [numeric, dark],
  );

  if (error) return <div className="message error">{error}</div>;
  if (!info) return <div className="message">Opening {entry.name}…</div>;

  return (
    <div className="data-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          <span className="muted">
            {info.format.toUpperCase()} · {info.rowCount.toLocaleString()} rows · {info.columns.length} columns ·{" "}
            {formatBytes(info.fileSize)}
          </span>
        </div>
        <button className="link" onClick={() => setShowSchema((s) => !s)}>
          {showSchema ? "Hide schema" : "Show schema"}
        </button>
      </div>
      {extra}
      {info.note && <div className="banner">{info.note}</div>}
      <div className="data-body">
        <div className="grid-wrap">
          <DataEditor
            ref={grid}
            columns={columns}
            rows={info.rowCount}
            getCellContent={getCellContent}
            onVisibleRegionChanged={onVisibleRegionChanged}
            onColumnResize={(c, w) => setWidths((x) => ({ ...x, [c.id as string]: w }))}
            rowMarkers="number"
            smoothScrollX
            smoothScrollY
            getCellsForSelection
            width="100%"
            height="100%"
            theme={dark ? darkTheme : undefined}
          />
        </div>
        {showSchema && <SchemaPanel info={info} />}
      </div>
    </div>
  );
}
