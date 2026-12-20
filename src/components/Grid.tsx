import "@glideapps/glide-data-grid/dist/index.css";
import { useTheme } from "../plugins/host";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import DataEditor, {
  CompactSelection,
  DataEditorRef,
  GridCell,
  GridSelection,
  GridCellKind,
  GridColumn,
  Item,
  Rectangle,
  Theme,
} from "@glideapps/glide-data-grid";
import { DatasetInfo, errorMessage, getSettings, isNumeric, isTemporal, matchesFind, onSettingsChanged, readRows, Row } from "../api";
import { t } from "../i18n";
import { useZoom, ZoomBadge } from "./zoom";
import { useContextMenu } from "../shell/ContextMenu";

// How many leading columns each set of columns keeps in place, while the app is open: a dataset
// filtered or sorted is another view with the same columns, and keeps them.
const frozenBy = new Map<string, number>();

const PAGE = 500;

const textWidth = (chars: number) => Math.min(Math.max(56, chars * 7 + 20), 320);

// Denser than the grid's defaults, closer to a spreadsheet; zoomed, everything in proportion.
const compact = (z: number): Partial<Theme> => ({
  baseFontStyle: `${Math.round(12 * z)}px`,
  headerFontStyle: `600 ${Math.round(12 * z)}px`,
  markerFontStyle: `${Math.round(10 * z)}px`,
  cellHorizontalPadding: Math.round(6 * z),
  cellVerticalPadding: Math.round(2 * z),
  headerIconSize: Math.round(16 * z),
});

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

const NO_WORDS: string[] = [];

// A value's colour says what kind its column is, as Stata's Data Editor does: text in a warm ink, dates and
// times in a cool one, numbers in the plain ink. Each is dark enough on its ground to read as easily as the plain.
// A value shown as its label (a Stata or SPSS value label) is in a third, as Stata shows one.
const KIND_INK = {
  text: { light: "#96341c", dark: "#e9a58d" },
  time: { light: "#0d6b5e", dark: "#7fd4c1" },
  label: { light: "#1c5f8f", dark: "#8fc4ea" },
};

export interface Sort {
  column: string;
  descending: boolean;
}

const ROW_HEIGHT = 24;
const HEADER_HEIGHT = 28;

interface Props {
  /** What to show; `info.path` is the key rows are fetched with. */
  info: DatasetInfo;
  sort?: Sort | null;
  onHeaderClick?: (column: string) => void;
  /** When set, cells can be edited; an empty value means missing. */
  onCellEdit?: (row: number, column: string, value: string | null) => void;
  /** Called with the selected row positions. */
  onRowsSelected?: (rows: number[]) => void;
  /** Change to refetch the rows in place, keeping the scroll position. */
  version?: number;
  /** Words whose columns to tint and scroll to, e.g. from a search. */
  find?: string[];
  /** A cell to scroll to and mark; a new `nonce` asks again for the same cell. */
  goTo?: { row: number; column?: string; nonce: number } | null;
  /** Offered when the rows cannot be read: open the file again. */
  onRetry?: () => void;
  /** Told first when rows of `path` cannot be read: "reopened" if it opens the file again
   * itself, "closed" if the file is not open, else "failed". */
  onLost?: (path: string) => Promise<"reopened" | "closed" | "failed">;
  /** Value labels by column name: a value that has one is shown as its label. */
  valueLabels?: Record<string, Map<string, string>> | null;
  /** A column to bring into view, by name; a new `nonce` asks again. */
  showColumn?: { name: string; nonce: number } | null;
}

/**
 * A read-only grid over a dataset, fetching rows in pages as they scroll into
 * view. Give it a new `key` for each dataset so its caches start empty.
 */
export default function Grid({ info, sort, onHeaderClick, onCellEdit, onRowsSelected, version = 0, find = NO_WORDS, goTo = null, onRetry, onLost, valueLabels = null, showColumn = null }: Props) {
  const menu = useContextMenu();
  const columnsKey = useMemo(() => info.columns.map((c) => c.name).join("\u0001"), [info]);
  const [frozen, setFrozen] = useState(() => frozenBy.get(columnsKey) ?? 0);
  const freeze = (n: number) => {
    if (n) frozenBy.set(columnsKey, n);
    else frozenBy.delete(columnsKey);
    setFrozen(n);
  };
  // A column asked for is brought into view and tinted for a moment.
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => {
    if (!showColumn) return;
    const col = info.columns.findIndex((c) => c.name === showColumn.name);
    if (col < 0) return;
    grid.current?.scrollTo(col, 0, "horizontal", 0, 0, { hAlign: "center" });
    setShown(col);
    const done = setTimeout(() => setShown(null), 1600);
    return () => clearTimeout(done);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showColumn]);
  const [error, setError] = useState<string | null>(null);
  // The file is not open, and was not opened again: said calmly, without the message.
  const [closed, setClosed] = useState(false);
  const lost = useRef(onLost);
  lost.current = onLost;
  const alive = useRef(true);
  useEffect(
    () => () => {
      alive.current = false;
    },
    [],
  );
  const [widths, setWidths] = useState<Record<string, number>>({});
  const [autoWidths, setAutoWidths] = useState<number[]>([]);
  const pages = useRef(new Map<number, Row[]>());
  const pending = useRef(new Set<number>());
  const grid = useRef<DataEditorRef>(null);
  const wrap = useRef<HTMLDivElement | null>(null);
  const { zoom, setZoom, ref: zoomRef } = useZoom<HTMLDivElement>();
  const rowHeight = Math.round(ROW_HEIGHT * zoom);
  const headerHeight = Math.round(HEADER_HEIGHT * zoom);
  // A cell a panel asked to see, as [column, row].
  const [marked, setMarked] = useState<[number, number] | null>(null);
  const region = useRef<Rectangle>({ x: 0, y: 0, width: 1, height: 50 });
  const [selection, setSelection] = useState<GridSelection>({
    rows: CompactSelection.empty(),
    columns: CompactSelection.empty(),
  });
  const dark = useTheme() === "dark";
  const found = useMemo(
    () => info.columns.flatMap((c, i) => (matchesFind(find, c.name, c.label) ? [i] : [])),
    [info, find],
  );
  // Bring the first matching column into view.
  useEffect(() => {
    if (found.length) grid.current?.scrollTo(found[0], 0, "horizontal", 0, 0, { hAlign: "center" });
  }, [found]);
  // Show a cell a panel asked for.
  useEffect(() => {
    if (!goTo) return;
    const col = Math.max(0, goTo.column ? info.columns.findIndex((c) => c.name === goTo.column) : 0);
    const row = Math.min(Math.max(0, goTo.row), Math.max(0, info.rowCount - 1));
    // Marked with a tint rather than selected: the grid scrolls to a new
    // selection by itself, from where it last saw the view, which lags a
    // jump, and so landed far off. The row's place is known, rows being of
    // one height: it is put in the middle directly, and only the column is
    // left to the grid.
    setMarked([col, row]);
    // Asked for from another tab, this one is shown in the same moment, and
    // showing it (or its rows arriving) can reset the scroll: so the jump is
    // made once the grid is visible, and made again until it holds.
    let frame = 0;
    let tries = 0;
    let held = 0;
    const jump = () => {
      const scroller = wrap.current?.querySelector<HTMLElement>(".dvn-scroller");
      if (scroller && scroller.clientHeight > 0) {
        // Rows taller in all than a browser lets a page be (about 1.4 million
        // rows) are scrolled through in proportion: the grid maps the
        // scroller's position onto the rows' full height.
        const room = scroller.scrollHeight - scroller.clientHeight;
        const full = info.rowCount * rowHeight + headerHeight;
        const wanted = Math.max(0, row * rowHeight - (scroller.clientHeight - headerHeight) / 2 + rowHeight / 2);
        const top = Math.min(room, full > scroller.scrollHeight + 5 ? (wanted * room) / (full - scroller.clientHeight) : wanted);
        if (Math.abs(scroller.scrollTop - top) <= rowHeight) held++;
        else {
          held = 0;
          scroller.scrollTop = top;
          grid.current?.scrollTo(col, row, "horizontal", 0, 0, { hAlign: "center" });
        }
      }
      if (held < 3 && ++tries < 90) frame = requestAnimationFrame(jump);
    };
    frame = requestAnimationFrame(jump);
    return () => cancelAnimationFrame(frame);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [goTo]);
  const path = info.path;

  const columns: GridColumn[] = useMemo(
    () =>
      info.columns.map((c, i) => ({
        id: c.name,
        title: sort?.column === c.name ? `${c.name} ${sort.descending ? "▼" : "▲"}` : c.name,
        width: Math.round((widths[c.name] ?? autoWidths[i] ?? textWidth(c.name.length)) * zoom),
      })),
    [info, widths, autoWidths, sort, zoom],
  );

  // The columns kept in place are fewer when they would take most of the grid's width, so the rest can still be reached.
  const [room, setRoom] = useState(0);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const watch = new ResizeObserver(() => setRoom(el.clientWidth));
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  const kept = useMemo(() => {
    let n = 0;
    let wide = 0;
    while (n < Math.min(frozen, columns.length) && (wide += (columns[n] as { width: number }).width) <= room * 0.7) n++;
    return n;
  }, [frozen, columns, room]);

  // Each column's labels, by its place; a number is looked up as the number it is ("1.0" as "1").
  const labelMaps = useMemo(() => info.columns.map((c) => valueLabels?.[c.name]), [info, valueLabels]);
  const labelMapsNow = useRef(labelMaps);
  labelMapsNow.current = labelMaps;
  const labelOf = (col: number, value: string) => {
    const map = labelMapsNow.current[col];
    return map?.get(isNumeric(info.columns[col].dtype) ? String(Number(value)) : value);
  };
  // Size columns to fit the header and the first rows of data, as they are shown.
  const fit = (rows: Row[]) =>
    setAutoWidths(
      info.columns.map((c, i) =>
        textWidth(Math.max(c.name.length + 2, ...rows.slice(0, 200).map((r) => (r[i] == null ? 0 : (labelOf(i, r[i]!) ?? r[i]!).length)))),
      ),
    );

  const fetchPage = useCallback(
    async (page: number) => {
      const store = pages.current;
      const inflight = pending.current;
      if (store.has(page) || inflight.has(page)) return;
      inflight.add(page);
      try {
        const rows = await readRows(path, page * PAGE, PAGE);
        store.set(page, rows);
        if (page === 0) fit(rows);
        const cells: { cell: Item }[] = [];
        for (let r = 0; r < rows.length; r++)
          for (let c = 0; c < info.columns.length; c++) cells.push({ cell: [c, page * PAGE + r] });
        grid.current?.updateCells(cells);
      } catch (e) {
        // A grid gone, or a view let go as another took its place: nothing to say.
        if (!alive.current) return;
        const how = lost.current ? await lost.current(path) : "failed";
        if (how === "reopened" || !alive.current) return;
        setClosed(how === "closed");
        setError(errorMessage(e));
      } finally {
        inflight.delete(page);
      }
    },
    [path, info],
  );

  useEffect(() => {
    fetchPage(0);
  }, [fetchPage]);

  // After an edit, drop cached rows and fetch what is on screen again.
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    pages.current = new Map();
    pending.current = new Set();
    const r = region.current;
    for (let p = Math.floor(r.y / PAGE); p <= Math.floor((r.y + r.height) / PAGE); p++) fetchPage(p);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version]);

  const onVisibleRegionChanged = useCallback(
    (r: Rectangle) => {
      region.current = r;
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

  const numeric = useMemo(() => info.columns.map((c) => isNumeric(c.dtype)), [info]);
  // Whether values are coloured by kind is a setting, followed as it changes.
  const [coloured, setColoured] = useState(true);
  useEffect(() => {
    let live = true;
    getSettings().then((s) => live && setColoured(s.typeColours !== false)).catch(() => {});
    const stop = onSettingsChanged((s) => setColoured(s.typeColours !== false));
    return () => {
      live = false;
      stop.then((f) => f());
    };
  }, []);
  // Each column's ink: none for numbers, booleans and whatever else is neither text nor a time.
  const inks = useMemo(
    () =>
      info.columns.map((c, i) => {
        if (!coloured || numeric[i]) return undefined;
        const kind = isTemporal(c.dtype) ? KIND_INK.time : /^(VARCHAR|CHAR|TEXT|STRING|ENUM)/.test(c.dtype) ? KIND_INK.text : undefined;
        return kind && { textDark: dark ? kind.dark : kind.light };
      }),
    [info, numeric, coloured, dark],
  );
  // The grid draws again when the inks or the labels change, its columns as wide as what they now show.
  useEffect(() => {
    const top = pages.current.get(0);
    if (top) fit(top);
    const r = region.current;
    const cells: { cell: Item }[] = [];
    for (let y = r.y; y < r.y + r.height + 2; y++) for (let x = 0; x < info.columns.length; x++) cells.push({ cell: [x, y] });
    grid.current?.updateCells(cells);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inks, labelMaps]);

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
          allowOverlay: !!onCellEdit,
          readonly: !onCellEdit,
          themeOverride: { textDark: dark ? "#7d7d7d" : "#9a9a9a" },
          contentAlign: "center",
        };
      // Text that is there but empty is not a missing value, and is shown as what it is.
      if (value === "")
        return {
          kind: GridCellKind.Text,
          data: "",
          displayData: '""',
          allowOverlay: !!onCellEdit,
          readonly: !onCellEdit,
          themeOverride: { textDark: dark ? "#7d7d7d" : "#9a9a9a" },
          contentAlign: "left",
        };
      // A value with a label is shown, and copied, as its label; the value itself stays the cell's.
      const label = labelMaps[col]?.get(numeric[col] ? String(Number(value)) : value);
      if (label !== undefined)
        return {
          kind: GridCellKind.Text,
          data: value,
          displayData: label,
          copyData: label,
          allowOverlay: true,
          readonly: !onCellEdit,
          contentAlign: "left",
          themeOverride: coloured ? { textDark: dark ? KIND_INK.label.dark : KIND_INK.label.light } : undefined,
        };
      return {
        kind: GridCellKind.Text,
        data: value,
        displayData: value,
        allowOverlay: true,
        readonly: !onCellEdit,
        contentAlign: numeric[col] ? "right" : "left",
        themeOverride: inks[col],
      };
    },
    [numeric, inks, labelMaps, coloured, dark, onCellEdit],
  );

  if (error)
    return (
      <div className={onRetry ? "message" : "message error"}>
        {onRetry && closed ? t("data.rowsUnread") : error}
        {onRetry && (
          <>
            {" "}
            <button className="link" onClick={onRetry}>
              {t("data.loadRows")}
            </button>
          </>
        )}
      </div>
    );
  if (info.columns.length === 0) return <div className="message">{t("data.noColumns")}</div>;

  return (
    // The cell shown for a panel, as "column,row", for tests and for anything that reads the page.
    <div
      className="grid-wrap"
      ref={(e) => {
        wrap.current = e;
        zoomRef(e);
      }}
      data-cell={marked ? marked.join(",") : undefined}
    >
      <DataEditor
        ref={grid}
        columns={columns}
        rows={info.rowCount}
        getCellContent={getCellContent}
        onVisibleRegionChanged={onVisibleRegionChanged}
        onColumnResize={(c, w) => setWidths((x) => ({ ...x, [c.id as string]: w / zoom }))}
        onHeaderClicked={onHeaderClick ? (col) => onHeaderClick(info.columns[col].name) : undefined}
        freezeColumns={kept}
        onHeaderContextMenu={(col, e) => {
          e.preventDefault();
          if (col < 0) return;
          menu.show(new MouseEvent("contextmenu", { clientX: e.bounds.x + e.localEventX, clientY: e.bounds.y + e.localEventY }), [
            { label: t("data.freezeTo", info.columns[col].name), onClick: () => freeze(col + 1), disabled: frozen === col + 1, code: info.columns[col].name },
            { label: t("data.unfreeze"), onClick: () => freeze(0), disabled: frozen === 0 },
          ]);
        }}
        onCellEdited={
          onCellEdit
            ? ([col, row], v) => {
                if (v.kind !== GridCellKind.Text) return;
                onCellEdit(row, info.columns[col].name, v.data === "" ? null : v.data);
              }
            : undefined
        }
        gridSelection={selection}
        onGridSelectionChange={(s) => {
          setSelection(s);
          onRowsSelected?.(s.rows.toArray());
        }}
        rowMarkers={onRowsSelected ? "clickable-number" : "number"}
        smoothScrollX
        smoothScrollY
        getCellsForSelection
        width="100%"
        height="100%"
        theme={dark ? { ...compact(zoom), ...darkTheme } : compact(zoom)}
        rowHeight={rowHeight}
        highlightRegions={[
          ...found.map((x) => ({
            color: dark ? "rgba(91, 141, 239, 0.18)" : "rgba(47, 111, 223, 0.12)",
            range: { x, y: 0, width: 1, height: info.rowCount },
          })),
          ...(shown !== null
            ? [{ color: dark ? "rgba(255, 170, 60, 0.22)" : "rgba(255, 150, 30, 0.18)", range: { x: shown, y: 0, width: 1, height: info.rowCount } }]
            : []),
          ...(marked
            ? [{ color: dark ? "rgba(255, 170, 60, 0.35)" : "rgba(255, 150, 30, 0.3)", range: { x: marked[0], y: marked[1], width: 1, height: 1 } }]
            : []),
        ]}
        headerHeight={headerHeight}
      />
      <ZoomBadge zoom={zoom} onReset={() => setZoom(1)} />
    </div>
  );
}
