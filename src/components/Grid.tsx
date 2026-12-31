import "@glideapps/glide-data-grid/dist/index.css";
import { useTheme } from "../plugins/host";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import DataEditor, {
  CompactSelection,
  DataEditorRef,
  GetCellsThunk,
  GridCell,
  GridSelection,
  GridCellKind,
  GridColumn,
  Item,
  Rectangle,
  Theme,
} from "@glideapps/glide-data-grid";
import { Column, DatasetInfo, errorMessage, formatBytes, getSettings, isNumeric, isTemporal, labelOf, matchesFind, onSettingsChanged, readRows, Row } from "../api";
import { t } from "../i18n";
import { useZoom, ZoomBadge } from "./zoom";
import { MenuItem, useContextMenu } from "../shell/ContextMenu";
import { useProject } from "../shell/project";

// How many leading columns each set of columns keeps in place, while the app is open: a dataset
// filtered or sorted is another view with the same columns, and keeps them.
const frozenBy = new Map<string, number>();
// The columns hidden from view in each set of columns, likewise; the file keeps them all.
const hiddenBy = new Map<string, Set<string>>();

const PAGE = 500;
// The most one copy takes: rows past these are left, and said to be.
const COPY_ROWS = 100_000;
const COPY_CELLS = 2_000_000;
// How many rows one read for a copy asks for; the back end gives no more at once.
const COPY_READ = 10_000;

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

/** A value as a menu names it: on one line, and shortened when long. */
export function shortValue(value: string): string {
  if (value === "") return t("data.emptyValue");
  const line = value.replace(/\s+/g, " ");
  return line.length > 40 ? `${line.slice(0, 39)}…` : line;
}

// How the values of these types are written where the type is shown as SQL has it. A large CSV file's rows are shown as the
// file writes them, and a value written another way (12/31/1999) is not one that a condition could be made of.
const WRITTEN: [RegExp, RegExp][] = [
  [/^DATE$/, /^(-?infinity|\d{4,6}-\d\d-\d\d( \(BC\))?)$/],
  [/^TIMESTAMP(?!.*ZONE)/, /^(-?infinity|\d{4,6}-\d\d-\d\d( \(BC\))?([ T]\d\d:\d\d(:\d\d(\.\d+)?)?)?)$/],
  [/^TIMESTAMP.*ZONE$/, /^(-?infinity|\d{4,6}-\d\d-\d\d( \(BC\))?([ T]\d\d:\d\d(:\d\d(\.\d+)?)?)?([+-]\d\d(:\d\d)?)?)$/],
  [/^TIME$/, /^\d\d:\d\d:\d\d(\.\d*[1-9])?$/],
  [/^BOOLEAN$/, /^(true|false|t|f)$/i],
];
const asTyped = (dtype: string, value: string) => WRITTEN.every(([type, written]) => !type.test(dtype) || written.test(value));

/** A menu's words about a column, its name set apart: not where the words before it hold the same letters, as "rows" holds a column `r`. */
function about(name: string, words: (name: string) => string): { label: string; code?: string } {
  const label = words(name);
  return label.indexOf(name) === words("\u0001").indexOf("\u0001") ? { label, code: name } : { label };
}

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
  /** When set, a cell's menu offers the rows with its value, or without it: the value itself, not its label; null is missing. */
  onFilterValue?: (column: Column, value: string | null, exclude: boolean) => void;
  /** How much such a filter reads, where the file is large enough to say so before it is chosen. */
  filterReads?: number;
  /** When set, a cell's menu offers to follow its value through the project. */
  onFollow?: (column: Column, value: string, label?: string) => void;
}

/**
 * A read-only grid over a dataset, fetching rows in pages as they scroll into
 * view. Give it a new `key` for each dataset so its caches start empty.
 */
export default function Grid({ info, sort, onHeaderClick, onCellEdit, onRowsSelected, version = 0, find = NO_WORDS, goTo = null, onRetry, onLost, valueLabels = null, showColumn = null, onFilterValue, filterReads, onFollow }: Props) {
  const menu = useContextMenu();
  const { notify } = useProject();
  const columnsKey = useMemo(() => info.columns.map((c) => c.name).join("\u0001"), [info]);
  const [frozen, setFrozen] = useState(() => frozenBy.get(columnsKey) ?? 0);
  const freeze = (n: number) => {
    if (n) frozenBy.set(columnsKey, n);
    else frozenBy.delete(columnsKey);
    setFrozen(n);
  };
  const [selection, setSelection] = useState<GridSelection>({
    rows: CompactSelection.empty(),
    columns: CompactSelection.empty(),
  });
  const [hidden, setHidden] = useState<Set<string>>(() => hiddenBy.get(columnsKey) ?? new Set());
  const hide = (next: Set<string>) => {
    if (next.size) hiddenBy.set(columnsKey, next);
    else hiddenBy.delete(columnsKey);
    setHidden(next);
    // Cells and columns are selected by place, and the places move: they would now be other columns. Rows stay.
    setSelection((s) => ({ rows: s.rows, columns: CompactSelection.empty() }));
  };
  // The columns shown, by their place in the file; the grid's own places count only these.
  const vis = useMemo(() => info.columns.flatMap((c, i) => (hidden.has(c.name) ? [] : [i])), [info, hidden]);
  // Where the grid shows a column of the file, once a hidden one asked for is shown again.
  const placeOf = (col: number) => {
    const name = info.columns[col].name;
    if (hidden.has(name)) {
      const next = new Set(hidden);
      next.delete(name);
      hide(next);
      return info.columns.slice(0, col).filter((c) => !next.has(c.name)).length;
    }
    return vis.indexOf(col);
  };
  // A column asked for is brought into view and tinted for a moment; its place in the file is kept.
  const [shown, setShown] = useState<number | null>(null);
  useEffect(() => {
    if (!showColumn) return;
    const col = info.columns.findIndex((c) => c.name === showColumn.name);
    if (col < 0) return;
    const at = placeOf(col);
    requestAnimationFrame(() => grid.current?.scrollTo(at, 0, "horizontal", 0, 0, { hAlign: "center" }));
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
  const dark = useTheme() === "dark";
  const found = useMemo(
    () => info.columns.flatMap((c, i) => (matchesFind(find, c.name, c.label) ? [i] : [])),
    [info, find],
  );
  const foundShown = useMemo(() => found.map((i) => vis.indexOf(i)).filter((x) => x >= 0), [found, vis]);
  // Bring the first matching column into view.
  useEffect(() => {
    if (foundShown.length) grid.current?.scrollTo(foundShown[0], 0, "horizontal", 0, 0, { hAlign: "center" });
    // eslint-disable-next-line react-hooks/exhaustive-deps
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
    const at = placeOf(col);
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
          grid.current?.scrollTo(at, row, "horizontal", 0, 0, { hAlign: "center" });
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
      vis.map((i) => {
        const c = info.columns[i];
        return {
          id: c.name,
          title: sort?.column === c.name ? `${c.name} ${sort.descending ? "▼" : "▲"}` : c.name,
          width: Math.round((widths[c.name] ?? autoWidths[i] ?? textWidth(c.name.length)) * zoom),
        };
      }),
    [info, vis, widths, autoWidths, sort, zoom],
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
  // How many columns are drawn, and how many of them are kept at the left.
  const drawn = useRef({ kept, shown: vis.length });
  drawn.current = { kept, shown: vis.length };

  // Each column's labels, by its place; a number is looked up as the number it is ("1.0" as "1").
  const labelMaps = useMemo(() => info.columns.map((c) => valueLabels?.[c.name]), [info, valueLabels]);
  const labelMapsNow = useRef(labelMaps);
  labelMapsNow.current = labelMaps;
  const labelAt = (col: number, value: string) => labelOf(labelMapsNow.current[col], info.columns[col].dtype, value);
  // Size columns to fit the header and the first rows of data, as they are shown.
  const fit = (rows: Row[]) =>
    setAutoWidths(
      info.columns.map((c, i) =>
        textWidth(Math.max(c.name.length + 2, ...rows.slice(0, 200).map((r) => (r[i] == null ? 0 : (labelAt(i, r[i]!) ?? r[i]!).length)))),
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
        // Drawn again where they are on screen, not in every column of a file that may have a thousand.
        const { x, y, width, height } = region.current;
        const cells: { cell: Item }[] = [];
        for (let r = Math.max(page * PAGE, y - 1); r < Math.min(page * PAGE + rows.length, y + height + 1); r++) {
          for (let c = 0; c < drawn.current.kept; c++) cells.push({ cell: [c, r] });
          for (let c = Math.max(drawn.current.kept, x - 1); c < Math.min(drawn.current.shown, x + width + 1); c++) cells.push({ cell: [c, r] });
        }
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
  }, [inks, labelMaps, vis]);

  // The cell a value of the file's column `col` is shown as.
  const cellOf = useCallback(
    (col: number, value: string | null | undefined): GridCell => {
      if (value === null || value === undefined)
        return {
          kind: GridCellKind.Text,
          data: "",
          displayData: "·",
          // Copied as nothing: the mark is how a missing value is shown, not what the cell holds.
          copyData: "",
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
          copyData: "",
          allowOverlay: !!onCellEdit,
          readonly: !onCellEdit,
          themeOverride: { textDark: dark ? "#7d7d7d" : "#9a9a9a" },
          contentAlign: "left",
        };
      // A value with a label is shown, and copied, as its label; the value itself stays the cell's.
      const label = labelOf(labelMaps[col], info.columns[col].dtype, value);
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
    [info, numeric, inks, labelMaps, coloured, dark, onCellEdit],
  );
  // A copy asked for with the keys is made as the menu's is, the grid writing the clipboard itself:
  // that still works once rows had to be read first, when the event's own clipboard has closed.
  useEffect(() => {
    const onCopy = (e: ClipboardEvent) => {
      if (!wrap.current?.contains(document.activeElement)) return;
      e.preventDefault();
      e.stopPropagation();
      void grid.current?.emit("copy");
    };
    window.addEventListener("copy", onCopy, true);
    return () => window.removeEventListener("copy", onCopy, true);
  }, []);
  const getCellContent = useCallback(
    ([at, row]: Item): GridCell => {
      const col = vis[at];
      const page = pages.current.get(Math.floor(row / PAGE));
      if (!page) return { kind: GridCellKind.Loading, allowOverlay: false };
      return cellOf(col, page[row % PAGE]?.[col]);
    },
    [vis, cellOf],
  );
  // The cells of a selection, for a copy. Rows already read are given at once; rows not yet read
  // (scrolled past, or never reached by a selection of whole columns) are read first, up to a limit
  // that is said when it cuts the copy short, where before they were copied as empty cells.
  const cellsOf = useCallback(
    (r: Rectangle): readonly (readonly GridCell[])[] | GetCellsThunk => {
      const end = Math.min(r.y + r.height, info.rowCount);
      const most = Math.min(COPY_ROWS, Math.max(1, Math.floor(COPY_CELLS / Math.max(1, r.width))));
      let read = end - r.y <= most;
      for (let p = Math.floor(r.y / PAGE); read && p <= Math.floor((end - 1) / PAGE); p++) read = pages.current.has(p);
      const cols = vis.slice(Math.max(0, r.x), r.x + r.width);
      if (read) {
        const out: GridCell[][] = [];
        for (let y = r.y; y < end; y++) {
          const row = pages.current.get(Math.floor(y / PAGE))?.[y % PAGE];
          out.push(cols.map((c) => cellOf(c, row?.[c])));
        }
        return out;
      }
      return async () => {
        const last = Math.min(end, r.y + most);
        const out: GridCell[][] = [];
        try {
          for (let at = r.y; at < last; at += COPY_READ) {
            const rows = await readRows(path, at, Math.min(COPY_READ, last - at));
            for (const row of rows) out.push(cols.map((c) => cellOf(c, row[c])));
          }
        } catch (e) {
          notify(errorMessage(e));
          return [];
        }
        if (last < end) notify(t("data.copiedFirst", last - r.y, end - r.y));
        return out;
      };
    },
    [info, vis, path, cellOf, notify],
  );

  // What a column's menu offers, for the column at the grid's place `col`.
  const columnItems = (col: number): MenuItem[] => {
    const name = info.columns[vis[col]].name;
    const gone = info.columns.filter((c) => hidden.has(c.name)).map((c) => c.name);
    return [
      { label: t("data.hideColumn", name), icon: "eye-off", code: name, disabled: vis.length < 2, onClick: () => hide(new Set(hidden).add(name)) },
      gone.length
        ? {
            label: t("data.showHidden", gone.length),
            icon: "eye",
            items: [
              { label: t("data.showAll"), onClick: () => hide(new Set()) },
              "separator",
              ...gone.map((n): MenuItem => ({
                label: n,
                code: n,
                onClick: () => {
                  const next = new Set(hidden);
                  next.delete(n);
                  hide(next);
                },
              })),
            ],
          }
        : { label: t("data.showHidden", 0), icon: "eye", onClick: () => {}, disabled: true },
      "separator",
      { label: t("data.freezeTo", name), icon: "freeze", onClick: () => freeze(col + 1), disabled: frozen === col + 1, code: name },
      { label: t("data.unfreeze"), icon: "unfreeze", onClick: () => freeze(0), disabled: frozen === 0 },
    ];
  };

  // What a cell's menu offers for its value, once its row has been read.
  const valueItems = (at: number, row: number): MenuItem[] => {
    const col = vis[at];
    const column = info.columns[col];
    const value = pages.current.get(Math.floor(row / PAGE))?.[row % PAGE]?.[col];
    if (value === undefined || (value !== null && !asTyped(column.dtype, value))) return [];
    const label = value === null ? undefined : labelAt(col, value);
    const said = value === null ? null : shortValue(label ?? value);
    const items: MenuItem[] = [];
    const reads = filterReads ? { shortcut: t("data.reads", formatBytes(filterReads)) } : {};
    if (onFilterValue)
      items.push(
        { ...about(column.name, (n) => t("data.onlyRows", n, said)), ...reads, onClick: () => onFilterValue(column, value, false) },
        { ...about(column.name, (n) => t("data.leaveOutRows", n, said)), ...reads, onClick: () => onFilterValue(column, value, true) },
        "separator",
      );
    // The Follow page asks for a value, which empty text is not.
    if (onFollow && value && said !== null)
      items.push({ ...about(column.name, (n) => t("data.follow", n, said)), onClick: () => onFollow(column, value, label) }, "separator");
    return items;
  };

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
        onHeaderClicked={onHeaderClick ? (col) => onHeaderClick(info.columns[vis[col]].name) : undefined}
        freezeColumns={kept}
        onHeaderContextMenu={(col, e) => {
          e.preventDefault();
          if (col < 0) return;
          menu.show(new MouseEvent("contextmenu", { clientX: e.bounds.x + e.localEventX, clientY: e.bounds.y + e.localEventY }), columnItems(col));
        }}
        onCellContextMenu={([col, row], e) => {
          e.preventDefault();
          if (col < 0 || row < 0) return;
          // A cell outside what is selected is selected first, so Copy copies what was pointed at.
          const s = selection.current;
          const inside = s && col >= s.range.x && col < s.range.x + s.range.width && row >= s.range.y && row < s.range.y + s.range.height;
          if (!inside) {
            const one: GridSelection = {
              current: { cell: [col, row], range: { x: col, y: row, width: 1, height: 1 }, rangeStack: [] },
              rows: CompactSelection.empty(),
              columns: CompactSelection.empty(),
            };
            setSelection(one);
          }
          menu.show(new MouseEvent("contextmenu", { clientX: e.bounds.x + e.localEventX, clientY: e.bounds.y + e.localEventY }), [
            { label: t("data.copy"), icon: "copy", shortcut: "Ctrl+C", onClick: () => void grid.current?.emit("copy") },
            "separator",
            ...valueItems(col, row),
            ...columnItems(col),
          ]);
        }}
        onCellEdited={
          onCellEdit
            ? ([col, row], v) => {
                if (v.kind !== GridCellKind.Text) return;
                onCellEdit(row, info.columns[vis[col]].name, v.data === "" ? null : v.data);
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
        getCellsForSelection={cellsOf}
        width="100%"
        height="100%"
        theme={dark ? { ...compact(zoom), ...darkTheme } : compact(zoom)}
        rowHeight={rowHeight}
        highlightRegions={[
          ...foundShown.map((x) => ({
            color: dark ? "rgba(91, 141, 239, 0.18)" : "rgba(47, 111, 223, 0.12)",
            range: { x, y: 0, width: 1, height: info.rowCount },
          })),
          ...(shown !== null && vis.includes(shown)
            ? [{ color: dark ? "rgba(255, 170, 60, 0.22)" : "rgba(255, 150, 30, 0.18)", range: { x: vis.indexOf(shown), y: 0, width: 1, height: info.rowCount } }]
            : []),
          ...(marked && vis.includes(marked[0])
            ? [{ color: dark ? "rgba(255, 170, 60, 0.35)" : "rgba(255, 150, 30, 0.3)", range: { x: vis.indexOf(marked[0]), y: marked[1], width: 1, height: 1 } }]
            : []),
        ]}
        headerHeight={headerHeight}
      />
      <div className="grid-badges">
        {hidden.size > 0 && (
          <button type="button" className="zoom-badge" data-hidden-columns={hidden.size} onClick={() => hide(new Set())} title={t("data.showAll")}>
            {t("data.hiddenCount", hidden.size)}
          </button>
        )}
        <ZoomBadge zoom={zoom} onReset={() => setZoom(1)} />
      </div>
    </div>
  );
}
