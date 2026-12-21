// The interface between frds and its plugins. Plugins import these types;
// the app implements them. See docs/plugins.md.

/** A run of text with a syntax class, as produced by highlighters. */
export interface Token {
  text: string;
  /** `property`: a key in JSON or YAML, an attribute in XML (added in frds 3.3.0; older frds shows it plain). */
  kind: "comment" | "string" | "number" | "keyword" | "property" | "plain";
}

export interface FileRef {
  path: string;
  name: string;
  /** Lower-case extension without the dot. */
  ext: string;
}

export interface ViewerContext {
  /** The file's contents. */
  readBytes(): Promise<Uint8Array>;
  readText(): Promise<string>;
  /**
   * The text of a file beside the viewed one, or in a folder under it
   * (`code/study.do`), read the same way; null when it is not there. No
   * absolute path and no `..`. Added in frds 3.0.1; treat a missing value as
   * unable to read anything else.
   */
  readNearby?(relative: string): Promise<string | null>;
  /** A URL for a file shipped inside the plugin's own folder. */
  assetUrl(relative: string): string;
  /** The app's current theme, and changes to it. */
  theme(): "light" | "dark";
  onThemeChange(listener: (theme: "light" | "dark") => void): () => void;
  /** Colour code with whichever highlighter handles the language, if any. */
  highlight(text: string, language: string): Token[][] | null;
  /** The language a file name suggests, e.g. "python" for x.py. */
  languageOf(path: string): string;
  /** Open another file in frds, optionally at a line. */
  openFile(path: string, line?: number): void;
  /**
   * An image on the web (http or https) a document links to, fetched by frds when the person asks for it,
   * as a data URL to show: viewers fetch nothing themselves. Rejects with a message to show when it cannot
   * (not an image, too large, unreachable). Added in frds 3.3.0; treat a missing method as no support.
   */
  loadImage?(url: string): Promise<string>;
  /** A line to scroll to, and lines to mark (where a script reads or writes). */
  focusLine: number | null;
  marks: Map<number, "read" | "write">;
  /**
   * Words to highlight, e.g. from the search that opened the file. Lower
   * case; may be empty. Added in frds 3.0.0; treat a missing value as empty.
   */
  find: string[];
  /**
   * The language frds shows, such as "en" or "zh-CN", for a viewer's own
   * words. Added in frds 3.0.0; treat a missing value as "en".
   */
  locale?: string;
  /**
   * Draw a fenced code block (such as ```mermaid) with the plugin that draws
   * its language, into `element`. Null when no plugin draws that language;
   * otherwise a promise that rejects if drawing fails, so the viewer can show
   * the code instead. Added in frds 3.0.0; treat a missing value as null.
   */
  renderBlock?(element: HTMLElement, language: string, source: string): Promise<void> | null;
}

export interface ViewerHandle {
  dispose(): void;
  /** Called when the app wants to show a different line of the same file. */
  setFocusLine?(line: number | null): void;
  /** Called when the words to highlight change. */
  setFind?(words: string[]): void;
  /**
   * Zoom in (1), out (-1), or back to how the file opened (0): what Ctrl+=, Ctrl+- and
   * Ctrl+0, and Ctrl with the wheel or a pinch over the viewer, ask for. Without it,
   * frds scales what the viewer shows. Added in frds 3.0.4.
   */
  zoom?(step: 1 | -1 | 0): void;
  /**
   * A page's settings, drawn into `element` when ⚙ beside its tabs is pressed; what it returns
   * takes them away. Added in frds 3.1.0.
   */
  settings?(element: HTMLElement): () => void;
}

export interface Viewer {
  id: string;
  title: string;
  /** Lower-case extensions without dots. */
  extensions: string[];
  /** Higher wins when several viewers handle an extension. Built-in viewers use 0. */
  priority?: number;
  mount(element: HTMLElement, file: FileRef, ctx: ViewerContext): ViewerHandle | Promise<ViewerHandle>;
  /**
   * The viewer's settings as a page of frds's Settings, where no file is open in it. Beside a
   * file open in it, its handle's `settings` draws them (⚙ beside the tab). Added in frds 3.2.0.
   */
  settings?: { mount(element: HTMLElement, ctx: PageContext): ViewerHandle | Promise<ViewerHandle> };
}

export interface Highlighter {
  id: string;
  /** Language names it colours, e.g. "python". */
  languages: string[];
  /** File extensions that map to those languages, e.g. { py: "python" }. */
  extensions: Record<string, string>;
  highlight(text: string, language: string): Token[][];
}

/** Draws fenced code blocks of some languages in place of their code. */
export interface BlockRenderer {
  id: string;
  /** Lower-case language names as written after the fence, e.g. "mermaid". */
  languages: string[];
  /** Draw `source` into `element`. Throwing or rejecting shows the code instead. */
  render(element: HTMLElement, source: string, ctx: ViewerContext): void | Promise<void>;
}

/** A column of a dataset open in frds. */
export interface DatasetColumn {
  name: string;
  /** DuckDB's name for its type, such as "DOUBLE", "DATE" or "VARCHAR". */
  dtype: string;
  /** The variable label, for formats that have them. */
  label?: string;
}

/** A dataset open in frds, as a dataset panel sees it. */
export interface DatasetInfo {
  path: string;
  name: string;
  /** "csv", "stata", "sas" and so on. */
  format: string;
  rowCount: number;
  /** `rowCount` is a guess while a large file's rows are being counted. */
  counting: boolean;
  /** Too large to load: rows are read from the file as they are needed. */
  large: boolean;
  /**
   * For a workbook, the sheet whose rows these are: the one chosen to show, else its first with
   * rows. Another sheet of the same file is another dataset. Missing for other files, and in frds 3.2.1 and before.
   */
  sheet?: string;
  columns: DatasetColumn[];
}

/** Values of some columns of a dataset, row by row. */
/** frds Pro's Data check engine; see `DatasetContext.pro`. */
export interface ProEngine {
  /** Another of frds Pro's commands (`pro_…`), such as Literature's. Added in frds 3.0.0. */
  invoke?<T>(command: string, args: Record<string, unknown>): Promise<T>;
  /** About how long each kind of check would take, and whether the file fits in one read. */
  estimate(off?: string[]): Promise<{ rows: number; columns: number; values: number; sampleRows: number; fits: boolean; quick: number; whole: number | null }>;
  /**
   * Start a check (`request` null for the engine's own guesses; `whole` to go
   * on to every row). Its steps come to `on`: "plan", "sample", "progress",
   * "whole" and "error", each with what it found.
   */
  check(request: Record<string, unknown> | null, whole: boolean, on: (event: { id: number; kind: string; [k: string]: unknown }) => void): Promise<number>;
  /** Check the rows read again with other settings, reading nothing again; `levelOnly` after every row was checked. */
  recheck(id: number, request: Record<string, unknown>, levelOnly: boolean): Promise<void>;
  /** Stop a check of every row. */
  stop(id: number): void;
  /** Forget a check and what it read. */
  close(id: number): void;
}

/** A dataset being read through; see `DatasetContext.scanColumns`. */
export interface ColumnScan {
  /** The next chunk of rows, or null once every row was read. */
  next(): Promise<ColumnData | null>;
  /** Stop reading. */
  close(): void;
}

export interface ColumnData {
  rows: number;
  /**
   * Columns of numbers: dates as days since 1970-01-01, times as seconds
   * since then, true and false as 1 and 0, NaN where a value is missing.
   */
  numbers: Record<string, Float64Array>;
  /** Other columns, as text; null where a value is missing. */
  texts: Record<string, (string | null)[]>;
}

export interface DatasetContext {
  dataset: DatasetInfo;
  /** Open a file, at a line (a PDF's page), with a phrase found in it. Added in frds 3.0.0. */
  openFile?(path: string, line?: number, find?: string): void;
  /**
   * Values of `columns` for rows `offset..offset+limit` (all rows by
   * default), at most 50 million values at a time. A large file not loaded
   * is read from its start, so a far offset takes longer; with `direct`,
   * such a read fails at once instead (an uncompressed SAS file finds any
   * row directly).
   */
  readColumns(columns: string[], options?: { offset?: number; limit?: number; direct?: boolean }): Promise<ColumnData>;
  /**
   * Read some columns of the whole dataset through once, from its first row
   * to its last, about `chunk` rows at a time (100,000 if not given): for
   * looking at every row of a file too large to hold at once. frds reads
   * ahead by no more than one chunk, so memory stays near two chunks however
   * large the file. Call `close` to stop early. Added in frds 3.0.0; treat a
   * missing method as no support.
   */
  scanColumns?(columns: string[], options?: { chunk?: number }): Promise<ColumnScan>;
  /**
   * frds Pro's Data check engine (pro/engine), when a licence key is in
   * place: it reads the dataset itself, on all processors, and reports each
   * step as an event. Added in 3.0.0; missing without a licence.
   */
  pro?: ProEngine;
  /**
   * Scroll the grid to a row (counted from 0) and mark a cell of it. From a
   * dataset page, this brings the dataset's own tab forward first.
   */
  showCell(row: number, column?: string): void;
  /**
   * Open one of this plugin's dataset pages (see `registerDatasetPage`) for
   * this dataset, in a tab of its own. Added in frds 3.0.0; treat a missing
   * method as no support.
   */
  openPage?(pageId: string): void;
  /**
   * Show only the rows `condition` picks out in the dataset's own tab, as if
   * typed into its filter (DuckDB SQL, e.g. `"prc" < 0`), bringing the tab
   * forward. Added in frds 3.0.0; treat a missing method as no support.
   */
  filterRows?(condition: string): void;
  assetUrl(relative: string): string;
  theme(): "light" | "dark";
  onThemeChange(listener: (theme: "light" | "dark") => void): () => void;
  /** The language frds shows, such as "en" or "zh-CN". */
  locale: string;
}

/**
 * A tab beside the schema in the dataset view, for work on the data such as
 * finding unusual values. Added in frds 3.0.0.
 */
export interface DatasetPanel {
  id: string;
  /** The tab's name. */
  title: string;
  /** The tab's name in other languages, by language code ("zh-CN" or "zh"). */
  titles?: Record<string, string>;
  mount(element: HTMLElement, ctx: DatasetContext): ViewerHandle | Promise<ViewerHandle>;
}

/**
 * A page about one dataset, in a tab of its own, with room for more than the
 * panel beside the schema: opened with `ctx.openPage(id)`. Added in frds 3.0.0.
 */
export interface DatasetPage {
  id: string;
  /** The page's name; the tab shows it with the dataset's file name. */
  title: string;
  titles?: Record<string, string>;
  mount(element: HTMLElement, ctx: DatasetContext): ViewerHandle | Promise<ViewerHandle>;
}

/** A file or folder in a folder's listing. */
export interface DirEntry {
  name: string;
  path: string;
  dir: boolean;
  /** Lower-case extension without the dot. */
  ext: string;
  size: number;
  /** Milliseconds since the Unix epoch. */
  modified: number | null;
  /** The contents are only in the cloud. */
  cloud: boolean;
}

/** What a page of a plugin's own is given. Added in frds 3.0.0. */
export interface PageContext {
  /** The page's own state, kept with its tab between sessions (null at first). */
  arg: string | null;
  /** Keep new state with the tab. */
  setArg(arg: string | null): void;
  /** Name the tab (by default the page's title and the file's name). */
  setTitle(title: string): void;
  /** frds Pro's commands, for Pro plugins when a licence key is in place. */
  pro?: ProCommands;
  /** Ask for a file, of these extensions; null if none was picked. */
  pickFile(extensions: string[]): Promise<string | null>;
  /**
   * Open a file, at a line (a PDF's page), with a phrase found and marked in
   * it (`find`, added in frds 3.0.0).
   */
  openFile(path: string, line?: number, find?: string): void;
  highlight(text: string, language: string): Token[][] | null;
  languageOf(path: string): string;
  assetUrl(relative: string): string;
  theme(): "light" | "dark";
  onThemeChange(listener: (theme: "light" | "dark") => void): () => void;
  locale: string;
  /** The open project's folders. */
  folders: string[];
  /**
   * Draw a file into an element with frds's own viewer for it (a PDF with the
   * PDF viewer), at a line (a PDF's page) with a phrase found; null when no
   * viewer takes the file. `show` moves it to another page and phrase.
   * Added in frds 3.0.0.
   */
  viewFile?(element: HTMLElement, path: string, at?: { line?: number; find?: string }): Promise<EmbeddedViewer | null>;
  /** A folder's files and folders, as the side bar lists them. */
  listDir(path: string): Promise<DirEntry[]>;
  /**
   * Open a text or code file as it was at a commit, read only, in a tab of
   * its own (`revPath`: its path then, after a rename). Added in frds 3.0.0;
   * treat a missing method as no support.
   */
  openFileAt?(path: string, version: { rev: string; revPath?: string | null; short: string; time: number; summary: string }): void;
  /**
   * The side bar's tree of the project's folders, drawn into `element`, to
   * pick a file from: a click picks one, a double click picks it to go on
   * with (`open`). Added in frds 3.0.0; treat a missing method as no support.
   */
  fileTree?(element: HTMLElement, options: FileTreeOptions): FileTreeHandle;
  /** Show the page's settings beside it, as ⚙ beside its tabs does. Added in frds 3.1.0. */
  openSettings?(): void;
  /**
   * Show frds's own menu at the pointer of `event` (a right-click), or at a point, so a page's menus look and
   * behave as the app's do. `icon` names one of frds's icons (copy, file, pencil, trash, globe, quote, book,
   * split, search...); "separator" draws a rule between groups. Added in frds 3.3.0; treat a missing method as
   * no support.
   */
  contextMenu?(at: MouseEvent | { x: number; y: number }, items: PluginMenuItem[]): void;
  /**
   * frds's SQL editor, as in its Query tab (its colours, and words offered as
   * they are typed), drawn into `element`; Ctrl+Enter runs. Added in frds
   * 3.2.0; treat a missing method as no support.
   */
  sqlEditor?(element: HTMLElement, options: SqlEditorOptions): SqlEditorHandle;
  /**
   * frds's data viewer for a dataset file (its grid, sorting, filter,
   * schema and overview), drawn into `element` as a file's tab draws it.
   * Added in frds 3.2.0; treat a missing method as no support.
   */
  dataView?(element: HTMLElement, path: string, options?: DataViewOptions): DataViewHandle;
}

export interface DataViewOptions {
  /** What to call the rows above them; the file's name by default. */
  name?: string;
}

export interface DataViewHandle {
  /** A tab shows the file too: going, the viewer leaves it open for that tab. */
  keepOpen(): void;
  /** Take the viewer away; it resolves once frds has let go of the file (it may then be deleted). */
  dispose(): Promise<void>;
}

export interface SqlEditorOptions {
  /** The query to start with. */
  value: string;
  /** The query changed as it was typed (not when set with `setValue`). */
  onChange(sql: string): void;
  /** Ctrl+Enter, to run the query. */
  onRun(): void;
  placeholder?: string;
  /** Extra words to offer, e.g. a remote server's tables and columns; offered as given, quoted or not. */
  names?(): string[];
  /** Offer the columns of local files the query names; default true; false for a remote server. */
  files?: boolean;
}

export interface SqlEditorHandle {
  /** Replace the query. */
  setValue(sql: string): void;
  /** Put text where the caret is (at the end before the editor is drawn). */
  insert(text: string): void;
  focus(): void;
  dispose(): void;
}

export interface FileTreeOptions {
  /** The file picked, marked and opened down to. */
  selected: string | null;
  /** Files greyed out, which cannot be picked. */
  dim?(path: string): boolean;
  onPick(path: string, open: boolean): void;
}

export interface FileTreeHandle {
  /** New options, such as another file picked or other files greyed out. */
  update(options: Partial<FileTreeOptions>): void;
  dispose(): void;
}

/** What a file page is given: a page's context and its file. Added in frds 3.0.0. */
export interface FilePageContext extends PageContext {
  file: FileRef;
}

/**
 * A page of a plugin's own, not about one file, in a tab of its own, opened
 * from a button on the toolbar. Added in frds 3.0.0.
 */
export interface PluginPage {
  id: string;
  /** The page's name, on its button and its tab. */
  title: string;
  titles?: Record<string, string>;
  /** A character before the name on its button and tab. */
  glyph?: string;
  /** What the button does, when pointed at. */
  hint?: string;
  hints?: Record<string, string>;
  /** The tab's name from the page's state, before the page is drawn (as after a restart). */
  tabTitle?(arg: string | null, locale: string): string | null;
  mount(element: HTMLElement, ctx: PageContext): ViewerHandle | Promise<ViewerHandle>;
  /**
   * The page's settings as a page of frds's Settings, where the page is not open. Beside an open
   * page, its handle's `settings` draws them. Added in frds 3.1.0.
   */
  settings?: { mount(element: HTMLElement, ctx: PageContext): ViewerHandle | Promise<ViewerHandle> };
}

/**
 * A page about one file, in a tab of its own, opened from the file's menu
 * (in the side bar, a folder's list and the file's tab). Added in frds 3.0.0.
 */
export interface FilePage {
  id: string;
  /** The page's name. */
  title: string;
  titles?: Record<string, string>;
  /** The file menu's entry, e.g. "Compare with…". */
  command: string;
  commands?: Record<string, string>;
  /** Lower-case extensions of the files it is offered for. */
  extensions: string[];
  /** The tab's name from the page's state, before the page is drawn (as after a restart). */
  tabTitle?(file: FileRef, arg: string | null, locale: string): string | null;
  mount(element: HTMLElement, ctx: FilePageContext): ViewerHandle | Promise<ViewerHandle>;
}

/** A file drawn into a plugin's page by frds's own viewer (`PageContext.viewFile`). */
export interface EmbeddedViewer {
  show(line: number, find?: string): void;
  dispose(): void;
}

/** frds Pro's commands, for Pro plugins when a licence key is in place. */
export interface ProCommands {
  invoke<T>(command: string, args: Record<string, unknown>): Promise<T>;
  /**
   * Hear an event from frds Pro's engines, such as `literature-changed` (what Literature shows has changed) or
   * `literature-download` (how far a model's download is). Returns a function that stops listening.
   */
  on(event: string, listener: (payload: unknown) => void): () => void;
}

/** What a paper's information is given. Added in frds 3.0.0. */
export interface PaperInfoContext {
  path: string;
  /** frds Pro's commands, for Pro plugins when a licence key is in place. */
  pro?: ProCommands;
  /** Open one of this plugin's pages, with its state. */
  openPage(page: string, arg?: string): void;
  /** Show a page of this paper with a phrase found and marked. */
  showInPaper(page: number, phrase?: string): void;
  theme(): "light" | "dark";
  onThemeChange(listener: (theme: "light" | "dark") => void): () => void;
  locale: string;
}

/**
 * A line under a paper's title and authors, such as the data it uses.
 * Added in frds 3.0.0.
 */
export interface PaperInfo {
  id: string;
  mount(element: HTMLElement, ctx: PaperInfoContext): ViewerHandle | Promise<ViewerHandle>;
}

/**
 * A role a folder of a project can be given from its menu, such as
 * "literature". Added in frds 3.0.0.
 */
export interface FolderRole {
  id: string;
  /** Its name, as in "Use as {title} folder". */
  title: string;
  titles?: Record<string, string>;
  /** A character shown beside such folders in the side bar and folder lists. */
  glyph: string;
}

export interface PluginApi {
  /** The running frds version, e.g. "3.0.0". */
  appVersion: string;
  registerViewer(viewer: Viewer): void;
  registerHighlighter(highlighter: Highlighter): void;
  /** Added in frds 3.0.0. */
  registerBlockRenderer(renderer: BlockRenderer): void;
  /** Added in frds 3.0.0; treat a missing method as no support. */
  registerDatasetPanel?(panel: DatasetPanel): void;
  /** Added in frds 3.0.0; treat a missing method as no support. */
  registerDatasetPage?(page: DatasetPage): void;
  /** Added in frds 3.0.0; treat a missing method as no support. */
  registerFilePage?(page: FilePage): void;
  /** Added in frds 3.0.0; treat a missing method as no support. */
  registerPage?(page: PluginPage): void;
  /** Added in frds 3.0.0; treat a missing method as no support. */
  registerFolderRole?(role: FolderRole): void;
  /** Added in frds 3.0.0; treat a missing method as no support. */
  registerPaperInfo?(info: PaperInfo): void;
  /**
   * frds Pro's commands and events, for Pro plugins when a licence key is in place, from the start rather
   * than only in a view (a plugin that answers agents, say). Added in frds 3.0.1; treat a missing value as no support.
   */
  pro?: ProCommands;
  /** A URL for a file shipped inside the plugin's own folder, as views have it. Added in frds 3.0.1. */
  assetUrl?(relative: string): string;
}

/** What a plugin's main module exports. */
export interface PluginModule {
  activate(api: PluginApi): void | Promise<void>;
}

/** A row of a menu shown with `PageContext.contextMenu`. Added in frds 3.3.0. */
export type PluginMenuItem = { label: string; onClick: () => void; icon?: string; disabled?: boolean; hint?: string } | "separator";
