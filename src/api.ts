// The commands and events the app's backend offers.

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { formatNumber, LanguageSetting, locale } from "./i18n";

// --- Files -----------------------------------------------------------------

export type Kind = "dir" | "data" | "code" | "paper" | "text" | "other";

export interface Entry {
  name: string;
  path: string;
  kind: Kind;
  /** Whether rows can be shown, not just variables. */
  previewable: boolean;
  size: number;
  /** Seconds since the Unix epoch. */
  modified: number | null;
  ext: string;
  /** The contents are only in the cloud. */
  cloud: boolean;
}

export interface TextPreview {
  text: string;
  truncated: boolean;
}

// Cloud-only files the person agreed to download, so every view of them may read them.
const approved = new Set<string>();
export const approveDownload = (path: string) => approved.add(path.toLowerCase());
export const isApproved = (path: string) => approved.has(path.toLowerCase());
const allowed = isApproved;
/** Downloads a cloud-only file through its sync app, then lets every view of it read it. */
export const downloadCloudFile = async (path: string) => {
  await invoke<void>("download_cloud_file", { path });
  approveDownload(path);
};

export const listDir = (path: string) => invoke<Entry[]>("list_dir", { path });
export const readText = (path: string) => invoke<TextPreview>("read_text", { path, allowDownload: allowed(path) });
export const readFileBytes = (path: string) =>
  invoke<ArrayBuffer>("read_file_bytes", { path, allowDownload: allowed(path) });
export const isCloudOnly = (path: string) => invoke<boolean>("is_cloud_only", { path });

/** True when an error says the file is only in the cloud. */

// --- Projects ----------------------------------------------------------------

export interface Project {
  id: number;
  name: string;
  folders: string[];
  /** When it was last opened, in seconds since 1970; 0 if never. */
  opened: number;
}

export interface Summary {
  files: number;
  datasets: number;
  variables: number;
  scripts: number;
  papers: number;
  texts: number;
  links: number;
  cloud: number;
  unavailable: string[];
  /** Folders of thousands of texts, listed by name unless asked for their contents. */
  bulk: BulkFolder[];
}

export interface BulkFolder {
  path: string;
  /** The kind of file, by extension. */
  ext: string;
  files: number;
  /** Their contents are read, as asked. */
  indexed: boolean;
}

/** Read a bulk folder's files' contents too, or stop. */
export const indexBulkFolder = (path: string, contents: boolean) => invoke<void>("index_bulk_folder", { path, contents });

export const listProjects = () => invoke<Project[]>("list_projects");
export const createProject = (name: string) => invoke<Project>("create_project", { name });
export const deleteProject = (id: number) => invoke<void>("delete_project", { id });
/** `tabs` are the tabs it had open last time, as `saveTabs` kept them. */
export const openProject = (id: number) => invoke<{ project: Project; summary: Summary; tabs: string | null }>("open_project", { id });
export const closeProject = () => invoke<void>("close_project");
/** The project that was open when frds last quit. */
export const lastProject = () => invoke<number | null>("last_project");
export const saveTabs = (project: number, tabs: string) => invoke<void>("save_tabs", { project, tabs });
export const addFolder = (project: number, path: string) => invoke<Project>("add_folder", { project, path });
export const removeFolder = (project: number, path: string) => invoke<Project>("remove_folder", { project, path });
/** What frds was opened with: a project (with a file in it), or a file outside every project, to open on its own. */
export const launchTarget = () => invoke<{ project: Project | null; file: string | null } | null>("launch_target");
/** The project of a file opened on its own: the one holding its folder, or one made for it. */
/** A file is open on its own: Query looks for files in its folder. */
export const openAlone = (path: string) => invoke<void>("open_alone", { path });
export const projectForFile = (path: string) => invoke<Project>("project_for_file", { path });
/** macOS sends files opened from the Finder while frds runs; fetch each with `launchTarget`. */
export const onLaunch = (f: () => void) => listen("launch", () => f());
/** The rows of a large file have been counted. */
export const onDatasetCounted = (f: (path: string, rows: number) => void) =>
  listen<{ path: string; rows: number }>("dataset-counted", (e) => f(e.payload.path, e.payload.rows));

/** A sorted view whose every row is now sorted: its first rows were shown before. */
export const onDatasetSorted = (f: (path: string) => void) => listen<{ path: string }>("dataset-sorted", (e) => f(e.payload.path));

// --- Data ----------------------------------------------------------------------

export interface Column {
  name: string;
  dtype: string;
  label?: string;
}

export interface DatasetInfo {
  path: string;
  format: string;
  rowCount: number;
  columns: Column[];
  fileSize: number;
  note: string | null;
  /** Too large to load: rows are read from the file as they are shown,
   * and filters, sorts and statistics read the whole file. */
  large: boolean;
  /** `rowCount` is an estimate until the rows have been counted. */
  counting: boolean;
  /** While counting, `rowCount` is the rows read so far, not an estimate. */
  atLeast: boolean;
  /** A sorted view whose rest are still being sorted: the rows sorted so far, its first. */
  firstSorted?: number;
  /** For a workbook, the sheet whose rows these are: the one chosen to show, else its first with rows. */
  sheet?: string;
}

export interface ColumnStats {
  name: string;
  dtype: string;
  min: string | null;
  max: string | null;
  approxUnique: string | null;
  mean: string | null;
  std: string | null;
  q25: string | null;
  q50: string | null;
  q75: string | null;
  nullPercentage: string | null;
}

export type Row = (string | null)[];

export interface Variable {
  name: string;
  label: string | null;
  dtype: string;
}

export interface DataMeta {
  format: string;
  rows: number | null;
  label: string | null;
  variables: Variable[];
}

export const openDataset = (path: string) => invoke<DatasetInfo>("open_dataset", { path, allowDownload: allowed(path) });
export const readRows = (path: string, offset: number, limit: number) => invoke<Row[]>("read_rows", { path, offset, limit });
/** A file's statistics, or null while a background job works them out
 * (`onStatsReady` says when it has). */
/** Counts over equal steps from `lo` to `hi`, and the values outside. */
export interface OvHist {
  lo: number;
  hi: number;
  counts: number[];
  below: number;
  above: number;
}
export type OvKind = "number" | "flag" | "category" | "time" | "id" | "text";
export interface OvColumn {
  name: string;
  dtype: string;
  label?: string;
  kind: OvKind;
  n: number;
  missing: number;
  distinct: number;
  distinctMore: boolean;
  num?: {
    min: number;
    max: number;
    mean: number;
    sd: number;
    skew: number | null;
    kurtosis: number | null;
    /** The 1st, 5th, 25th, 50th, 75th, 95th and 99th percentiles. */
    q: number[];
    zeros: number;
    negatives: number;
    infinite: number;
    whole: boolean;
    low: number;
    high: number;
    atMin: number;
    atMax: number;
    hist: OvHist;
    log?: OvHist;
  };
  time?: { form: string; first: string; last: string; by: "year" | "month"; step: number; start: number; counts: number[] };
  text?: { shortest: number; longest: number; numbers: number };
  top?: [string, number][];
}
export interface OvNote {
  kind: string;
  columns: string[];
  value?: number;
  text?: string;
}
/** A dataset at a glance, from the rows read (see `overview.rs`). */
export interface Overview {
  rows: number;
  read: number;
  how: "whole" | "blocks" | "first";
  /** After every row of a long file was read: the rows some figures still come from; 0 when none do. */
  sampled: number;
  columns: OvColumn[];
  missingCells: number;
  completeRows: number;
  repeatedRows: number;
  patterns: { columns: number[]; rows: number }[];
  related?: { columns: number[]; pearson: (number | null)[]; spearman: (number | null)[]; more: number };
  absent?: { by: "year" | "month"; step: number; start: number; rows: number[]; columns: number[]; share: (number | null)[][] };
  keys: { id?: string; time?: string; repeated: number; guessed: boolean; series: boolean };
  notes: OvNote[];
}
/** Entities over time, from every row's key. */
export interface OvPanel {
  rows: number;
  unkeyed: number;
  entities: number;
  entitiesMore: boolean;
  periods: number;
  step: "year" | "quarter" | "month" | "day";
  first: string;
  last: string;
  by: "year" | "month";
  every: number;
  start: number;
  counts: number[];
  entered: number[];
  left: number[];
  perEntity: number[];
  perEntityHist: OvHist;
  complete: number;
  withGaps?: number;
  repeated: number;
}
/** `id` and `time` name the key ("" for none); without either, frds looks for one. `whole`: every row of a long file is read. */
export const datasetOverview = (path: string, id?: string, time?: string, whole?: boolean) =>
  invoke<Overview>("dataset_overview", { path, id, time, whole });
export const datasetPanel = (path: string, id: string | undefined, time: string) => invoke<OvPanel>("dataset_panel", { path, id, time });
export const columnStats = (path: string) => invoke<ColumnStats[] | null>("column_stats", { path });
/** Statistics for a glance (a script's margin): kept ones only; worked out now if the file is
 * under the large-file size; or worked out whatever its size. A file opened for it is let go again. */
export const glanceStats = (path: string, workOut: "kept" | "small" | "any") => invoke<ColumnStats[] | null>("glance_stats", { path, workOut });
export const onStatsReady = (f: (path: string) => void) => listen<{ path: string }>("stats-ready", (e) => f(e.payload.path));
/** The most common values of a column. With `keptOnly`, only ones counted
 * before (null if none), without counting. */
export const valueCounts = (path: string, column: string, keptOnly = false) =>
  invoke<[string | null, number][] | null>("value_counts", { path, column, keptOnly });
/** Stop a filter or sort ("view"), or a count of values ("counts"), running on a file. */
export const stopWork = (path: string, task: "view" | "counts") => invoke<void>("stop_work", { path, task });
export const closeDataset = (path: string) => invoke<void>("close_dataset", { path });
/** Load the page again, its files and results closed first: its tabs will not get to close them. */
export const reloadWindow = () =>
  invoke<void>("close_window")
    .catch(() => {})
    .finally(() => location.reload());
/** Formats the Query tab reads by name. */
export const QUERYABLE = new Set(
  "csv tsv parquet pq json jsonl ndjson dta sav zsav sas7bdat xpt xport xlsx xlsm xls xlsb ods feather arrow arrows ipc rds rdata rda".split(" "),
);
/** A first query over one file: its first thousand rows. */
export const querySql = (path: string) => `SELECT *\nFROM '${path.replace(/'/g, "''")}'\nLIMIT 1000;`; // i18n-ignore: SQL is code
/** A workbook's sheet names and the one its rows are shown from (none for other files). */
export interface WorkbookSheets {
  names: string[];
  current: string | null;
}
export const workbookSheets = (path: string) => invoke<WorkbookSheets>("workbook_sheets", { path });
/** Show another sheet of a workbook: open it again after, and its rows come from that sheet. Every
 * view of the file is told, before (`frds:sheet-choosing`: what it shows is let go, so that it reads
 * no rows of the sheet chosen under the columns of the one before) and after (`frds:sheet-chosen`:
 * it opens the file again), as what was open of the file now reads the sheet chosen. */
export const chooseSheet = async (path: string, sheet: string) => {
  const tell = (kind: string) => window.dispatchEvent(new CustomEvent(kind, { detail: { path, sheet } }));
  tell("frds:sheet-choosing");
  try {
    await invoke<void>("choose_sheet", { path, sheet });
  } finally {
    tell("frds:sheet-chosen");
  }
};
export const datasetIsOpen = (path: string) => invoke<boolean>("dataset_is_open", { path });
/** The value labels a Stata or SPSS file carries: each labelled variable's name, with its values and their labels. */
export const datasetValueLabels = (path: string) => invoke<[string, [string, string][]][]>("dataset_value_labels", { path });
export const viewDataset = (path: string, filter: string | null, sort: string | null, descending: boolean) =>
  invoke<DatasetInfo>("view_dataset", { path, filter, sort, descending });
/** The filter box's text with a condition added: the rows whose `column` is `value` (null: missing), or with
 * `exclude` those where it is not. `existing` is what the box holds; a condition already in it is not added twice. */
export const filterCondition = (existing: string, column: string, dtype: string, value: string | null, exclude: boolean) =>
  invoke<string>("filter_condition", { existing, column, dtype, value, exclude });
export const runQuery = (sql: string) => invoke<DatasetInfo>("run_query", { sql });
export const datasetMeta = (path: string) => invoke<DataMeta>("dataset_meta", { path });

export interface Paper {
  title: string | null;
  authors: string[];
  journal: string | null;
  year: number | null;
  doi: string | null;
  pages: number;
  excerpt: string;
}

export const paperInfo = (path: string) => invoke<Paper>("paper_info", { path, allowDownload: allowed(path) });

// --- Index, search and links ----------------------------------------------

/** A line of a script that matched a search. */
export interface HitLine {
  line: number;
  /** The line's text, the file it reads or writes, or the name it defines. */
  text: string;
  /** What the line defines, when it does. */
  def?: Definition["kind"];
}

export interface Hit {
  path: string;
  name: string;
  kind: Kind;
  folder: string;
  cloud: boolean;
  exact: boolean;
  matches: Variable[];
  snippet: string | null;
  lines: HitLine[];
  /** Where the words were found: name, variables, definitions, contents, comments or notes. */
  foundIn: string[];
  format: string | null;
  rows: number | null;
  title: string | null;
  ext: string;
  size: number;
  /** Seconds since the Unix epoch. */
  modified: number;
}

export interface Count {
  value: string;
  count: number;
}

/** Counts over every result of a search, before refining. */
export interface Facets {
  kinds: Count[];
  foundIn: Count[];
  exts: Count[];
  folders: Count[];
}

export interface SearchResult {
  hits: Hit[];
  /** How many results there are after refining; `hits` holds the first of them. */
  total: number;
  facets: Facets;
}

/** Search the project. `refine` holds filters such as `kind:code`, applied after counting. */
export const search = (query: string, refine = "", limit = 200) => invoke<SearchResult>("search", { query, refine, limit });
export const rescan = () => invoke<void>("rescan");
export const pauseIndexing = (paused: boolean) => invoke<void>("pause_indexing", { paused });

export interface IndexProgress {
  folder: string;
  done: number;
  total: number;
  queued: number;
}

export const onIndexProgress = (f: (p: IndexProgress) => void) => listen<IndexProgress>("index-progress", (e) => f(e.payload));
/** What scripts read and write is worked out, while the scan reads the rest of the folder. */
export const onIndexLinked = (f: (summary: Summary) => void) => listen<Summary>("index-linked", (e) => f(e.payload));
export const onIndexDone = (f: (d: { summary: Summary; changed: string[] }) => void) =>
  listen<{ summary: Summary; changed: string[] }>("index-done", (e) => f(e.payload));

export interface ScriptUse {
  script: string;
  line: number;
  target: string;
  certain: boolean;
}

export interface DatasetLinks {
  readBy: ScriptUse[];
  writtenBy: ScriptUse[];
}

export interface FileUse {
  line: number;
  target: string;
  path: string | null;
  exists: boolean;
  dataset: boolean;
  partial: boolean;
  /** Why the path's unknown folder was taken to be what it was: `agree:3`, `columns:5`, `only`. */
  note?: string;
}

export interface Definition {
  name: string;
  kind: "function" | "class" | "program" | "table" | "column" | "change" | "variable" | "macro";
  line: number;
}

export interface ScriptLinks {
  reads: FileUse[];
  writes: FileUse[];
  /** Functions, programs and tables the script defines, and columns it sets. */
  defines: Definition[];
}

export const datasetLinks = (path: string) => invoke<DatasetLinks>("dataset_links", { path });
export const scriptLinks = (path: string) => invoke<ScriptLinks>("script_links", { path });

export type NodeKind = "dataset" | "script" | "file" | "missing" | "source";

export interface GraphNode {
  id: string;
  kind: NodeKind;
  path: string;
  /** What the node does with the column in focus, when following one. */
  column?: ColumnRole;
  /** The line to open a script at. */
  line?: number;
}

/** What a file does with a column. */
export interface ColumnRole {
  sets: number[];
  changes: number[];
  /** How many lines use it. */
  uses: number;
  /** A dataset that has it. */
  has: boolean;
  /** A script that reads and writes datasets with it without naming it. */
  passes: boolean;
}

export interface GraphEdge {
  from: string;
  to: string;
  line: number;
  certain: boolean;
  /** `from`, a script, writes `to`; else `to` reads (or runs) `from`. */
  write: boolean;
  /** As `FileUse.note`. */
  note?: string;
}

export interface BrokenLink {
  script: string;
  line: number;
  target: string;
}

/** A file a script writes that is older than what makes it. */
export interface Stale {
  path: string;
  /** The newer script or input; with `upstream`, the out-of-date file it is made from. */
  because: string;
  /** Seconds. */
  newerBy: number;
  upstream: boolean;
}

export interface ProjectGraph {
  nodes: GraphNode[];
  edges: GraphEdge[];
  orphans: string[];
  broken: BrokenLink[];
  stale: Stale[];
}

export const projectGraph = () => invoke<ProjectGraph>("project_graph");
/** A file on the Timeline: its kind, and when it last changed (ms). */
export interface TimedFile {
  path: string;
  kind: Kind;
  size: number;
  mtime: number;
  /** What it is for, the user's choice if they made one. */
  role: FileRole | null;
}
/** A commit on the Timeline, with its repository's folder. */
export interface RepoCommit {
  repo: string;
  id: string;
  short: string;
  /** ms */
  time: number;
  author: string;
  summary: string;
}
export interface Timeline {
  files: TimedFile[];
  /** Files in bulk folders, or beyond the most shown. */
  leftOut: number;
  commits: RepoCommit[];
}
export const timeline = () => invoke<Timeline>("timeline");
// --- Changes since a mark -----------------------------------------------------------
/** One change since the project's mark (marks.rs `Change`). */
export interface MarkChange {
  path: string;
  /** By the file's role, as the Timeline's lanes; `stale` for an output out of date since the mark. */
  group: "scripts" | "data" | "outputs" | "documents" | "other" | "stale";
  what: "added" | "removed" | "changed" | "stale";
  /** When it last changed, ms. */
  time: number;
  /** Lines added and removed, against the copy kept at the mark. */
  lines?: [number, number];
  /** Rows at the mark and now, when known. */
  rows?: [number | null, number | null];
  columnsAdded?: string[];
  columnsDropped?: string[];
  /** As [name, type at the mark, type now]. */
  columnsRetyped?: [string, string, string][];
  /** Columns whose summary changed, each as [at the mark, now]. */
  columnsChanged?: { name: string; missing?: [number, number]; distinct?: [number, number]; min?: [string | null, string | null]; max?: [string | null, string | null]; mean?: [number | null, number | null] }[];
  /** Rows added, dropped and (with a key) changed, about. */
  rowShift?: { added: number; dropped: number; changed?: number; key?: string[]; repeated?: number };
  /** Being read on frds's worker, to say how it changed. */
  counting?: boolean;
  /** Why it was not read at the mark: large, cloud, moving, format, stopped, failed. */
  notRead?: string;
  /** The copy kept at the mark, to compare with. */
  kept?: string;
  /** Why no copy was kept: large, cloud, moving, room. */
  notKept?: string;
  /** For an output out of date: the newer file. */
  because?: string;
  /** `because` did not change itself but may be out of date; the output is made from it. */
  upstream?: boolean;
}
export interface MarkChanges {
  /** When the mark was taken, ms. */
  taken: number;
  /** The agent it was taken for; empty when the person took it. */
  why: string;
  keptBytes: number;
  changes: MarkChange[];
  /** Datasets read so far and in all, while the mark's are being read. */
  reading?: [number, number];
  /** Datasets the mark has read. */
  printed: number;
}
export interface MarkState {
  marking: boolean;
  changes: MarkChanges | null;
}
export const markChanges = () => invoke<MarkState>("mark_changes");
export const markNow = () => invoke<void>("mark_now");
export const markStop = () => invoke<void>("mark_stop");
export const onMarkProgress = (f: () => void) => listen("mark-progress", () => f());
export const onMarkStarted = (f: () => void) => listen("mark-started", () => f());
export const onMarkDone = (f: (error: string | null) => void) => listen<{ project: number; error: string | null }>("mark-done", (e) => f(e.payload.error));
// --- Files by role: raw data, derived data, scripts… ------------------------------
export type FileRole = "raw" | "derived" | "script" | "output" | "document" | "other";
export interface RoleCounts {
  counts: Record<FileRole, number>;
  /** Each role's files by type (extension, lower case, "" for none), the most common first. */
  types: Record<FileRole, { ext: string; kind: Kind; count: number }[]>;
  /** Files in bulk folders, left out unless given a role by hand. */
  bulk: number;
}
export type RoleSort = "name" | "folder" | "kind" | "size" | "modified";
/** A role's files, of one type if `ext` is given (lower case without the dot, "" for none). */
export interface RolePageQuery {
  role?: FileRole;
  ext?: string;
  sort: RoleSort;
  desc: boolean;
  filter: string;
  offset: number;
  limit: number;
}
export interface RoleFile {
  path: string;
  kind: Kind;
  size: number;
  /** ms */
  mtime: number;
  /** The user gave it this role. */
  set: boolean;
}
export interface RolePage {
  /** Files matching, before paging, and their total size. */
  total: number;
  size: number;
  files: RoleFile[];
}
export const fileRoleCounts = () => invoke<RoleCounts>("file_role_counts");
export const fileRolePage = (query: RolePageQuery) => invoke<RolePage>("file_role_page", { query });
/** Give a file a role, or let frds work it out again (null). */
export const setFileRole = (path: string, role: FileRole | null) => invoke<void>("set_file_role", { path, role });

/** The project as a replication manifest, in Markdown. */
export const replicationManifest = () => invoke<string>("replication_manifest");

// --- Git, read only: what changed since the last commit --------------------------

export type GitStatus = "modified" | "added" | "untracked";

export interface LineChange {
  kind: "added" | "changed" | "deleted";
  /** 1-based; `to` exclusive. A deletion falls before line `from`. */
  from: number;
  to: number;
}

/** Files of the project changed since the last commit, by lower-cased path with `/`. */
export const gitStatus = () => invoke<Record<string, GitStatus>>("git_status");
export const gitLineChanges = (path: string) => invoke<LineChange[]>("git_line_changes", { path });
/** A text file as it was at a commit (by its path then, after a rename). */
export const gitShowText = (path: string, rev: string, revPath?: string | null) => invoke<TextPreview>("git_show_text", { path, rev, revPath: revPath ?? null });

export interface DefSite {
  path: string;
  line: number;
  kind: Definition["kind"];
  name: string;
}

/** Where a name is defined in the project, nearest to the script `from` first. */
/** Where `name` is defined, seen from `line` of the script `from`. */
export const definitions = (name: string, from: string | null, line: number | null) => invoke<DefSite[]>("definitions", { name, from, line });

export interface ColumnTouch {
  script: string;
  line: number;
  how: "sets" | "changes" | "uses";
  text: string;
}

export interface ColumnLineage {
  name: string;
  graph: ProjectGraph;
  touches: ColumnTouch[];
}

/** Where a column is, and the scripts that set, change, use or pass it on. */
export const columnLineage = (name: string) => invoke<ColumnLineage>("column_lineage", { name });
/** Column names starting with `prefix`, for picking one. */
export const columnNames = (prefix: string) => invoke<string[]>("column_names", { prefix });

export interface VariableUse {
  script: string;
  line: number;
  text: string;
  linked: boolean;
  /** Whether the line creates or changes the variable. */
  sets: "creates" | "changes" | null;
}

export const variableUses = (name: string, dataset: string | null) => invoke<VariableUse[]>("variable_uses", { name, dataset });

export interface Duplicates {
  /** same-file: same variables, rows and size; same-shape: same variables and rows. */
  datasets: { reason: "same-file" | "same-shape"; paths: string[] }[];
  /** same-label (with the label), or same-name: names that differ only in case or underscores. */
  variables: { reason: "same-label" | "same-name"; label?: string; names: [string, string][] }[];
}

export const projectDuplicates = () => invoke<Duplicates>("project_duplicates");

/** How many scripts and other files depend, directly or not, on each node. */
export function downstreamCounts(g: ProjectGraph, ids: string[]): Map<string, { scripts: number; outputs: number }> {
  const next = new Map<string, string[]>();
  for (const e of g.edges) next.set(e.from, [...(next.get(e.from) ?? []), e.to]);
  const kind = new Map(g.nodes.map((n) => [n.id, n.kind]));
  const out = new Map<string, { scripts: number; outputs: number }>();
  for (const id of ids) {
    const seen = new Set<string>();
    const stack = [id];
    while (stack.length) for (const n of next.get(stack.pop()!) ?? []) if (!seen.has(n)) seen.add(n), stack.push(n);
    let scripts = 0;
    for (const n of seen) if (kind.get(n) === "script") scripts++;
    out.set(id, { scripts, outputs: seen.size - scripts });
  }
  return out;
}

// --- Path variables ----------------------------------------------------------

export interface UnresolvedVar {
  name: string;
  uses: number;
  script: string;
  line: number;
  target: string;
  suggestion: string | null;
  agree: number;
}

export const pathVariables = () => invoke<{ set: [string, string][]; unresolved: UnresolvedVar[] }>("path_variables");
export const setPathVariable = (name: string, value: string | null) => invoke<void>("set_path_variable", { name, value });

// --- Notes, tags, smart folders -----------------------------------------

export interface Note {
  tags: string[];
  note: string;
}

export interface SmartFolder {
  id: number;
  name: string;
  query: string;
}

export const getNote = (path: string) => invoke<Note>("get_note", { path });
export const setNote = (path: string, note: Note) => invoke<Note>("set_note", { path, note });
export const listTags = () => invoke<[string, number][]>("list_tags");
export const listSmartFolders = () => invoke<SmartFolder[]>("list_smart_folders");
export const addSmartFolder = (name: string, query: string) => invoke<SmartFolder>("add_smart_folder", { name, query });
export const removeSmartFolder = (id: number) => invoke<void>("remove_smart_folder", { id });

// --- Settings ----------------------------------------------------------------

export interface Settings {
  /** On start: the project and tabs open when frds quit, or the welcome screen. */
  startup: "restore" | "fresh";
  language: LanguageSetting;
  theme: "system" | "light" | "dark";
  fontSize: number;
  showHiddenFiles: boolean;
  fileIcons: boolean;
  railLabels: "icons" | "names";
  railSize: "compact" | "normal" | "large";
  /** Wrap long lines in scripts and text files instead of scrolling sideways. */
  wrapLines: boolean;
  dataInMargin: boolean;
  previewTabs: boolean;
  maxTabs: number;
  watchFolders: boolean;
  rescanMinutes: number;
  indexContents: boolean;
  searchComments: boolean;
  maxIndexMb: number;
  skipFolders: string[];
  /** Work out paths from this computer's user name, home folder and environment. */
  resolveWithComputer: boolean;
  cloudFiles: "never" | "ask" | "open";
  largeFileMb: number;
  overviewRows: number;
  /** A dataset's rows show their column's kind by colour. */
  typeColours: boolean;
  /** Memory frds may use for data, in MB; 0 for a quarter of this computer's. */
  memoryMb: number;
  statusCpu: boolean;
  statusMemory: boolean;
  statusDiskIo: boolean;
  statusDiskFree: boolean;
  /** Ask frds's website, at most once a day, whether a newer frds is out. */
  checkUpdates: boolean;
  /** Let agents on this computer use frds Pro's Blueprint over MCP while frds is open. */
  agents: boolean;
  agentsPort: number;
  onClose: "ask" | "quit" | "tray";
  /** The newer version the person chose not to be told of. */
  updateSkipped: string;
  /** The newer version already announced once. */
  updateTold: string;
  markOnConnect: boolean;
  markDatasets: "off" | "columns" | "rows";
  markLargestMb: number;
  markPace: "gentle" | "normal";
  markDataCopies: boolean;
  markCopyMb: number;
  markCopiesMb: number;
}

/** The newer frds that is out, if there is one and frds is set to look. */
/** A newer frds, if one is out: `fresh` asks frds.io now, as frds starts; otherwise its answer is kept for a day. */
export const checkUpdate = (fresh = false) => invoke<string | null>("check_update", { fresh });
/** What is new in the newer release, in a line, when the site said. */
export const updateNote = () => invoke<string | null>("update_note");
export const openDownloadPage = () => invoke<void>("open_download_page");

export const getSettings = () => invoke<Settings>("get_settings");
export const setSettings = (settings: Settings) => invoke<Settings>("set_settings", { settings });
export const onSettingsChanged = (f: (s: Settings) => void) => listen<Settings>("settings-changed", (e) => f(e.payload));

// --- Jobs --------------------------------------------------------------------

export interface Job {
  pid: number;
  program: string;
  script: string | null;
  started: number;
  memory: number;
}

/** What frds itself uses: percent of the computer's processors, bytes of
 * memory, and bytes read and written per second. */
export const appUsage = () => invoke<{ cpu: number; memory: number; read: number; written: number }>("app_usage");
export const diskSpace = () => invoke<{ available: number; total: number } | null>("disk_space");
export const onJobs = (f: (jobs: Job[]) => void) => listen<Job[]>("jobs", (e) => f(e.payload));
export const onJobFinished = (f: (job: Job, message: string) => void) =>
  listen<[Job, string]>("job-finished", (e) => f(e.payload[0], e.payload[1]));

// --- Menu ----------------------------------------------------------------------

export const onMenu = (f: (id: string) => void) => listen<string>("menu", (e) => f(e.payload));

// --- Helpers -------------------------------------------------------------------

export function formatBytes(n: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i++;
  }
  return `${formatNumber(n, { maximumFractionDigits: i === 0 ? 0 : 1, minimumFractionDigits: i === 0 ? 0 : 1 })} ${units[i]}`;
}

export function formatDate(secs: number | null): string {
  if (!secs) return "";
  const d = new Date(secs * 1000);
  return (
    d.toLocaleDateString(locale(), { year: "numeric", month: "short", day: "numeric" }) +
    " " +
    d.toLocaleTimeString(locale(), { hour: "2-digit", minute: "2-digit" })
  );
}

/** The day alone, for lists where the time of day is noise. */
export function formatDay(secs: number | null): string {
  return secs ? new Date(secs * 1000).toLocaleDateString(locale(), { year: "numeric", month: "short", day: "numeric" }) : "";
}

export function errorMessage(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

const NUMERIC = /^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|FLOAT|DOUBLE|DECIMAL)/;
export const isNumeric = (dtype: string) => NUMERIC.test(dtype);
/** The label a value goes by, if it has one; a number is looked up as the number it is ("1.0" as "1"). */
export const labelOf = (labels: Map<string, string> | undefined, dtype: string, value: string) => labels?.get(isNumeric(dtype) ? String(Number(value)) : value);
export const isTemporal = (dtype: string) => /^(DATE|TIME|TIMESTAMP|INTERVAL)/.test(dtype);

export const baseName = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() ?? path;
export const extOf = (path: string) => {
  const n = baseName(path);
  const i = n.lastIndexOf(".");
  return i > 0 ? n.slice(i + 1).toLowerCase() : "";
};

/** The project folder that holds a path (the innermost, if folders nest), or the folder itself. */
export const rootOf = (folders: string[], path: string): string | undefined =>
  folders
    // Inside the folder, not beside it under a longer name; a folder kept with its separator (a drive, `D:\`) ends in one.
    .filter((f) => path.toLowerCase().startsWith(f.toLowerCase()) && (/[\\/]$/.test(f) || /[\\/]/.test(path[f.length] ?? "/")))
    .sort((a, b) => b.length - a.length)[0];

/** A path shown relative to the project folder that holds it. */
export function displayPath(folders: string[], path: string): string {
  const f = rootOf(folders, path);
  if (!f) return path;
  const rest = path.slice(f.length).replace(/^[\\/]/, "");
  const sep = path.includes("\\") ? "\\" : "/";
  return folders.length > 1 ? `${baseName(f)}${sep}${rest}` : rest || baseName(f);
}

// Mirrors what the backend opens (meta::is_dataset), compressed text included.
// A .json file is text, shown as code: only JSON Lines (a record a line) are rows.
const PREVIEWABLE = /\.(csv|tsv|tab|parquet|pq|jsonl|ndjson|dta|sav|zsav|xlsx|xlsm|xls|xlsb|ods|feather|arrow|arrows|ipc|sas7bdat|xpt|xport|rds|rdata|rda|(csv|tsv|tab|json|jsonl|ndjson)\.(gz|zst))$/i;
const CODE = /\.(do|ado|py|r|sql|ipynb|qmd|rmd|jl|sas|m|sh|ps1|tex)$/i;
const TEXT = /\.(txt|md|log|smcl|bib|json|geojson|yaml|yml|toml|ini|cfg|xml|html|htm)$/i;

/**
 * The words of a search worth highlighting in a file it found: plain words
 * (without a trailing `*`) and the arguments of var:, uses:, reads: and
 * writes:. Lower case, longest first.
 */
/**
 * The start every form of a word shares, so that highlighting finds what the
 * search found: search matches "returns" to "returned" and "winsorize" to
 * "winsorizing". Words are matched anywhere in the text, so the stem is
 * enough. Short words are kept whole.
 */
export function stem(word: string): string {
  // Names such as ret_lag or x2 are code, not English.
  if (!/^[a-z]+$/.test(word)) return word;
  for (const end of ["ing", "ies", "ed", "es", "ly", "s", "e"]) {
    if (word.endsWith(end) && word.length - end.length >= 4) return word.slice(0, -end.length);
  }
  return word;
}

export function findWords(query: string): string[] {
  const out = new Set<string>();
  for (const m of query.matchAll(/(\w+:)?("[^"]*"|\S+)/g)) {
    const op = m[1]?.slice(0, -1).toLowerCase();
    const arg = m[2].replace(/^"|"$/g, "").replace(/\*+$/, "").toLowerCase();
    if (arg.length < 2) continue;
    if (!op || op === "text" || op === "comment") out.add(stem(arg));
    else if (op === "var" || op === "uses" || op === "def") out.add(arg);
    else if (op === "reads" || op === "writes") out.add(baseName(arg));
  }
  return [...out].sort((a, b) => b.length - a.length);
}

/** Whether a variable's name or label contains one of the words. */
export function matchesFind(words: string[], name: string, label?: string | null): boolean {
  if (!words.length) return false;
  const n = name.toLowerCase();
  const l = (label ?? "").toLowerCase();
  return words.some((w) => n.includes(w) || (l !== "" && l.includes(w)));
}

/** What kind of file a path is, from its name. */
export function kindOf(path: string): Kind {
  if (PREVIEWABLE.test(path)) return "data";
  if (/\.pdf$/i.test(path)) return "paper";
  if (CODE.test(path)) return "code";
  if (TEXT.test(path)) return "text";
  return "other";
}

/** An entry for a path reached through search, links or lineage. */
export function entryFor(path: string, kind: Kind = kindOf(path)): Entry {
  return { name: baseName(path), path, kind, previewable: PREVIEWABLE.test(path), size: 0, modified: null, ext: extOf(path), cloud: false };
}

// --- Match -----------------------------------------------------------------

export type MatchBand = "sure" | "likely" | "unsure" | "unmatched" | "checked";

export interface MatchSummary {
  id: number;
  files: [string, string];
  rows: [number, number];
  /** What was compared, in words. */
  compared: string[];
  /** The comparisons a person may name as what decided a pick. */
  reasons: string[];
  sure: number;
  likely: number;
  unsure: number;
  unmatched: number;
  answered: number;
  confirmed: number;
  learned: string[];
  /** name: the file it was kept from, or "" for answers kept. */
  packs: { id: string; name: string; description: string; on: boolean }[];
  /** The project's tables used in this match only. */
  helpers: string[];
  /** The columns of names and of keys, A's and B's. */
  names: [string, string];
  keys: [string | null, string | null];
  /** How the engine read the tables and what it did, line by line. */
  report: string[];
  seconds: number;
}

export type MatchKind = "name" | "years" | "number" | "share" | "code" | "id" | "category" | "empty";

export interface MatchColumn {
  name: string;
  kind: MatchKind;
  /** What it means, where Match knows ("gvkey", "cusip"). */
  meaning: string | null;
  examples: string[];
}

export interface MatchPlan {
  plan: {
    a: MatchColumn[];
    b: MatchColumn[];
    names: [number | null, number | null];
    fields: { a: string; b: string; kind: string }[];
    report: string[];
  };
  rows: [number, number];
  packs: { id: string; name: string; connects: Omit<MatchHelper, "keepable"> | null; description: string; kind: "names" | "memory"; unused: string | null }[];
}

/** How a table that may help joins a match: by which of its IDs, to which side. */
export interface MatchHelper {
  rows: number;
  names: string | null;
  joins: { column: string; side: 0 | 1; with: string }[];
  /** It has an ID Match knows, so it can be kept for every match. */
  keepable: boolean;
}

export type MatchCardinality = "many-to-one" | "one-to-one" | "many-to-many";

/** Rules the engine follows; all on unless turned off. */
export const MATCH_RULES = ["names_in_names", "word_order", "legal_form", "descriptors", "initials", "dated_names", "helper_names", "helper_links", "group_names", "routes"] as const;
export type MatchRule = (typeof MATCH_RULES)[number];

export interface MatchSetup {
  names?: [string, string] | null;
  keys?: [string | null, string | null];
  /** Pairs of columns to compare besides the names; null lets Match find them. */
  fields?: [string, string][] | null;
  helpers?: string[];
  off?: string[];
  cardinality?: MatchCardinality;
  rules?: Partial<Record<MatchRule | "find_columns", boolean>>;
  /** A match of the same files whose answers carry over. */
  answers_from?: number | null;
}

export interface MatchRow {
  a_row: number;
  a_name: string;
  a_key: string | null;
  b_row: number | null;
  b_name: string | null;
  b_key: string | null;
  probability: number | null;
  band: MatchBand;
}

export interface MatchCandidate {
  b_row: number;
  record: [string, string][];
  probability: number;
  /** What counted for and against: comparison, how it came out, bits. */
  why: [string, string, number][];
}

export interface MatchQuestion {
  a_row: number;
  drawn: boolean;
  record: [string, string][];
  candidates: MatchCandidate[];
}

export interface MatchPack {
  id: string;
  description: string;
  licence: string;
  attach: string[];
  kind: "names" | "memory";
}

export const matchPlan = (a: string, b: string, names: [string, string] | null) => invoke<MatchPlan>("match_plan", { a, b, names });
export const matchHelper = (a: string, b: string, h: string) => invoke<MatchHelper>("match_helper", { a, b, h });
export const matchStart = (a: string, b: string, setup: MatchSetup = {}) => invoke<MatchSummary>("match_start", { a, b, setup });
export const matchRerun = (id: number, off?: string[]) => invoke<MatchSummary>("match_rerun", { id, off });
export const matchLinks = (id: number, band: MatchBand | "all", find: string, offset: number, limit: number) =>
  invoke<{ total: number; rows: MatchRow[] }>("match_links", { id, band, find, offset, limit });
export const matchAsk = (id: number, k: number) => invoke<MatchQuestion[]>("match_ask", { id, k });
export const matchAskAbout = (id: number, aRow: number) => invoke<MatchQuestion>("match_ask_about", { id, aRow });
export const matchAnswer = (id: number, aRow: number, shown: number[], picked: number | null, reason: string | null, drawn: boolean) =>
  invoke<void>("match_answer", { id, aRow, shown, picked, reason, drawn });
/** Asks for a folder and saves the match there as new files; null if the person cancels. */
export const matchSave = (id: number, stem: string) => invoke<string[] | null>("match_save", { id, stem });
export const matchRemember = (id: number) => invoke<string>("match_remember", { id });
export const matchClose = (id: number) => invoke<void>("match_close", { id });
export const matchPacks = () => invoke<{ packs: MatchPack[]; problems: string[] }>("match_packs");
export const matchPackAdd = (path: string) => invoke<MatchPack>("match_pack_add", { path });
export const matchPackRemove = (id: string) => invoke<void>("match_pack_remove", { id });
