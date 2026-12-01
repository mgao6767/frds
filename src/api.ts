import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type Kind = "dir" | "data" | "code" | "paper" | "text" | "other";

export interface Entry {
  name: string;
  path: string;
  kind: Kind;
  /** Whether rows can be previewed, not just variables. */
  previewable: boolean;
  size: number;
  modified: number | null;
}

export interface Column {
  name: string;
  dtype: string;
  /** The variable label, for Stata and SPSS files. */
  label?: string;
}

export interface DatasetInfo {
  path: string;
  format: "csv" | "tsv" | "parquet" | "json" | "query" | "stata" | "spss" | "excel" | "feather" | "sas";
  rowCount: number;
  columns: Column[];
  fileSize: number;
  /** Set when the file could only be read with relaxed settings. */
  note: string | null;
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

export interface TextPreview {
  text: string;
  truncated: boolean;
}

export type Row = (string | null)[];

export const listDir = (path: string) => invoke<Entry[]>("list_dir", { path });
export const readText = (path: string) => invoke<TextPreview>("read_text", { path });
export const openDataset = (path: string) => invoke<DatasetInfo>("open_dataset", { path });
export const readRows = (path: string, offset: number, limit: number) =>
  invoke<Row[]>("read_rows", { path, offset, limit });
export const columnStats = (path: string) => invoke<ColumnStats[]>("column_stats", { path });
export const valueCounts = (path: string, column: string) =>
  invoke<[string | null, number][]>("value_counts", { path, column });
export const closeDataset = (path: string) => invoke<void>("close_dataset", { path });

export function formatBytes(n: number): string {
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i++;
  }
  return `${i === 0 ? n : n.toFixed(1)} ${units[i]}`;
}

export function errorMessage(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

const NUMERIC = /^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|FLOAT|DOUBLE|DECIMAL)/;
export const isNumeric = (dtype: string) => NUMERIC.test(dtype);

export interface LaunchTarget {
  root: string;
  file: Entry | null;
}

export const launchTarget = () => invoke<LaunchTarget | null>("launch_target");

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
  /** Set when the file could not be read now and the last indexed copy is shown. */
  error: string | null;
}

export interface IndexSummary {
  datasets: number;
  variables: number;
  scripts: number;
  papers: number;
  links: number;
  updated: number;
  removed: number;
  failed: number;
}

export interface DatasetHit {
  path: string;
  format: string | null;
  rows: number | null;
  label: string | null;
  variableCount: number;
  matches: Variable[];
}

export interface IndexProgress {
  root: string;
  done: number;
  total: number;
}

export const indexFolder = (root: string) => invoke<IndexSummary>("index_folder", { root });
export const searchVariables = (root: string, query: string) =>
  invoke<DatasetHit[]>("search_variables", { root, query });
export const datasetMeta = (path: string) => invoke<DataMeta>("dataset_meta", { path });
export const onIndexProgress = (f: (p: IndexProgress) => void) =>
  listen<IndexProgress>("index-progress", (e) => f(e.payload));

const PREVIEWABLE = /\.(csv|tsv|tab|parquet|pq|json|jsonl|ndjson|dta|sav|zsav|xlsx|xlsm|xls|xlsb|ods|feather|arrow|ipc|sas7bdat|xpt|xport)$/i;

/** An entry for a dataset path found by search rather than in the file tree. */
export function datasetEntry(path: string): Entry {
  return {
    name: path.split(/[\\/]/).pop() ?? path,
    path,
    kind: "data",
    previewable: PREVIEWABLE.test(path),
    size: 0,
    modified: null,
  };
}

export function relativePath(root: string, path: string): string {
  return path.startsWith(root) ? path.slice(root.length).replace(/^[\\/]/, "") : path;
}

export interface ScriptUse {
  script: string;
  line: number;
  target: string;
  /** False when the link rests on the file name alone. */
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
}

export interface ScriptLinks {
  reads: FileUse[];
  writes: FileUse[];
}

export const datasetLinks = (root: string, path: string) => invoke<DatasetLinks>("dataset_links", { root, path });
export const scriptLinks = (root: string, path: string) => invoke<ScriptLinks>("script_links", { root, path });

/** An entry for a script path reached through a link. */
export function scriptEntry(path: string): Entry {
  return { name: path.split(/[\\/]/).pop() ?? path, path, kind: "code", previewable: false, size: 0, modified: null };
}

export type NodeKind = "dataset" | "script" | "file" | "missing";

export interface GraphNode {
  id: string;
  kind: NodeKind;
  path: string;
}

/** Data flows from `from` to `to`. */
export interface GraphEdge {
  from: string;
  to: string;
  line: number;
  certain: boolean;
}

export interface BrokenLink {
  script: string;
  line: number;
  target: string;
}

export interface ProjectGraph {
  nodes: GraphNode[];
  edges: GraphEdge[];
  orphans: string[];
  broken: BrokenLink[];
}

export const projectGraph = (root: string) => invoke<ProjectGraph>("project_graph", { root });

/** Run a SQL query over the project's files; page the result with its `path`. */
export const runQuery = (root: string, sql: string) => invoke<DatasetInfo>("run_query", { root, sql });

/** The rows of an open file matching `filter`, sorted by `sort`; page them with the result's `path`. */
export const viewDataset = (path: string, filter: string | null, sort: string | null, descending: boolean) =>
  invoke<DatasetInfo>("view_dataset", { path, filter, sort, descending });

export interface FolderChanged {
  root: string;
  changed: string[];
  summary: IndexSummary;
}

/** Keep the index of `root` current as files change. */
export const watchFolder = (root: string) => invoke<void>("watch_folder", { root });
export const onFolderChanged = (f: (c: FolderChanged) => void) =>
  listen<FolderChanged>("folder-changed", (e) => f(e.payload));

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

export interface FileHit {
  path: string;
  kind: "dataset" | "script" | "paper" | "file";
  format: string | null;
  rows: number | null;
  variableCount: number | null;
  matches: Variable[];
  snippets: { line: number | null; text: string }[];
  tags: string[];
}

export interface Note {
  tags: string[];
  note: string;
}

export interface SmartFolder {
  id: number;
  name: string;
  query: string;
}

export const findFiles = (root: string, query: string) => invoke<FileHit[]>("find_files", { root, query });
export const getNote = (path: string) => invoke<Note>("get_note", { path });
export const setNote = (path: string, note: Note) => invoke<Note>("set_note", { path, note });
export const listTags = (root: string) => invoke<[string, number][]>("list_tags", { root });
export const listSmartFolders = (root: string) => invoke<SmartFolder[]>("list_smart_folders", { root });
export const addSmartFolder = (root: string, name: string, query: string) =>
  invoke<SmartFolder>("add_smart_folder", { root, name, query });
export const removeSmartFolder = (id: number) => invoke<void>("remove_smart_folder", { id });

export interface Job {
  pid: number;
  program: string;
  script: string | null;
  /** Seconds since the Unix epoch. */
  started: number;
  memory: number;
}

export const diskSpace = (root: string) => invoke<{ available: number; total: number } | null>("disk_space", { root });
export const onJobs = (f: (jobs: Job[]) => void) => listen<Job[]>("jobs", (e) => f(e.payload));
export const onJobFinished = (f: (job: Job, message: string) => void) =>
  listen<[Job, string]>("job-finished", (e) => f(e.payload[0], e.payload[1]));

export type EditRequest =
  | { kind: "setCell"; row: number; column: string; value: string | null }
  | { kind: "insertRow" }
  | { kind: "deleteRows"; rows: number[] }
  | { kind: "renameColumn"; from: string; to: string };

export interface EditState {
  /** The working copy; read its rows with `info.path`. */
  info: DatasetInfo;
  edits: number;
  canUndo: boolean;
  canRedo: boolean;
  /** Set when edits can only be exported, with the reason. */
  saveBlocked: string | null;
  /** What else changes when saving over the file, besides the edits. */
  saveNote: string | null;
}

export const beginEdit = (path: string) => invoke<EditState>("begin_edit", { path });
export const applyEdit = (key: string, edit: EditRequest) => invoke<EditState>("apply_edit", { key, edit });
export const undoEdit = (key: string) => invoke<EditState>("undo_edit", { key });
export const redoEdit = (key: string) => invoke<EditState>("redo_edit", { key });
/** Save to the original file, or export to `target`. Returns the written path. */
export const saveEdit = (key: string, target: string | null) => invoke<string>("save_edit", { key, target });
export const discardEdit = (key: string) => invoke<void>("discard_edit", { key });

export interface VariableUse {
  script: string;
  line: number;
  text: string;
  /** Whether the script also reads or writes the dataset. */
  linked: boolean;
}

export interface Paper {
  title: string | null;
  authors: string[];
  journal: string | null;
  year: number | null;
  doi: string | null;
  pages: number;
  excerpt: string;
}

export const paperInfo = (path: string) => invoke<Paper>("paper_info", { path });

/** An entry for a PDF reached through search or the lineage graph. */
export function paperEntry(path: string): Entry {
  return { name: path.split(/[\\/]/).pop() ?? path, path, kind: "paper", previewable: false, size: 0, modified: null };
}

export interface Duplicates {
  datasets: { reason: string; paths: string[] }[];
  variables: { reason: string; names: [string, string][] }[];
}

export const variableUses = (root: string, name: string, dataset: string | null) =>
  invoke<VariableUse[]>("variable_uses", { root, name, dataset });
export const projectDuplicates = (root: string) => invoke<Duplicates>("project_duplicates", { root });
