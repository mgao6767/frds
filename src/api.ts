import { invoke } from "@tauri-apps/api/core";

export type Kind = "dir" | "data" | "code" | "text" | "other";

export interface Entry {
  name: string;
  path: string;
  kind: Kind;
  size: number;
  modified: number | null;
}

export interface Column {
  name: string;
  dtype: string;
}

export interface DatasetInfo {
  path: string;
  format: "csv" | "tsv" | "parquet" | "json";
  rowCount: number;
  columns: Column[];
  fileSize: number;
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
