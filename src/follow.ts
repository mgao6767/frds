// Follow: where one value of a column is through the project's datasets. The words the back end is asked
// with (src-tauri/src/follow.rs), and what a tab of it keeps.

import { invoke } from "@tauri-apps/api/core";

export interface FollowDataset {
  path: string;
  /** Its path as shown, relative to the project folder. */
  folder: string;
  /** `raw`: no script writes it. */
  role: "raw" | "derived";
  rows: number | null;
  size: number;
  cloud: boolean;
  large: boolean;
  /** The column of the name asked for, ignoring case, as this dataset writes it. */
  column: string | null;
  /** Every column, to choose another. */
  columns: string[];
  /** The datasets it is made from, through one script. */
  from: string[];
  madeBy: { script: string; line: number }[];
}

/** The project's datasets, inputs before what is made from them. */
export interface FollowPlan {
  datasets: FollowDataset[];
}

export interface FollowFound {
  rows: number;
  /** The dataset's date column, with the first and last date among the rows found. */
  time: string | null;
  first: string | null;
  last: string | null;
  /** The SQL that picks the same rows in the dataset's filter box. */
  condition: string;
}

/** The project's datasets and which have the column: reads only the index. */
export const followPlan = (column: string) => invoke<FollowPlan>("follow_plan", { column });

/** Looks for the value in one dataset. `id` is what `followStop` stops it by. */
export const followLook = (id: number, path: string, column: string, value: string, numeric: boolean) =>
  invoke<FollowFound>("follow_look", { id, path, column, value, numeric });

/** Stops every look of that id. */
export const followStop = (id: number) => invoke<void>("follow_stop", { id });

/** What is followed: a value as the grid had it, and whether its column holds numbers. */
export interface Followed {
  column: string;
  value: string;
  numeric: boolean;
  /** The value's label, where the dataset it was picked in has one. */
  label?: string;
}

/** What is followed, as a tab keeps it (its `query`). */
export function followQuery(f: Followed): string {
  return JSON.stringify({ column: f.column, value: f.value, numeric: f.numeric, ...(f.label ? { label: f.label } : {}) });
}

export function parseFollow(query: string | null | undefined): Followed | null {
  if (!query) return null;
  try {
    const f = JSON.parse(query) as Partial<Followed> | null;
    if (!f || typeof f.column !== "string" || !f.column || typeof f.value !== "string") return null;
    return { column: f.column, value: f.value, numeric: !!f.numeric, label: typeof f.label === "string" && f.label ? f.label : undefined };
  } catch {
    return null;
  }
}

const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i;

/** What is typed in the page's boxes, in place of what was followed. Another value of the same column is of the
 * same type while it can be. Another column's type is not known: a value that reads as a number is taken as one,
 * but not 001004, which only text is written as. */
export function typedFollow(before: Followed | null, column: string, value: string): Followed {
  const name = column.trim();
  const same = !!before && before.column.toLowerCase() === name.toLowerCase();
  if (same && before.value === value) return { ...before, column: name };
  const reads = NUMBER.test(value.trim());
  return { column: name, value, numeric: same ? before.numeric && reads : reads && !/^[+-]?0\d/.test(value.trim()) };
}
