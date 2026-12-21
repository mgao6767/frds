// Where a line of a notebook is, as a person reading it finds it: in which code cell, and which line of it.
// frds reads a notebook as its code cells one after another, each headed "# In[n]:" (links, definitions and
// search all count lines in that text); the notebook itself shows cells, not those lines.

import { useEffect, useState } from "react";
import { readText } from "../api";

/** The line each code cell's heading is on, in order: cell n's heading is `starts[n - 1]`. */
export function cellStarts(code: string): number[] {
  const starts: number[] = [];
  code.split("\n").forEach((l, i) => {
    if (/^# In\[\d+\]:$/.test(l)) starts.push(i + 1);
  });
  return starts;
}

/** The cell (from 1) a line is in, and its line within the cell (from 1); null before the first cell. */
export function placeIn(starts: number[], line: number): { cell: number; line: number } | null {
  let lo = 0;
  let hi = starts.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (starts[mid] <= line) (found = mid), (lo = mid + 1);
    else hi = mid - 1;
  }
  if (found < 0) return null;
  // The heading itself stands for the cell's first line.
  return { cell: found + 1, line: Math.max(1, line - starts[found]) };
}

/** For a notebook, its cells' starts (read once for the file and kept); null for any other file. */
export function useCellStarts(path: string, version: number): number[] | null {
  const [starts, setStarts] = useState<number[] | null>(null);
  useEffect(() => {
    setStarts(null);
    if (!/\.ipynb$/i.test(path)) return;
    let live = true;
    readText(path)
      .then((p) => live && setStarts(cellStarts(p.text)))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [path, version]);
  return starts;
}
