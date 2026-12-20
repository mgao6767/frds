// How a JSON file is shown: as saved, or laid out the compact way json-stringify-pretty-compact and Prettier
// lay JSON out, an array or object kept on one line when it fits the width and broken over lines only when
// it does not. Values are never read as numbers: each number and string is kept as it is written (a 20-digit
// identifier, 1.0, 1e5 and escapes stay as they are), only the space between them changes.

import { useEffect, useState } from "react";

type Node = { raw: string } | { items: Node[] } | { entries: [string, Node][] };

const WIDTH = 80;
const INDENT = "  ";

/** Read JSON text into a tree that keeps each value's text; null when it is not JSON. */
function parse(text: string): Node | null {
  let i = 0;
  const n = text.length;
  const space = () => {
    while (i < n && (text[i] === " " || text[i] === "\n" || text[i] === "\r" || text[i] === "\t")) i++;
  };
  const string = (): string => {
    const start = i++;
    while (i < n && text[i] !== '"') i += text[i] === "\\" ? 2 : 1;
    if (i >= n) throw 0;
    i++;
    return text.slice(start, i);
  };
  const value = (depth: number): Node => {
    if (depth > 500) throw 0;
    space();
    const c = text[i];
    if (c === "{") {
      i++;
      const entries: [string, Node][] = [];
      space();
      if (text[i] === "}") return i++, { entries };
      for (;;) {
        space();
        if (text[i] !== '"') throw 0;
        const key = string();
        space();
        if (text[i++] !== ":") throw 0;
        entries.push([key, value(depth + 1)]);
        space();
        if (text[i] === ",") i++;
        else if (text[i] === "}") return i++, { entries };
        else throw 0;
      }
    }
    if (c === "[") {
      i++;
      const items: Node[] = [];
      space();
      if (text[i] === "]") return i++, { items };
      for (;;) {
        items.push(value(depth + 1));
        space();
        if (text[i] === ",") i++;
        else if (text[i] === "]") return i++, { items };
        else throw 0;
      }
    }
    if (c === '"') return { raw: string() };
    const m = /^(?:-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null)/.exec(text.slice(i, i + 400));
    if (!m) throw 0;
    i += m[0].length;
    return { raw: m[0] };
  };
  try {
    const root = value(0);
    space();
    return i === n ? root : null;
  } catch {
    return null;
  }
}

function oneLine(v: Node): string {
  if ("raw" in v) return v.raw;
  if ("items" in v) return `[${v.items.map(oneLine).join(", ")}]`;
  return `{${v.entries.map(([k, x]) => `${k}: ${oneLine(x)}`).join(", ")}}`;
}

/** What is left of `room` once `v` is written on one line, or -1 as soon as it is known not to fit: a large
 * array is not written out whole at each level to learn that it is too wide. */
function left(v: Node, room: number): number {
  if ("raw" in v) return room - v.raw.length;
  room -= 2;
  const parts: Node[] = "items" in v ? v.items : v.entries.map((e) => e[1]);
  for (let j = 0; j < parts.length && room >= 0; j++) {
    if (j) room -= 2;
    if ("entries" in v) room -= v.entries[j][0].length + 2;
    room = left(parts[j], room);
  }
  return room;
}

function layout(v: Node, indent: string, room: number): string {
  if ("raw" in v || left(v, room) >= 0) return oneLine(v);
  const inner = indent + INDENT;
  // A long array of plain values (numbers, short words) fills each line, as Prettier lays out numbers,
  // rather than taking a line for each value.
  if ("items" in v && v.items.every((x) => "raw" in x && x.raw.length <= 24)) {
    const lines: string[] = [];
    let line = "";
    for (const x of v.items as { raw: string }[]) {
      if (line && inner.length + line.length + 2 + x.raw.length + 1 > WIDTH) {
        lines.push(line + ",");
        line = x.raw;
      } else line = line ? `${line}, ${x.raw}` : x.raw;
    }
    lines.push(line);
    return `[\n${lines.map((l) => inner + l).join("\n")}\n${indent}]`;
  }
  if ("items" in v) return `[\n${v.items.map((x) => inner + layout(x, inner, WIDTH - inner.length - 1)).join(",\n")}\n${indent}]`;
  return `{\n${v.entries.map(([k, x]) => `${inner}${k}: ${layout(x, inner, WIDTH - inner.length - k.length - 3)}`).join(",\n")}\n${indent}}`;
}

/** JSON text laid out compactly; null when the text is not JSON (cut short, or not JSON at all). */
export function compactJson(text: string): string | null {
  const tree = parse(text.replace(/^\uFEFF/, ""));
  return tree ? layout(tree, "", WIDTH) : null;
}

export const isJsonFile = (path: string) => /\.(json|geojson)$/i.test(path);

// The choice, kept between sessions and shared by every JSON tab.
const KEY = "frds-json-as-saved";
const listeners = new Set<(asSaved: boolean) => void>();

/** Whether JSON is shown as saved (true) or laid out (false, the default), and a way to change it. */
export function useJsonAsSaved(): [boolean, (asSaved: boolean) => void] {
  const [asSaved, setAsSaved] = useState(() => localStorage.getItem(KEY) === "1");
  useEffect(() => {
    listeners.add(setAsSaved);
    return () => void listeners.delete(setAsSaved);
  }, []);
  const set = (v: boolean) => {
    localStorage.setItem(KEY, v ? "1" : "0");
    listeners.forEach((l) => l(v));
  };
  return [asSaved, set];
}
