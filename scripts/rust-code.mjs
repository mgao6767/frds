// The Rust code frds ships, for the checks that read it (writes-check.mjs, defender-check.mjs): each file's
// lines, with those compiled only for tests marked. Left out: files that are themselves test modules
// (`#[cfg(test)]` on the line before `mod name;`). Marked: each `#[cfg(test)] mod name { … }`, to its closing
// brace at the same indent, wherever in the file it is, so code that follows one is still checked.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

/** `[{ rel, lines, inTests }]` for the .rs files under `dirs` (relative to `root`), folders named in `skip` left out. */
export function rustCode(root, dirs, skip = []) {
  const files = [];
  const walk = (dir) => {
    for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      if (statSync(p).isDirectory()) {
        if (!skip.includes(name)) walk(p);
      } else if (name.endsWith(".rs")) files.push(p);
    }
  };
  for (const d of dirs) walk(join(root, d));

  const sources = new Map(files.map((f) => [f, readFileSync(f, "utf8").split(/\r?\n/)]));
  const testOnly = new Set();
  for (const [f, lines] of sources)
    lines.forEach((l, i) => {
      const m = /^\s*(?:pub(?:\([a-z]+\))?\s+)?mod\s+([a-z_0-9]+)\s*;/.exec(l);
      if (m && /^\s*#\[cfg\(test\)\]/.test(lines[i - 1] ?? "")) testOnly.add(join(f, "..", `${m[1]}.rs`));
    });

  const out = [];
  for (const [f, lines] of sources) {
    if (testOnly.has(f)) continue;
    const inTests = new Set();
    for (let i = 0; i < lines.length; i++) {
      if (!/^\s*#\[cfg\(test\)\]/.test(lines[i]) || !/^\s*(?:pub(?:\([a-z]+\))?\s+)?mod\s+\w+\s*\{/.test(lines[i + 1] ?? "")) continue;
      const indent = /^\s*/.exec(lines[i + 1])[0];
      let j = i + 2;
      while (j < lines.length && lines[j] !== `${indent}}`) j++;
      for (let k = i; k <= j; k++) inTests.add(k);
      i = j;
    }
    out.push({ rel: relative(root, f).replace(/\\/g, "/"), lines, inTests });
  }
  return out;
}
