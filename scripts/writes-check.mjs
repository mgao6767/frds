// Check that frds cannot change a person's files: every write, removal and
// rename in the app's Rust code goes through src-tauri/src/own.rs, which
// refuses any path outside frds's own folders. This fails when code
// elsewhere calls the standard library's writing functions, opens a database
// file without the gate, or starts a program not listed here.
//
//   node scripts/writes-check.mjs
//
// Code compiled only for tests is left out: a `#[cfg(test)] mod` at a file's
// end, and files that are themselves such modules.

import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";

import { rustCode } from "./rust-code.mjs";

const root = resolve(import.meta.dirname, "..");
const DIRS = ["src-tauri/src", "pro/engine/src", "pro/compare/src", "pro/literature/src", "pro/connect/src", "crates/match/src"];
const GATE = "src-tauri/src/own.rs";
// Crates of their own, which cannot name the gate: the app checks the folder where it calls them.
// [the crate's file that writes, the app's file that calls it, the calls that write]
const CALLED = [
  ["pro/connect/src/catalog.rs", "src-tauri/src/remote.rs", /\bCatalog::open\s*\(/],
  ["crates/match/src/knowledge/packs.rs", "src-tauri/src/matching.rs", /\bpacks::(save|remove)\s*\(/],
];

// What changes the disk, in the standard library and the crates frds uses.
const WRITES = [
  [/\bfs::(write|remove_file|remove_dir|remove_dir_all|rename|copy|create_dir|create_dir_all|hard_link|set_permissions)\s*\(/, "a write, removal, rename or copy"],
  [/\bFile::(create|create_new|options)\s*\(/, "a file created or opened to write"],
  [/\bOpenOptions\b/, "a file opened with options, which can write"],
  [/\b(symlink|symlink_file|symlink_dir|soft_link)\s*\(/, "a link made"],
  [/\.set_len\s*\(/, "a file's length set"],
  [/\bNamedTempFile\b|\btempfile::/, "a temporary file made outside the gate"],
];
// A database file frds opens is created if it is not there: the path is checked first, on the same line.
const OPENS = /\bConnection::open\s*\((?!\s*crate::own::check\()|\bMmapDirectory::open\s*\((?!\s*crate::own::check\()|\bIndex::(?:create_in_dir|open_in_dir)\s*\(/;
// The statements that make DuckDB write a file: a check of the path comes just before.
const DUCKDB = /"(ATTACH|COPY \(|EXPORT )/;
// The programs frds starts, and why. Anything else is a failure.
const PROGRAMS = {
  "src-tauri/src/files.rs": "the system's file manager and browser, to show a file, open it at the person's request, or open a web page of frds's own",
  "src-tauri/src/i18n.rs": "macOS's `defaults`, read to learn the system's language",
  "src-tauri/src/model.rs": "frds Pro's local model runtime, which frds downloaded to its own folder",
};

// The code that ships: test-only files left out, each file's own test modules marked (rust-code.mjs).
const sources = rustCode(root, DIRS);

const problems = [];
let checked = 0;
for (const { rel, lines, inTests } of sources) {
  if (rel === GATE) continue;
  const called = CALLED.some(([file]) => file === rel);
  for (const [, caller, call] of CALLED) {
    if (caller !== rel) continue;
    lines.forEach((l, i) => {
      if (!inTests.has(i) && call.test(l) && !lines.slice(Math.max(0, i - 2), i + 1).some((x) => x.includes("own::check(")))
        problems.push(`${rel}:${i + 1}: a crate told to write to a folder not checked just before: ${l.trim().slice(0, 120)}`);
    });
  }
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    if (inTests.has(i) || /^\s*\/\//.test(l)) continue;
    checked++;
    for (const [re, what] of called ? [] : WRITES) if (re.test(l)) problems.push(`${rel}:${i + 1}: ${what}, not through own.rs: ${l.trim().slice(0, 120)}`);
    if (!called && OPENS.test(l)) problems.push(`${rel}:${i + 1}: a database file opened without own::check: ${l.trim().slice(0, 120)}`);
    // (A COPY to STDOUT asks a database server for rows; it writes no file.)
    if (DUCKDB.test(l) && !/TO STDOUT/.test(l) && !lines.slice(Math.max(0, i - 4), i + 1).some((x) => x.includes("own::check("))) problems.push(`${rel}:${i + 1}: DuckDB told to write a file whose path was not checked just before: ${l.trim().slice(0, 120)}`);
    // An archive unpacked writes many files: where to is checked on the same line.
    if (/\.(extract|unpack)\s*\(/.test(l) && /(zip|tar|Archive)/i.test(lines.slice(Math.max(0, i - 2), i + 1).join(" ")) && !l.includes("own::check(")) problems.push(`${rel}:${i + 1}: an archive unpacked to a folder not checked on that line: ${l.trim().slice(0, 120)}`);
    // Only frds's start names a folder as its own: a claim elsewhere could name a project's.
    if (/\bown::claim\s*\(/.test(l) && rel !== "src-tauri/src/lib.rs") problems.push(`${rel}:${i + 1}: a folder claimed as frds's own outside its start (lib.rs): ${l.trim().slice(0, 120)}`);
    if (/\bCommand::new\s*\(/.test(l) && !PROGRAMS[rel]) problems.push(`${rel}:${i + 1}: a program started in a file not listed in writes-check.mjs: ${l.trim().slice(0, 120)}`);
  }
}

// The gate itself: every function that changes the disk checks its path.
const gate = readFileSync(join(root, GATE), "utf8").split(/\r?\n/);
const gateEnd = gate.findIndex((l) => /^\s*#\[cfg\(test\)\]/.test(l) && /mod tests/.test(gate[gate.indexOf(l) + 1] ?? ""));
gate.slice(0, gateEnd < 0 ? gate.length : gateEnd).forEach((l, i) => {
  if (/\bstd::fs::\w+\s*\(/.test(l) && !/check\(/.test(l)) problems.push(`${GATE}:${i + 1}: a function of the gate that does not check its path: ${l.trim()}`);
});

for (const p of problems) console.error(p);
console.log(`${checked} lines of ${sources.length} files checked, ${problems.length} problems`);
process.exit(problems.length ? 1 : 0);
