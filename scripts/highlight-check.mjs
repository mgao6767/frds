// Check the shipped syntax highlighter (highlight.js, through the plugin)
// on a sample of each language.
//
//   npm run build:plugins && node scripts/highlight-check.mjs
//
// Each case names text that must come out as a comment, string or keyword,
// and text that must not be a comment.

import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const built = resolve(import.meta.dirname, "..", "src-tauri", "plugins", "frds.highlight", "index.js");
const plugin = await import(pathToFileURL(built).href);
let h;
plugin.activate({ registerHighlighter: (x) => (h = x) });

const CASES = [
  ["do", "* note\ngen x = a * b // why\nuse \"a//b.dta\"\nlocal q = 1/*c*/+2", { comment: ["* note", "// why", "/*c*/"], keyword: ["gen", "use", "local"], string: ['"a//b.dta"'], plain: ["* b"] }],
  [
    "sas",
    "* first comment;\ndata out; set in;\n  x = a * b; /* block */\nrun;\nproc sql;\n  select *\n  from t;\nquit;\n%let y = &x.;\nlabel n = 'it''s';",
    { comment: ["* first comment;", "/* block */"], keyword: ["data", "proc", "select", "%let", "run"], string: ["'it''s'"], plain: ["a * b"] },
  ],
  ["py", "'''doc'''\nx = 'it\\'s'  # c\ns = \"#no\"", { string: ["'''doc'''", "'it\\'s'", '"#no"'], comment: ["# c"], keyword: [] }],
  ["r", "# c\nx <- \"a#b\" # d\nf <- function(x) TRUE", { comment: ["# c", "# d"], string: ['"a#b"'], keyword: ["function", "TRUE"] }],
  ["sql", "-- c\nSELECT 'a--b' AS x /* d */ FROM t", { comment: ["-- c", "/* d */"], string: ["'a--b'"], keyword: ["SELECT", "AS", "FROM"] }],
  ["jl", "#= a =#\nx = \"#no\" # c\nfunction f() end", { comment: ["#= a =#", "# c"], string: ['"#no"'], keyword: ["function", "end"] }],
  ["m", "% c\nx = a' * b'; s = 'it''s';\n%{\nblock\n%}\nfunction y = f(x)", { comment: ["% c", "%{", "block", "%}"], string: ["'it''s'"], keyword: ["function"], plain: ["a'"] }],
  ["tex", "50\\% of firms % why\n\\section{A}", { comment: ["% why"], keyword: ["\\section", "\\%"] }],
  ["sh", "# c\nn=$# m=${#x} s='# no' # yes\nfor f in *.csv; do echo $f; done", { comment: ["# c", "# yes"], string: ["'# no'"], keyword: ["for", "do", "done"], plain: ["$#"] }],
  ["ps1", "<# block #>\n$x = 'a#b' # c\nforeach ($f in $files) { }", { comment: ["<# block #>", "# c"], string: ["'a#b'"], keyword: ["foreach"] }],
];

let failures = 0;
for (const [ext, text, want] of CASES) {
  const lang = h.extensions[ext];
  if (!lang || !h.languages.includes(lang)) {
    console.log(`FAIL .${ext}: no highlighter`);
    failures++;
    continue;
  }
  const tokens = h.highlight(text, lang).flat();
  const of = (kind) => tokens.filter((t) => t.kind === kind).map((t) => t.text);
  // Pieces of one comment (its opening, a line of it) come as separate tokens.
  const joined = (kind) => of(kind).join("");
  for (const kind of ["comment", "string", "keyword"]) {
    for (const piece of want[kind] ?? []) {
      // A block comment over several lines comes out a line at a time.
      // highlight.js may take a keyword with what follows ("proc sql;").
      const ok = kind === "keyword" ? of(kind).some((k) => k === piece || k.startsWith(`${piece} `) || k.startsWith(`${piece};`)) : joined(kind).includes(piece);
      if (!ok) {
        console.log(`FAIL .${ext}: ${JSON.stringify(piece)} is not a ${kind}; ${kind}s: ${JSON.stringify(of(kind))}`);
        failures++;
      }
    }
  }
  for (const piece of want.plain ?? []) {
    if (joined("comment").includes(piece) || joined("string").includes(piece)) {
      console.log(`FAIL .${ext}: ${JSON.stringify(piece)} should be code`);
      failures++;
    }
  }
}
console.log(failures ? `${failures} failed` : `${CASES.length} languages highlighted`);
process.exit(failures ? 1 : 0);
