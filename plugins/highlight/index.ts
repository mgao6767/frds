// The syntax highlighter shipped with frds, as a plugin.
// It colours comments, strings, numbers and keywords line by line, carrying
// block comments and multi-line strings from one line to the next.

import type { PluginApi, Token } from "../../src/plugins/types";

const LANGS = ["stata", "sas", "python", "r", "sql", "julia", "matlab", "tex", "shell", "powershell"] as const;
type Lang = (typeof LANGS)[number] | "plain";

const EXTENSIONS: Record<string, Lang> = {
  do: "stata",
  ado: "stata",
  sas: "sas",
  py: "python",
  ipynb: "python",
  r: "r",
  rmd: "r",
  sql: "sql",
  jl: "julia",
  m: "matlab",
  tex: "tex",
  sty: "tex",
  cls: "tex",
  bib: "tex",
  sh: "shell",
  bash: "shell",
  zsh: "shell",
  ps1: "powershell",
  psm1: "powershell",
};

const words = (s: string) => new Set(s.split(/\s+/).filter(Boolean));

const KEYWORDS: Record<Exclude<Lang, "plain">, Set<string>> = {
  stata: words(
    "use save merge append joinby cross import export insheet outsheet gen generate replace egen drop keep if in by bysort bys sort gsort collapse reshape rename label foreach forvalues while local global capture quietly noisily preserve restore tempfile tempvar tempname program end return clear using do run reg regress xtreg areg reghdfe logit probit summarize sum tabulate tab count display di estimates esttab eststo outreg2 graph twoway set cd log assert merge destring tostring format",
  ),
  sas: words(
    "data set merge update by if then else do end to while until run quit proc libname filename input infile output put file keep drop rename retain length format informat label where class var model tables table means freq sort print contents datasets transpose import export sql select from create view as on left right inner join group order having into distinct and or not in is null array call symput symget options title footnote ods",
  ),
  python: words(
    "def class return if elif else for while in not and or is import from as with try except finally raise pass break continue lambda yield None True False global nonlocal async await del assert",
  ),
  r: words("function if else for while repeat in next break return TRUE FALSE NULL NA NaN Inf library require"),
  sql: words(
    "select from where group by order having limit offset join left right inner outer full on as and or not in is null create table view insert into values update set delete with union all distinct case when then else end copy to format header like between exists cast replace temp temporary",
  ),
  julia: words(
    "function end if elseif else for while in return using import module struct mutable begin let do try catch finally true false nothing const global local break continue",
  ),
  matlab: words(
    "function end if elseif else for parfor while switch case otherwise try catch return break continue global persistent classdef properties methods events true false",
  ),
  tex: words(""),
  shell: words(
    "if then else elif fi for while until do done case esac in function return export local readonly set unset source echo exit cd shift",
  ),
  powershell: words(
    "function param if elseif else foreach for while do until switch return break continue try catch finally throw begin process end in filter exit",
  ),
};

/** Where a comment marker counts: anywhere outside a string; at the start
 * of a line (Stata `*`); where a statement starts, after the `;` ending the
 * last one (SAS `*`); or after a space (`#` in shell, `//` in Stata). */
type Where = "anywhere" | "start" | "statement" | "space";

interface Mark {
  open: string;
  where?: Where;
}

interface Block extends Mark {
  close: string;
  kind: "comment" | "string";
}

interface Rules {
  line: Mark[];
  blocks?: Block[];
  quotes: string[];
  caseInsensitive?: boolean;
  /** `'` after a name or a bracket is a transpose, not a quote (MATLAB). */
  transpose?: boolean;
  /** Words starting with these are macro names (`%let`, `&var`, `$x`). */
  sigils?: string[];
  /** Quotes are escaped by doubling them, not with a backslash. */
  doubled?: boolean;
}

const comment = (open: string, close: string, where: Where = "anywhere"): Block => ({ open, close, kind: "comment", where });
const string = (open: string): Block => ({ open, close: open, kind: "string" });

const RULES: Record<Exclude<Lang, "plain">, Rules> = {
  stata: { line: [{ open: "//", where: "space" }, { open: "*", where: "start" }], blocks: [comment("/*", "*/")], quotes: ['"'] },
  // `* text;` is a comment statement and may run over several lines.
  sas: {
    line: [],
    blocks: [comment("/*", "*/"), comment("*", ";", "statement")],
    quotes: ['"', "'"],
    caseInsensitive: true,
    sigils: ["%", "&"],
    doubled: true,
  },
  python: { line: [{ open: "#" }], blocks: [string('"""'), string("'''")], quotes: ['"', "'"] },
  r: { line: [{ open: "#" }], quotes: ['"', "'", "`"] },
  sql: { line: [{ open: "--" }], blocks: [comment("/*", "*/")], quotes: ["'", '"'], caseInsensitive: true, doubled: true },
  julia: { line: [{ open: "#" }], blocks: [comment("#=", "=#"), string('"""')], quotes: ['"'] },
  matlab: { line: [{ open: "%" }], blocks: [comment("%{", "%}", "start")], quotes: ['"', "'"], transpose: true, doubled: true },
  tex: { line: [{ open: "%" }], quotes: [] },
  shell: { line: [{ open: "#", where: "space" }], quotes: ['"', "'"], sigils: ["$"] },
  powershell: {
    line: [{ open: "#", where: "space" }],
    blocks: [comment("<#", "#>")],
    quotes: ['"', "'"],
    caseInsensitive: true,
    sigils: ["$"],
    doubled: true,
  },
};

/** Whether a marker at `i` in `line` may start a comment; `last` is the
 * last character of code before it, in this line or an earlier one. */
function placed(line: string, i: number, last: string, where: Where = "anywhere"): boolean {
  if (where === "anywhere") return true;
  if (where === "start") return line.slice(0, i).trim() === "";
  if (where === "statement") return last === ";";
  return i === 0 || /[\s;]/.test(line[i - 1]);
}

/** Tokens for each line of `text`. */
function highlight(text: string, lang: Lang): Token[][] {
  const lines = text.split("\n");
  if (lang === "plain") return lines.map((l) => [{ text: l, kind: "plain" }]);
  const rules = RULES[lang];
  const keywords = KEYWORDS[lang];
  let open: Block | null = null;
  // The last character of code seen, for where a statement starts.
  let last = ";";
  return lines.map((line) => {
    const out: Token[] = [];
    let i = 0;
    let plain = "";
    const push = (t: string, kind: Token["kind"]) => {
      if (plain) out.push({ text: plain, kind: "plain" }), (plain = "");
      if (t) out.push({ text: t, kind });
      if (kind !== "comment" && t.trim()) last = t.trim().slice(-1);
    };
    const addPlain = (t: string) => {
      plain += t;
      if (t.trim()) last = t.trim().slice(-1);
    };
    while (i < line.length) {
      if (open) {
        const end = line.indexOf(open.close, i);
        const stop = end < 0 ? line.length : end + open.close.length;
        push(line.slice(i, stop), open.kind);
        i = stop;
        if (end >= 0) open = null;
        continue;
      }
      const rest = line.slice(i);
      const block = rules.blocks?.find((b) => rest.startsWith(b.open) && placed(line, i, last, b.where));
      if (block) {
        open = block;
        push(block.open, block.kind);
        i += block.open.length;
        continue;
      }
      if (rules.line.some((m) => rest.startsWith(m.open) && placed(line, i, last, m.where))) {
        push(rest, "comment");
        break;
      }
      const c = line[i];
      // LaTeX commands such as \section or \cite.
      if (lang === "tex" && c === "\\") {
        const m = /^\\([A-Za-z@]+\*?|.)?/.exec(rest)!;
        push(m[0], "keyword");
        i += m[0].length;
        continue;
      }
      const transposed = rules.transpose && c === "'" && /[\w)\]}.']/.test(line[i - 1] ?? " ");
      if (rules.quotes.includes(c) && !transposed) {
        let j = i + 1;
        for (; j < line.length; j++) {
          if (line[j] === "\\" && !rules.doubled) j++;
          else if (line[j] === c && rules.doubled && line[j + 1] === c) j++;
          else if (line[j] === c) break;
        }
        push(line.slice(i, j + 1), "string");
        i = j + 1;
        continue;
      }
      if (/[0-9]/.test(c) && !/[A-Za-z_]/.test(line[i - 1] ?? "")) {
        const m = /^[0-9][0-9_.eE]*/.exec(rest)!;
        push(m[0], "number");
        i += m[0].length;
        continue;
      }
      const macro = rules.sigils?.includes(c) ? /^.\{?[A-Za-z_][A-Za-z0-9_]*\}?\.?/.exec(rest) : null;
      if (macro) {
        push(macro[0], "keyword");
        i += macro[0].length;
        continue;
      }
      if (/[A-Za-z_]/.test(c)) {
        const m = /^[A-Za-z_][A-Za-z0-9_.]*/.exec(rest)!;
        const w = m[0];
        const key = rules.caseInsensitive ? w.toLowerCase() : w;
        if (keywords.has(key)) push(w, "keyword");
        else addPlain(w);
        i += w.length;
        continue;
      }
      addPlain(c);
      i++;
    }
    push("", "plain");
    return out;
  });
}

export function activate(api: PluginApi) {
  api.registerHighlighter({
    id: "frds.highlight",
    languages: [...LANGS],
    extensions: EXTENSIONS,
    highlight: (text, language) => highlight(text, (language in RULES ? language : "plain") as Lang),
  });
}
