// The syntax highlighter shipped with frds, as a plugin.
// It colours comments, strings, numbers and keywords line by line, carrying
// block comments and multi-line strings from one line to the next.

import type { PluginApi, Token } from "../../src/plugins/types";

type Lang = "stata" | "python" | "r" | "sql" | "julia" | "tex" | "shell" | "plain";

const EXTENSIONS: Record<string, Lang> = {
  do: "stata",
  ado: "stata",
  py: "python",
  ipynb: "python",
  r: "r",
  rmd: "r",
  sql: "sql",
  jl: "julia",
  tex: "tex",
  sty: "tex",
  cls: "tex",
  bib: "tex",
  sh: "shell",
  bash: "shell",
  zsh: "shell",
};

const words = (s: string) => new Set(s.split(/\s+/));

const KEYWORDS: Record<Exclude<Lang, "plain">, Set<string>> = {
  stata: words(
    "use save merge append joinby cross import export insheet outsheet gen generate replace egen drop keep if in by bysort bys sort gsort collapse reshape rename label foreach forvalues while local global capture quietly noisily preserve restore tempfile tempvar tempname program end return clear using do run reg regress xtreg areg reghdfe logit probit summarize sum tabulate tab count display di estimates esttab eststo outreg2 graph twoway set cd log assert merge destring tostring format",
  ),
  python: words(
    "def class return if elif else for while in not and or is import from as with try except finally raise pass break continue lambda yield None True False global nonlocal async await del assert",
  ),
  r: words("function if else for while repeat in next break return TRUE FALSE NULL NA NaN Inf library require"),
  sql: words(
    "select from where group by order having limit offset join left right inner outer full on as and or not in is null create table view insert into values update set delete with union all distinct case when then else end copy to format header like between exists cast",
  ),
  julia: words(
    "function end if elseif else for while in return using import module struct mutable begin let do try catch finally true false nothing const global local break continue",
  ),
  tex: words(""),
  shell: words(
    "if then else elif fi for while until do done case esac in function return export local readonly set unset source echo exit cd shift",
  ),
};

interface Rules {
  line: string[];
  block?: [string, string];
  quotes: string[];
  caseInsensitive?: boolean;
}

const RULES: Record<Exclude<Lang, "plain">, Rules> = {
  stata: { line: ["//", "*"], block: ["/*", "*/"], quotes: ['"'] },
  python: { line: ["#"], block: ['"""', '"""'], quotes: ['"', "'"] },
  r: { line: ["#"], quotes: ['"', "'"] },
  sql: { line: ["--"], block: ["/*", "*/"], quotes: ["'", '"'], caseInsensitive: true },
  julia: { line: ["#"], block: ["#=", "=#"], quotes: ['"'] },
  tex: { line: ["%"], quotes: [] },
  shell: { line: ["#"], quotes: ['"', "'"] },
};

/** Tokens for each line of `text`. */
function highlight(text: string, lang: Lang): Token[][] {
  const lines = text.split("\n");
  if (lang === "plain") return lines.map((l) => [{ text: l, kind: "plain" }]);
  const rules = RULES[lang];
  const keywords = KEYWORDS[lang];
  let inBlock = false;
  return lines.map((line) => {
    const out: Token[] = [];
    let i = 0;
    let plain = "";
    const push = (t: string, kind: Token["kind"]) => {
      if (plain) out.push({ text: plain, kind: "plain" }), (plain = "");
      if (t) out.push({ text: t, kind });
    };
    while (i < line.length) {
      if (inBlock && rules.block) {
        const end = line.indexOf(rules.block[1], i);
        const stop = end < 0 ? line.length : end + rules.block[1].length;
        push(line.slice(i, stop), rules.block[0] === '"""' ? "string" : "comment");
        i = stop;
        if (end >= 0) inBlock = false;
        continue;
      }
      const rest = line.slice(i);
      if (rules.block && rest.startsWith(rules.block[0])) {
        inBlock = true;
        push(rules.block[0], rules.block[0] === '"""' ? "string" : "comment");
        i += rules.block[0].length;
        continue;
      }
      // Stata's * comments only count at the start of a line.
      const lineComment = rules.line.find((m) =>
        m === "*" ? line.slice(0, i).trim() === "" && rest.startsWith("*") : rest.startsWith(m),
      );
      if (lineComment) {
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
      if (rules.quotes.includes(c)) {
        let j = i + 1;
        while (j < line.length && line[j] !== c) j += line[j] === "\\" ? 2 : 1;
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
      if (/[A-Za-z_]/.test(c)) {
        const m = /^[A-Za-z_][A-Za-z0-9_.]*/.exec(rest)!;
        const w = m[0];
        const key = rules.caseInsensitive ? w.toLowerCase() : w;
        if (keywords.has(key)) push(w, "keyword");
        else plain += w;
        i += w.length;
        continue;
      }
      plain += c;
      i++;
    }
    push("", "plain");
    return out;
  });
}

export function activate(api: PluginApi) {
  api.registerHighlighter({
    id: "frds.highlight",
    languages: ["stata", "python", "r", "sql", "julia", "tex", "shell"],
    extensions: EXTENSIONS,
    highlight: (text, language) => highlight(text, (language in RULES ? language : "plain") as Lang),
  });
}
