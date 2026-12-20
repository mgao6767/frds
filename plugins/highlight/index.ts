// The syntax highlighter shipped with frds, as a plugin. The grammars are
// highlight.js's; this file only maps its scopes to the kinds of token frds
// colours, and splits the result into lines.

import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import json from "highlight.js/lib/languages/json";
import julia from "highlight.js/lib/languages/julia";
import latex from "highlight.js/lib/languages/latex";
import matlab from "highlight.js/lib/languages/matlab";
import powershell from "highlight.js/lib/languages/powershell";
import python from "highlight.js/lib/languages/python";
import r from "highlight.js/lib/languages/r";
import sas from "highlight.js/lib/languages/sas";
import sql from "highlight.js/lib/languages/sql";
import stata from "highlight.js/lib/languages/stata";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";
import type { PluginApi, Token } from "../../src/plugins/types";

/** frds's language names, as used by other plugins, and highlight.js's grammar for each. */
const GRAMMARS = {
  stata,
  sas,
  python,
  r,
  sql,
  julia,
  matlab,
  tex: latex,
  shell: bash,
  powershell,
  json,
  yaml,
  xml,
} as const;
type Lang = keyof typeof GRAMMARS;

for (const [name, grammar] of Object.entries(GRAMMARS)) hljs.registerLanguage(name, grammar);

const EXTENSIONS: Record<string, Lang> = {
  do: "stata",
  ado: "stata",
  sas: "sas",
  py: "python",
  ipynb: "python",
  r: "r",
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
  json: "json",
  geojson: "json",
  yaml: "yaml",
  yml: "yaml",
  xml: "xml",
};

/** highlight.js scopes and the kind of token frds shows them as. Scopes not
 * listed take the kind of the scope around them, or are plain. */
const KINDS: Record<string, Token["kind"]> = {
  comment: "comment",
  doctag: "comment",
  quote: "comment",
  string: "string",
  regexp: "string",
  number: "number",
  keyword: "keyword",
  built_in: "keyword",
  literal: "keyword",
  type: "keyword",
  // JSON and YAML keys, XML tags and their attributes.
  attr: "property",
  attribute: "property",
  name: "keyword",
  tag: "plain",
};

const ENTITIES: Record<string, string> = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#x27;": "'", "&#39;": "'" };
const decode = (s: string) => s.replace(/&(?:amp|lt|gt|quot|#x27|#39);/g, (e) => ENTITIES[e]);

/** Tokens for each line of `text`, from highlight.js's HTML, which holds
 * only `<span class="hljs-…">` elements and escaped text. */
function highlight(text: string, lang: Lang): Token[][] {
  const html = hljs.highlight(text, { language: lang, ignoreIllegals: true }).value;
  const lines: Token[][] = [[]];
  const stack: (Token["kind"] | null)[] = [];
  const kind = (): Token["kind"] => {
    for (let i = stack.length - 1; i >= 0; i--) if (stack[i]) return stack[i]!;
    return "plain";
  };
  const add = (piece: string, k: Token["kind"]) => {
    const line = lines[lines.length - 1];
    const last = line[line.length - 1];
    if (last && last.kind === k) last.text += piece;
    else line.push({ text: piece, kind: k });
  };
  for (const m of html.matchAll(/<span class="([^"]*)">|<\/span>|[^<]+/g)) {
    if (m[1] !== undefined) {
      // "hljs-title function_": the first word names the scope.
      const scope = m[1].split(" ")[0].replace(/^hljs-/, "");
      stack.push(KINDS[scope] ?? null);
    } else if (m[0] === "</span>") {
      stack.pop();
    } else {
      const k = kind();
      decode(m[0])
        .split("\n")
        .forEach((piece, i) => {
          if (i > 0) lines.push([]);
          if (piece) add(piece, k);
        });
    }
  }
  return lines;
}

export function activate(api: PluginApi) {
  api.registerHighlighter({
    id: "frds.highlight",
    languages: Object.keys(GRAMMARS),
    extensions: EXTENSIONS,
    highlight: (text, language) =>
      language in GRAMMARS ? highlight(text, language as Lang) : text.split("\n").map((l) => [{ text: l, kind: "plain" as const }]),
  });
}
