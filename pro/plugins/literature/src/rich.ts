// A brief's text as a note shows it: maths in LaTeX typeset with KaTeX ($…$ and \(…\) inline,
// $$…$$ displayed), **bold**, *italic* and `code`. Nothing else is read as markup, and the text
// is never parsed as HTML: each piece becomes a text node or an element made here.

import type { PageContext, ViewerContext } from "../../../../src/plugins/types.ts";
import { typeset } from "../../../../plugins/shared/math.ts";

// Dollar signs follow pandoc's rules, so prices stay prices: the opening $ is not followed by a
// space, the closing $ is not preceded by one nor followed by a digit.
const PIECE = /(\$\$(?:\\.|[^\\$])+?\$\$|\$(?!\s)(?:\\.|[^\\$\n])*?(?:\\.|[^\s\\$])\$(?!\d)|\\\((?:\\.|[^\\])+?\\\)|\*\*[^*\n]+?\*\*|\*(?!\s)[^*\n]+?\*|`[^`\n]+`)/g;

const math = (tex: string, display: boolean) => {
  const el = document.createElement(display ? "div" : "span");
  el.className = display ? "fx-math fx-math-display" : "fx-math";
  el.dataset.tex = tex.trim();
  return el;
};

// A paper cited by its authors and year: "Smith (2019)", "Smith and Lee (2019)", "Smith et al.
// (2019)", and inside brackets "(Smith 2019; Lee, 2020a)". Each is marked to be linked to the
// paper in the library, if it is there (the library's own doing: `data-author`, `data-year`).
const NAME = String.raw`[A-Z][\p{L}'’\-]+`;
const YEAR = String.raw`(?:1[6-9]|20)\d{2}`;
// The others after the first author: "and Lee", "Lee, and Park", "et al."
const MORE = String.raw`(?:(?:,\s+${NAME})*,?\s+(?:and|&)\s+${NAME}|\s+et al\.?)?`;
const NARRATIVE = new RegExp(String.raw`\b(${NAME})(${MORE})\s+\((${YEAR})[a-z]?\)`, "gu");
const BRACKET = new RegExp(String.raw`\(([^()]{0,240}?\b${YEAR}[a-z]?[^()]{0,40}?)\)`, "gu");
const ONE = new RegExp(String.raw`^(?:(?:e\.g\.|see|cf\.)\s*,?\s*)?(${NAME})(${MORE}),?\s+(${YEAR})[a-z]?$`, "u");
// Papers in brackets apart: by semicolons, or by commas before the next author and year.
const APART = new RegExp(String.raw`;\s*|,\s*(?=${NAME}(?:\s+(?:and|&)\s+${NAME}|\s+et al\.?)?,?\s+${YEAR})`, "u");

// Maths a model wrote without its dollar signs: a letter, a few letters or a Greek letter (by its
// name, or as it is) with a subscript or superscript, and what it is of: z_s, D_s^s(x),
// theta_{t,n}, α_i, λ_1J.
const GREEK = "varepsilon|varphi|alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Sigma|Phi|Psi|Omega";
const SCRIPT = String.raw`[_^](?:\{[^{}\s]{1,20}\}|[+\-]?[A-Za-z0-9\u0391-\u03C9]{1,4})`;
const BARE = new RegExp(String.raw`(?<![\p{L}\p{N}\\_^$])(?:${GREEK}|[A-Za-z]{1,3}|[\u0391-\u03A9\u03B1-\u03C9])(?:${SCRIPT})+(?:\([^()\s]{1,30}\))?(?![\p{L}\p{N}])`, "gu");
const bareTex = (t: string) =>
  t.replace(new RegExp(String.raw`(?<![\\A-Za-z])(${GREEK})(?![A-Za-z])`, "g"), "\\$1").replace(/([_^])([+-]?[A-Za-z0-9\u0391-\u03C9]{2,4})/g, "$1{$2}");

/** Plain text: the maths written without dollar signs typeset, the papers it cites marked. */
function plain(text: string): Node[] {
  const out: Node[] = [];
  let at = 0;
  for (const m of text.matchAll(BARE)) {
    const i = m.index ?? 0;
    if (i > at) out.push(...cites(text.slice(at, i)));
    out.push(math(bareTex(m[0]), false));
    at = i + m[0].length;
  }
  if (at < text.length) out.push(...cites(text.slice(at)));
  return out;
}

/** A backslash the model did not double in its JSON, read as a control character: "\beta" read
 * as a backspace and "eta", "\frac" as a form feed, "\theta" as a tab; put back. */
const mended = (text: string) =>
  text
    .replace(/\x08/g, "\\b")
    .replace(/\x0c/g, "\\f")
    .replace(/\t(?=[a-z])/g, "\\t")
    .replace(/\r(?=[a-z])/g, "\\r")
    .replace(/\$[^$]*\$/g, (m) => m.replace(/\n(?=[a-z])/g, "\\n"));

const ref = (shown: string, author: string, year: string) => {
  const a = document.createElement("a");
  a.className = "lib-ref";
  a.href = "#";
  a.dataset.author = author;
  a.dataset.year = year;
  a.textContent = shown;
  return a;
};

/** Plain text with the papers it cites marked. */
function cites(text: string): Node[] {
  const found: { at: number; end: number; nodes: Node[] }[] = [];
  for (const m of text.matchAll(NARRATIVE)) {
    const at = m.index ?? 0;
    found.push({ at, end: at + m[0].length, nodes: [ref(m[0], m[1], m[3])] });
  }
  for (const m of text.matchAll(BRACKET)) {
    const at = m.index ?? 0;
    if (found.some((f) => at < f.end && f.at < at + m[0].length)) continue;
    const parts = m[1].split(APART);
    const marked = parts.map((x) => ONE.exec(x.trim()));
    if (!marked.some(Boolean)) continue;
    const nodes: Node[] = [document.createTextNode("(")];
    parts.forEach((x, i) => {
      if (i) nodes.push(document.createTextNode(m[1].includes(";") ? "; " : ", "));
      const c = marked[i];
      nodes.push(c ? ref(x.trim(), c[1], c[3]) : document.createTextNode(x.trim()));
    });
    nodes.push(document.createTextNode(")"));
    found.push({ at, end: at + m[0].length, nodes });
  }
  found.sort((a, b) => a.at - b.at);
  const out: Node[] = [];
  let at = 0;
  for (const f of found) {
    if (f.at < at) continue;
    if (f.at > at) out.push(document.createTextNode(text.slice(at, f.at)));
    out.push(...f.nodes);
    at = f.end;
  }
  if (at < text.length) out.push(document.createTextNode(text.slice(at)));
  return out;
}

/** `text` as nodes: its maths, bold, italic and code marked, and the papers it cites; the rest
 * as it is. */
export function rich(raw: string): Node[] {
  const text = mended(raw);
  const out: Node[] = [];
  let at = 0;
  for (const m of text.matchAll(PIECE)) {
    const p = m[0];
    const i = m.index ?? 0;
    if (i > at) out.push(...plain(text.slice(at, i)));
    at = i + p.length;
    if (p.startsWith("$$")) out.push(math(p.slice(2, -2), true));
    else if (p.startsWith("$")) out.push(math(p.slice(1, -1), false));
    else if (p.startsWith("\\(")) out.push(math(p.slice(2, -2), false));
    else if (p.startsWith("**")) out.push(Object.assign(document.createElement("strong"), { textContent: p.slice(2, -2) }));
    else if (p.startsWith("`")) out.push(Object.assign(document.createElement("code"), { textContent: p.slice(1, -1) }));
    else out.push(Object.assign(document.createElement("em"), { textContent: p.slice(1, -1) }));
  }
  if (at < text.length) out.push(...plain(text.slice(at)));
  return out;
}

/** The maths marked in `root` typeset, with KaTeX's fonts from the plugin's own folder. */
export function typesetIn(ctx: PageContext, root: ParentNode) {
  typeset({ assetUrl: (r: string) => ctx.assetUrl(r) } as unknown as ViewerContext, root);
}
