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
const NARRATIVE = new RegExp(String.raw`\b(${NAME})((?:\s+(?:and|&)\s+${NAME}|\s+et al\.?)?)\s+\((${YEAR})[a-z]?\)`, "gu");
const BRACKET = new RegExp(String.raw`\(([^()]{0,240}?\b${YEAR}[a-z]?[^()]{0,40}?)\)`, "gu");
const ONE = new RegExp(String.raw`^(?:(?:e\.g\.|see|cf\.)\s*,?\s*)?(${NAME})((?:\s+(?:and|&)\s+${NAME}|\s+et al\.?)?),?\s+(${YEAR})[a-z]?$`, "u");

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
    const parts = m[1].split(/;\s*/);
    const marked = parts.map((x) => ONE.exec(x.trim()));
    if (!marked.some(Boolean)) continue;
    const nodes: Node[] = [document.createTextNode("(")];
    parts.forEach((x, i) => {
      if (i) nodes.push(document.createTextNode("; "));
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
export function rich(text: string): Node[] {
  const out: Node[] = [];
  let at = 0;
  for (const m of text.matchAll(PIECE)) {
    const p = m[0];
    const i = m.index ?? 0;
    if (i > at) out.push(...cites(text.slice(at, i)));
    at = i + p.length;
    if (p.startsWith("$$")) out.push(math(p.slice(2, -2), true));
    else if (p.startsWith("$")) out.push(math(p.slice(1, -1), false));
    else if (p.startsWith("\\(")) out.push(math(p.slice(2, -2), false));
    else if (p.startsWith("**")) out.push(Object.assign(document.createElement("strong"), { textContent: p.slice(2, -2) }));
    else if (p.startsWith("`")) out.push(Object.assign(document.createElement("code"), { textContent: p.slice(1, -1) }));
    else out.push(Object.assign(document.createElement("em"), { textContent: p.slice(1, -1) }));
  }
  if (at < text.length) out.push(...cites(text.slice(at)));
  return out;
}

/** The maths marked in `root` typeset, with KaTeX's fonts from the plugin's own folder. */
export function typesetIn(ctx: PageContext, root: ParentNode) {
  typeset({ assetUrl: (r: string) => ctx.assetUrl(r) } as unknown as ViewerContext, root);
}
