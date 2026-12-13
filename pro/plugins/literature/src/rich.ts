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

/** `text` as nodes: its maths, bold, italic and code marked; the rest as it is. */
export function rich(text: string): Node[] {
  const out: Node[] = [];
  let at = 0;
  for (const m of text.matchAll(PIECE)) {
    const p = m[0];
    const i = m.index ?? 0;
    if (i > at) out.push(document.createTextNode(text.slice(at, i)));
    at = i + p.length;
    if (p.startsWith("$$")) out.push(math(p.slice(2, -2), true));
    else if (p.startsWith("$")) out.push(math(p.slice(1, -1), false));
    else if (p.startsWith("\\(")) out.push(math(p.slice(2, -2), false));
    else if (p.startsWith("**")) out.push(Object.assign(document.createElement("strong"), { textContent: p.slice(2, -2) }));
    else if (p.startsWith("`")) out.push(Object.assign(document.createElement("code"), { textContent: p.slice(1, -1) }));
    else out.push(Object.assign(document.createElement("em"), { textContent: p.slice(1, -1) }));
  }
  if (at < text.length) out.push(document.createTextNode(text.slice(at)));
  return out;
}

/** The maths marked in `root` typeset, with KaTeX's fonts from the plugin's own folder. */
export function typesetIn(ctx: PageContext, root: ParentNode) {
  typeset({ assetUrl: (r: string) => ctx.assetUrl(r) } as unknown as ViewerContext, root);
}
