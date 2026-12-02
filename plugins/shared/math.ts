// Maths in Markdown, typeset with KaTeX: $…$ and \(…\) inline, $$…$$ and
// \[…\] on lines of their own. Dollar signs follow pandoc's rules, so prices
// stay prices: the opening $ is not followed by a space, the closing $ is
// not preceded by one nor followed by a digit. Code is left alone.
//
// marked only marks where the maths is; it is typeset after the HTML is
// sanitised, so neither marked nor DOMPurify sees TeX.

import katex from "katex";
import katexCss from "katex/dist/katex.min.css?raw";
import type { MarkedExtension, Tokens } from "marked";
import type { ViewerContext } from "../../src/plugins/types";

const escape = (s: string) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const tag = (tex: string, display: boolean) =>
  display ? `<div class="fx-math fx-math-display" data-tex="${escape(tex)}"></div>` : `<span class="fx-math" data-tex="${escape(tex)}"></span>`;

/** Inline: $x$ (pandoc's rules) or \(x\). */
// (No lookbehind: older Safari webviews cannot parse it. The last character
// before the closing $ is matched as a non-space instead.)
const INLINE = /^(?:\$(?!\s)((?:\\.|[^\\$\n])*?(?:\\.|[^\s\\$]))\$(?!\d)|\\\(((?:\\.|[^\\])+?)\\\))/;
/** Display: $$…$$ or \[…\] starting a line, possibly over several. */
const BLOCK = /^ {0,3}(?:\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\])[ \t]*(?:\n|$)/;

export const mathExtension: MarkedExtension = {
  extensions: [
    {
      name: "mathBlock",
      level: "block",
      start: (src: string) => src.match(/^ {0,3}(?:\$\$|\\\[)/m)?.index,
      tokenizer(src: string) {
        const m = BLOCK.exec(src);
        if (m) return { type: "mathBlock", raw: m[0], text: (m[1] ?? m[2]).trim() };
      },
      renderer: (t: Tokens.Generic) => tag(t.text, true),
    },
    {
      name: "mathInline",
      level: "inline",
      start: (src: string) => src.match(/\$|\\\(/)?.index,
      tokenizer(src: string) {
        // $$…$$ inside a paragraph is display maths too.
        const d = /^\$\$((?:\\.|[^\\$])+?)\$\$/.exec(src);
        if (d) return { type: "mathInline", raw: d[0], text: d[1].trim(), display: true };
        const m = INLINE.exec(src);
        if (m) return { type: "mathInline", raw: m[0], text: m[1] ?? m[2], display: false };
      },
      renderer: (t: Tokens.Generic) => tag(t.text, !!t.display),
    },
  ],
};

/** KaTeX's stylesheet, with its fonts from the plugin's own folder. */
function addStyle(ctx: ViewerContext) {
  const fonts = ctx.assetUrl("katex-fonts/");
  // Only the woff2 fonts are shipped; every webview frds runs in reads them.
  const css = katexCss
    .replace(/,\s*url\(fonts\/[^)]+\.(?:woff|ttf)\) format\("(?:woff|truetype)"\)/g, "")
    .replace(/url\(fonts\//g, `url(${fonts}`) +
    // A formula wider than the pane scrolls on its own.
    ".fx-math-display{overflow-x:auto;overflow-y:hidden}";
  if (document.getElementById("frds-katex")) return;
  const s = document.createElement("style");
  s.id = "frds-katex";
  s.textContent = css;
  document.head.appendChild(s);
}

/** Typeset the maths marked in `root`. A formula KaTeX cannot read is shown as typed, in red. */
export function typeset(ctx: ViewerContext, root: ParentNode) {
  const found = root.querySelectorAll<HTMLElement>(".fx-math[data-tex]");
  if (!found.length) return;
  addStyle(ctx);
  found.forEach((el) => {
    const display = el.classList.contains("fx-math-display");
    katex.render(el.dataset.tex ?? "", el, { displayMode: display, throwOnError: false, output: "htmlAndMathml", trust: false, strict: "ignore" });
  });
}
