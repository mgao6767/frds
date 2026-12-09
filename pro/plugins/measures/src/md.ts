// An entry's Markdown, set: the text by marked, the maths ($…$ and $$…$$) by
// KaTeX. The maths is taken out before marked reads the text, so that its
// underscores and backslashes are not read as Markdown; code is left alone,
// so a dollar sign in Stata or R is not taken for maths.

import katex from "katex";
import katexCss from "katex/dist/katex.min.css?raw";
import { marked } from "marked";

/** KaTeX's stylesheet, once, with its fonts from the plugin's own folder. */
function addStyle(assetUrl: (relative: string) => string) {
  if (document.getElementById("frds-measures-katex")) return;
  const fonts = assetUrl("katex-fonts/");
  // Only the woff2 fonts are shipped; every webview frds runs in reads them.
  const css = katexCss.replace(/,\s*url\(fonts\/[^)]+\.(?:woff|ttf)\) format\("(?:woff|truetype)"\)/g, "").replace(/url\(fonts\//g, `url(${fonts}`);
  const s = document.createElement("style");
  s.id = "frds-measures-katex";
  s.textContent = css;
  document.head.appendChild(s);
}

const set = (tex: string, display: boolean) => katex.renderToString(tex, { displayMode: display, throwOnError: false, output: "html", strict: false });

/** Markdown with maths, as HTML. `inline`: a table cell's text, with no paragraph around it. */
export function mdHtml(md: string, inline = false): string {
  const maths: { tex: string; display: boolean }[] = [];
  const hold = (tex: string, display: boolean) => `MATH${maths.push({ tex, display }) - 1}HTAM`;
  // Code is kept whole: a fenced block, or a span in backticks.
  const parts = md.split(/(```[\s\S]*?```|`[^`\n]*`)/);
  const text = parts
    .map((p, i) =>
      i % 2
        ? p
        : p
            .replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => hold(t.trim(), true))
            .replace(/\\\$/g, "&#36;")
            .replace(/\$([^$\n]+?)\$/g, (_, t) => hold(t, false)),
    )
    .join("");
  const html = (inline ? marked.parseInline(text, { async: false }) : marked.parse(text, { async: false })) as string;
  return html.replace(/MATH(\d+)HTAM/g, (_, n) => {
    const m = maths[Number(n)];
    return m.display ? `<span class="ms-display">${set(m.tex, true)}</span>` : set(m.tex, false);
  });
}

/** Markdown with maths, set in an element of its own. */
export function md(text: string, assetUrl: (relative: string) => string, inline = false): HTMLElement {
  addStyle(assetUrl);
  const el = document.createElement(inline ? "span" : "div");
  el.className = inline ? "ms-md-inline" : "ms-md";
  // The book's own pages, shipped inside the plugin: not a page from elsewhere.
  el.innerHTML = mdHtml(text, inline);
  return el;
}
