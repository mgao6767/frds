// HTML files (exported tables, reports, regression output), rendered safely:
// scripts, forms, frames and event handlers are removed, the page's styles
// stay inside it, links go nowhere and nothing is fetched from the network.

import DOMPurify from "dompurify";
import type { PluginApi } from "../../src/plugins/types";
import { codeLines, el, markWords, style } from "../shared/dom";
import { IMAGE, type Words, wordsFor } from "../shared/words";

const CSS = `
.fx-html { position:absolute; inset:0; display:flex; flex-direction:column; }
.fx-html-bar { display:flex; gap:8px; align-items:center; padding:4px 8px; border-bottom:1px solid var(--border); color:var(--muted); font-size:12px; }
.fx-html-page { flex:1; overflow:auto; background:#fff; color:#000; }
.fx-html-source { flex:1; overflow:auto; padding:8px 12px; font-family: ui-monospace, Consolas, monospace; font-size:12px; white-space:pre; user-select:text; }
.fx-html-source .fx-line { min-height: 1.4em; }
`;

const INSIDE = `
:host { all: initial; display: block; font-family: system-ui, sans-serif; font-size: 14px; color: #000; }
.fx-body { padding: 12px 16px; user-select: text; }
mark.fx-find { background: #ffe28a; color: inherit; }
img { max-width: 100%; }
`;

const WORDS: Words<{ showSource: string; showPage: string; safe: string }> = {
  en: { showSource: "Show source", showPage: "Show page", safe: "Shown without scripts, forms or anything from the internet" },
  "zh-CN": { showSource: "显示源代码", showPage: "显示页面", safe: "已去除脚本、表单和所有来自互联网的内容" },
};

function render(html: string, image: (what: string) => string): DocumentFragment {
  // The whole document, so that styles in <head> are kept with the body.
  const doc = DOMPurify.sanitize(html, {
    WHOLE_DOCUMENT: true,
    ADD_TAGS: ["style"],
    FORBID_TAGS: ["script", "iframe", "frame", "frameset", "object", "embed", "form", "input", "button", "link", "meta", "base"],
    RETURN_DOM: true,
  }) as HTMLElement;
  const clean = document.createDocumentFragment();
  clean.append(...Array.from(doc.querySelectorAll("head style")));
  const body = doc.querySelector("body");
  clean.append(...Array.from((body ?? doc).childNodes));
  // Only images embedded in the file itself are shown.
  clean.querySelectorAll("img").forEach((img) => {
    if (!/^data:image\//.test(img.getAttribute("src") ?? "")) {
      img.replaceWith(el("span", "", image(img.getAttribute("alt") || img.getAttribute("src") || "")));
    }
  });
  return clean;
}

export function activate(api: PluginApi) {
  api.registerViewer({
    id: "frds.html",
    title: "HTML",
    extensions: ["html", "htm"],
    async mount(element, _file, ctx) {
      style("frds-html", CSS);
      const source = await ctx.readText();
      const root = el("div", "fx-html");
      const bar = el("div", "fx-html-bar");
      const w = wordsFor(ctx, WORDS);
      const toggle = el("button", "", w.showSource);
      bar.append(toggle, el("span", "", w.safe));
      const page = el("div", "fx-html-page");
      const shadow = page.attachShadow({ mode: "open" });
      const body = el("div", "fx-body");
      shadow.append(el("style", "", INSIDE), body);
      body.append(render(source, wordsFor(ctx, IMAGE)));
      // Links inside the page must not navigate the app.
      shadow.addEventListener("click", (e) => {
        if ((e.target as Element | null)?.closest?.("a[href]")) e.preventDefault();
      });
      const code = el("div", "fx-html-source");
      code.append(...codeLines(ctx, source, "html"));
      code.hidden = true;
      let showingSource = false;
      toggle.onclick = () => {
        showingSource = !showingSource;
        page.hidden = showingSource;
        code.hidden = !showingSource;
        toggle.textContent = showingSource ? w.showPage : w.showSource;
      };
      root.append(bar, page, code);
      element.append(root);
      const find = (words: string[]) => {
        markWords(body, words);
        markWords(code, words);
      };
      find(ctx.find ?? []);
      return { dispose: () => root.remove(), setFind: find };
    },
  });
}
