// Helpers shared by the plugins shipped with frds. Each plugin bundles its
// own copy, so plugins stay independent of each other.

import DOMPurify from "dompurify";
import { marked } from "marked";
import type { Token, ViewerContext } from "../../src/plugins/types";
import { IMAGE, wordsFor } from "./words";

export function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Add a stylesheet once per document. */
export function style(id: string, css: string) {
  if (document.getElementById(id)) return;
  const s = el("style");
  s.id = id;
  s.textContent = css;
  document.head.appendChild(s);
}

/** Lines of code coloured with the app's highlighter, as DOM nodes. */
export function codeLines(ctx: ViewerContext, text: string, language: string): HTMLElement[] {
  const tokens: Token[][] =
    ctx.highlight(text, language) ?? text.split("\n").map((l) => [{ text: l, kind: "plain" as const }]);
  return tokens.map((line) => {
    const div = el("div", "fx-line");
    for (const t of line) {
      if (t.kind === "plain") div.append(t.text);
      else div.append(el("span", `tok-${t.kind}`, t.text));
    }
    if (!line.length || line.every((t) => !t.text)) div.append("​");
    return div;
  });
}

const LANGS: Record<string, string> = { py: "python", python: "python", r: "r", stata: "stata", sql: "sql", julia: "julia", jl: "julia", tex: "tex", latex: "tex", sh: "shell", bash: "shell", shell: "shell" };

/**
 * Markdown as safe HTML: scripts, event handlers and remote images are
 * removed, links open nothing inside the app, and code blocks are coloured.
 */
export function markdown(ctx: ViewerContext, source: string): DocumentFragment {
  const html = marked.parse(source, { async: false, gfm: true }) as string;
  const clean = DOMPurify.sanitize(html, { FORBID_TAGS: ["style", "form", "input", "iframe"], FORBID_ATTR: ["style"] });
  const tpl = el("template");
  tpl.innerHTML = clean;
  const frag = tpl.content;
  frag.querySelectorAll("pre > code").forEach((code) => {
    const m = /language-(\S+)/.exec(code.className);
    const lang = m ? (LANGS[m[1].toLowerCase()] ?? m[1].toLowerCase()) : "plain";
    const pre = code.parentElement!;
    const block = el("div", "fx-code");
    block.append(...codeLines(ctx, (code.textContent ?? "").replace(/\n$/, ""), lang));
    pre.replaceWith(block);
  });
  // Nothing is fetched from the network, and links do not navigate the app.
  frag.querySelectorAll("img").forEach((img) => {
    if (!/^data:image\//.test(img.getAttribute("src") ?? "")) {
      img.replaceWith(el("span", "fx-muted", wordsFor(ctx, IMAGE)(img.getAttribute("alt") || img.getAttribute("src") || "")));
    }
  });
  frag.querySelectorAll("a").forEach((a) => {
    a.setAttribute("title", a.getAttribute("href") ?? "");
    a.addEventListener("click", (e) => e.preventDefault());
  });
  return frag;
}

/**
 * Wrap each occurrence of the words in `<mark>` and scroll to the first.
 * Earlier marks are removed first, so this can run again with new words.
 */
export function markWords(root: HTMLElement, words: string[]): number {
  root.querySelectorAll("mark.fx-find").forEach((m) => m.replaceWith(...Array.from(m.childNodes)));
  root.normalize();
  const ws = words.map((w) => w.toLowerCase()).filter((w) => w.length > 1);
  if (!ws.length) return 0;
  const re = new RegExp(ws.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gi");
  const texts: Text[] = [];
  const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  for (let n = walk.nextNode(); n; n = walk.nextNode()) texts.push(n as Text);
  let count = 0;
  for (const t of texts) {
    const s = t.data;
    re.lastIndex = 0;
    if (!re.test(s)) continue;
    re.lastIndex = 0;
    const frag = document.createDocumentFragment();
    let last = 0;
    for (let m = re.exec(s); m; m = re.exec(s)) {
      frag.append(s.slice(last, m.index));
      const mark = el("mark", "fx-find", m[0]);
      frag.append(mark);
      last = m.index + m[0].length;
      count++;
    }
    frag.append(s.slice(last));
    t.replaceWith(frag);
  }
  root.querySelector("mark.fx-find")?.scrollIntoView({ block: "center" });
  return count;
}

export const PROSE_CSS = `
mark.fx-find { background: color-mix(in srgb, var(--accent) 35%, transparent); color: inherit; border-radius: 2px; }
.fx-prose { padding: 16px 24px 40px; max-width: 860px; line-height: 1.55; color: var(--fg); user-select: text; }
.fx-prose h1, .fx-prose h2 { border-bottom: 1px solid var(--border); padding-bottom: 4px; }
.fx-prose code { font-family: ui-monospace, Consolas, monospace; font-size: 0.92em; background: var(--bg-alt); padding: 1px 4px; border-radius: 4px; }
.fx-prose table { border-collapse: collapse; }
.fx-prose th, .fx-prose td { border: 1px solid var(--border); padding: 3px 8px; }
.fx-prose blockquote { margin: 0; padding-left: 12px; border-left: 3px solid var(--border); color: var(--muted); }
.fx-prose a { color: var(--accent); cursor: default; }
.fx-code { font-family: ui-monospace, Consolas, monospace; font-size: 12px; background: var(--bg-alt); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; overflow-x: auto; white-space: pre; margin: 8px 0; user-select: text; }
.fx-line { min-height: 1.4em; line-height: 1.4em; }
.fx-muted { color: var(--muted); }
`;
