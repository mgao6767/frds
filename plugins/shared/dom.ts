// Helpers shared by the plugins shipped with frds. Each plugin bundles its
// own copy, so plugins stay independent of each other.

import DOMPurify from "dompurify";
import { Marked } from "marked";
import type { Token, ViewerContext } from "../../src/plugins/types";
import { mathExtension, typeset } from "./math";
import { el, markWords, style } from "./find";
import { CALLOUT, IMAGE, WEB_IMAGE, wordsFor } from "./words";

export { el, markWords, style };

const marked = new Marked({ async: false, gfm: true }, mathExtension);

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

const LANGS: Record<string, string> = {
  py: "python",
  python: "python",
  r: "r",
  stata: "stata",
  sas: "sas",
  sql: "sql",
  julia: "julia",
  jl: "julia",
  matlab: "matlab",
  tex: "tex",
  latex: "tex",
  sh: "shell",
  bash: "shell",
  shell: "shell",
  powershell: "powershell",
  ps1: "powershell",
};

/**
 * Markdown as safe HTML: scripts, event handlers and remote images are
 * removed, links open nothing inside the app, code blocks are coloured and
 * maths is typeset.
 */
export function markdown(ctx: ViewerContext, source: string): DocumentFragment {
  const html = marked.parse(source) as string;
  const clean = DOMPurify.sanitize(html, { FORBID_TAGS: ["style", "form", "input", "iframe"], FORBID_ATTR: ["style"] });
  const tpl = el("template");
  tpl.innerHTML = clean;
  const frag = tpl.content;
  frag.querySelectorAll("pre > code").forEach((code) => {
    const m = /language-(\S+)/.exec(code.className);
    const lang = m ? (LANGS[m[1].toLowerCase()] ?? m[1].toLowerCase()) : "plain";
    const text = (code.textContent ?? "").replace(/\n$/, "");
    const pre = code.parentElement!;
    const asCode = () => {
      const block = el("div", "fx-code");
      block.append(...codeLines(ctx, text, lang));
      return block;
    };
    // A plugin may draw the block instead, such as a Mermaid diagram.
    const drawing = el("div", "fx-block");
    const drawn = m ? ctx.renderBlock?.(drawing, m[1].toLowerCase(), text) : null;
    if (drawn) {
      pre.replaceWith(drawing);
      drawn.catch(() => drawing.replaceWith(asCode()));
    } else {
      pre.replaceWith(asCode());
    }
  });
  // Nothing is fetched from the network unless asked for, and links do not navigate the app.
  holdImages(ctx, frag);
  // Quarto callouts: a heading of their own title, or of their kind.
  frag.querySelectorAll<HTMLElement>(".fx-callout").forEach((box) => {
    const kind = /fx-callout-(\w+)/.exec(box.className)?.[1] ?? "note";
    box.prepend(el("div", "fx-callout-title", box.dataset.title || wordsFor(ctx, CALLOUT)[kind] || kind));
  });
  frag.querySelectorAll("a").forEach((a) => {
    a.setAttribute("title", a.getAttribute("href") ?? "");
    a.addEventListener("click", (e) => e.preventDefault());
  });
  typeset(ctx, frag);
  return frag;
}

/**
 * Images in `root` that are not in the file itself put aside: one on the web becomes a note of where it is with a
 * button to load it (frds fetches it then, and only then); any other is named.
 */
export function holdImages(ctx: ViewerContext, root: ParentNode) {
  style("frds-web-image", WEB_IMAGE_CSS);
  root.querySelectorAll("img").forEach((img) => {
    const src = img.getAttribute("src") ?? "";
    if (/^data:image\//.test(src)) return;
    const name = wordsFor(ctx, IMAGE)(img.getAttribute("alt") || src);
    if (!/^https?:\/\//i.test(src) || !ctx.loadImage) {
      img.replaceWith(el("span", "fx-muted", name));
      return;
    }
    const w = wordsFor(ctx, WEB_IMAGE);
    const host = (() => {
      try {
        return new URL(src).host;
      } catch {
        return src;
      }
    })();
    const box = el("span", "fx-webimg");
    box.title = src;
    const button = el("button", "fx-load", w.load(host)) as HTMLButtonElement;
    button.type = "button";
    const note = el("span", "fx-muted", img.getAttribute("alt") || "");
    box.append(button, note);
    button.addEventListener("click", () => {
      button.disabled = true;
      button.textContent = w.loading;
      ctx.loadImage!(src).then(
        (data) => {
          const shown = el("img") as HTMLImageElement;
          shown.src = data;
          shown.alt = img.getAttribute("alt") ?? "";
          for (const a of ["width", "height"]) if (img.getAttribute(a)) shown.setAttribute(a, img.getAttribute(a)!);
          shown.style.maxWidth = "100%";
          box.replaceWith(shown);
        },
        (e) => {
          button.disabled = false;
          button.textContent = w.load(host);
          note.textContent = w.failed(String(e));
        },
      );
    });
    img.replaceWith(box);
  });
}

const WEB_IMAGE_CSS = `
.fx-webimg { display: inline-flex; align-items: center; gap: 10px; max-width: 100%; padding: 6px 10px; border: 1px dashed var(--border); border-radius: 6px; }
.fx-load { background: none; border: 0; padding: 0; font: inherit; color: var(--accent); cursor: pointer; }
.fx-load:disabled { color: var(--muted); cursor: default; }
`;

export const PROSE_CSS = `
mark.fx-find { background: color-mix(in srgb, var(--accent) 35%, transparent); color: inherit; border-radius: 2px; }
.fx-prose { padding: 16px 28px 40px; line-height: 1.55; color: var(--fg); user-select: text; overflow-wrap: break-word; }
.fx-prose h1, .fx-prose h2 { border-bottom: 1px solid var(--border); padding-bottom: 4px; }
.fx-prose code { font-family: ui-monospace, Consolas, monospace; font-size: 0.92em; background: var(--bg-alt); padding: 1px 4px; border-radius: 4px; }
.fx-prose table { border-collapse: collapse; }
.fx-prose th, .fx-prose td { border: 1px solid var(--border); padding: 3px 8px; }
.fx-prose blockquote { margin: 0; padding-left: 12px; border-left: 3px solid var(--border); color: var(--muted); }
.fx-prose a { color: var(--accent); cursor: default; }
.fx-code { font-family: ui-monospace, Consolas, monospace; font-size: 12px; background: var(--bg-alt); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; overflow-x: auto; white-space: pre; margin: 8px 0; user-select: text; }
.fx-line { min-height: 1.4em; line-height: 1.4em; }
.fx-muted { color: var(--muted); }
.fx-callout { margin: 12px 0; padding: 6px 14px; border-left: 4px solid var(--accent); background: var(--bg-alt); border-radius: 4px; }
.fx-callout-tip { border-left-color: var(--badge-data); }
.fx-callout-warning, .fx-callout-caution { border-left-color: #d97706; }
.fx-callout-important { border-left-color: var(--error); }
.fx-callout-title { font-weight: 600; margin: 4px 0; }
.fx-front { border-bottom: 1px solid var(--border); margin-bottom: 12px; padding-bottom: 8px; }
.fx-front h1 { border: 0; margin: 8px 0 2px; }
.fx-front .fx-subtitle { font-size: 1.15em; margin: 0 0 4px; }
.fx-notice { font-size: 12px; color: var(--muted); background: var(--bg-alt); border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px; margin-bottom: 12px; }
`;

/** The front matter of a Quarto or R Markdown file that is shown. */
export interface FrontMatter {
  title?: string;
  subtitle?: string;
  /** Author and date, as written. */
  byline: string[];
}

/** Read the simple `key: value` lines of a YAML header. */
function frontMatter(yaml: string): FrontMatter {
  const get = (key: string) => {
    const m = new RegExp(`^${key}:\\s*(.+)$`, "m").exec(yaml);
    const v = m?.[1].trim().replace(/^(["'])(.*)\1$/, "$2");
    return v && v !== "|" && v !== ">" ? v : undefined;
  };
  // `author:` may be a list of names.
  let author = get("author");
  if (!author) {
    const list = /^author:\s*\n((?:[ \t]+-.*\n?)+)/m.exec(yaml);
    author = list?.[1]
      .split("\n")
      .map((l) => /^\s*-\s*(?:name:\s*)?(.+)$/.exec(l)?.[1].replace(/^(["'])(.*)\1$/, "$2"))
      .filter(Boolean)
      .join(", ");
  }
  return { title: get("title"), subtitle: get("subtitle"), byline: [author, get("date")].filter((x): x is string => !!x) };
}

const CALLOUTS = ["note", "tip", "warning", "important", "caution"];

/**
 * Quarto (.qmd) and R Markdown (.Rmd) as plain Markdown, without running
 * anything: the YAML header is taken off and returned, code chunks such as
 * ```{python} become code blocks in their language, `:::` blocks become
 * divs (callouts are marked as such), and shortcodes are shown as code.
 */
export function literate(source: string): { body: string; front: FrontMatter | null } {
  let front: FrontMatter | null = null;
  let text = source.replace(/\r\n/g, "\n");
  const head = /^---\n([\s\S]*?)\n(?:---|\.\.\.)\s*(?:\n|$)/.exec(text);
  if (head) {
    front = frontMatter(head[1]);
    text = text.slice(head[0].length);
  }
  const out: string[] = [];
  let fence: string | null = null;
  for (const line of text.split("\n")) {
    if (fence) {
      out.push(line);
      if (line.trim().startsWith(fence) && line.trim().replace(/[`~]/g, "") === "") fence = null;
      continue;
    }
    const chunk = /^(\s*)(`{3,}|~{3,})\s*\{\s*([^}]*)\}\s*$/.exec(line);
    if (chunk) {
      // {python}, {r setup, echo=FALSE}, {.python} (shown, not run), {=html} (raw).
      const lang = (chunk[3].split(/[\s,]+/)[0] ?? "").replace(/^[.=]/, "");
      out.push(`${chunk[1]}${chunk[2]}${lang}`);
      fence = chunk[2];
      continue;
    }
    const plain = /^(\s*)(`{3,}|~{3,})/.exec(line);
    if (plain) {
      out.push(line);
      fence = plain[2];
      continue;
    }
    const div = /^\s*:{3,}\s*(.*?)\s*$/.exec(line);
    if (div) {
      const attrs = div[1].replace(/^\{|\}$/g, "");
      if (!attrs) {
        out.push("", "</div>", "");
        continue;
      }
      const type = CALLOUTS.find((c) => new RegExp(`\\.callout-${c}\\b`).test(attrs));
      const title = /title="([^"]*)"/.exec(attrs)?.[1];
      const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
      if (type) {
        out.push("", `<div class="fx-callout fx-callout-${type}" data-title="${esc(title ?? "")}">`, "");
      } else {
        out.push("", "<div>", "");
      }
      continue;
    }
    // {{< include x.qmd >}} and other shortcodes, shown as written.
    out.push(line.replace(/\{\{<\s*([^>]*?)\s*>\}\}/g, (_, s) => `\`{{< ${s} >}}\``));
  }
  return { body: out.join("\n"), front };
}
