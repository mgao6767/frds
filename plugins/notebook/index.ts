// Jupyter notebooks as cells with their saved outputs. Nothing is run.
//
// Line numbers follow the code frds indexes for a notebook: each code cell
// is a "# In[n]:" line, the cell's source, then a blank line. That way the
// lines where a notebook reads or writes files can be marked and jumped to.

import DOMPurify from "dompurify";
import type { PluginApi, ViewerContext } from "../../src/plugins/types";
import { codeLines, el, holdImages, markdown, markWords, PROSE_CSS, style } from "../shared/dom";
import { OUTLINE, wordsFor } from "../shared/words";

type Source = string | string[];
interface Output {
  output_type: "stream" | "execute_result" | "display_data" | "error";
  name?: string;
  text?: Source;
  data?: Record<string, Source>;
  ename?: string;
  evalue?: string;
  traceback?: string[];
}
interface Cell {
  cell_type: "code" | "markdown" | "raw";
  source: Source;
  execution_count?: number | null;
  outputs?: Output[];
}
interface Notebook {
  cells?: Cell[];
  metadata?: { kernelspec?: { language?: string }; language_info?: { name?: string } };
}

const join = (s: Source | undefined) => (Array.isArray(s) ? s.join("") : (s ?? ""));
const stripAnsi = (s: string) => s.replace(/\u001b\[[0-9;]*[A-Za-z]/g, "");

const CSS = `
.fx-nb { position:absolute; inset:0; overflow:auto; padding: 12px 16px 40px; }
.fx-cell { display:grid; grid-template-columns: 64px minmax(0,1fr); gap: 4px 8px; margin-bottom: 10px; }
.fx-prompt { font-family: ui-monospace, Consolas, monospace; font-size: 11px; color: var(--muted); text-align:right; padding-top: 9px; }
.fx-cell .fx-code { margin: 0; }
.fx-cell .fx-prose { padding: 0 4px; max-width: none; }
.fx-out { font-family: ui-monospace, Consolas, monospace; font-size: 12px; white-space: pre-wrap; padding: 4px 10px; overflow-x:auto; user-select:text; }
.fx-out.fx-err { color: var(--error); }
.fx-out img { max-width: 100%; background: #fff; }
.fx-out table { border-collapse: collapse; font-size: 12px; white-space: normal; }
.fx-out th, .fx-out td { border: 1px solid var(--border); padding: 2px 6px; text-align: right; }
.fx-line[data-mark="read"] { background: color-mix(in srgb, var(--badge-data) 14%, transparent); }
.fx-line[data-mark="write"] { background: color-mix(in srgb, var(--badge-code) 16%, transparent); }
.fx-line.fx-focus { outline: 2px solid var(--accent); outline-offset: -1px; }
/* The outline: the notebook's headings beside it, to go to one; shown or not, as last chosen. */
/* A slim strip above the notebook holds the switch, so it never lies over the notebook's words. */
.fx-nb.fx-has-outline { top: 30px; }
.fx-nb.fx-with-outline { right: 240px; }
.fx-outline-bar { position: absolute; top: 0; left: 0; right: 0; height: 30px; display: flex; align-items: center; justify-content: flex-end; padding: 0 18px; }
.fx-outline-toggle { background: none; border: 0; padding: 2px 4px; font: inherit; font-size: 12px; color: var(--accent); cursor: pointer; }
.fx-outline { position: absolute; top: 30px; right: 0; bottom: 0; width: 240px; overflow: auto; border-left: 1px solid var(--border); padding: 8px 10px 20px 12px; font-size: 12.5px; }
.fx-outline-title { font-size: 11px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); margin: 0 0 6px 6px; }
.fx-outline button { display: block; width: 100%; text-align: left; background: none; border: 0; border-radius: 4px; padding: 3px 6px; font: inherit; color: var(--fg); cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.fx-outline button:hover { background: var(--bg-alt); }
.fx-outline button.fx-here { color: var(--accent); background: color-mix(in srgb, var(--accent) 10%, transparent); }
.fx-outline .fx-h2 { padding-left: 16px; }
.fx-outline .fx-h3 { padding-left: 28px; color: var(--muted); }
/* R's vectors (IRkernel), on one wrapped line with a dot between values, as Jupyter shows them. */
.fx-out .list-inline { list-style: none; margin: 0; padding: 0; }
.fx-out .list-inline > li { display: inline-block; }
.fx-out .list-inline > li:not(:last-child)::after { content: "·"; padding: 0 0.5em; color: var(--muted); }
`;

function output(o: Output, ctx: ViewerContext): HTMLElement | null {
  if (o.output_type === "stream") return el("div", `fx-out${o.name === "stderr" ? " fx-err" : ""}`, stripAnsi(join(o.text)));
  if (o.output_type === "error") {
    return el("div", "fx-out fx-err", stripAnsi((o.traceback ?? [`${o.ename}: ${o.evalue}`]).join("\n")));
  }
  const d = o.data ?? {};
  const box = el("div", "fx-out");
  for (const type of ["image/png", "image/jpeg", "image/gif"]) {
    if (d[type]) {
      const img = el("img");
      img.src = `data:${type};base64,${join(d[type]).replace(/\s/g, "")}`;
      box.append(img);
      return box;
    }
  }
  if (d["image/svg+xml"]) {
    // As an image, so scripts in the SVG do not run.
    const img = el("img");
    img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(join(d["image/svg+xml"]))}`;
    box.append(img);
    return box;
  }
  if (d["text/html"]) {
    box.style.whiteSpace = "normal";
    box.innerHTML = DOMPurify.sanitize(join(d["text/html"]), { FORBID_TAGS: ["style", "script", "iframe", "form"], FORBID_ATTR: ["style"] });
    holdImages(ctx, box);
    return box;
  }
  if (d["text/plain"]) {
    box.textContent = stripAnsi(join(d["text/plain"]));
    return box;
  }
  return null;
}

function render(nb: Notebook, ctx: ViewerContext, root: HTMLElement): Map<number, HTMLElement> {
  const language = (nb.metadata?.kernelspec?.language ?? nb.metadata?.language_info?.name ?? "python").toLowerCase();
  const byLine = new Map<number, HTMLElement>();
  let line = 1;
  for (const cell of nb.cells ?? []) {
    const box = el("div", "fx-cell");
    const src = join(cell.source);
    if (cell.cell_type === "code") {
      box.append(el("div", "fx-prompt", `In [${cell.execution_count ?? " "}]:`));
      const code = el("div", "fx-code");
      const text = src.endsWith("\n") ? src.slice(0, -1) : src;
      const lines = codeLines(ctx, text, language);
      lines.forEach((div, i) => {
        const at = line + 1 + i;
        div.dataset.line = String(at);
        const mark = ctx.marks.get(at);
        if (mark) div.dataset.mark = mark;
        byLine.set(at, div);
      });
      // The "# In[n]:" line points at the cell's first line.
      if (lines[0]) byLine.set(line, lines[0]);
      line += lines.length + 2;
      code.append(...lines);
      box.append(code);
      for (const o of cell.outputs ?? []) {
        const out = output(o, ctx);
        if (!out) continue;
        const prompt = el("div", "fx-prompt", o.output_type === "execute_result" ? `Out[${cell.execution_count ?? " "}]:` : "");
        box.append(prompt, out);
      }
    } else if (cell.cell_type === "markdown") {
      box.append(el("div"));
      const prose = el("div", "fx-prose");
      prose.append(markdown(ctx, src));
      box.append(prose);
    } else {
      box.append(el("div"), el("div", "fx-out", src));
    }
    root.append(box);
  }
  return byLine;
}

const OUTLINE_KEY = "frds-notebook-outline";

/** A notebook's headings, beside it when asked for (a choice kept for every notebook), each going to its place,
 * the one being read marked as the notebook scrolls. None for a notebook of fewer than two headings. Returns
 * what takes it away again. */
function outlineOf(ctx: ViewerContext, element: HTMLElement, root: HTMLElement): (() => void) | null {
  const heads = [...root.querySelectorAll<HTMLElement>(".fx-prose h1, .fx-prose h2, .fx-prose h3")].filter((h) => h.textContent?.trim());
  if (heads.length < 2) return null;
  const w = wordsFor(ctx, OUTLINE);
  const toggle = el("button", "fx-outline-toggle") as HTMLButtonElement;
  toggle.type = "button";
  const panel = el("nav", "fx-outline");
  panel.append(el("div", "fx-outline-title", w.title));
  const items = heads.map((h) => {
    const b = el("button", `fx-${h.tagName.toLowerCase()}`, h.textContent!.trim()) as HTMLButtonElement;
    b.type = "button";
    b.title = h.textContent!.trim();
    b.addEventListener("click", () => h.scrollIntoView({ block: "start", behavior: "smooth" }));
    panel.append(b);
    return b;
  });
  // The heading last passed at the top of the view is the one being read.
  const mark = () => {
    const top = root.getBoundingClientRect().top + 24;
    let here = 0;
    heads.forEach((h, i) => {
      if (h.getBoundingClientRect().top <= top) here = i;
    });
    items.forEach((b, i) => b.classList.toggle("fx-here", i === here));
  };
  let frame = 0;
  const onScroll = () => {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(mark);
  };
  const show = (on: boolean) => {
    localStorage.setItem(OUTLINE_KEY, on ? "1" : "0");
    toggle.textContent = on ? w.hide : w.show;
    root.classList.toggle("fx-with-outline", on);
    if (on) {
      element.append(panel);
      mark();
    } else panel.remove();
  };
  toggle.addEventListener("click", () => show(!panel.isConnected));
  root.addEventListener("scroll", onScroll, { passive: true });
  const bar = el("div", "fx-outline-bar");
  bar.append(toggle);
  root.classList.add("fx-has-outline");
  element.append(bar);
  show(localStorage.getItem(OUTLINE_KEY) === "1");
  return () => {
    root.removeEventListener("scroll", onScroll);
    bar.remove();
    panel.remove();
  };
}

export function activate(api: PluginApi) {
  api.registerViewer({
    id: "frds.notebook",
    title: "Notebook",
    extensions: ["ipynb"],
    async mount(element, _file, ctx) {
      style("frds-prose", PROSE_CSS);
      style("frds-notebook", CSS);
      const nb = JSON.parse(await ctx.readText()) as Notebook;
      const root = el("div", "fx-nb");
      const byLine = render(nb, ctx, root);
      element.append(root);
      const outline = outlineOf(ctx, element, root);
      let focused: HTMLElement | null = null;
      const focus = (line: number | null) => {
        focused?.classList.remove("fx-focus");
        focused = line ? (byLine.get(line) ?? null) : null;
        if (focused) {
          focused.classList.add("fx-focus");
          focused.scrollIntoView({ block: "center" });
        }
      };
      // A line to show wins over words to find.
      if (ctx.focusLine) focus(ctx.focusLine);
      else markWords(root, ctx.find ?? []);
      return { dispose: () => (root.remove(), outline?.()), setFocusLine: focus, setFind: (words) => markWords(root, words) };
    },
  });
}
