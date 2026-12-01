// Jupyter notebooks as cells with their saved outputs. Nothing is run.
//
// Line numbers follow the code frds indexes for a notebook: each code cell
// is a "# In[n]:" line, the cell's source, then a blank line. That way the
// lines where a notebook reads or writes files can be marked and jumped to.

import DOMPurify from "dompurify";
import type { PluginApi, ViewerContext } from "../../src/plugins/types";
import { codeLines, el, markdown, markWords, PROSE_CSS, style } from "../shared/dom";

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
`;

function output(o: Output): HTMLElement | null {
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
    box.querySelectorAll("img").forEach((i) => {
      if (!/^data:image\//.test(i.getAttribute("src") ?? "")) i.remove();
    });
    return box;
  }
  if (d["text/plain"]) {
    box.textContent = stripAnsi(join(d["text/plain"]));
    return box;
  }
  return null;
}

function render(nb: Notebook, ctx: ViewerContext, root: HTMLElement): Map<number, HTMLElement> {
  const language = nb.metadata?.kernelspec?.language ?? nb.metadata?.language_info?.name ?? "python";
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
        const out = output(o);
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
      return { dispose: () => root.remove(), setFocusLine: focus, setFind: (words) => markWords(root, words) };
    },
  });
}
