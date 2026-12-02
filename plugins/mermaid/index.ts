// Mermaid diagrams: ```mermaid blocks in the other viewers, and .mmd files.
// Mermaid is large, so it is loaded the first time a diagram is shown, not
// when frds starts. Diagrams are drawn with Mermaid's strict security level:
// no scripts, no clicks that run code, labels as plain text.

import type { PluginApi, ViewerContext } from "../../src/plugins/types";
import { type Words, wordsFor } from "../shared/words";

interface Mermaid {
  initialize(config: Record<string, unknown>): void;
  render(id: string, text: string): Promise<{ svg: string }>;
}

const WORDS: Words<{ failed: (why: string) => string }> = {
  en: { failed: (why) => `This diagram could not be drawn: ${why}` },
  "zh-CN": { failed: (why) => `无法绘制此图：${why}` },
};

const CSS = `
.fx-block svg { max-width: 100%; height: auto; }
.fx-block { margin: 8px 0; overflow-x: auto; }
.fx-mermaid-file { position: absolute; inset: 0; overflow: auto; padding: 16px 24px; }
.fx-mermaid-error { color: var(--error); margin-bottom: 8px; }
.fx-mermaid-source { font-family: ui-monospace, Consolas, monospace; font-size: 12px; background: var(--bg-alt); border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px; margin: 0; overflow-x: auto; user-select: text; }
`;

// Small helpers of its own: the shared ones bring in the Markdown renderer.
function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function style(id: string, css: string) {
  if (document.getElementById(id)) return;
  const s = document.createElement("style");
  s.id = id;
  s.textContent = css;
  document.head.append(s);
}

let loading: Promise<Mermaid> | null = null;

/** Mermaid's own bundle sets globalThis.mermaid; it is a classic script, not a module. */
function load(ctx: ViewerContext): Promise<Mermaid> {
  loading ??= new Promise<Mermaid>((resolve, reject) => {
    const s = document.createElement("script");
    s.src = ctx.assetUrl("mermaid.min.js");
    s.onload = () => {
      const m = (globalThis as { mermaid?: Mermaid }).mermaid;
      if (m) resolve(m);
      else reject(new Error("Mermaid did not start"));
    };
    s.onerror = () => {
      loading = null;
      reject(new Error("Mermaid could not be loaded"));
    };
    document.head.append(s);
  });
  return loading;
}

let count = 0;

/** Draw `source` into `element`, in the app's theme, and again when it changes. */
async function draw(element: HTMLElement, source: string, ctx: ViewerContext): Promise<void> {
  const mermaid = await load(ctx);
  const paint = async () => {
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: ctx.theme() === "dark" ? "dark" : "default",
      fontFamily: "system-ui, sans-serif",
    });
    const id = `fx-mermaid-${++count}`;
    try {
      const { svg } = await mermaid.render(id, source);
      element.innerHTML = svg;
    } finally {
      // Mermaid draws in a scratch element of its own (its id is the diagram's
      // with a "d" in front); a failure can leave it behind.
      document.getElementById(`d${id}`)?.remove();
    }
  };
  await paint();
  const off = ctx.onThemeChange(() => {
    if (!element.isConnected) off();
    else paint().catch(() => {});
  });
}

const reason = (e: unknown) => (e instanceof Error ? e.message : String(e)).split("\n")[0];

export function activate(api: PluginApi) {
  style("frds-mermaid", CSS);

  api.registerBlockRenderer({
    id: "frds.mermaid",
    languages: ["mermaid"],
    render: (element, source, ctx) => draw(element, source, ctx),
  });

  api.registerViewer({
    id: "frds.mermaid",
    title: "Mermaid",
    extensions: ["mmd", "mermaid"],
    async mount(element, _file, ctx) {
      const root = el("div", "fx-mermaid-file");
      element.append(root);
      const source = await ctx.readText();
      const diagram = el("div", "fx-block");
      root.append(diagram);
      try {
        await draw(diagram, source, ctx);
      } catch (e) {
        // Show what is wrong and the text, so the file can still be read.
        diagram.remove();
        root.append(el("div", "fx-mermaid-error", wordsFor(ctx, WORDS).failed(reason(e))));
        root.append(el("pre", "fx-mermaid-source", source));
      }
      return { dispose: () => root.remove() };
    },
  });
}
