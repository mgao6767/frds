// Word documents (.docx) laid out as Word lays them out, by docx-preview:
// pages, headers and footers, footnotes, tables and pictures. The document is
// drawn inside a shadow root, so its styles stay inside it; links go nowhere,
// nothing in it runs, and only pictures kept in the file are shown.

import { renderAsync } from "docx-preview";
import type { PluginApi } from "../../src/plugins/types";
import { el, markWords, style } from "../shared/find";
import { type Words, wordsFor } from "../shared/words";

const CSS = `
.fx-docx { position:absolute; inset:0; display:flex; flex-direction:column; }
.fx-docx-bar { display:flex; gap:6px; align-items:center; padding:4px 8px; border-bottom:1px solid var(--border); color:var(--muted); font-size:12px; flex-wrap:wrap; }
.fx-docx-bar button { font:inherit; color:var(--fg, inherit); background:var(--bg-alt, transparent); border:1px solid var(--border); border-radius:6px; padding:1px 8px; cursor:pointer; }
.fx-docx-bar button[aria-pressed="true"] { border-color:var(--accent, #4a7bd0); }
.fx-docx-bar .fx-docx-zoom { min-width:3.5em; text-align:center; }
.fx-docx-bar .fx-docx-note { margin-left:auto; }
.fx-docx-page { flex:1; overflow:auto; background:var(--bg-alt, #e8e8e8); }
.fx-docx-message { padding:16px; }
`;

const INSIDE = `
:host { all: initial; display: block; }
.docx-wrapper { background: transparent !important; padding: 16px 0 !important; }
.docx-wrapper > section.docx { box-shadow: 0 1px 4px rgba(0,0,0,.25); margin-bottom: 16px !important; user-select: text; }
:host(.dark) section.docx { filter: invert(0.9) hue-rotate(180deg); }
mark.fx-find { background: #ffe28a; color: inherit; }
`;

type W = {
  zoomIn: string;
  zoomOut: string;
  fitWidth: string;
  changes: string;
  safe: string;
  reading: string;
  failed: (why: string) => string;
};

const WORDS: Words<W> = {
  en: {
    zoomIn: "Zoom in",
    zoomOut: "Zoom out",
    fitWidth: "Fit width",
    changes: "Tracked changes",
    safe: "Nothing in the document runs or is fetched from the internet",
    reading: "Reading the document…",
    failed: (why) => `This file could not be read as a Word document (${why}). It may be an older .doc saved under a new name, or damaged; it can still be opened in the program the system uses for it.`,
  },
  "zh-CN": {
    zoomIn: "放大",
    zoomOut: "缩小",
    fitWidth: "适合宽度",
    changes: "修订",
    safe: "文档中的任何内容都不会运行，也不会从互联网获取",
    reading: "正在读取文档…",
    failed: (why) => `无法将此文件作为 Word 文档读取（${why}）。它可能是改了扩展名的旧 .doc 文件，或已损坏；仍可用系统默认程序打开。`,
  },
};

const ZOOMS = [0.5, 0.67, 0.75, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3];

export function activate(api: PluginApi) {
  api.registerViewer({
    id: "frds.docx",
    title: "Word",
    extensions: ["docx", "docm", "dotx"],
    async mount(element, _file, ctx) {
      style("frds-docx", CSS);
      const w = wordsFor(ctx, WORDS);
      const root = el("div", "fx-docx");
      const bar = el("div", "fx-docx-bar");
      const out = el("button", "", "−");
      out.title = w.zoomOut;
      const level = el("span", "fx-docx-zoom", "100%");
      const into = el("button", "", "+");
      into.title = w.zoomIn;
      const fit = el("button", "", w.fitWidth);
      const changes = el("button", "", w.changes);
      changes.setAttribute("aria-pressed", "false");
      bar.append(out, level, into, fit, changes, el("span", "fx-docx-note", w.safe));
      const page = el("div", "fx-docx-page");
      const host = el("div");
      const shadow = host.attachShadow({ mode: "open" });
      const styles = el("div");
      const body = el("div");
      shadow.append(el("style", "", INSIDE), styles, body);
      page.append(host);
      root.append(bar, page);
      element.append(root);

      const theme = (t: "light" | "dark") => host.classList.toggle("dark", t === "dark");
      theme(ctx.theme());
      const stopTheme = ctx.onThemeChange(theme);

      // Links inside the document must not navigate the app.
      shadow.addEventListener("click", (e) => {
        if ((e.target as Element | null)?.closest?.("a[href]")) e.preventDefault();
      });

      let zoom = 1;
      const setZoom = (z: number) => {
        zoom = Math.min(3, Math.max(0.25, z));
        body.style.setProperty("zoom", String(zoom));
        level.textContent = `${Math.round(zoom * 100)}%`;
      };
      // The page's width at 100%, measured without the zoom in place.
      const pageWidth = () => {
        body.style.setProperty("zoom", "1");
        const width = (body.querySelector("section.docx") as HTMLElement | null)?.offsetWidth ?? 0;
        body.style.setProperty("zoom", String(zoom));
        return width;
      };
      const fitWidth = () => {
        const width = pageWidth();
        const room = page.clientWidth - 32;
        if (width && room > 100) setZoom(room / width);
      };
      out.onclick = () => setZoom([...ZOOMS].reverse().find((z) => z < zoom - 0.001) ?? zoom);
      into.onclick = () => setZoom(ZOOMS.find((z) => z > zoom + 0.001) ?? zoom);
      fit.onclick = fitWidth;

      let words = ctx.find ?? [];
      let bytes: Uint8Array | null = null;
      let drawn = 0;
      const draw = async (showChanges: boolean) => {
        const run = ++drawn;
        body.replaceChildren(el("div", "fx-docx-message", w.reading));
        styles.replaceChildren();
        try {
          bytes ??= await ctx.readBytes();
          const pages = el("div");
          const sheets = el("div");
          await renderAsync(bytes, pages, sheets, {
            className: "docx",
            inWrapper: true,
            breakPages: true,
            ignoreLastRenderedPageBreak: true,
            renderHeaders: true,
            renderFooters: true,
            renderFootnotes: true,
            renderEndnotes: true,
            renderChanges: showChanges,
            renderComments: false,
            // Parts of other formats kept inside the document would need frames.
            renderAltChunks: false,
            useBase64URL: true,
            experimental: true,
          });
          if (run !== drawn) return;
          // Only pictures kept in the file itself are shown.
          pages.querySelectorAll("img").forEach((img) => {
            if (!/^data:image\//.test(img.getAttribute("src") ?? "")) img.remove();
          });
          pages.querySelectorAll("script, iframe, object, embed").forEach((n) => n.remove());
          styles.replaceChildren(...Array.from(sheets.childNodes));
          body.replaceChildren(...Array.from(pages.childNodes));
          // A page wider than the pane is fitted to it.
          const width = pageWidth();
          const room = page.clientWidth - 32;
          if (width && room > 100 && width * zoom > room) setZoom(room / width);
          markWords(body, words);
        } catch (e) {
          if (run !== drawn) return;
          body.replaceChildren(el("div", "fx-docx-message", w.failed(e instanceof Error ? e.message : String(e))));
        }
      };
      changes.onclick = () => {
        const on = changes.getAttribute("aria-pressed") !== "true";
        changes.setAttribute("aria-pressed", String(on));
        void draw(on);
      };
      await draw(false);
      return {
        // Back is how it opened: 100%, or the pane's width if the page is wider.
        zoom: (step) => {
          if (step > 0) into.click();
          else if (step < 0) out.click();
          else {
            setZoom(1);
            const width = pageWidth();
            const room = page.clientWidth - 32;
            if (width && room > 100 && width > room) setZoom(room / width);
          }
        },
        dispose: () => {
          drawn++;
          stopTheme();
          root.remove();
        },
        setFind: (next: string[]) => {
          words = next;
          markWords(body, words);
        },
      };
    },
  });
}
