// PDF viewer: pages rendered by pdf.js, with zoom, page navigation, text
// selection and find.

import * as pdfjsLib from "pdfjs-dist";
import viewerCss from "pdfjs-dist/web/pdf_viewer.css?inline";
import type { PluginApi, ViewerContext } from "../../src/plugins/types";
import { type Words, wordsFor } from "../shared/words";

const WORDS: Words<{
  prev: string;
  next: string;
  page: string;
  of: (pages: number) => string;
  zoomIn: string;
  zoomOut: string;
  fitWidth: string;
  find: string;
  findIn: string;
}> = {
  en: {
    prev: "Previous page",
    next: "Next page",
    page: "Page",
    of: (pages) => `of ${pages}`,
    zoomIn: "Zoom in",
    zoomOut: "Zoom out",
    fitWidth: "Fit width",
    find: "Find",
    findIn: "Find in document",
  },
  "zh-CN": {
    prev: "上一页",
    next: "下一页",
    page: "页码",
    of: (pages) => `/ ${pages}`,
    zoomIn: "放大",
    zoomOut: "缩小",
    fitWidth: "适合宽度",
    find: "查找",
    findIn: "在文档中查找",
  },
};

const STYLE = `
.frds-pdf { position: absolute; inset: 0; display: flex; flex-direction: column; background: var(--bg-alt, #eee); }
.frds-pdf-bar { display: flex; gap: 6px; align-items: center; padding: 6px 10px; border-bottom: 1px solid var(--border, #ddd);
  background: var(--bg, #fff); color: var(--fg, #222); font: 13px system-ui, sans-serif; flex-wrap: wrap; }
.frds-pdf-bar button { font: inherit; color: inherit; background: var(--bg-alt, #f4f4f4); border: 1px solid var(--border, #ccc);
  border-radius: 6px; padding: 2px 9px; cursor: pointer; }
.frds-pdf-bar input { font: inherit; color: inherit; background: var(--bg, #fff); border: 1px solid var(--border, #ccc);
  border-radius: 6px; padding: 2px 6px; }
.frds-pdf-bar .page { width: 48px; text-align: right; }
.frds-pdf-bar .find { width: 160px; margin-left: auto; }
.frds-pdf-bar .muted { opacity: 0.7; }
.frds-pdf-scroll { position: absolute; inset: 0; overflow: auto; }
/* pdf.js sizes a page's text and link layers for its own box model, the border outside the page;
   the app's border-box would shrink the drawn page inside its border and leave them out of place. */
.frds-pdf .pdfViewer .page { box-sizing: content-box; }
.frds-pdf-holder { position: relative; flex: 1; }
.frds-pdf.dark .page canvas { filter: invert(0.9) hue-rotate(180deg); }
`;

let worker: Worker | null = null;

async function startWorker(ctx: ViewerContext) {
  if (worker) return;
  // Workers must come from the page's own origin, so the worker script is
  // fetched from the plugin folder and started from a blob.
  const code = await (await fetch(ctx.assetUrl("pdf.worker.min.mjs"))).text();
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  worker = new Worker(url, { type: "module" });
  pdfjsLib.GlobalWorkerOptions.workerPort = worker;
}

export async function activate(api: PluginApi) {
  (globalThis as { pdfjsLib?: unknown }).pdfjsLib = pdfjsLib;
  const { EventBus, PDFViewer, PDFLinkService, PDFFindController } = await import("pdfjs-dist/web/pdf_viewer.mjs");

  api.registerViewer({
    id: "pdf",
    title: "PDF",
    extensions: ["pdf"],
    async mount(element, _file, ctx) {
      await startWorker(ctx);
      const root = document.createElement("div");
      root.className = "frds-pdf";
      const w = wordsFor(ctx, WORDS);
      root.innerHTML = `<style>${viewerCss}${STYLE}</style>
        <div class="frds-pdf-bar">
          <button data-a="prev" title="${w.prev}">‹</button>
          <input class="page" value="1" aria-label="${w.page}"> <span class="muted count"></span>
          <button data-a="next" title="${w.next}">›</button>
          <button data-a="out" title="${w.zoomOut}">−</button>
          <span class="muted zoom">100%</span>
          <button data-a="in" title="${w.zoomIn}">+</button>
          <button data-a="width">${w.fitWidth}</button>
          <input class="find" placeholder="${w.findIn}" aria-label="${w.find}">
        </div>
        <div class="frds-pdf-holder"><div class="frds-pdf-scroll"><div class="pdfViewer"></div></div></div>`;
      element.appendChild(root);
      const container = root.querySelector(".frds-pdf-scroll") as HTMLDivElement;
      const $ = (s: string) => root.querySelector(s) as HTMLElement;

      const eventBus = new EventBus();
      const linkService = new PDFLinkService({ eventBus });
      const findController = new PDFFindController({ eventBus, linkService });
      const viewer = new PDFViewer({ container, eventBus, linkService, findController, removePageBorders: false });
      linkService.setViewer(viewer);

      const data = await ctx.readBytes();
      const doc = await pdfjsLib.getDocument({
        data,
        cMapUrl: ctx.assetUrl("cmaps/"),
        cMapPacked: true,
        standardFontDataUrl: ctx.assetUrl("standard_fonts/"),
        isEvalSupported: false,
      }).promise;
      viewer.setDocument(doc);
      linkService.setDocument(doc);
      ($(".count") as HTMLElement).textContent = w.of(doc.numPages);

      const findWords = (words: string[]) => {
        if (!words.length) return;
        ($(".find") as HTMLInputElement).value = words.join(" ");
        eventBus.dispatch("find", {
          source: null,
          type: "",
          // One phrase is found whole; several words, each.
          query: words.length === 1 ? words[0] : words,
          caseSensitive: false,
          entireWord: false,
          highlightAll: true,
          findPrevious: false,
          matchDiacritics: false,
        });
      };
      // The line a PDF is opened at is a page; finding starts from it.
      const toPage = (n: number | null) => {
        if (n && n >= 1 && n <= doc.numPages) viewer.currentPageNumber = n;
      };
      // The page fills the pane's width, and keeps filling it as the pane is resized, until the
      // user zooms in or out.
      let fitting = true;
      const fit = () => {
        fitting = true;
        viewer.currentScaleValue = "page-width";
      };
      let lastWidth = 0;
      const resized = new ResizeObserver(() => {
        const w = container.clientWidth;
        // Refitted only for a real change of width (not a scroll bar coming and going), and the
        // reader kept at the same place in the paper, not sent to the top of the page.
        if (fitting && w && lastWidth && Math.abs(w - lastWidth) > 24 && doc.numPages) {
          const at = container.scrollHeight ? container.scrollTop / container.scrollHeight : 0;
          viewer.currentScaleValue = "page-width";
          requestAnimationFrame(() => (container.scrollTop = at * container.scrollHeight));
        }
        if (w) lastWidth = w;
      });
      resized.observe(container);
      eventBus.on("pagesinit", () => {
        fit();
        toPage(ctx.focusLine);
        findWords(ctx.find ?? []);
      });
      eventBus.on("pagechanging", (e: { pageNumber: number }) => (($(".page") as HTMLInputElement).value = String(e.pageNumber)));
      eventBus.on("scalechanging", (e: { scale: number }) => ($(".zoom").textContent = `${Math.round(e.scale * 100)}%`));

      const onClick = (ev: Event) => {
        const a = (ev.target as HTMLElement).dataset.a;
        if (a === "prev") viewer.previousPage();
        if (a === "next") viewer.nextPage();
        if (a === "in") (fitting = false), viewer.increaseScale();
        if (a === "out") (fitting = false), viewer.decreaseScale();
        if (a === "width") fit();
      };
      root.querySelector(".frds-pdf-bar")!.addEventListener("click", onClick);
      ($(".page") as HTMLInputElement).addEventListener("change", (ev) => {
        const n = Number((ev.target as HTMLInputElement).value);
        if (n >= 1 && n <= doc.numPages) viewer.currentPageNumber = n;
      });
      ($(".find") as HTMLInputElement).addEventListener("keydown", (ev) => {
        if (ev.key !== "Enter") return;
        eventBus.dispatch("find", {
          source: null,
          type: "again",
          query: (ev.target as HTMLInputElement).value,
          caseSensitive: false,
          entireWord: false,
          highlightAll: true,
          findPrevious: ev.shiftKey,
          matchDiacritics: false,
        });
      });

      const applyTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
      applyTheme(ctx.theme());
      const stopTheme = ctx.onThemeChange(applyTheme);

      return {
        setFocusLine: toPage,
        // Back is the page's width, as it opened.
        zoom(step) {
          if (step > 0) (fitting = false), viewer.increaseScale();
          else if (step < 0) (fitting = false), viewer.decreaseScale();
          else fit();
        },
        dispose() {
          resized.disconnect();
          stopTheme();
          doc.destroy();
          root.remove();
        },
        setFind: findWords,
      };
    },
  });
}
