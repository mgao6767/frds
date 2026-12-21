// PDF viewer: pages rendered by pdf.js, with zoom, page navigation, text
// selection and find; the document's contents beside the pages, when it has
// them; and settings (⚙ beside the tab, or Settings ▸ PDF): the zoom it opens
// at, how pages are laid out, and more.

import * as pdfjsLib from "pdfjs-dist";
import viewerCss from "pdfjs-dist/web/pdf_viewer.css?inline";
import type { PageContext, PluginApi, ViewerContext, ViewerHandle } from "../../src/plugins/types";
import { type Words, wordsFor } from "../shared/words";

type OpenAt = "actual" | "width" | "page";
type Layout = "vertical" | "horizontal" | "wrapped" | "single";
type Spread = "none" | "odd" | "even";

/** The viewer's settings, kept on this computer. */
interface Prefs {
  openAt: OpenAt;
  layout: Layout;
  spread: Spread;
  /** Show the contents beside the pages when the document has them. */
  contents: boolean;
  /** Open a file at the page it was last read at. */
  resume: boolean;
  /** In the dark theme, pages darkened too. */
  darkPages: boolean;
}

const DEFAULTS: Prefs = { openAt: "actual", layout: "vertical", spread: "none", contents: true, resume: true, darkPages: true };
const PREFS_KEY = "frds.pdf.settings";
const PAGES_KEY = "frds.pdf.lastPages";
/** Files whose last page is kept, the most recent first. */
const MOST_PAGES = 300;

function loadPrefs(): Prefs {
  try {
    return { ...DEFAULTS, ...(JSON.parse(localStorage.getItem(PREFS_KEY) ?? "{}") as Partial<Prefs>) };
  } catch {
    return { ...DEFAULTS };
  }
}

// Open viewers follow a change of settings at once.
const listeners = new Set<(p: Prefs) => void>();
function savePrefs(p: Prefs) {
  localStorage.setItem(PREFS_KEY, JSON.stringify(p));
  listeners.forEach((f) => f(p));
}

function lastPages(): [string, number][] {
  try {
    const v = JSON.parse(localStorage.getItem(PAGES_KEY) ?? "[]");
    return Array.isArray(v) ? v : [];
  } catch {
    return [];
  }
}
function lastPage(path: string): number | null {
  return lastPages().find(([p]) => p === path)?.[1] ?? null;
}
function keepPage(path: string, page: number) {
  const list = lastPages().filter(([p]) => p !== path);
  list.unshift([path, page]);
  localStorage.setItem(PAGES_KEY, JSON.stringify(list.slice(0, MOST_PAGES)));
}

interface W {
  prev: string;
  next: string;
  page: string;
  of: (pages: number) => string;
  zoomIn: string;
  zoomOut: string;
  actualSize: string;
  fitWidth: string;
  fitPage: string;
  find: string;
  findIn: string;
  contents: string;
  noContents: string;
  openAt: string;
  openAtHint: string;
  openAtChoices: Record<OpenAt, string>;
  layout: string;
  layoutHint: string;
  layoutChoices: Record<Layout, string>;
  spread: string;
  spreadHint: string;
  spreadChoices: Record<Spread, string>;
  showContents: string;
  showContentsHint: string;
  resume: string;
  resumeHint: string;
  darkPages: string;
  darkPagesHint: string;
}

const WORDS: Words<W> = {
  en: {
    prev: "Previous page",
    next: "Next page",
    page: "Page",
    of: (pages) => `of ${pages}`,
    zoomIn: "Zoom in",
    zoomOut: "Zoom out",
    actualSize: "Actual size",
    fitWidth: "Fit width",
    fitPage: "Fit page",
    find: "Find",
    findIn: "Find in document",
    contents: "Contents",
    noContents: "This PDF has no contents",
    openAt: "Open PDFs at",
    openAtHint: "The zoom a PDF opens at, and Ctrl+0 goes back to",
    openAtChoices: { actual: "Actual size (100%)", width: "The pane's width", page: "A whole page" },
    layout: "Pages",
    layoutHint: "How the pages are laid out",
    layoutChoices: { vertical: "One below another", horizontal: "Side by side", wrapped: "Wrapped in rows", single: "One at a time" },
    spread: "Two pages together",
    spreadHint: "Pages shown in pairs, as a printed book opens",
    spreadChoices: { none: "No", odd: "Yes, from page 1", even: "Yes, page 1 alone, as a cover" },
    showContents: "Show contents",
    showContentsHint: "The PDF's contents beside its pages, when it has them",
    resume: "Open at the page last read",
    resumeHint: "A PDF opened again shows the page it was left at",
    darkPages: "Darken pages in the dark theme",
    darkPagesHint: "Pages shown light on dark when frds is dark",
  },
  "zh-CN": {
    prev: "上一页",
    next: "下一页",
    page: "页码",
    of: (pages) => `/ ${pages}`,
    zoomIn: "放大",
    zoomOut: "缩小",
    actualSize: "实际大小",
    fitWidth: "适合宽度",
    fitPage: "适合页面",
    find: "查找",
    findIn: "在文档中查找",
    contents: "目录",
    noContents: "此 PDF 没有目录",
    openAt: "PDF 打开时",
    openAtHint: "PDF 打开时的缩放，Ctrl+0 也回到这一缩放",
    openAtChoices: { actual: "实际大小（100%）", width: "适合窗格宽度", page: "显示整页" },
    layout: "页面排列",
    layoutHint: "页面如何排列",
    layoutChoices: { vertical: "上下排列", horizontal: "左右排列", wrapped: "成行排列", single: "一次一页" },
    spread: "双页显示",
    spreadHint: "像翻开的书一样成对显示页面",
    spreadChoices: { none: "否", odd: "是，从第 1 页起", even: "是，第 1 页单独作为封面" },
    showContents: "显示目录",
    showContentsHint: "PDF 有目录时，在页面旁显示",
    resume: "打开时回到上次阅读的页",
    resumeHint: "再次打开 PDF 时显示上次离开的页",
    darkPages: "深色主题下页面也变暗",
    darkPagesHint: "frds 为深色主题时，页面以深底浅字显示",
  },
};

const STYLE = `
.frds-pdf { position: absolute; inset: 0; display: flex; flex-direction: column; background: var(--bg-alt, #eee); }
.frds-pdf-bar { display: flex; gap: 6px; align-items: center; padding: 6px 10px; border-bottom: 1px solid var(--border, #ddd);
  background: var(--bg, #fff); color: var(--fg, #222); font: 13px system-ui, sans-serif; flex-wrap: wrap; }
.frds-pdf-bar button { font: inherit; color: inherit; background: var(--bg-alt, #f4f4f4); border: 1px solid var(--border, #ccc);
  border-radius: 6px; padding: 2px 9px; cursor: pointer; }
.frds-pdf-bar button.on { background: var(--bg-selected, #dde); font-weight: 600; }
.frds-pdf-bar button:disabled { opacity: 0.45; cursor: default; }
.frds-pdf-bar input { font: inherit; color: inherit; background: var(--bg, #fff); border: 1px solid var(--border, #ccc);
  border-radius: 6px; padding: 2px 6px; }
.frds-pdf-bar .page { width: 48px; text-align: right; }
.frds-pdf-bar .find { width: 160px; margin-left: auto; }
.frds-pdf-bar .muted { opacity: 0.7; }
.frds-pdf-bar .zoom { min-width: 3.2em; text-align: center; font-variant-numeric: tabular-nums; }
.frds-pdf-main { position: relative; flex: 1; display: flex; min-height: 0; }
.frds-pdf-toc { width: 260px; flex: none; overflow: auto; border-right: 1px solid var(--border, #ddd); background: var(--bg, #fff);
  color: var(--fg, #222); font: 13px system-ui, sans-serif; padding: 6px 0; }
.frds-pdf-toc[hidden] { display: none; }
.frds-pdf-toc ul { list-style: none; margin: 0; padding: 0; }
.frds-pdf-toc ul ul { padding-left: 14px; }
.frds-pdf-toc .item { display: flex; align-items: baseline; gap: 2px; }
.frds-pdf-toc .twisty { width: 14px; flex: none; border: 0; background: none; color: var(--muted, #888); cursor: pointer; padding: 0; font: inherit; }
.frds-pdf-toc a { flex: 1; display: block; padding: 3px 10px 3px 7px; color: inherit; text-decoration: none; cursor: pointer; border-radius: 4px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.frds-pdf-toc a:hover { background: var(--bg-hover, #eee); }
.frds-pdf-toc a.current { box-shadow: inset 3px 0 0 var(--accent, #36c); font-weight: 600; }
.frds-pdf-toc a.bold { font-weight: 600; }
.frds-pdf-toc a.italic { font-style: italic; }
.frds-pdf-toc .pg { color: var(--muted, #888); font-size: 11.5px; padding-right: 10px; font-variant-numeric: tabular-nums; }
.frds-pdf-holder { position: relative; flex: 1; min-width: 0; }
.frds-pdf-scroll { position: absolute; inset: 0; overflow: auto; }
/* pdf.js sizes a page's text and link layers for its own box model, the border outside the page;
   the app's border-box would shrink the drawn page inside its border and leave them out of place. */
.frds-pdf .pdfViewer .page { box-sizing: content-box; }
/* A page darkened as a whole until its pixels are darkened with its pictures left as they are (darkenPage);
   and as a whole still, should that fail. */
.frds-pdf.dark.dark-pages .page canvas:not(.frds-darkened) { filter: invert(0.9) hue-rotate(180deg); }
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

function esc(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
}

/** The settings, drawn with frds's own rows of settings; every change kept and shown at once. */
function drawSettings(element: HTMLElement, ctx: Pick<ViewerContext, "locale">): () => void {
  const w = wordsFor(ctx, WORDS);
  const p = loadPrefs();
  const select = <K extends keyof Prefs>(k: K, label: string, hint: string, choices: Record<string, string>) =>
    `<label class="setting" title="${esc(hint)}"><div class="setting-text"><div>${esc(label)}</div></div><div class="setting-control"><select data-k="${k}">${Object.entries(choices)
      .map(([v, t]) => `<option value="${v}"${p[k] === v ? " selected" : ""}>${esc(t)}</option>`)
      .join("")}</select></div></label>`;
  const check = (k: keyof Prefs, label: string, hint: string) =>
    `<label class="setting" title="${esc(hint)}"><div class="setting-text"><div>${esc(label)}</div></div><div class="setting-control"><input type="checkbox" data-k="${k}"${p[k] ? " checked" : ""}></div></label>`;
  const box = document.createElement("div");
  box.className = "frds-pdf-settings";
  box.innerHTML = [
    select("openAt", w.openAt, w.openAtHint, w.openAtChoices),
    select("layout", w.layout, w.layoutHint, w.layoutChoices),
    select("spread", w.spread, w.spreadHint, w.spreadChoices),
    check("contents", w.showContents, w.showContentsHint),
    check("resume", w.resume, w.resumeHint),
    check("darkPages", w.darkPages, w.darkPagesHint),
  ].join("");
  box.addEventListener("change", (e) => {
    const el = e.target as HTMLInputElement | HTMLSelectElement;
    const k = el.dataset.k as keyof Prefs | undefined;
    if (!k) return;
    const value = el instanceof HTMLInputElement && el.type === "checkbox" ? el.checked : el.value;
    savePrefs({ ...loadPrefs(), [k]: value });
  });
  element.appendChild(box);
  return () => box.remove();
}

// Darkening a page in the dark theme: its text, lines and charts light on dark, with their hues kept (as the CSS
// filter did), and its pictures (photographs, scanned figures) left as they are rather than turned into
// negatives. Where a page's pictures lie is read from the page's drawing operations, once per page.

type Matrix = [number, number, number, number, number, number];
const times = (m: Matrix, n: Matrix): Matrix => [
  m[0] * n[0] + m[2] * n[1],
  m[1] * n[0] + m[3] * n[1],
  m[0] * n[2] + m[2] * n[3],
  m[1] * n[2] + m[3] * n[3],
  m[0] * n[4] + m[2] * n[5] + m[4],
  m[1] * n[4] + m[3] * n[5] + m[5],
];

/** The boxes, in the page's own units, of the pictures a page paints (each painted into the unit square of its
 * transform). Masks, painted in one colour as text is, are not pictures. */
async function pictureBoxes(page: { getOperatorList(): Promise<{ fnArray: number[]; argsArray: unknown[][] }> }): Promise<number[][]> {
  const { OPS } = pdfjsLib;
  const { fnArray, argsArray } = await page.getOperatorList();
  const stack: Matrix[] = [];
  let ctm: Matrix = [1, 0, 0, 1, 0, 0];
  const boxes: number[][] = [];
  const box = (m: Matrix) => {
    const pts = [[0, 0], [1, 0], [0, 1], [1, 1]].map(([x, y]) => [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]);
    boxes.push([Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1]))]);
  };
  for (let i = 0; i < fnArray.length; i++) {
    const op = fnArray[i];
    const args = argsArray[i];
    if (op === OPS.save) stack.push(ctm);
    else if (op === OPS.restore) ctm = stack.pop() ?? ctm;
    else if (op === OPS.transform) ctm = times(ctm, args as Matrix);
    else if (op === OPS.paintFormXObjectBegin) {
      stack.push(ctm);
      if (Array.isArray(args[0]) && args[0].length === 6) ctm = times(ctm, args[0] as Matrix);
    } else if (op === OPS.paintFormXObjectEnd) ctm = stack.pop() ?? ctm;
    else if (op === OPS.paintImageXObject || op === OPS.paintInlineImageXObject) box(ctm);
    else if (op === OPS.paintImageXObjectRepeat) {
      const [, sx, sy, at] = args as [unknown, number, number, number[]];
      for (let j = 0; j + 1 < at.length; j += 2) box(times(ctm, [sx, 0, 0, sy, at[j], at[j + 1]]));
    }
  }
  return boxes;
}

interface DrawnPage {
  canvas?: HTMLCanvasElement;
  viewport: { width: number; convertToViewportRectangle(rect: number[]): number[] };
  pdfPage?: { pageNumber: number; getOperatorList(): Promise<{ fnArray: number[]; argsArray: unknown[][] }> };
}

/** Darken a drawn page's pixels on the graphics card, then put its pictures back as they were drawn. */
async function darkenPage(view: DrawnPage, boxesOf: (n: number) => Promise<number[][]>) {
  const canvas = view.canvas;
  if (!canvas || !view.pdfPage || canvas.classList.contains("frds-darkened")) return;
  const boxes = await boxesOf(view.pdfPage.pageNumber);
  // Drawn again meanwhile (a zoom): that drawing is darkened when it is shown.
  if (view.canvas !== canvas || !canvas.isConnected) return;
  const copy = document.createElement("canvas");
  copy.width = canvas.width;
  copy.height = canvas.height;
  copy.getContext("2d")!.drawImage(canvas, 0, 0);
  const ctx = canvas.getContext("2d")!;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.filter = "invert(0.9) hue-rotate(180deg)";
  ctx.drawImage(copy, 0, 0);
  ctx.filter = "none";
  const scale = canvas.width / view.viewport.width;
  for (const b of boxes) {
    const [x1, y1, x2, y2] = view.viewport.convertToViewportRectangle(b);
    const x = Math.max(0, Math.floor(Math.min(x1, x2) * scale));
    const y = Math.max(0, Math.floor(Math.min(y1, y2) * scale));
    const w = Math.min(canvas.width, Math.ceil(Math.max(x1, x2) * scale)) - x;
    const h = Math.min(canvas.height, Math.ceil(Math.max(y1, y2) * scale)) - y;
    if (w > 0 && h > 0) ctx.drawImage(copy, x, y, w, h, x, y, w, h);
  }
  ctx.restore();
  canvas.classList.add("frds-darkened");
}

/** An outline item of pdf.js. */
interface OutlineItem {
  title: string;
  dest: string | unknown[] | null;
  url?: string | null;
  bold?: boolean;
  italic?: boolean;
  items: OutlineItem[];
}

export async function activate(api: PluginApi) {
  (globalThis as { pdfjsLib?: unknown }).pdfjsLib = pdfjsLib;
  const { EventBus, PDFViewer, PDFLinkService, PDFFindController, ScrollMode, SpreadMode } = await import("pdfjs-dist/web/pdf_viewer.mjs");
  const SCROLL: Record<Layout, number> = { vertical: ScrollMode.VERTICAL, horizontal: ScrollMode.HORIZONTAL, wrapped: ScrollMode.WRAPPED, single: ScrollMode.PAGE };
  const SPREAD: Record<Spread, number> = { none: SpreadMode.NONE, odd: SpreadMode.ODD, even: SpreadMode.EVEN };
  const SCALE: Record<OpenAt, string> = { actual: "page-actual", width: "page-width", page: "page-fit" };

  api.registerViewer({
    id: "pdf",
    title: "PDF",
    extensions: ["pdf"],
    settings: {
      mount(element: HTMLElement, ctx: PageContext): ViewerHandle {
        const undo = drawSettings(element, ctx as unknown as Pick<ViewerContext, "locale">);
        return { dispose: undo };
      },
    },
    async mount(element, file, ctx) {
      await startWorker(ctx);
      let prefs = loadPrefs();
      const root = document.createElement("div");
      root.className = "frds-pdf";
      const w = wordsFor(ctx, WORDS);
      root.innerHTML = `<style>${viewerCss}${STYLE}</style>
        <div class="frds-pdf-bar">
          <button data-a="toc" class="toc-button" title="${w.contents}" aria-label="${w.contents}">☰</button>
          <button data-a="prev" title="${w.prev}">‹</button>
          <input class="page" value="1" aria-label="${w.page}"> <span class="muted count"></span>
          <button data-a="next" title="${w.next}">›</button>
          <button data-a="out" title="${w.zoomOut}">−</button>
          <span class="muted zoom">100%</span>
          <button data-a="in" title="${w.zoomIn}">+</button>
          <button data-a="actual" data-fit="actual">${w.actualSize}</button>
          <button data-a="width" data-fit="width">${w.fitWidth}</button>
          <button data-a="page" data-fit="page">${w.fitPage}</button>
          <input class="find" placeholder="${w.findIn}" aria-label="${w.find}">
        </div>
        <div class="frds-pdf-main">
          <nav class="frds-pdf-toc" aria-label="${w.contents}" hidden></nav>
          <div class="frds-pdf-holder"><div class="frds-pdf-scroll"><div class="pdfViewer"></div></div></div>
        </div>`;
      element.appendChild(root);
      const container = root.querySelector(".frds-pdf-scroll") as HTMLDivElement;
      const toc = root.querySelector(".frds-pdf-toc") as HTMLElement;
      const $ = (s: string) => root.querySelector(s) as HTMLElement;

      const eventBus = new EventBus();
      const linkService = new PDFLinkService({ eventBus });
      const findController = new PDFFindController({ eventBus, linkService });
      const viewer = new PDFViewer({ container, eventBus, linkService, findController, removePageBorders: false });
      linkService.setViewer(viewer);

      // Pages are darkened as they are drawn; drawn light again, or darkened, when the theme or the setting changes.
      const darkened = () => root.classList.contains("dark") && root.classList.contains("dark-pages");
      const boxes = new Map<number, Promise<number[][]>>();
      const boxesOf = (n: number) => {
        if (!boxes.has(n)) boxes.set(n, doc.getPage(n).then((p) => pictureBoxes(p)).catch(() => []));
        return boxes.get(n)!;
      };
      eventBus.on("pagerendered", (e: { source: DrawnPage; cssTransform?: boolean; error?: unknown }) => {
        if (!e.cssTransform && !e.error && darkened()) void darkenPage(e.source, boxesOf).catch(() => {});
      });
      let wasDark = false;
      const redraw = () => {
        const now = darkened();
        if (now !== wasDark && doc) viewer.refresh();
        wasDark = now;
      };

      // What pdf.js holds for a document is let go by taking the document from the viewer: its pages'
      // canvases, and the text layers and listeners it keeps on the whole window, which would
      // otherwise outlive the tab and keep every page of every PDF ever opened.
      const letGo = () => {
        viewer.setDocument(null as never);
        linkService.setDocument(null, null);
        root.remove();
      };
      let doc: Awaited<ReturnType<typeof pdfjsLib.getDocument>["promise"]>;
      try {
        const data = await ctx.readBytes();
        doc = await pdfjsLib.getDocument({
          data,
          cMapUrl: ctx.assetUrl("cmaps/"),
          cMapPacked: true,
          standardFontDataUrl: ctx.assetUrl("standard_fonts/"),
          isEvalSupported: false,
        }).promise;
      } catch (e) {
        letGo();
        throw e;
      }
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

      // The zoom: a fit (the pane's width, or a whole page) is kept as the pane is resized,
      // until the user zooms in or out; actual size is 100%.
      let fitting: OpenAt | null = null;
      const fitTo = (f: OpenAt) => {
        fitting = f === "actual" ? null : f;
        viewer.currentScaleValue = SCALE[f];
        markFit(f);
      };
      const markFit = (f: OpenAt | null) => root.querySelectorAll<HTMLButtonElement>("[data-fit]").forEach((b) => b.classList.toggle("on", b.dataset.fit === f));
      const zoomBy = (step: 1 | -1) => {
        fitting = null;
        markFit(null);
        if (step > 0) viewer.increaseScale();
        else viewer.decreaseScale();
      };
      let lastWidth = 0;
      let lastHeight = 0;
      const resized = new ResizeObserver(() => {
        const [cw, ch] = [container.clientWidth, container.clientHeight];
        // Refitted only for a real change of size (not a scroll bar coming and going), and the
        // reader kept at the same place in the paper, not sent to the top of the page.
        const changed = Math.abs(cw - lastWidth) > 24 || (fitting === "page" && Math.abs(ch - lastHeight) > 24);
        if (fitting && cw && lastWidth && changed && doc.numPages) {
          const at = container.scrollHeight ? container.scrollTop / container.scrollHeight : 0;
          viewer.currentScaleValue = SCALE[fitting];
          requestAnimationFrame(() => (container.scrollTop = at * container.scrollHeight));
        }
        if (cw) lastWidth = cw;
        if (ch) lastHeight = ch;
      });
      resized.observe(container);

      // The layout and look the settings say.
      const applyLayout = () => {
        viewer.scrollMode = SCROLL[prefs.layout];
        viewer.spreadMode = SPREAD[prefs.spread];
        root.classList.toggle("dark-pages", prefs.darkPages);
        redraw();
      };

      // The contents, from the document's outline; the section being read marked.
      let outline: OutlineItem[] = [];
      const links: { a: HTMLAnchorElement; page: number | null }[] = [];
      const pageOf = async (dest: OutlineItem["dest"]): Promise<number | null> => {
        try {
          const explicit = typeof dest === "string" ? await doc.getDestination(dest) : dest;
          if (!Array.isArray(explicit) || !explicit.length) return null;
          const ref = explicit[0];
          const index = typeof ref === "object" && ref !== null ? await doc.getPageIndex(ref as never) : Number.isInteger(ref) ? (ref as number) : null;
          return index === null ? null : index + 1;
        } catch {
          return null;
        }
      };
      const drawOutline = (items: OutlineItem[], into: HTMLElement, depth: number) => {
        const ul = document.createElement("ul");
        for (const it of items) {
          const li = document.createElement("li");
          const row = document.createElement("div");
          row.className = "item";
          const twisty = document.createElement("button");
          twisty.className = "twisty";
          twisty.tabIndex = -1;
          const a = document.createElement("a");
          a.textContent = it.title;
          a.title = it.title;
          if (it.bold) a.classList.add("bold");
          if (it.italic) a.classList.add("italic");
          a.tabIndex = 0;
          const go = () => {
            if (it.dest) void linkService.goToDestination(it.dest as never);
          };
          a.onclick = go;
          a.onkeydown = (e) => e.key === "Enter" && go();
          const pg = document.createElement("span");
          pg.className = "pg";
          row.append(twisty, a, pg);
          li.append(row);
          const link = { a, page: null as number | null };
          links.push(link);
          void pageOf(it.dest).then((n) => {
            link.page = n;
            pg.textContent = n ? String(n) : "";
            markCurrent(viewer.currentPageNumber);
          });
          if (it.items?.length) {
            // Deeper levels start folded, the first two open.
            let open = depth < 1;
            const sub = document.createElement("div");
            drawOutline(it.items, sub, depth + 1);
            const show = () => {
              sub.hidden = !open;
              twisty.textContent = open ? "▾" : "▸";
            };
            twisty.onclick = () => {
              open = !open;
              show();
            };
            show();
            li.append(sub);
          }
          ul.append(li);
        }
        into.append(ul);
      };
      const markCurrent = (page: number) => {
        let best: HTMLAnchorElement | null = null;
        let bestPage = 0;
        for (const l of links) if (l.page !== null && l.page <= page && l.page >= bestPage) (best = l.a), (bestPage = l.page);
        links.forEach((l) => l.a.classList.toggle("current", l.a === best));
      };
      const tocButton = $(".toc-button") as HTMLButtonElement;
      const showToc = (on: boolean) => {
        toc.hidden = !on || !outline.length;
        tocButton.classList.toggle("on", !toc.hidden);
      };
      void doc.getOutline().then((o: OutlineItem[] | null) => {
        outline = o ?? [];
        tocButton.disabled = !outline.length;
        tocButton.title = outline.length ? w.contents : w.noContents;
        if (outline.length) drawOutline(outline, toc, 0);
        showToc(prefs.contents);
      });

      const path = file.path;
      eventBus.on("pagesinit", () => {
        applyLayout();
        fitTo(prefs.openAt);
        const resume = prefs.resume && !ctx.focusLine ? lastPage(path) : null;
        toPage(ctx.focusLine ?? resume);
        findWords(ctx.find ?? []);
      });
      let keepTimer = 0;
      eventBus.on("pagechanging", (e: { pageNumber: number }) => {
        ($(".page") as HTMLInputElement).value = String(e.pageNumber);
        markCurrent(e.pageNumber);
        window.clearTimeout(keepTimer);
        keepTimer = window.setTimeout(() => keepPage(path, e.pageNumber), 500);
      });
      eventBus.on("scalechanging", (e: { scale: number }) => ($(".zoom").textContent = `${Math.round(e.scale * 100)}%`));

      const onPrefs = (p: Prefs) => {
        const layoutChanged = p.layout !== prefs.layout || p.spread !== prefs.spread || p.darkPages !== prefs.darkPages;
        const contentsChanged = p.contents !== prefs.contents;
        prefs = p;
        if (layoutChanged) applyLayout();
        if (contentsChanged) showToc(p.contents);
      };
      listeners.add(onPrefs);

      const onClick = (ev: Event) => {
        const a = (ev.target as HTMLElement).closest<HTMLElement>("[data-a]")?.dataset.a;
        if (a === "prev") viewer.previousPage();
        if (a === "next") viewer.nextPage();
        if (a === "in") zoomBy(1);
        if (a === "out") zoomBy(-1);
        if (a === "actual" || a === "width" || a === "page") fitTo(a);
        if (a === "toc") showToc(toc.hidden);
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

      const applyTheme = (t: "light" | "dark") => {
        root.classList.toggle("dark", t === "dark");
        redraw();
      };
      applyTheme(ctx.theme());
      const stopTheme = ctx.onThemeChange(applyTheme);

      return {
        setFocusLine: toPage,
        // Back is the zoom it opens at.
        zoom(step) {
          if (step) zoomBy(step);
          else fitTo(prefs.openAt);
        },
        settings: (el: HTMLElement) => drawSettings(el, ctx),
        dispose() {
          window.clearTimeout(keepTimer);
          // The page left at is kept, however soon after turning to it the tab is closed.
          if (doc.numPages && viewer.currentPageNumber) keepPage(path, viewer.currentPageNumber);
          listeners.delete(onPrefs);
          resized.disconnect();
          stopTheme();
          letGo();
          void doc.destroy();
        },
        setFind: findWords,
      };
    },
  });
}
