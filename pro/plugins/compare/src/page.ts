// Compare's page: first a picker of the file's other versions, then the two
// files side by side or in one column, run by the engine in pro/compare.
// The page is sent the rows of changes and a few either side; a fold's rows
// are asked for when it is opened, so a large file costs only what is drawn.

import type { DirEntry, FilePageContext, FileRef, PageContext, Token, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { words, type Words } from "./words.ts";

// What the engine sends (pro/compare/src/diff.rs and read.rs).
type Kind = "line" | "paragraph" | "heading" | "item" | "cell" | "footnote" | "endnote" | "comment" | "remark";
interface Mark {
  start: number;
  end: number;
  bold: boolean;
  italic: boolean;
}
interface Block {
  kind: Kind;
  text: string;
  level?: number;
  table?: number;
  row?: number;
  col?: number;
  n?: number;
  marks?: Mark[];
}
type Change = "same" | "format" | "changed" | "deleted" | "added" | "moved";
interface Span {
  start: number;
  end: number;
  kind: "same" | "deleted" | "added";
}
interface Row {
  left: number | null;
  right: number | null;
  change: Change;
  spansLeft?: Span[];
  spansRight?: Span[];
  moved?: number;
}
interface Counts {
  changed: number;
  added: number;
  deleted: number;
  moved: number;
}
type Item = { i: number; row: Row } | { fold: [number, number] };
interface View {
  family: "code" | "tex" | "docx";
  items: Item[];
  left: Record<number, Block>;
  right: Record<number, Block>;
  counts: Counts;
  notes: ("tracked-left" | "tracked-right" | "large" | "timeout")[];
  rows: number;
}
interface Pair extends View {
  id: number;
  leftPath: string;
  rightPath: string;
  leftModified: number;
  rightModified: number;
  leftEncoding: string | null;
  rightEncoding: string | null;
}
interface Version {
  path: string;
  modified: number;
  size: number;
  likely: boolean;
  similar: boolean;
  same: boolean;
}

/**
 * What the tab keeps. About a file: the other file. Two files picked on
 * their own: each side's file and folder, and whether they are compared yet.
 * Then which is on the left if swapped, and the view.
 */
interface State {
  with?: string;
  a?: string;
  b?: string;
  dirs?: [string | null, string | null];
  open?: boolean;
  left?: string;
  view?: "side" | "one";
  space?: boolean;
  case?: boolean;
  comments?: boolean;
}

// The kinds of file compared with one another (pro/compare/src/read.rs).
const TEX = ["tex", "sty", "cls"];
const DOCX = ["docx", "docm"];
export const CODE = [
  "do", "ado", "py", "r", "sql", "ipynb", "jl", "sas", "m", "sh", "ps1", "md", "txt", "csv", "tsv", "bib", "json", "yaml", "yml", "toml", "log", "rmd", "qmd",
  "js", "ts", "c", "cpp", "h", "java", "go", "rs", "bat", "cfg", "ini", "xml", "html", "css",
];
export const EXTENSIONS = [...CODE, ...TEX, ...DOCX];

function familyOf(ext: string): string[] {
  return TEX.includes(ext) ? TEX : DOCX.includes(ext) ? DOCX : CODE;
}

/** Items drawn at first, and rows of a fold opened at a time. */
const FIRST_ITEMS = 3000;
const FOLD_ROWS = 2000;

function baseName(p: string): string {
  return p.split(/[\\/]/).pop() ?? p;
}
function dirName(p: string): string {
  const i = Math.max(p.lastIndexOf("/"), p.lastIndexOf("\\"));
  return i > 0 ? p.slice(0, i) : "";
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

/** The tab's name: the two files compared, or the page's title while picking. */
export function tabTitle(name: string | null, arg: string | null, w: Words): string {
  const s = parse(arg);
  if (name !== null) return s?.with ? `${name} ↔ ${baseName(s.with)}` : `${w.title} · ${name}`;
  return s?.a && s.b && s.open ? `${baseName(s.a)} ↔ ${baseName(s.b)}` : w.title;
}

function parse(arg: string | null): State | null {
  if (!arg) return null;
  try {
    const s = JSON.parse(arg) as State;
    return s && typeof s === "object" ? s : null;
  } catch {
    return null;
  }
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : typeof e === "string" ? e : JSON.stringify(e);
}

// --- Drawing text ------------------------------------------------------------

/** A run of text with a class, by UTF-16 offsets. */
interface Run {
  start: number;
  end: number;
  cls: string;
}

/** Where each UTF-8 byte offset of a text falls in its UTF-16 string. */
function byteIndex(text: string): (b: number) => number {
  const at = new Int32Array(text.length * 3 + 2);
  let b = 0;
  for (let u = 0; u < text.length; ) {
    const cp = text.codePointAt(u)!;
    const n = cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    at[b] = u;
    b += n;
    u += cp >= 0x10000 ? 2 : 1;
  }
  at[b] = text.length;
  return (x) => (x >= b ? text.length : at[x]);
}

function tokenRuns(tokens: Token[] | null): Run[] {
  const out: Run[] = [];
  let at = 0;
  for (const t of tokens ?? []) {
    if (t.kind !== "plain") out.push({ start: at, end: at + t.text.length, cls: `tok-${t.kind}` });
    at += t.text.length;
  }
  return out;
}

/** Text drawn with layers of runs (each in order, not overlapping), every piece with the classes over it. */
function paint(into: HTMLElement, text: string, layers: Run[][]) {
  const cuts = new Set<number>([0, text.length]);
  for (const l of layers) for (const r of l) cuts.add(r.start).add(r.end);
  const at = [...cuts].filter((c) => c >= 0 && c <= text.length).sort((x, y) => x - y);
  const next = layers.map(() => 0);
  for (let k = 0; k + 1 < at.length; k++) {
    const [a, z] = [at[k], at[k + 1]];
    if (a === z) continue;
    const cls: string[] = [];
    layers.forEach((l, n) => {
      while (next[n] < l.length && l[next[n]].end <= a) next[n]++;
      const r = l[next[n]];
      if (r && r.start <= a && z <= r.end) cls.push(r.cls);
    });
    const piece = text.slice(a, z);
    into.append(cls.length ? el("span", cls.join(" "), piece) : piece);
  }
}

/** A block's text with its changed words, bold and italic (byte offsets from the engine), and its code's colours. */
function drawText(b: Block, spans: Span[] | undefined, into: HTMLElement, tokens: Token[] | null) {
  if (!spans?.length && !b.marks?.length && !tokens) {
    into.append(b.text);
    return;
  }
  const ix = byteIndex(b.text);
  const changes = (spans ?? []).filter((s) => s.kind !== "same").map((s) => ({ start: ix(s.start), end: ix(s.end), cls: s.kind === "deleted" ? "d" : "a" }));
  const marks = (b.marks ?? []).map((m) => ({ start: ix(m.start), end: ix(m.end), cls: `${m.bold ? "b" : ""}${m.italic ? " i" : ""}`.trim() }));
  paint(into, b.text, [tokenRuns(tokens), changes, marks]);
}

/**
 * A changed block's two sides as one line: the same parts once, the deleted
 * and added parts where they were. Null when the two sides' unchanged parts
 * do not pair one for one.
 */
function mergeSpans(l: Span[] | undefined, r: Span[] | undefined): { side: "l" | "r"; span: Span }[] | null {
  if (!l?.length || !r?.length) return null;
  if (l.filter((s) => s.kind === "same").length !== r.filter((s) => s.kind === "same").length) return null;
  const out: { side: "l" | "r"; span: Span }[] = [];
  let i = 0;
  let j = 0;
  while (i < l.length || j < r.length) {
    if (i < l.length && l[i].kind === "deleted") out.push({ side: "l", span: l[i++] });
    else if (j < r.length && r[j].kind === "added") out.push({ side: "r", span: r[j++] });
    else if (i < l.length && j < r.length) {
      out.push({ side: "r", span: r[j] });
      i++;
      j++;
    } else return null;
  }
  return out;
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function drawMerged(left: string, right: string, parts: { side: "l" | "r"; span: Span }[], into: HTMLElement, highlight: ((text: string) => Token[] | null) | null) {
  const lb = encoder.encode(left);
  const rb = encoder.encode(right);
  let text = "";
  const changes: Run[] = [];
  for (const p of parts) {
    const piece = decoder.decode((p.side === "l" ? lb : rb).subarray(p.span.start, p.span.end));
    if (p.span.kind !== "same") changes.push({ start: text.length, end: text.length + piece.length, cls: p.span.kind === "deleted" ? "d" : "a" });
    text += piece;
  }
  paint(into, text, [tokenRuns(highlight?.(text) ?? null), changes]);
}

// --- The page -----------------------------------------------------------------

/** Compare about a file, opened from its menu: its versions offered first. */
export function mountPage(element: HTMLElement, ctx: FilePageContext): ViewerHandle {
  return mountCompare(element, ctx, ctx.file);
}

/** Compare on its own: a file picked on each side, from two panels. */
export function mountTwo(element: HTMLElement, ctx: PageContext): ViewerHandle {
  return mountCompare(element, ctx, null);
}

function mountCompare(element: HTMLElement, ctx: PageContext, file: FileRef | null): ViewerHandle {
  const w = words(ctx.locale);
  const root = el("div", "cmp");
  root.tabIndex = -1;
  const style = el("style");
  style.textContent = STYLES;
  element.append(style, root);
  const theme = () => root.classList.toggle("dark", ctx.theme() === "dark");
  theme();
  const offTheme = ctx.onThemeChange(theme);
  let state = parse(ctx.arg);
  let gone = false;
  let run = 0;
  let keys: ((e: KeyboardEvent) => void) | null = null;
  const save = () => ctx.setArg(state ? JSON.stringify(state) : null);
  const fmtDate = (ms: number) => (ms ? new Date(ms).toLocaleString(ctx.locale) : "");

  const render = () => {
    run++;
    root.replaceChildren();
    if (keys) root.removeEventListener("keydown", keys);
    keys = null;
    const two = state && pairOf(state);
    if (state && two) void showCompare(state, two, run, false);
    else if (file) showPicker(file, run);
    else showPanels(run);
  };

  /** The two files to compare, once both are known. */
  function pairOf(s: State): [string, string] | null {
    if (file) return s.with ? [file.path, s.with] : null;
    return s.a && s.b && s.open ? [s.a, s.b] : null;
  }

  /** Back to choosing: about a file, its versions; on its own, the two panels as they were. */
  const back = (s: State) => {
    state = file ? null : { ...s, open: false, left: undefined };
    save();
    render();
  };

  const choose = (path: string) => {
    state = { with: path, view: state?.view };
    save();
    render();
  };

  // --- The picker ----------------------------------------------------------

  function showPicker(file: FileRef, me: number) {
    const pick = el("div", "cmp-pick");
    pick.append(el("h2", undefined, w.pickTitle(file.name)));
    const tools = el("div", "cmp-row-tools");
    const search = el("input");
    search.type = "search";
    search.placeholder = w.filter;
    const browse = el("button", "cmp-button", w.browse);
    browse.onclick = async () => {
      const p = await ctx.pickFile(familyOf(file.ext));
      if (p) choose(p);
    };
    tools.append(search, browse);
    const likely = el("div");
    const similarHead = el("h3", undefined, w.similar);
    const similar = el("div");
    const othersHead = el("h3", undefined, w.others);
    const others = el("div");
    similarHead.hidden = true;
    othersHead.hidden = true;
    pick.append(tools, el("h3", undefined, w.likely), likely, similarHead, similar, othersHead, others);
    root.append(pick);

    const list = (vs: Version[]) => {
      const l = el("div", "cmp-list");
      for (const v of vs) {
        const b = el("button", "cmp-item");
        const name = el("span", "cmp-name", baseName(v.path));
        if (v.same) name.append(el("span", "cmp-tag", w.identical));
        b.append(name, el("span", "cmp-when", fmtDate(v.modified)), el("span", "cmp-where", dirName(v.path)));
        b.title = v.path;
        b.onclick = () => choose(v.path);
        l.append(b);
      }
      return l;
    };
    const load = async (query: string | null) => {
      try {
        const vs = await ctx.pro!.invoke<Version[]>("pro_compare_versions", { path: file.path, query });
        if (gone || me !== run) return;
        if (query === null) {
          const ls = vs.filter((v) => v.likely);
          likely.replaceChildren(ls.length ? list(ls) : el("div", "cmp-muted", w.noLikely));
          const ss = vs.filter((v) => v.similar);
          similarHead.hidden = !ss.length;
          similar.replaceChildren(...(ss.length ? [el("div", "cmp-muted", w.similarHint), list(ss)] : []));
        } else {
          const os = vs.filter((v) => !v.likely && !v.similar);
          othersHead.hidden = false;
          others.replaceChildren(os.length ? list(os) : el("div", "cmp-muted", w.noneFound));
        }
      } catch (e) {
        if (!gone && me === run) likely.replaceChildren(el("div", "cmp-muted", w.failed(errorText(e))));
      }
    };
    void load(null);
    let timer = 0;
    search.oninput = () => {
      window.clearTimeout(timer);
      const q = search.value.trim();
      if (!q) {
        othersHead.hidden = true;
        others.replaceChildren();
        return;
      }
      timer = window.setTimeout(() => void load(q), 200);
    };
    search.focus();
  }

  // --- Two panels, a file picked on each -------------------------------------

  function showPanels(me: number) {
    const s: State = state ?? {};
    const chosen: [string | null, string | null] = [s.a ?? null, s.b ?? null];
    const dirs: [string | null, string | null] = s.dirs ?? [null, null];
    const keep = () => {
      state = { ...s, a: chosen[0] ?? undefined, b: chosen[1] ?? undefined, dirs: [dirs[0], dirs[1]], open: false };
      save();
    };
    const wrap = el("div", "cmp-two-page");
    wrap.append(el("h2", undefined, w.twoTitle), el("div", "cmp-muted", w.twoHint));
    const panes = el("div", "cmp-two");
    const foot = el("div", "cmp-row-tools cmp-two-foot");
    const go = el("button", "cmp-button cmp-go", w.compareButton);
    const why = el("span", "cmp-muted");
    foot.append(go, why);
    wrap.append(panes, foot);
    root.append(wrap);

    const extOf = (p: string) => {
      const n = baseName(p);
      const d = n.lastIndexOf(".");
      return d > 0 ? n.slice(d + 1).toLowerCase() : "";
    };
    // Word's lock files (~$paper.docx) are not documents.
    const comparable = (p: string) => EXTENSIONS.includes(extOf(p)) && !baseName(p).startsWith("~$");
    const sameKind = (x: string, y: string) => familyOf(extOf(x)) === familyOf(extOf(y));
    const refreshFoot = () => {
      const [x, y] = chosen;
      go.disabled = !(x && y && sameKind(x, y) && x.toLowerCase() !== y.toLowerCase());
      why.textContent = !x || !y ? w.pickBoth : x.toLowerCase() === y.toLowerCase() ? w.sameFile : !sameKind(x, y) ? w.notSameKind : "";
      panels.forEach((p) => p.refresh());
    };
    const compare = () => {
      if (go.disabled) return;
      state = { ...s, a: chosen[0]!, b: chosen[1]!, dirs: [dirs[0], dirs[1]], open: true, left: undefined };
      save();
      render();
    };
    go.onclick = compare;

    const panel = (side: 0 | 1) => {
      const box = el("div", "cmp-panel");
      const head = el("div", "cmp-panel-head");
      const label = el("b", undefined, side === 0 ? w.leftFile : w.rightFile);
      const pickedName = el("span", "cmp-picked");
      head.append(label, pickedName);
      const nav = el("div", "cmp-row-tools");
      const up = el("button", "cmp-button", "↑");
      up.title = w.up;
      const where = el("div", "cmp-crumbs");
      const browse = el("button", "cmp-button", w.browse);
      nav.append(up, where, browse);
      const filter = el("input");
      filter.type = "search";
      filter.placeholder = w.filterFolder;
      const list = el("div", "cmp-list cmp-files-list");
      box.append(head, nav, filter, list);
      let entries: DirEntry[] = [];

      const showPicked = () => {
        const p = chosen[side];
        pickedName.textContent = p ? baseName(p) : w.noneChosen;
        pickedName.title = p ?? "";
        pickedName.classList.toggle("cmp-muted", !p);
      };
      const pick = (p: string) => {
        chosen[side] = p;
        keep();
        showPicked();
        refreshFoot();
      };
      const draw = () => {
        const q = filter.value.trim().toLowerCase();
        const other = chosen[side === 0 ? 1 : 0];
        list.replaceChildren();
        if (dirs[side] === null) {
          // The project's folders to start from.
          for (const f of ctx.folders) {
            const b = el("button", "cmp-item cmp-entry");
            b.append(el("span", "cmp-name", `▸ ${baseName(f) || f}`), el("span", "cmp-where", f));
            b.onclick = () => go_(f);
            list.append(b);
          }
          if (!ctx.folders.length) list.append(el("div", "cmp-muted cmp-pad", w.noFolders));
          return;
        }
        const shown = entries.filter((e) => !q || e.name.toLowerCase().includes(q));
        for (const e of shown) {
          const b = el("button", "cmp-item cmp-entry");
          b.title = e.path;
          if (e.dir) {
            b.append(el("span", "cmp-name", `▸ ${e.name}`));
            b.onclick = () => go_(e.path);
          } else {
            const ok = comparable(e.path) && (!other || sameKind(e.path, other));
            b.disabled = !ok;
            if (!ok) b.title = comparable(e.path) ? w.notSameKind : w.cannotCompare;
            const name = el("span", "cmp-name", e.name);
            if (e.cloud) name.append(el("span", "cmp-tag", "☁"));
            b.append(name, el("span", "cmp-when", e.modified ? fmtDate(e.modified) : ""));
            b.classList.toggle("on", chosen[side]?.toLowerCase() === e.path.toLowerCase());
            b.onclick = () => pick(e.path);
            b.ondblclick = () => {
              pick(e.path);
              compare();
            };
          }
          list.append(b);
        }
        if (!shown.length) list.append(el("div", "cmp-muted cmp-pad", w.emptyFolder));
      };
      const crumbs = () => {
        where.replaceChildren();
        const d = dirs[side];
        if (d === null) {
          where.append(el("span", "cmp-muted", w.projectFolders));
          up.disabled = true;
          return;
        }
        up.disabled = false;
        const sep = d.includes("\\") ? "\\" : "/";
        // Inside a project folder, the path from that folder; elsewhere, all of it.
        const home = ctx.folders.find((f) => d.toLowerCase() === f.toLowerCase() || d.toLowerCase().startsWith(f.toLowerCase().replace(/[\\/]$/, "") + sep));
        const steps: { name: string; to: string }[] = [];
        if (home) {
          steps.push({ name: baseName(home.replace(/[\\/]$/, "")) || home, to: home });
          let at = home.replace(/[\\/]$/, "");
          for (const part of d.slice(at.length).split(/[\\/]/).filter(Boolean)) {
            at += sep + part;
            steps.push({ name: part, to: at });
          }
        } else {
          const parts = d.split(/[\\/]/).filter(Boolean);
          const lead = d.startsWith("\\\\") ? "\\\\" : d.startsWith("/") ? "/" : "";
          parts.forEach((part, i) => steps.push({ name: part, to: lead + parts.slice(0, i + 1).join(sep) + (i === 0 && /^[A-Za-z]:$/.test(part) ? sep : "") }));
        }
        steps.forEach((s, i) => {
          if (i) where.append(el("span", "cmp-muted", " › "));
          const c = el("button", "cmp-crumb", s.name);
          c.title = s.to;
          c.onclick = () => go_(s.to);
          where.append(c);
        });
        where.title = d;
      };
      async function go_(d: string | null) {
        dirs[side] = d;
        keep();
        filter.value = "";
        crumbs();
        if (d === null) {
          entries = [];
          draw();
          return;
        }
        try {
          const es = await ctx.listDir(d);
          if (gone || me !== run || dirs[side] !== d) return;
          entries = es.sort((x, y) => Number(y.dir) - Number(x.dir) || x.name.localeCompare(y.name, undefined, { numeric: true, sensitivity: "base" }));
        } catch (e) {
          entries = [];
          list.replaceChildren(el("div", "cmp-muted cmp-pad", w.failed(errorText(e))));
          return;
        }
        draw();
      }
      up.onclick = () => {
        const d = dirs[side];
        if (d === null) return;
        // Above a project folder, the project's folders again; else the folder above.
        if (ctx.folders.some((f) => f.toLowerCase() === d.toLowerCase()) || /^[A-Za-z]:[\\/]?$/.test(d)) return void go_(null);
        const parent = dirName(d);
        void go_(parent && parent !== d ? (/^[A-Za-z]:$/.test(parent) ? parent + "\\" : parent) : null);
      };
      browse.onclick = async () => {
        const other = chosen[side === 0 ? 1 : 0];
        const p = await ctx.pickFile(other ? familyOf(extOf(other)) : EXTENSIONS);
        if (!p) return;
        pick(p);
        void go_(dirName(p) || null);
      };
      filter.oninput = draw;
      showPicked();
      void go_(dirs[side] ?? (chosen[side] ? dirName(chosen[side]!) : null));
      return { box, refresh: draw };
    };
    const panels = [panel(0), panel(1)];
    panes.append(panels[0].box, panels[1].box);
    refreshFoot();
  }

  // --- The comparison -------------------------------------------------------

  async function showCompare(s: State, [p1, p2]: [string, string], me: number, allowDownload: boolean) {
    const [a, b] = s.left ? [s.left, s.left === p2 ? p1 : p2] : [p1, p2];
    root.append(el("div", "cmp-empty", w.reading));
    let pair: Pair;
    try {
      pair = await ctx.pro!.invoke<Pair>("pro_compare", {
        a,
        b,
        options: { ignoreSpace: !!s.space, ignoreCase: !!s.case, hideComments: !!s.comments },
        // About a file, the older on the left; two files picked on their own stay where they were put.
        olderFirst: !!file && !s.left,
        allowDownload,
      });
    } catch (e) {
      if (gone || me !== run) return;
      root.replaceChildren();
      const box = el("div", "cmp-pick");
      const again = el("button", "cmp-button", file ? w.changeFile : w.changeFiles);
      again.onclick = () => back(s);
      const why = errorText(e);
      // A file only in the cloud is downloaded only when asked to.
      const cloud = /^cloud-only: (.*)$/.exec(why);
      const tools = el("div", "cmp-row-tools");
      box.append(el("div", undefined, cloud ? w.cloudOnly(baseName(cloud[1])) : w.failed(why)), tools);
      if (cloud) {
        const download = el("button", "cmp-button", w.download);
        download.onclick = () => {
          root.replaceChildren();
          void showCompare(s, [p1, p2], me, true);
        };
        tools.append(download);
      }
      tools.append(again);
      root.append(box);
      return;
    }
    if (gone || me !== run) return;
    root.replaceChildren();
    drawCompare(s, pair, w, me);
  }

  function drawCompare(s: State, pair: Pair, w: Words, me: number) {
    const one = s.view === "one";
    const code = pair.family === "code";
    const language = code ? ctx.languageOf(pair.rightPath) : "plain";
    const hl = code && language !== "plain" ? (text: string) => ctx.highlight(text, language)?.[0] ?? null : null;
    const leftBlocks: Record<number, Block> = { ...pair.left };
    const rightBlocks: Record<number, Block> = { ...pair.right };

    // Changes, gathered into runs of rows next to one another. Every changed row is sent.
    const changed = (r: Row) => r.change !== "same" && r.change !== "format";
    const changedAt = new Set<number>();
    for (const it of pair.items) if ("row" in it && changed(it.row)) changedAt.add(it.i);
    const hunks = [...changedAt].sort((x, y) => x - y).filter((i) => !changedAt.has(i - 1));
    let at = -1;

    // The toolbar.
    const bar = el("div", "cmp-bar");
    const seg = el("div", "cmp-seg");
    for (const [v, label] of [
      ["side", w.sideBySide],
      ["one", w.oneColumn],
    ] as const) {
      const btn = el("button", (s.view ?? "side") === v ? "on" : undefined, label);
      btn.onclick = () => {
        state = { ...s, view: v };
        save();
        render();
      };
      seg.append(btn);
    }
    const prev = el("button", "cmp-button", "↑");
    const next = el("button", "cmp-button", "↓");
    prev.title = `${w.prev} (Shift+F7)`;
    next.title = `${w.next} (F7)`;
    const count = el("span", "cmp-count");
    const showCount = () => {
      count.textContent = !hunks.length ? w.same : at < 0 ? w.counts(pair.counts) : `${w.of(at + 1, hunks.length)} · ${w.counts(pair.counts)}`;
      prev.disabled = at <= 0;
      next.disabled = at >= hunks.length - 1;
    };
    const check = (label: string, on: boolean, set: (v: boolean) => State) => {
      const l = el("label", "cmp-check");
      const c = el("input");
      c.type = "checkbox";
      c.checked = on;
      c.onchange = () => {
        state = set(c.checked);
        save();
        render();
      };
      l.append(c, label);
      return l;
    };
    const swap = el("button", "cmp-button", `⇄ ${w.swap}`);
    swap.onclick = () => {
      state = { ...s, left: pair.rightPath };
      save();
      render();
    };
    const change = el("button", "cmp-button", file ? w.changeFile : w.changeFiles);
    change.onclick = () => back(s);
    bar.append(seg, prev, next, count, el("span", "cmp-spacer"), check(w.ignoreSpace, !!s.space, (v) => ({ ...s, space: v })), check(w.ignoreCase, !!s.case, (v) => ({ ...s, case: v })));
    if (pair.family !== "code") bar.append(check(w.hideComments, !!s.comments, (v) => ({ ...s, comments: v })));
    bar.append(swap, change);
    root.append(bar);

    // Which file is which.
    const files = el("div", one ? "cmp-files one" : "cmp-files");
    const fileLine = (path: string, when: number, sign: string) => {
      const d = el("div");
      d.title = path;
      d.append(`${sign} `, el("b", undefined, baseName(path)), el("span", "cmp-muted", `  ${dirName(path)} · ${w.modified(fmtDate(when))}`));
      return d;
    };
    files.append(fileLine(pair.leftPath, pair.leftModified, one ? "−" : ""), fileLine(pair.rightPath, pair.rightModified, one ? "+" : ""));
    root.append(files);
    for (const n of pair.notes) {
      const text = { "tracked-left": w.trackedLeft, "tracked-right": w.trackedRight, large: w.large, timeout: w.timeout }[n];
      root.append(el("div", "cmp-note", text));
    }
    for (const [enc, path] of [
      [pair.leftEncoding, pair.leftPath],
      [pair.rightEncoding, pair.rightPath],
    ] as const) {
      if (enc) root.append(el("div", "cmp-note", w.encoding(baseName(path), enc)));
    }

    const body = el("div", "cmp-body");
    root.append(body);
    if (!hunks.length && !pair.items.some((it) => "row" in it && it.row.change === "format")) {
      body.append(el("div", "cmp-empty", w.same));
    }
    const grid = el("div", `cmp-grid${one ? " one" : ""}${code ? " code" : ""}`);
    body.append(grid);

    // Where each row is drawn, to go to a change or a moved block's other end.
    const cellsOf = new Map<number, HTMLElement[]>();

    const decorate = (b: Block, cell: HTMLElement) => {
      if (b.kind === "heading") cell.classList.add(`h${Math.min(4, b.level ?? 1)}`);
      if (b.kind === "comment" || b.kind === "remark") cell.classList.add("comment");
      const tag =
        b.kind === "cell" ? w.cell(b.table ?? 0, b.row ?? 0, b.col ?? 0) : b.kind === "footnote" ? w.footnote(b.n ?? 0) : b.kind === "endnote" ? w.endnote(b.n ?? 0) : b.kind === "remark" ? w.remark(b.n ?? 0) : b.kind === "item" && pair.family === "docx" ? "•" : null;
      if (tag) cell.append(el("span", "cmp-kind", tag));
    };
    const textCell = (b: Block | null, spans: Span[] | undefined, cls: string, r: Row, i: number) => {
      const c = el("div", `cmp-cell ${cls}`);
      if (!b) return c;
      decorate(b, c);
      drawText(b, spans, c, hl && b.kind !== "comment" ? hl(b.text) : null);
      if (r.change === "format") {
        c.classList.add("fmt");
        c.title = w.format;
      }
      if (r.change === "moved" && r.moved !== undefined) {
        const link = el("button", "cmp-movelink", `${w.moved} ${r.moved > i ? "↓" : "↑"}`);
        link.title = w.movedHint;
        link.onclick = () => goTo(r.moved!);
        c.append(link);
      }
      return c;
    };
    const num = (n: number | null, cls = "") => el("div", `cmp-num ${cls}`, n === null ? "" : String(n + 1));

    /** A row's cells, kept by its number. */
    const rowCells = (i: number, r: Row): HTMLElement[] => {
      const L = r.left === null ? null : (leftBlocks[r.left] ?? null);
      const R = r.right === null ? null : (rightBlocks[r.right] ?? null);
      const cells: HTMLElement[] = [];
      if (!one) {
        const lc = r.change === "changed" || r.change === "deleted" ? "del" : r.change === "moved" ? (L ? "mov" : "gap") : L ? "" : "gap";
        const rc = r.change === "changed" || r.change === "added" ? "add" : r.change === "moved" ? (R ? "mov" : "gap") : R ? "" : "gap";
        cells.push(num(r.left), textCell(L, r.spansLeft, lc, r, i), num(r.right, "r"), textCell(R, r.spansRight, rc, r, i));
      } else {
        const line = (n: number | null, sign: string, cell: HTMLElement) => cells.push(num(n), el("div", "cmp-sign", sign), cell);
        const merged = r.change === "changed" && L && R ? mergeSpans(r.spansLeft, r.spansRight) : null;
        if (merged && L && R) {
          const c = el("div", "cmp-cell");
          decorate(R, c);
          drawMerged(L.text, R.text, merged, c, hl);
          line(r.right, "~", c);
        } else if (r.change === "changed") {
          line(r.left, "−", textCell(L, r.spansLeft, "del", r, i));
          line(r.right, "+", textCell(R, r.spansRight, "add", r, i));
        } else if (r.change === "deleted") line(r.left, "−", textCell(L, r.spansLeft, "del", r, i));
        else if (r.change === "added") line(r.right, "+", textCell(R, r.spansRight, "add", r, i));
        else if (r.change === "moved") line(L ? r.left : r.right, L ? "↷" : "↶", textCell(L ?? R, L ? r.spansLeft : r.spansRight, "mov", r, i));
        else line(r.right, " ", textCell(R, undefined, "", r, i));
      }
      cellsOf.set(i, cells);
      return cells;
    };

    /** A fold's button; opening it asks for its rows, a few thousand at a time. */
    const foldButton = (from: number, to: number) => {
      const btn = el("button", "cmp-fold", w.showUnchanged(to - from));
      btn.onclick = async () => {
        btn.disabled = true;
        const upto = Math.min(to, from + FOLD_ROWS);
        const v = await ctx.pro!.invoke<View | null>("pro_compare_rows", { id: pair.id, from, to: upto });
        if (gone || me !== run) return;
        // No longer kept (eight comparisons later): compare again.
        if (!v) return render();
        Object.assign(leftBlocks, v.left);
        Object.assign(rightBlocks, v.right);
        const nodes: Node[] = [];
        for (const it of v.items) if ("row" in it) nodes.push(...rowCells(it.i, it.row));
        if (upto < to) nodes.push(foldButton(upto, to));
        btn.replaceWith(...nodes);
      };
      return btn;
    };

    // The items, a few thousand at a time.
    let more: HTMLButtonElement | null = null;
    const drawFrom = (start: number) => {
      let k = start;
      for (; k < pair.items.length && k < start + FIRST_ITEMS; k++) {
        const it = pair.items[k];
        if ("row" in it) grid.append(...rowCells(it.i, it.row));
        else grid.append(foldButton(it.fold[0], it.fold[1]));
      }
      more = null;
      if (k < pair.items.length) {
        const btn = el("button", "cmp-fold", w.showMore(pair.items.length - k));
        btn.onclick = () => {
          btn.remove();
          drawFrom(k);
        };
        grid.append(btn);
        more = btn;
      }
    };
    drawFrom(0);

    function goTo(row: number) {
      // A change not drawn yet: draw the items after those drawn until it is.
      while (!cellsOf.has(row) && more) more.click();
      const cells = cellsOf.get(row);
      if (!cells) return;
      root.querySelectorAll(".cmp-current").forEach((e) => e.classList.remove("cmp-current"));
      for (const c of cells) c.classList.add("cmp-current");
      cells[1]?.scrollIntoView({ block: "center" });
    }
    const step = (d: number) => {
      if (!hunks.length) return;
      at = Math.max(0, Math.min(hunks.length - 1, at + d));
      goTo(hunks[at]);
      showCount();
    };
    prev.onclick = () => step(-1);
    next.onclick = () => step(1);
    keys = (e: KeyboardEvent) => {
      if (e.key === "F7") {
        e.preventDefault();
        step(e.shiftKey ? -1 : 1);
      }
    };
    root.addEventListener("keydown", keys);
    showCount();
    root.focus({ preventScroll: true });
  }

  render();
  return {
    dispose() {
      gone = true;
      offTheme();
      element.replaceChildren();
    },
  };
}
