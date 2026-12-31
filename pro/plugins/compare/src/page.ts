// Compare's page: first a picker of the file's other versions, then the two
// files side by side or in one column, run by the engine in pro/compare.
// The page is sent the rows of changes and a few either side; a fold's rows
// are asked for when it is opened, so a large file costs only what is drawn.

import type { FilePageContext, FileRef, PageContext, Token, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { words, type Words } from "./words.ts";
import { drawData, type DataPair, type DataState, DEFAULT_TOLERANCE } from "./data.ts";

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
  leftRev: Commit | null;
  rightRev: Commit | null;
  leftEmpty: boolean;
  rightEmpty: boolean;
}
/** A commit (src-tauri/src/git.rs). `path` is the file's path in it, relative to the repository. */
interface Commit {
  id: string;
  short: string;
  time: number;
  author: string;
  summary: string;
  path: string;
}
interface FileHistory {
  inRepo: boolean;
  uncommitted: boolean;
  commits: Commit[];
  next: string | null;
}
interface RepoRefs {
  work: string;
  name: string;
  refs: { tags: { name: string; commit: Commit }[]; recent: Commit[] };
}
interface FileChange {
  path: string;
  kind: "added" | "modified" | "deleted" | "renamed";
  from: string | null;
}

/** One side of a comparison: a file, as it is or at a commit (by its path then), or nothing. */
interface Side {
  path: string;
  rev?: string;
  revPath?: string;
  short?: string;
  empty?: boolean;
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
 * What the tab keeps. About a file: the other file, or a version of either
 * (`withRev`, at the commit's path `withRevPath`). Two files picked on their
 * own: each side's file and version, and whether they are compared yet; or,
 * for *Changes since…*, the repository and commit, and the change compared.
 * Then the sides as swapped (`order`), and the view.
 */
interface State {
  with?: string;
  withRev?: string;
  withRevPath?: string;
  withShort?: string;
  a?: string;
  b?: string;
  revs?: [Side | null, Side | null];
  mode?: "two" | "since";
  since?: { work: string; rev: string; label: string };
  open?: boolean;
  order?: [Side, Side];
  view?: "side" | "one";
  space?: boolean;
  case?: boolean;
  comments?: boolean;
  /** Two datasets: how they are compared. */
  data?: DataState;
  /** Two CSV or TSV files compared as text rather than as data. */
  asText?: boolean;
}

// The kinds of file compared with one another (pro/compare/src/read.rs).
const TEX = ["tex", "sty", "cls"];
const DOCX = ["docx", "docm"];
export const CODE = [
  "do", "ado", "py", "r", "sql", "ipynb", "jl", "sas", "m", "sh", "ps1", "md", "txt", "bib", "json", "yaml", "yml", "toml", "log", "rmd", "qmd",
  "js", "ts", "c", "cpp", "h", "java", "go", "rs", "bat", "cfg", "ini", "xml", "html", "css",
];
/** Datasets, compared by their columns and rows; CSV and TSV can be compared as text too. */
export const DATA = [
  "csv", "tsv", "tab", "parquet", "pq", "jsonl", "ndjson", "dta", "sav", "zsav", "xlsx", "xlsm", "xls", "xlsb", "ods", "feather", "arrow", "ipc", "sas7bdat", "xpt", "xport", "rds", "rdata", "rda",
];
const DELIMITED = ["csv", "tsv", "tab"];
export const EXTENSIONS = [...CODE, ...TEX, ...DOCX, ...DATA];

function familyOf(ext: string): string[] {
  return TEX.includes(ext) ? TEX : DOCX.includes(ext) ? DOCX : DATA.includes(ext) ? DATA : CODE;
}

function extOf(p: string): string {
  const n = baseName(p);
  const d = n.lastIndexOf(".");
  return d > 0 ? n.slice(d + 1).toLowerCase() : "";
}

/** A dataset, compared by its columns and rows. */
function isData(p: string): boolean {
  return DATA.includes(extOf(p));
}

/** A dataset with no versions in Git: CSV and TSV are text there, and are compared as text at a commit. */
function noHistory(p: string): boolean {
  return isData(p) && !DELIMITED.includes(extOf(p));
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
  const label = (x: Side) => `${baseName(x.path)}${x.short ? ` @ ${x.short}` : ""}`;
  if (name !== null) return s?.with ? `${name} ↔ ${baseName(s.with)}${s.withShort ? ` @ ${s.withShort}` : ""}` : `${w.title} · ${name}`;
  if (s?.open && s.order) return `${label(s.order[0])} ↔ ${label(s.order[1])}`;
  return s?.a && s.b && s.open ? `${label({ path: s.a, ...(s.revs?.[0] ?? {}) })} ↔ ${label({ path: s.b, ...(s.revs?.[1] ?? {}) })}` : w.title;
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

  // The side bar's trees drawn in the panels, let go before the page is drawn again.
  let trees: { dispose(): void }[] = [];
  // Comparisons this page shows, kept by the app for their rows; let go when it is drawn again or closed.
  let shown: { text: number[]; data: number[] } = { text: [], data: [] };
  const forgetShown = () => {
    if (shown.text.length || shown.data.length) void ctx.pro!.invoke("pro_compare_forget", shown).catch(() => {});
    shown = { text: [], data: [] };
  };
  const render = () => {
    run++;
    stopData();
    forgetShown();
    trees.forEach((t) => t.dispose());
    trees = [];
    root.replaceChildren();
    if (keys) root.removeEventListener("keydown", keys);
    keys = null;
    const two = state && sidesOf(state);
    if (state && two) void showCompare(state, two, run, false);
    else if (file) showPicker(file, run);
    else if (state?.mode === "since") showSince(run);
    else showPanels(run);
  };

  /** The two sides to compare, once both are known. */
  function sidesOf(s: State): [Side, Side] | null {
    if (file) {
      if (!s.with) return null;
      return s.order ?? [{ path: file.path }, { path: s.with, rev: s.withRev, revPath: s.withRevPath, short: s.withShort }];
    }
    if (!s.open) return null;
    if (s.order) return s.order;
    return s.a && s.b ? [{ path: s.a, ...(s.revs?.[0] ?? {}) }, { path: s.b, ...(s.revs?.[1] ?? {}) }] : null;
  }

  /** Back to choosing: about a file, its versions; on its own, the panels (or the changes) as they were. */
  const back = (s: State) => {
    state = file ? null : { ...s, open: false, order: undefined };
    save();
    render();
  };

  /** About a file: compare it with another file, or with a version (`rev`) of `path` (itself, or its name then). */
  const choose = (path: string, rev?: Commit | "HEAD") => {
    const v = rev === "HEAD" ? { withRev: "HEAD", withShort: "HEAD" } : rev ? { withRev: rev.id, withRevPath: rev.path, withShort: rev.short } : {};
    state = { with: path, view: state?.view, ...v };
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
    // Its history in Git, when it is in a repository of the project.
    const historyHead = el("h3", undefined, w.history);
    const historyBox = el("div");
    historyHead.hidden = true;
    pick.append(tools, historyHead, historyBox, el("h3", undefined, w.likely), likely, similarHead, similar, othersHead, others);
    root.append(pick);

    const openable = !DOCX.includes(file.ext) && !noHistory(file.path);
    const commitRow = (c: Commit) => {
      const row = el("div", "cmp-item cmp-commit");
      row.tabIndex = 0;
      const name = el("span", "cmp-name");
      name.append(el("code", "cmp-hash", c.short), ` ${c.summary}`);
      const right = el("span", "cmp-when");
      right.append(`${c.author} · ${fmtDate(c.time)}`);
      if (openable) {
        const openBtn = el("button", "cmp-link", w.openVersion);
        openBtn.title = w.openVersionHint;
        openBtn.onclick = (e) => {
          e.stopPropagation();
          ctx.openFileAt?.(file.path, { rev: c.id, revPath: c.path, short: c.short, time: c.time, summary: c.summary });
        };
        right.append(" ", openBtn);
      }
      row.append(name, right);
      // Before a rename, its name then.
      if (c.path && !file.path.replace(/\\/g, "/").toLowerCase().endsWith(`/${c.path.toLowerCase()}`)) {
        row.append(el("span", "cmp-where", w.wasNamed(c.path)));
      }
      row.title = c.id;
      row.onclick = () => choose(file.path, c);
      row.onkeydown = (e) => e.key === "Enter" && choose(file.path, c);
      return row;
    };
    const loadHistory = async (after: string | null, into: HTMLElement | null) => {
      try {
        const h = await ctx.pro!.invoke<FileHistory>("pro_compare_history", { path: file.path, after });
        if (gone || me !== run || !h.inRepo) return;
        let l = into;
        if (!l) {
          historyHead.hidden = false;
          if (!h.commits.length) return void historyBox.replaceChildren(el("div", "cmp-muted", w.notCommitted));
          l = el("div", "cmp-list");
          historyBox.replaceChildren(l);
          if (h.uncommitted) {
            const now = el("button", "cmp-item cmp-uncommitted");
            now.append(el("span", "cmp-name", w.uncommitted), el("span", "cmp-when", w.uncommittedHint));
            now.onclick = () => choose(file.path, "HEAD");
            l.append(now);
          }
        }
        for (const c of h.commits) l.append(commitRow(c));
        if (h.next) {
          const more = el("button", "cmp-fold", w.showOlder);
          more.onclick = () => {
            more.remove();
            void loadHistory(h.next, l);
          };
          l.append(more);
        }
      } catch {
        // Without Git, the picker is as it was.
      }
    };
    // A dataset is compared as it is now, not at a commit; CSV and TSV, as text, at one too.
    if (!noHistory(file.path)) void loadHistory(null, null);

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
        // What was searched for is no longer what the box says: a newer search is on its way, or none is wanted.
        if (query !== null && search.value.trim() !== query) return;
        if (query === null) {
          const ls = vs.filter((v) => v.likely);
          likely.replaceChildren(ls.length ? list(ls) : el("div", "cmp-muted", w.noLikely));
          const ss = vs.filter((v) => v.similar);
          similarHead.hidden = !ss.length;
          similar.replaceChildren(...(ss.length ? [list(ss)] : []));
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

  /** The switch between two files and the changes since a commit. */
  function modes(s: State, on: "two" | "since") {
    const seg = el("div", "cmp-seg cmp-modes");
    for (const [m, label] of [
      ["two", w.twoFiles],
      ["since", w.changesSince],
    ] as const) {
      const b = el("button", m === on ? "on" : undefined, label);
      b.onclick = () => {
        if (m === on) return;
        state = { ...s, mode: m, open: false, order: undefined };
        save();
        render();
      };
      seg.append(b);
    }
    return seg;
  }

  function showPanels(me: number) {
    const s: State = state ?? {};
    const chosen: [string | null, string | null] = [s.a ?? null, s.b ?? null];
    const revs: [Side | null, Side | null] = s.revs ?? [null, null];
    const keep = () => {
      state = { ...s, a: chosen[0] ?? undefined, b: chosen[1] ?? undefined, revs: [revs[0], revs[1]], open: false };
      save();
    };
    const wrap = el("div", "cmp-two-page");
    const top = el("div", "cmp-row-tools");
    top.append(el("h2", undefined, w.twoTitle), el("span", "cmp-spacer"), modes(s, "two"));
    wrap.append(top);
    const panes = el("div", "cmp-two");
    const foot = el("div", "cmp-row-tools cmp-two-foot");
    const go = el("button", "cmp-button cmp-go", w.compareButton);
    const why = el("span", "cmp-muted");
    foot.append(go, why);
    wrap.append(panes, foot);
    root.append(wrap);

    // Word's lock files (~$paper.docx) are not documents.
    const comparable = (p: string) => EXTENSIONS.includes(extOf(p)) && !baseName(p).startsWith("~$");
    const sameKind = (x: string, y: string) => familyOf(extOf(x)) === familyOf(extOf(y));
    const refreshFoot = () => {
      const [x, y] = chosen;
      // The same file is fine as two versions of it.
      const same = !!x && !!y && x.toLowerCase() === y.toLowerCase() && (revs[0]?.rev ?? "") === (revs[1]?.rev ?? "");
      go.disabled = !(x && y && sameKind(x, y) && !same);
      why.textContent = !x || !y ? w.pickBoth : same ? w.sameFile : !sameKind(x, y) ? w.notSameKind : "";
      panels.forEach((p) => p.refresh());
    };
    const compare = () => {
      if (go.disabled) return;
      state = { ...s, a: chosen[0]!, b: chosen[1]!, revs: [revs[0], revs[1]], open: true, order: undefined };
      save();
      render();
    };
    go.onclick = compare;

    /** A panel as the side bar is: the project's folders as a tree, a click picking a file, a double click comparing. */
    function treePanel(side: 0 | 1) {
      const box = el("div", "cmp-panel");
      const head = el("div", "cmp-panel-head");
      const pickedName = el("span", "cmp-picked");
      const browse = el("button", "cmp-button", w.browse);
      head.append(el("b", undefined, side === 0 ? w.leftFile : w.rightFile), pickedName, el("span", "cmp-spacer"), browse);
      const where = el("div", "cmp-tree");
      // Which version of the picked file: as it is now, or at one of its commits.
      const version = el("div", "cmp-row-tools cmp-version");
      const select = el("select");
      version.append(el("span", "cmp-muted", w.version), select);
      version.hidden = true;
      box.append(head, where, version);
      let history: Commit[] = [];
      let next: string | null = null;
      const fillVersions = () => {
        select.replaceChildren();
        const now = el("option", undefined, w.versionNow);
        now.value = "";
        select.append(now);
        history.forEach((c, i) => {
          const o = el("option", undefined, `${c.short} · ${fmtDate(c.time)} · ${c.summary}`);
          o.value = String(i);
          select.append(o);
        });
        if (next) {
          const more = el("option", undefined, w.showOlder);
          more.value = "more";
          select.append(more);
        }
        const at = history.findIndex((c) => c.id === revs[side]?.rev);
        select.value = at >= 0 ? String(at) : "";
      };
      const loadVersions = async (after: string | null) => {
        const p = chosen[side];
        // A dataset is compared as it is now, not at a commit; CSV and TSV, as text, at one too.
        if (!p || noHistory(p)) return void (version.hidden = true);
        try {
          const h = await ctx.pro!.invoke<FileHistory>("pro_compare_history", { path: p, after });
          if (gone || me !== run || chosen[side] !== p) return;
          version.hidden = !h.inRepo || (!h.commits.length && !after);
          history = after ? [...history, ...h.commits] : h.commits;
          next = h.next;
          fillVersions();
        } catch {
          version.hidden = true;
        }
      };
      select.onchange = () => {
        if (select.value === "more") return void loadVersions(next);
        const c = select.value === "" ? null : history[Number(select.value)];
        revs[side] = c ? { path: chosen[side]!, rev: c.id, revPath: c.path, short: c.short } : null;
        keep();
        refreshFoot();
      };
      const showPicked = () => {
        const p = chosen[side];
        pickedName.textContent = p ? baseName(p) : w.noneChosen;
        pickedName.title = p ?? "";
        pickedName.classList.toggle("cmp-muted", !p);
      };
      const dim = (p: string) => {
        const other = chosen[side === 0 ? 1 : 0];
        return !comparable(p) || (!!other && !sameKind(p, other));
      };
      const pick = (p: string) => {
        if (chosen[side] !== p) revs[side] = null;
        chosen[side] = p;
        keep();
        showPicked();
        refreshFoot();
        void loadVersions(null);
      };
      if (!ctx.fileTree) throw new Error("this frds cannot show its file tree to plugins");
      const handle = ctx.fileTree(where, {
        selected: chosen[side],
        dim,
        onPick: (p, open) => {
          pick(p);
          if (open) compare();
        },
      });
      trees.push(handle);
      if (!ctx.folders.length) where.append(el("div", "cmp-muted cmp-pad", w.noFolders));
      browse.onclick = async () => {
        const other = chosen[side === 0 ? 1 : 0];
        const p = await ctx.pickFile(other ? familyOf(extOf(other)) : EXTENSIONS);
        if (p) pick(p);
      };
      showPicked();
      void loadVersions(null);
      return { box, refresh: () => handle.update({ selected: chosen[side], dim }) };
    }

    const panels = [treePanel(0), treePanel(1)];
    panes.append(panels[0].box, panels[1].box);
    refreshFoot();
  }

  // --- Changes since a commit ---------------------------------------------------------

  function showSince(me: number) {
    const s: State = state ?? {};
    const wrap = el("div", "cmp-two-page");
    const top = el("div", "cmp-row-tools");
    top.append(el("h2", undefined, w.sinceTitle), el("span", "cmp-spacer"), modes(s, "since"));
    const tools = el("div", "cmp-row-tools");
    const repoSel = el("select");
    const revSel = el("select");
    tools.append(repoSel, el("span", "cmp-muted", w.since), revSel);
    const list = el("div", "cmp-changes");
    wrap.append(top, tools, list);
    root.append(wrap);
    let repos: RepoRefs[] = [];
    const comparable = (p: string) => {
      const n = baseName(p);
      const d = n.lastIndexOf(".");
      return d > 0 && EXTENSIONS.includes(n.slice(d + 1).toLowerCase()) && !n.startsWith("~$");
    };
    const rel = (work: string, p: string) => (p.toLowerCase().startsWith(work.toLowerCase()) ? p.slice(work.length).replace(/^[\\/]/, "") : p);
    let changesAsked = 0;
    const showChanges = async (repo: RepoRefs, rev: string, label: string) => {
      state = { ...s, mode: "since", since: { work: repo.work, rev, label }, open: false };
      save();
      list.replaceChildren(el("div", "cmp-muted cmp-pad", w.reading));
      // The changes of the commit last picked only: an earlier one's, slower to come, are not shown under it.
      const mine = ++changesAsked;
      let changes: FileChange[];
      try {
        changes = await ctx.pro!.invoke<FileChange[]>("pro_compare_changes", { work: repo.work, commit: rev });
      } catch (e) {
        if (!gone && me === run && mine === changesAsked) list.replaceChildren(el("div", "cmp-muted cmp-pad", w.failed(errorText(e))));
        return;
      }
      if (gone || me !== run || mine !== changesAsked) return;
      if (!changes.length) return void list.replaceChildren(el("div", "cmp-muted cmp-pad", w.noChanges));
      const l = el("div", "cmp-list");
      for (const c of changes) {
        const ok = comparable(c.path) && !noHistory(c.path);
        const b = el("button", "cmp-item cmp-change");
        b.disabled = !ok;
        if (!ok) b.title = noHistory(c.path) ? w.dataAtCommit : w.cannotCompare;
        const name = el("span", "cmp-name");
        name.append(el("span", `cmp-kind-letter git-${c.kind}`, w.changeLetter[c.kind]), ` ${rel(repo.work, c.path)}`);
        b.append(name, el("span", "cmp-when", w.changeKind[c.kind]));
        if (c.from) b.append(el("span", "cmp-where", w.wasNamed(rel(repo.work, c.from))));
        b.onclick = () => {
          const before: Side = c.kind === "added" ? { path: c.path, empty: true } : { path: c.from ?? c.path, rev, revPath: c.from ?? c.path, short: label };
          const after: Side = c.kind === "deleted" ? { path: c.path, empty: true } : { path: c.path };
          state = { ...s, mode: "since", since: { work: repo.work, rev, label }, open: true, order: [before, after] };
          save();
          render();
        };
        l.append(b);
      }
      list.replaceChildren(l);
    };
    const fillRevs = (repo: RepoRefs) => {
      revSel.replaceChildren();
      const add = (group: string, items: { id: string; text: string; label: string }[]) => {
        if (!items.length) return;
        const g = el("optgroup");
        g.label = group;
        for (const it of items) {
          const o = el("option", undefined, it.text);
          o.value = it.id;
          o.dataset.label = it.label;
          g.append(o);
        }
        revSel.append(g);
      };
      add(w.tags, repo.refs.tags.map((t) => ({ id: t.commit.id, text: `${t.name} · ${fmtDate(t.commit.time)}`, label: t.name })));
      add(w.recentCommits, repo.refs.recent.map((c) => ({ id: c.id, text: `${c.short} · ${fmtDate(c.time)} · ${c.summary}`, label: c.short })));
      const keepRev = s.since && s.since.work === repo.work && [...revSel.querySelectorAll("option")].some((o) => o.value === s.since!.rev) ? s.since.rev : null;
      // By default the last tag, else the last commit.
      revSel.value = keepRev ?? repo.refs.tags[0]?.commit.id ?? repo.refs.recent[0]?.id ?? "";
    };
    const pickRev = () => {
      const repo = repos.find((r) => r.work === repoSel.value) ?? repos[0];
      const o = revSel.selectedOptions[0];
      if (repo && o) void showChanges(repo, o.value, o.dataset.label ?? o.value.slice(0, 7));
    };
    repoSel.onchange = () => {
      const repo = repos.find((r) => r.work === repoSel.value);
      if (repo) fillRevs(repo);
      pickRev();
    };
    revSel.onchange = pickRev;
    void (async () => {
      try {
        repos = await ctx.pro!.invoke<RepoRefs[]>("pro_compare_refs", {});
      } catch (e) {
        if (!gone && me === run) list.replaceChildren(el("div", "cmp-muted cmp-pad", w.failed(errorText(e))));
        return;
      }
      if (gone || me !== run) return;
      if (!repos.length) {
        tools.hidden = true;
        return void list.replaceChildren(el("div", "cmp-muted cmp-pad", w.noRepo));
      }
      for (const r of repos) {
        const o = el("option", undefined, r.name);
        o.value = r.work;
        o.title = r.work;
        repoSel.append(o);
      }
      repoSel.hidden = repos.length < 2;
      repoSel.value = repos.find((r) => r.work === s.since?.work)?.work ?? repos[0].work;
      fillRevs(repos.find((r) => r.work === repoSel.value)!);
      pickRev();
    })();
  }

  // --- The comparison -------------------------------------------------------

  async function showCompare(s: State, sides: [Side, Side], me: number, allowDownload: boolean) {
    const [a, b] = sides;
    const delimited = DELIMITED.includes(extOf(a.path)) && DELIMITED.includes(extOf(b.path));
    // CSV and TSV at a commit, or added or deleted since one, are compared as text.
    const asText = delimited && (!!s.asText || !!(a.rev || b.rev || a.empty || b.empty));
    if (isData(a.path) && isData(b.path) && !asText) return showData(s, sides, me, allowDownload);
    const opts = (x: Side) => ({ rev: x.rev ?? null, revPath: x.revPath ?? null, empty: !!x.empty });
    root.append(el("div", "cmp-empty", w.reading));
    let pair: Pair;
    try {
      pair = await ctx.pro!.invoke<Pair>("pro_compare", {
        a: a.path,
        b: b.path,
        sides: [opts(a), opts(b)],
        options: { ignoreSpace: !!s.space, ignoreCase: !!s.case, hideComments: !!s.comments },
        // About a file, the older on the left; sides picked or swapped stay where they were put.
        olderFirst: !!file && !s.order,
        allowDownload,
      });
    } catch (e) {
      if (gone || me !== run) return;
      return showFailure(s, errorText(e), () => void showCompare(s, sides, me, true));
    }
    if (gone || me !== run) return void ctx.pro!.invoke("pro_compare_forget", { text: [pair.id], data: [] }).catch(() => {});
    shown.text.push(pair.id);
    root.replaceChildren();
    drawCompare(s, pair, w, me);
  }

  /** Why a comparison could not be made, with a way to download a file only in the cloud. */
  function showFailure(s: State, why: string, retry: () => void) {
    root.replaceChildren();
    const box = el("div", "cmp-pick");
    const again = el("button", "cmp-button", file ? w.changeFile : w.changeFiles);
    again.onclick = () => back(s);
    const cloud = /^cloud-only: (.*)$/.exec(why);
    const tools = el("div", "cmp-row-tools");
    box.append(el("div", undefined, cloud ? w.cloudOnly(baseName(cloud[1])) : w.failed(why)), tools);
    if (cloud) {
      const download = el("button", "cmp-button", w.download);
      download.onclick = () => {
        root.replaceChildren();
        retry();
      };
      tools.append(download);
    }
    tools.append(again);
    root.append(box);
  }

  // A dataset comparison running, to stop when the page closes or compares again.
  let dataToken: string | null = null;
  const stopData = () => {
    if (dataToken) void ctx.pro!.invoke("pro_compare_data_stop", { token: dataToken }).catch(() => {});
    dataToken = null;
  };

  async function showData(s: State, sides: [Side, Side], me: number, allowDownload: boolean) {
    const [a, b] = sides;
    if (a.rev || b.rev || a.empty || b.empty) return showFailure(s, w.dataAtCommit, () => {});
    const d: DataState = s.data ?? {};
    root.append(el("div", "cmp-empty", w.reading));
    stopData();
    const token = `cmp-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    dataToken = token;
    let pair: DataPair;
    try {
      pair = await ctx.pro!.invoke<DataPair>("pro_compare_data", {
        a: a.path,
        b: b.path,
        options: { tolerance: d.tolerance === undefined ? DEFAULT_TOLERANCE : d.tolerance, key: d.key ?? null, ignoreCase: !!d.case, ignoreSpace: !!d.space },
        token,
        // About a file, the older on the left; sides picked or swapped stay where they were put.
        olderFirst: !!file && !s.order,
        allowDownload,
      });
    } catch (e) {
      if (dataToken === token) dataToken = null;
      if (gone || me !== run) return;
      return showFailure(s, errorText(e), () => void showData(s, sides, me, true));
    }
    if (dataToken === token) dataToken = null;
    // A page closed or drawn again meanwhile lets this comparison go at once.
    if (gone || me !== run) return void ctx.pro!.invoke("pro_compare_forget", { text: [], data: [pair.id] }).catch(() => {});
    shown.data.push(pair.id);
    root.replaceChildren();
    const swap = el("button", "cmp-button", `⇄ ${w.swap}`);
    swap.onclick = () => {
      state = { ...s, order: [{ path: pair.rightPath }, { path: pair.leftPath }] };
      save();
      render();
    };
    const change = el("button", "cmp-button", file ? w.changeFile : w.changeFiles);
    change.onclick = () => back(s);
    const tools: HTMLElement[] = [];
    if (DELIMITED.includes(extOf(a.path)) && DELIMITED.includes(extOf(b.path))) {
      const l = el("label", "cmp-check");
      const c = el("input");
      c.type = "checkbox";
      c.onchange = () => {
        state = { ...s, asText: true };
        save();
        render();
      };
      l.append(c, w.asText);
      tools.push(l);
    }
    tools.push(swap, change);
    drawData({
      ctx,
      w,
      root,
      pair,
      state: d,
      current: () => !gone && me === run,
      update: (x) => {
        state = { ...s, data: x };
        save();
        render();
      },
      keep: (x) => {
        state = { ...s, data: x };
        save();
      },
      tools,
      fmtDate,
    });
    root.focus({ preventScroll: true });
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
    // The sides as drawn, the other way round, kept so.
    const drawn = (path: string, rev: Commit | null, empty: boolean): Side => (empty ? { path, empty: true } : rev ? { path, rev: rev.id, revPath: rev.path, short: rev.short } : { path });
    swap.onclick = () => {
      state = { ...s, order: [drawn(pair.rightPath, pair.rightRev, pair.rightEmpty), drawn(pair.leftPath, pair.leftRev, pair.leftEmpty)] };
      save();
      render();
    };
    const change = el("button", "cmp-button", file ? w.changeFile : w.changeFiles);
    change.onclick = () => back(s);
    bar.append(seg, prev, next, count, el("span", "cmp-spacer"), check(w.ignoreSpace, !!s.space, (v) => ({ ...s, space: v })), check(w.ignoreCase, !!s.case, (v) => ({ ...s, case: v })));
    if (pair.family !== "code") bar.append(check(w.hideComments, !!s.comments, (v) => ({ ...s, comments: v })));
    if (s.asText && DELIMITED.includes(extOf(pair.leftPath)) && DELIMITED.includes(extOf(pair.rightPath))) bar.append(check(w.asText, true, () => ({ ...s, asText: false })));
    bar.append(swap, change);
    root.append(bar);

    // Which file is which.
    const files = el("div", one ? "cmp-files one" : "cmp-files");
    const fileLine = (path: string, when: number, sign: string, rev: Commit | null, empty: boolean) => {
      const d = el("div");
      d.title = rev ? `${path} @ ${rev.id}` : path;
      d.append(`${sign} `, el("b", undefined, baseName(path)));
      if (empty) d.append(el("span", "cmp-muted", `  ${w.nothingThen}`));
      else if (rev) {
        d.append(" ", el("code", "cmp-hash", `@ ${rev.short}`), el("span", "cmp-muted", `  ${fmtDate(rev.time)} · ${rev.summary}`));
      } else d.append(el("span", "cmp-muted", `  ${dirName(path)} · ${w.modified(fmtDate(when))}`));
      return d;
    };
    files.append(
      fileLine(pair.leftPath, pair.leftModified, one ? "−" : "", pair.leftRev, pair.leftEmpty),
      fileLine(pair.rightPath, pair.rightModified, one ? "+" : "", pair.rightRev, pair.rightEmpty),
    );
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
      stopData();
      forgetShown();
      trees.forEach((t) => t.dispose());
      offTheme();
      element.replaceChildren();
    },
  };
}
