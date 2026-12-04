// Compare's page: first a picker of the file's other versions, then the two
// files side by side or in one column, run by the engine in pro/compare.

import type { FilePageContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { words, type Words } from "./words.ts";

// What the engine sends (pro/compare/src/diff.rs and read.rs).
type Kind = "line" | "paragraph" | "heading" | "item" | "cell" | "footnote" | "endnote" | "comment";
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
interface Pair {
  family: "code" | "tex" | "docx";
  left: Block[];
  right: Block[];
  rows: Row[];
  counts: Counts;
  notes: ("tracked-left" | "tracked-right" | "large" | "timeout")[];
  leftPath: string;
  rightPath: string;
  leftModified: number;
  rightModified: number;
}
interface Version {
  path: string;
  modified: number;
  size: number;
  likely: boolean;
  same: boolean;
}

/** What the tab keeps: the other file, which is on the left if chosen, and the view. */
interface State {
  with: string;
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

const CONTEXT = 3;
/** Rows drawn at first; more on asking. */
const FIRST_ROWS = 3000;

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

function parse(arg: string | null): State | null {
  if (!arg) return null;
  try {
    const s = JSON.parse(arg) as State;
    return typeof s.with === "string" ? s : null;
  } catch {
    return null;
  }
}

function errorText(e: unknown): string {
  return e instanceof Error ? e.message : typeof e === "string" ? e : JSON.stringify(e);
}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

/** A block's text drawn with its changed words (byte offsets) and its bold and italic. */
function drawText(b: Block, spans: Span[] | undefined, into: HTMLElement, highlight: ((text: string) => { text: string; kind: string }[] | null) | null) {
  if (!spans?.length && !b.marks?.length && highlight) {
    const toks = highlight(b.text);
    if (toks) {
      for (const t of toks) {
        const s = el("span", t.kind === "plain" ? undefined : `tok-${t.kind}`, t.text);
        into.append(s);
      }
      return;
    }
  }
  if (!spans?.length && !b.marks?.length) {
    into.append(b.text);
    return;
  }
  const bytes = encoder.encode(b.text);
  const cuts = new Set<number>([0, bytes.length]);
  for (const s of spans ?? []) cuts.add(s.start).add(s.end);
  for (const m of b.marks ?? []) cuts.add(m.start).add(m.end);
  const at = [...cuts].filter((c) => c >= 0 && c <= bytes.length).sort((x, y) => x - y);
  for (let i = 0; i + 1 < at.length; i++) {
    const [a, z] = [at[i], at[i + 1]];
    if (a === z) continue;
    const text = decoder.decode(bytes.subarray(a, z));
    const span = spans?.find((s) => s.start <= a && z <= s.end);
    const mark = b.marks?.find((m) => m.start <= a && z <= m.end);
    let node: Node = document.createTextNode(text);
    if (mark?.italic) {
      const i2 = el("i");
      i2.append(node);
      node = i2;
    }
    if (mark?.bold) {
      const b2 = el("b");
      b2.append(node);
      node = b2;
    }
    if (span && span.kind !== "same") {
      const s = el("span", span.kind === "deleted" ? "d" : "a");
      s.append(node);
      node = s;
    }
    into.append(node);
  }
}

export function mountPage(element: HTMLElement, ctx: FilePageContext): ViewerHandle {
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
    if (state) void showCompare(state, run, false);
    else showPicker(run);
  };

  const choose = (path: string) => {
    state = { with: path, view: state?.view };
    save();
    render();
  };

  // --- The picker ----------------------------------------------------------

  function showPicker(me: number) {
    ctx.setTitle(`${w.title} · ${ctx.file.name}`);
    const pick = el("div", "cmp-pick");
    pick.append(el("h2", undefined, w.pickTitle(ctx.file.name)));
    const tools = el("div", "cmp-row-tools");
    const search = el("input");
    search.type = "search";
    search.placeholder = w.filter;
    const browse = el("button", "cmp-button", w.browse);
    browse.onclick = async () => {
      const p = await ctx.pickFile(familyOf(ctx.file.ext));
      if (p) choose(p);
    };
    tools.append(search, browse);
    const likelyHead = el("h3", undefined, w.likely);
    const likely = el("div");
    const othersHead = el("h3", undefined, w.others);
    const others = el("div");
    othersHead.hidden = true;
    pick.append(tools, likelyHead, likely, othersHead, others);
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
        const vs = await ctx.pro!.invoke<Version[]>("pro_compare_versions", { path: ctx.file.path, query });
        if (gone || me !== run) return;
        if (query === null) {
          const ls = vs.filter((v) => v.likely);
          likely.replaceChildren(ls.length ? list(ls) : el("div", "cmp-muted", w.noLikely));
        } else {
          const os = vs.filter((v) => !v.likely);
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

  // --- The comparison -------------------------------------------------------

  async function showCompare(s: State, me: number, allowDownload: boolean) {
    const other = s.with;
    const [a, b] = s.left ? [s.left, s.left === other ? ctx.file.path : other] : [ctx.file.path, other];
    root.append(el("div", "cmp-empty", w.reading));
    let pair: Pair;
    try {
      pair = await ctx.pro!.invoke<Pair>("pro_compare", {
        a,
        b,
        options: { ignoreSpace: !!s.space, ignoreCase: !!s.case, hideComments: !!s.comments },
        olderFirst: !s.left,
        allowDownload,
      });
    } catch (e) {
      if (gone || me !== run) return;
      root.replaceChildren();
      const box = el("div", "cmp-pick");
      const again = el("button", "cmp-button", w.changeFile);
      again.onclick = () => {
        state = null;
        save();
        render();
      };
      const why = errorText(e);
      // A file only in the cloud is downloaded only when asked to.
      const cloud = /^cloud-only: (.*)$/.exec(why);
      box.append(el("div", undefined, cloud ? w.cloudOnly(baseName(cloud[1])) : w.failed(why)), el("div", "cmp-row-tools"));
      if (cloud) {
        const download = el("button", "cmp-button", w.download);
        download.onclick = () => {
          root.replaceChildren();
          void showCompare(s, me, true);
        };
        box.lastElementChild!.append(download);
      }
      box.lastElementChild!.append(again);
      root.append(box);
      return;
    }
    if (gone || me !== run) return;
    root.replaceChildren();
    ctx.setTitle(`${baseName(pair.leftPath)} ↔ ${baseName(pair.rightPath)}`);
    drawCompare(s, pair, w);
  }

  function drawCompare(s: State, pair: Pair, w: Words) {
    const one = s.view === "one";
    const code = pair.family === "code";
    const language = code ? ctx.languageOf(pair.rightPath) : "plain";
    const hl = code && language !== "plain" ? (text: string) => ctx.highlight(text, language)?.[0] ?? null : null;

    // Changes, gathered into runs of rows next to one another.
    const changed = (r: Row) => r.change !== "same" && r.change !== "format";
    const hunks: number[] = [];
    pair.rows.forEach((r, i) => {
      if (changed(r) && (i === 0 || !changed(pair.rows[i - 1]))) hunks.push(i);
    });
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
    const change = el("button", "cmp-button", w.changeFile);
    change.onclick = () => {
      state = null;
      save();
      render();
    };
    bar.append(seg, prev, next, count, el("span", "cmp-spacer"), check(w.ignoreSpace, !!s.space, (v) => ({ ...s, space: v })), check(w.ignoreCase, !!s.case, (v) => ({ ...s, case: v })));
    if (pair.family === "tex") bar.append(check(w.hideComments, !!s.comments, (v) => ({ ...s, comments: v })));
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

    const body = el("div", "cmp-body");
    root.append(body);
    if (!hunks.length && !pair.rows.some((r) => r.change === "format")) {
      body.append(el("div", "cmp-empty", w.same));
    }
    const grid = el("div", `cmp-grid${one ? " one" : ""}${code ? " code" : ""}`);
    body.append(grid);

    // Where each row is drawn, to go to a change or a moved block's other end.
    const cellsOf = new Map<number, HTMLElement[]>();

    const decorate = (b: Block, cell: HTMLElement) => {
      if (b.kind === "heading") cell.classList.add(`h${Math.min(4, b.level ?? 1)}`);
      if (b.kind === "comment") cell.classList.add("comment");
      const tag =
        b.kind === "cell" ? w.cell(b.table ?? 0, b.row ?? 0, b.col ?? 0) : b.kind === "footnote" ? w.footnote(b.n ?? 0) : b.kind === "endnote" ? w.endnote(b.n ?? 0) : b.kind === "item" && pair.family === "docx" ? "•" : null;
      if (tag) cell.append(el("span", "cmp-kind", tag));
    };
    const textCell = (b: Block | null, spans: Span[] | undefined, cls: string, r: Row, i: number) => {
      const c = el("div", `cmp-cell ${cls}`);
      if (!b) return c;
      decorate(b, c);
      drawText(b, spans, c, r.change === "same" ? hl : null);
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

    const drawRow = (i: number) => {
      const r = pair.rows[i];
      const L = r.left === null ? null : pair.left[r.left];
      const R = r.right === null ? null : pair.right[r.right];
      const cells: HTMLElement[] = [];
      if (!one) {
        const lc = r.change === "changed" || r.change === "deleted" ? "del" : r.change === "moved" ? (L ? "mov" : "gap") : L ? "" : "gap";
        const rc = r.change === "changed" || r.change === "added" ? "add" : r.change === "moved" ? (R ? "mov" : "gap") : R ? "" : "gap";
        cells.push(num(r.left), textCell(L, r.spansLeft, lc, r, i), num(r.right, "r"), textCell(R, r.spansRight, rc, r, i));
      } else {
        const line = (n: number | null, sign: string, cell: HTMLElement) => cells.push(num(n), el("div", "cmp-sign", sign), cell);
        if (r.change === "changed" && L && R) {
          const merged = mergeSpans(r.spansLeft, r.spansRight);
          if (merged) {
            const c = el("div", "cmp-cell");
            decorate(R, c);
            drawMerged(L.text, R.text, merged, c);
            line(r.right, "~", c);
          } else {
            line(r.left, "−", textCell(L, r.spansLeft, "del", r, i));
            line(r.right, "+", textCell(R, r.spansRight, "add", r, i));
          }
        } else if (r.change === "deleted") line(r.left, "−", textCell(L, r.spansLeft, "del", r, i));
        else if (r.change === "added") line(r.right, "+", textCell(R, r.spansRight, "add", r, i));
        else if (r.change === "moved") line(L ? r.left : r.right, L ? "↷" : "↶", textCell(L ?? R, L ? r.spansLeft : r.spansRight, "mov", r, i));
        else line(r.right, " ", textCell(R, undefined, "", r, i));
      }
      cellsOf.set(i, cells);
      grid.append(...cells);
    };

    // Unchanged runs folded to a few rows either side of each change.
    const plan: ({ row: number } | { fold: [number, number] })[] = [];
    for (let i = 0; i < pair.rows.length; ) {
      if (changed(pair.rows[i])) {
        plan.push({ row: i++ });
        continue;
      }
      let j = i;
      while (j < pair.rows.length && !changed(pair.rows[j])) j++;
      const head = i === 0 ? 0 : CONTEXT;
      const tail = j === pair.rows.length ? 0 : CONTEXT;
      if (j - i > head + tail + 1 && hunks.length) {
        for (let k = i; k < i + head; k++) plan.push({ row: k });
        plan.push({ fold: [i + head, j - tail] });
        for (let k = j - tail; k < j; k++) plan.push({ row: k });
      } else for (let k = i; k < j; k++) plan.push({ row: k });
      i = j;
    }
    const folds: { from: number; to: number; btn: HTMLButtonElement }[] = [];
    let more: HTMLButtonElement | null = null;
    const foldButton = (from: number, to: number) => {
      const btn = el("button", "cmp-fold", w.showUnchanged(to - from));
      folds.push({ from, to, btn });
      btn.onclick = () => {
        const marker = btn;
        const before = grid.childNodes.length;
        for (let k = from; k < to; k++) drawRow(k);
        // The new rows were added at the end: move them to where the button is.
        const added = [...grid.childNodes].slice(before);
        marker.replaceWith(...added);
        folds.splice(folds.findIndex((f) => f.btn === btn), 1);
      };
      return btn;
    };
    let drawn = 0;
    const drawFrom = (start: number) => {
      let k = start;
      for (; k < plan.length && drawn < FIRST_ROWS; k++, drawn++) {
        const p = plan[k];
        if ("row" in p) drawRow(p.row);
        else grid.append(foldButton(p.fold[0], p.fold[1]));
      }
      more = null;
      if (k < plan.length) {
        const btn = el("button", "cmp-fold", w.showUnchanged(plan.length - k));
        btn.onclick = () => {
          btn.remove();
          drawn = 0;
          drawFrom(k);
        };
        grid.append(btn);
        more = btn;
      }
    };
    drawFrom(0);

    function goTo(row: number) {
      // Not drawn yet: draw the rows after those drawn until it is, then open its fold if folded.
      while (!cellsOf.has(row) && more && !folds.some((f) => f.from <= row && row < f.to)) more.click();
      folds.find((f) => f.from <= row && row < f.to)?.btn.click();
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

/**
 * A changed block's two sides as one line: the same parts once, the deleted
 * and added parts where they were. Null when the two sides' unchanged parts
 * do not pair one for one.
 */
function mergeSpans(l: Span[] | undefined, r: Span[] | undefined): { side: "l" | "r"; span: Span }[] | null {
  if (!l?.length || !r?.length) return null;
  const sameL = l.filter((s) => s.kind === "same").length;
  const sameR = r.filter((s) => s.kind === "same").length;
  if (sameL !== sameR) return null;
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

function drawMerged(left: string, right: string, parts: { side: "l" | "r"; span: Span }[], into: HTMLElement) {
  const lb = encoder.encode(left);
  const rb = encoder.encode(right);
  for (const p of parts) {
    const text = decoder.decode((p.side === "l" ? lb : rb).subarray(p.span.start, p.span.end));
    if (p.span.kind === "same") into.append(text);
    else into.append(el("span", p.span.kind === "deleted" ? "d" : "a", text));
  }
}
