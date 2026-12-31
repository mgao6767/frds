// Literature's library: every project's literature as one library of papers, searched on this
// computer, grouped by facets (type, field, method, data, country, sample period, journal, year)
// and each paper read as a one-page brief written by the literature model
// (src-tauri/src/commands/library.rs). A paper is a record; its PDFs are copies of it.

import type { EmbeddedViewer, PageContext, PluginMenuItem } from "../../../../src/plugins/types.ts";
import { briefWords, fieldName } from "./briefwords.ts";
import { libWords } from "./libwords.ts";
import { h, message, type ModelStatus } from "./ui.ts";
import { modelLabel, modelPanel } from "./model.ts";
import { words } from "./words.ts";
import { rich, typesetIn } from "./rich.ts";

interface Brief {
  tldr: string;
  kind: string;
  jel: string[];
  jelPrinted: boolean;
  topics: string[];
  question: string;
  motivation: string;
  theory: { framework: string; mechanism: string; hypotheses: string[] };
  data: { sources: string[]; sample: string; unit: string; observations: string; periodFrom: number; periodTo: number; countries: string[] };
  strategy: { designs: string[]; identification: string; specification: string; measures: { name: string; definition: string }[] };
  results: { finding: string; magnitude: string }[];
  mechanisms: string[];
  robustness: string[];
  contribution: { literature: string; advance: string }[];
  limitations: string[];
  implications: string;
  model: string;
  whole: boolean;
}
interface Facets {
  kind: string | null;
  fields: string[];
  methods: string[];
  countries: string[];
  data: string[];
  period: [number, number] | null;
}
interface Ref {
  title: string | null;
  authors: string[];
  year: number | null;
  venue: string | null;
  doi: string | null;
  abstract: string | null;
  kind: string | null;
  volume: string | null;
  issue: string | null;
  pages: string | null;
  url: string | null;
}
interface Row {
  id: number;
  title: string | null;
  authors: string[];
  year: number | null;
  venue: string | null;
  doi: string | null;
  doiChecked: boolean;
  kind: string | null;
  path: string | null;
  copies: number;
  inProject: boolean;
  /** The sources in the library it comes from (`Source.key`). */
  sources: string[];
  tags: string[];
  lists: number[];
  designs: string[];
  databases: [string, string][];
  tldr: string | null;
  topics: string[];
  facets: Facets;
  hasNote: boolean;
  hasAbstract: boolean;
  lookup: string | null;
  source: string;
  added: number;
}
interface List {
  id: number;
  name: string;
  note: string;
  papers: number;
}
/** Where papers come from: a project's literature folder, a folder outside every project, or
 * the papers imported from BibTeX; in the library, or left out of it for now. */
interface Source {
  key: string;
  kind: "folder" | "place" | "imported";
  projects: string[];
  here: boolean;
  on: boolean;
  papers: number;
  found: boolean;
}
interface View {
  papers: Row[];
  lists: List[];
  tags: [string, number][];
  folders: number;
  projectFolders: number;
  sources: Source[];
  syncing: boolean;
  error: string | null;
  lookup: { running: boolean; progress: [number, number] | null; error: string | null; services: string[] };
  broken: { why: string; newer: boolean; file: string; backup: string | null } | null;
  briefs: { on: boolean; running: boolean; done: number; total: number; model: string | null; error: string | null };
  model: ModelStatus;
  meaning: { on: boolean; here: boolean; starting: boolean; ready: boolean; download: [string, number, number] | null; embedding: [number, number] | null; error: string | null; model: string; size: number; page: string };
}
interface Hit {
  id: number;
  score: number;
  snippet: string | null;
  /** Found by its meaning, not its words. */
  meaning?: boolean;
}
interface Paper extends Ref {
  id: number;
  doiChecked: boolean;
  edited: string[];
  source: string;
  copies: { path: string; size: number; cloud: boolean }[];
  tags: string[];
  lists: number[];
  hasNote: boolean;
  lookup: { at: number; outcome: string; source: string | null; candidate: Ref | null } | null;
}
interface Detail {
  paper: Paper;
  brief: Brief | null;
  databases: [string, string][];
  path: string | null;
}
interface Settings {
  phds: boolean;
  crossref: boolean;
  auto: boolean;
  openalexKey: string | null;
  email: string | null;
}

type Scope = { kind: "all" } | { kind: "project" } | { kind: "nopdf" } | { kind: "tocheck" };
type FacetKey = "brief" | "kind" | "field" | "method" | "data" | "country" | "period" | "journal" | "published";
const FACETS: FacetKey[] = ["brief", "kind", "journal", "published", "field", "method", "data", "country", "period"];
/** Values shown of a facet before "All". */
const FEW = 6;
const decades = (from: number, to: number) => {
  const out: string[] = [];
  for (let d = Math.floor(from / 10) * 10; d <= to; d += 10) out.push(`${d}s`);
  return out;
};
/** A journal grouped by its name, with or without a leading "The" ("The Journal of Finance"). */
const journal = (v: string): string => v.trim().replace(/^the\s+/i, "");
/** A paper's values of a facet. */
const valuesOf = (p: Row, k: FacetKey): string[] => {
  const f = p.facets;
  switch (k) {
    case "brief":
      return [p.tldr ? "yes" : "no"];
    case "kind":
      return f.kind ? [f.kind] : [];
    case "field":
      return f.fields;
    case "method":
      return f.methods;
    case "data":
      return f.data;
    case "country":
      return f.countries;
    case "period":
      return f.period ? decades(f.period[0], f.period[1]) : [];
    case "journal":
      return p.venue ? [journal(p.venue)] : [];
    case "published":
      return p.year ? decades(p.year, p.year) : [];
  }
};
type Sort = "relevance" | "newest" | "year" | "title";
type Panel = null | "add" | { lookup: number[] };

const CHUNK = 150;
const SETTLE_MS = 300;

export interface LibraryHandle {
  element: HTMLElement;
  /** Draw again (the page came back to the library). */
  show(): void;
  /** Its settings drawn into `into` (beside the page, or as a page of frds's Settings). */
  settings(into: HTMLElement): () => void;
  dispose(): void;
}

/** The library, drawn into its own element. */
/** Where the user last chose a paper to open: beside the list or on a page of its own. */
const LAYOUT_KEY = "frds.literature.layout";
/** The widths the user dragged the library's columns to. */
const SIZES_KEY = "frds.literature.sizes";
/** The list's width is its own when a paper's brief and PDF are beside it, as they need the room. */
type Sizes = { side: number; list: number; listBoth: number; brief: number };
/** A model as the user knows it: `openai:http://host:port/v1:qwen` is qwen. */
const modelName = (m: string) => m.replace(/^(anthropic|openai):(https?:\/\/[^/]+[^:]*|[^:]*):/, "");
const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
const readSizes = (): Sizes => {
  const d: Sizes = { side: 220, list: 380, listBoth: 280, brief: 0.45 };
  try {
    const s = JSON.parse(localStorage.getItem(SIZES_KEY) ?? "{}") as Partial<Sizes>;
    return {
      side: clamp(Number(s.side) || d.side, 140, 480),
      list: clamp(Number(s.list) || d.list, 240, 900),
      listBoth: clamp(Number(s.listBoth) || d.listBoth, 200, 900),
      brief: clamp(Number(s.brief) || d.brief, 0.2, 0.8),
    };
  } catch {
    return d;
  }
};

export function mountLibrary(ctx: PageContext, selected: number | null, onSelect: (id: number | null) => void, only: { settings?: HTMLElement } = {}): LibraryHandle {
  const w = libWords(ctx.locale);
  const mw = words(ctx.locale);
  const bw = briefWords(ctx.locale);
  const pro = ctx.pro!;
  const root = h("div", { class: "lib" });
  let live = true;
  // Where its settings are drawn: beside the page (⚙), or alone as a page of frds's Settings.
  let settingsHost: HTMLElement | null = only.settings ?? null;
  let settingsDrawn: { key: string; el: HTMLElement } | null = null;
  let choosingModel = false;
  // frds's focus changed: drawn again for the room there is.
  const onFocused = () => live && draw();
  window.addEventListener("frds:focused", onFocused);
  // Escape closes what is open, one at a time (a panel, a form, a paper), before it leaves focus.
  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Escape" || !live || !root.isConnected || !root.getClientRects().length) return;
    // Its settings shown beside it are closed first, by frds.
    if (settingsHost?.isConnected) return;
    if (menuEl) {
      closeMenu();
      e.preventDefault();
      return;
    }
    const menu = root.querySelector("details.lib-more[open]");
    if (menu) {
      menu.removeAttribute("open");
      e.preventDefault();
      return;
    }
    if (st.panel) st.panel = null;
    else if (st.editing) st.editing = false;
    else if (st.selected !== null) toList();
    else return;
    e.preventDefault();
    drawBody();
  };
  window.addEventListener("keydown", onKey, true);
  // A click anywhere but on an open menu closes it.
  const onDown = (e: PointerEvent) => {
    for (const m of root.querySelectorAll("details.lib-more[open]")) if (!m.contains(e.target as Node)) m.removeAttribute("open");
    if (menuEl && !menuEl.contains(e.target as Node)) closeMenu();
  };
  const onAway = () => closeMenu();
  window.addEventListener("blur", onAway);
  window.addEventListener("resize", onAway);
  root.addEventListener("scroll", onAway, true);
  window.addEventListener("pointerdown", onDown, true);
  const st = {
    view: null as View | null,
    error: null as string | null,
    flash: null as string | null,
    query: "",
    hits: null as Map<number, Hit> | null,
    scope: { kind: "all" } as Scope,
    /** The sources picked to show, none for all of them. */
    sources: new Set<string>(),
    facets: Object.fromEntries(FACETS.map((k) => [k, new Set<string>()])) as Record<FacetKey, Set<string>>,
    open: new Set<FacetKey>(),
    sort: "newest" as Sort,
    selected,
    checked: new Set<number>(),
    detail: null as Detail | null,
    editing: false,
    panel: null as Panel,
    drawn: CHUNK,
    /** What a paper open shows: its brief, its PDF, or both side by side. */
    mode: (document.querySelector(".app.focus") ? "both" : "brief") as "brief" | "pdf" | "both",
    /** Where a paper opens: beside the list, which stays where it was, or on a page of its own. */
    layout: (localStorage.getItem(LAYOUT_KEY) === "page" ? "page" : "beside") as "beside" | "page",
  };

  const invoke = <T,>(cmd: string, args: Record<string, unknown> = {}) => pro.invoke<T>(cmd, args);
  /** A folder's own name, the last part of its path. */
  const baseName = (p: string) => p.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || p;
  const sourceName = (x: Source) => (x.kind === "imported" ? w.importedSource : baseName(x.key));
  /** Where a source is: the project it is a literature folder of, or none. */
  const sourceWhere = (x: Source) => (x.kind === "imported" ? w.fromBibtex : x.here ? w.thisProject : x.projects.length ? w.inProjects(x.projects) : w.notInProject);
  const sourceTitle = (x: Source) => (x.kind === "imported" ? w.fromBibtex : `${x.key}\n${sourceWhere(x)}`);
  /** `parent` made to hold `kids`, in order, moving none already where it should be: a node
   * taken out of the page and put back loses its scroll and the keyboard (a PDF read halfway,
   * a setting being typed). */
  const place = (parent: HTMLElement, kids: (Node | null | false | undefined)[]) => {
    const want = kids.filter(Boolean) as Node[];
    for (const c of [...parent.childNodes]) if (!want.includes(c)) c.remove();
    want.forEach((k, i) => {
      if (parent.childNodes[i] !== k) parent.insertBefore(k, parent.childNodes[i] ?? null);
    });
  };
  /** The part already shown, if the one just made shows the same: nothing is swapped for its
   * like, so nothing flickers, loses its hover or its place. */
  const same = <T extends HTMLElement>(old: T | null | undefined, next: T | null): T | null => (old && next && old.outerHTML === next.outerHTML && controls(old) === controls(next) ? old : next);
  /** What a part's boxes and buttons hold, which its HTML does not say (ticked, typed, disabled). */
  const controls = (el: HTMLElement) =>
    [el, ...el.querySelectorAll("input, select, textarea, button")]
      .filter((x): x is HTMLInputElement => x instanceof HTMLInputElement || x instanceof HTMLSelectElement || x instanceof HTMLTextAreaElement || x instanceof HTMLButtonElement)
      .map((x) => `${(x as HTMLInputElement).checked ?? ""}|${x.value}|${x.disabled}`)
      .join(",");
  /** The paper's citations shown, to copy. */
  let citing = false;
  /** A message that something was done, gone by itself after a while (errors stay until closed). */
  const notice = (msg: string) => {
    st.flash = msg;
    setTimeout(() => {
      if (st.flash === msg && live) (st.flash = null), draw();
    }, 8000);
  };
  const fail = (e: unknown) => {
    st.flash = String(e);
    draw();
  };

  // ---- loading --------------------------------------------------------------------------------
  let timer: ReturnType<typeof setTimeout> | null = null;
  const soon = () => {
    if (!timer) timer = setTimeout(() => ((timer = null), void load()), SETTLE_MS);
  };
  const stops = [pro.on("literature-changed", soon)];

  const load = async () => {
    if (!live) return;
    try {
      const v = await invoke<View>("pro_library");
      // A source picked that is gone or left out is no longer picked.
      for (const k of st.sources) if (!v.sources.some((x) => x.key === k && x.on)) st.sources.delete(k);
      const changed = JSON.stringify(v) !== JSON.stringify(st.view);
      st.view = v;
      st.error = null;
      if (st.query) await search(false);
      if (st.selected !== null && changed) await loadDetail(false);
      if (changed) draw();
    } catch (e) {
      st.error = String(e);
      draw();
    }
  };

  let searchTimer: ReturnType<typeof setTimeout> | null = null;
  const search = async (redraw = true) => {
    const q = st.query.trim();
    if (!q) {
      st.hits = null;
    } else {
      try {
        const hits = await invoke<Hit[]>("pro_library_search", { query: q });
        if (q !== st.query.trim()) return;
        st.hits = new Map(hits.map((x) => [x.id, x]));
      } catch (e) {
        st.flash = String(e);
      }
    }
    if (redraw) drawBody();
  };

  const loadDetail = async (redraw = true) => {
    if (st.selected === null) {
      st.detail = null;
    } else {
      // An answer for a paper no longer the one picked is dropped: it would be shown, and edited, under the other.
      const id = st.selected;
      try {
        const d = await invoke<Detail>("pro_library_paper", { id });
        if (id !== st.selected) return;
        st.detail = d;
      } catch {
        if (id !== st.selected) return;
        st.detail = null;
      }
    }
    if (redraw) drawBody();
  };

  const select = (id: number | null) => {
    st.selected = id;
    st.editing = false;
    citing = false;
    st.detail = st.detail?.paper.id === id ? st.detail : null;
    onSelect(id);
    drawBody();
    void loadDetail();
  };

  /** Back to the papers from one paper's page. */
  const toList = () => {
    if (st.selected === null) return;
    st.selected = null;
    st.editing = false;
    citing = false;
    onSelect(null);
  };

  // ---- what is shown --------------------------------------------------------------------------
  const inScope = (p: Row): boolean => {
    const s = st.scope;
    switch (s.kind) {
      case "all":
        return true;
      case "project":
        return p.inProject;
      case "nopdf":
        return p.copies === 0;
      case "tocheck":
        return p.lookup === "offered";
    }
  };
  /** A paper from a source picked, or any paper when none is. */
  const fromPicked = (p: Row) => !st.sources.size || p.sources.some((k) => st.sources.has(k));
  const scoped = (): Row[] => (st.view?.papers ?? []).filter(inScope).filter(fromPicked).filter((p) => !st.hits || st.hits.has(p.id));
  /** Whether a paper has a value picked in each facet but `skip`. */
  const passes = (p: Row, skip: FacetKey | null = null) =>
    FACETS.every((k) => k === skip || !st.facets[k].size || valuesOf(p, k).some((v) => st.facets[k].has(v)));
  const shown = (): Row[] => {
    const v = scoped().filter((p) => passes(p));
    const sort = st.hits && st.sort === "newest" ? "relevance" : st.sort;
    const title = (p: Row) => (p.title ?? "").toLowerCase();
    if (sort === "relevance" && st.hits) return v.sort((a, b) => (st.hits!.get(b.id)?.score ?? 0) - (st.hits!.get(a.id)?.score ?? 0));
    if (sort === "year") return v.sort((a, b) => (b.year ?? 0) - (a.year ?? 0) || title(a).localeCompare(title(b)));
    if (sort === "title") return v.sort((a, b) => title(a).localeCompare(title(b)));
    return v.sort((a, b) => b.added - a.added || b.id - a.id);
  };

  // ---- pieces ---------------------------------------------------------------------------------
  const authorsShort = (a: string[]) => {
    const fam = a.map((x) => x.split(",")[0].trim()).filter(Boolean);
    return fam.length > 3 ? `${fam[0]} et al.` : fam.join(", ");
  };
  const plainChip = (text: string, opts: { on?: boolean; onClick?: () => void; n?: number; cls?: string; title?: string } = {}) =>
    h(opts.onClick ? "button" : "span", { class: `lib-chip ${opts.cls ?? ""}${opts.on ? " on" : ""}`, type: opts.onClick ? "button" : undefined, onclick: opts.onClick, title: opts.title }, text, opts.n !== undefined ? h("span", { class: "lib-n" }, opts.n) : null);

  // ---- the bar --------------------------------------------------------------------------------
  let searchBox: HTMLInputElement | null = null;
  // The bar and its search box are made once and kept: one put back as the library changes
  // would lose what is being typed into it.
  let barEl: HTMLElement | null = null;
  const bar = () => {
    const v = st.view!;
    if (!searchBox) {
      searchBox = h("input", { type: "search", class: "lib-search", placeholder: w.search, title: w.searchHelp }) as HTMLInputElement;
      searchBox.oninput = () => {
        st.query = searchBox!.value;
        st.drawn = CHUNK;
        toList();
        if (searchTimer) clearTimeout(searchTimer);
        searchTimer = setTimeout(() => void search(), 200);
      };
    }
    if (searchBox.value !== st.query) searchBox.value = st.query;
    const l = v.lookup;
    const b = v.briefs;
    // What is going on, in a few words; the settings behind it.
    const status = [
      v.syncing ? w.syncing : w.papers(v.papers.length),
      b.running ? bw.briefsDone(b.done, b.total) : null,
      l.running && l.progress ? w.lookingUp(l.progress[0], l.progress[1]) : null,
      v.model.error ? `⚠ ${modelLabel(mw, v.model)}` : null,
    ].filter(Boolean).join(" · ");
    barEl ??= h("div", { class: "lib-bar" });
    place(barEl, [
      searchBox,
      same(barEl.querySelector<HTMLElement>(".lib-looking"), meaningNote(v.meaning)),
      h("button", { class: "lit-link lib-status", type: "button", title: w.settings, onclick: () => ctx.openSettings?.() }, status),
      l.running ? h("button", { class: "lit-link", type: "button", onclick: () => void invoke("pro_library_lookup_stop").then(load) }, w.stop) : null,
      same(barEl.querySelector<HTMLElement>(".lib-add"), h("button", { class: "lit-button lib-icon lib-add", type: "button", title: w.addPaper, "aria-label": w.addPaper, onclick: (e: MouseEvent) => addMenu(e) }, "＋")),
    ]);
    return barEl;
  };

  const mb = (n: number) => `${Math.round(n / 1e6)} MB`;
  const meaningNote = (m: View["meaning"]) =>
    m.download
      ? h("span", { class: "lib-looking" }, w.meaningDownloading(m.download[0] === "runtime" ? "llama.cpp" : m.model, mb(m.download[1]), mb(m.download[2])))
      : m.embedding
        ? h("span", { class: "lib-looking" }, w.meaningReading(m.embedding[0], m.embedding[1]))
        : null;

  /** The user's library file could not be opened: why, where it is, and what can be done. */
  const brokenView = (b: NonNullable<View["broken"]>) => {
    const mend = (restore: boolean) => () => void invoke("pro_library_mend", { restore }).then(load).catch(fail);
    return h(
      "div",
      { class: "lit-empty lib-broken" },
      h("h2", null, w.brokenTitle),
      h("p", null, b.why),
      h("p", { class: "lit-muted" }, b.newer ? w.brokenNewer(b.file) : w.brokenHow(b.file)),
      b.newer
        ? null
        : h(
            "div",
            { class: "lib-row" },
            b.backup ? h("button", { class: "lit-button on", type: "button", onclick: mend(true) }, w.brokenRestore(b.backup.replace(/^papers-/, ""))) : null,
            h("button", { class: "lit-button", type: "button", onclick: mend(false) }, w.brokenNew),
          ),
      st.flash ? h("p", { class: "lib-flash" }, st.flash) : null,
    );
  };

  // ---- the side: where to look, then the facets ----------------------------------------------
  const side = () => {
    const v = st.view!;
    const all = v.papers;
    const item = (label: string, n: number, scope: Scope) => {
      const on = JSON.stringify(scope) === JSON.stringify(st.scope);
      return h("button", { class: `lib-side-item lib-scope${on ? " on" : ""}`, type: "button", "aria-current": on ? "true" : undefined, onclick: () => setScope(scope) }, h("span", null, label), h("span", { class: "lib-n" }, n));
    };
    const toCheck = all.filter((p) => p.lookup === "offered").length;
    const dbName = new Map(all.flatMap((p) => p.databases));
    const label = (k: FacetKey, x: string) =>
      k === "brief" ? (x === "yes" ? bw.briefed.yes : bw.briefed.no) : k === "kind" ? (bw.kindName[x] ?? x) : k === "field" ? fieldName(bw, x) : k === "method" ? (bw.designName[x] ?? x) : k === "data" ? (dbName.get(x) ?? x).replace(/\s*\(.*\)\s*$/, "") : x;
    const rows = scoped();
    const groups = FACETS.map((k) => {
      // Counts with the other facets' picks applied: what picking this value would show.
      const counts = new Map<string, number>();
      for (const p of rows) if (passes(p, k)) for (const x of new Set(valuesOf(p, k))) counts.set(x, (counts.get(x) ?? 0) + 1);
      const picked = st.facets[k];
      for (const x of picked) if (!counts.has(x)) counts.set(x, 0);
      if (!counts.size) return null;
      const byTime = k === "period" || k === "published";
      const vals = [...counts.entries()].sort((a, b) =>
        k === "brief" ? b[0].localeCompare(a[0]) : byTime ? b[0].localeCompare(a[0]) : b[1] - a[1] || label(k, a[0]).localeCompare(label(k, b[0])),
      );
      const open = st.open.has(k);
      const showing = open ? vals : vals.filter(([x], i) => i < FEW || picked.has(x));
      return h(
        "div",
        { class: "lib-facet", role: "group", "aria-label": bw.facet[k] },
        h(
          "div",
          { class: "lib-facet-head" },
          h("span", { class: "lib-facet-name" }, bw.facet[k]),
          picked.size ? h("button", { class: "lit-link", type: "button", onclick: () => (picked.clear(), (st.drawn = CHUNK), drawBody()) }, bw.clearFacets) : null,
        ),
        showing.map(([x, n]) =>
          h(
            "button",
            { class: `lib-fv${picked.has(x) ? " on" : ""}${n ? "" : " zero"}`, type: "button", role: "checkbox", "aria-checked": String(picked.has(x)), title: label(k, x), onclick: () => toggle(picked, x) },
            h("span", { class: "lib-fv-name" }, label(k, x)),
            h("span", { class: "lib-n" }, n),
          ),
        ),
        vals.length > FEW
          ? h("button", { class: `lit-link lib-more-values${open ? " open" : ""}`, type: "button", "aria-expanded": String(open), onclick: () => (open ? st.open.delete(k) : st.open.add(k), drawBody()) }, open ? bw.fewer : bw.allValues(vals.length))
          : null,
      );
    });
    return h(
      "div",
      { class: "lib-side" },
      h(
        "nav",
        { class: "lib-scopes", "aria-label": w.papersHead },
        h("div", { class: "lib-side-title" }, w.papersHead),
        item(w.all, all.length, { kind: "all" }),
        v.projectFolders ? item(w.thisProject, all.filter((p) => p.inProject).length, { kind: "project" }) : null,
        item(w.noPdf, all.filter((p) => p.copies === 0).length, { kind: "nopdf" }),
        toCheck ? item(w.toCheck, toCheck, { kind: "tocheck" }) : null,
      ),
      sourcesNav(),
      groups.some(Boolean) ? h("div", { class: "lib-side-title lib-facets-title" }, w.facetsHead) : null,
      groups,
    );
  };
  /** Where the papers come from, each with how many of those shown it holds: a click shows only
   * its papers, as a facet's value does. A source left out shows nothing, so it is not listed here,
   * only in Sources (Manage…). */
  const sourcesNav = () => {
    const v = st.view!;
    const using = v.sources.filter((x) => x.on);
    if (!using.length) return null;
    const rows = (v.papers ?? []).filter(inScope).filter((p) => !st.hits || st.hits.has(p.id)).filter((p) => passes(p));
    const open = () => ctx.openSettings?.();
    return h(
      "nav",
      { class: "lib-sources", "aria-label": w.sources },
      h(
        "div",
        { class: "lib-side-title lib-sources-title" },
        h("span", null, w.sources),
        st.sources.size ? h("button", { class: "lit-link", type: "button", onclick: () => (st.sources.clear(), (st.drawn = CHUNK), drawBody()) }, w.clearSources) : null,
        ctx.openSettings ? h("button", { class: "lit-link lib-sources-manage", type: "button", onclick: open }, w.manage) : null,
      ),
      using.map((x) => {
        const name = h("span", { class: "lib-src-text" }, h("span", { class: "lib-fv-name" }, sourceName(x)), h("span", { class: "lib-src-where" }, x.found ? sourceWhere(x) : w.folderNotFound));
        const on = st.sources.has(x.key);
        const n = rows.filter((p) => p.sources.includes(x.key)).length;
        return h(
          "button",
          { class: `lib-fv lib-src${on ? " on" : ""}${n ? "" : " zero"}${x.found ? "" : " lib-src-gone"}`, type: "button", role: "checkbox", "aria-checked": String(on), title: sourceTitle(x), onclick: () => (toList(), toggle(st.sources, x.key)) },
          name,
          h("span", { class: "lib-n" }, n),
        );
      }),
    );
  };
  const toggle = (set: Set<string>, k: string) => {
    if (set.has(k)) set.delete(k);
    else set.add(k);
    st.drawn = CHUNK;
    drawBody();
  };
  /** Show the papers with this value of a facet (from a paper's brief). */
  const pick = (k: FacetKey, x: string) => {
    toList();
    st.facets[k].clear();
    st.facets[k].add(x);
    st.drawn = CHUNK;
    drawBody();
  };
  const setScope = (s: Scope) => {
    toList();
    st.scope = s;
    st.drawn = CHUNK;
    drawBody();
  };

  // ---- the list -------------------------------------------------------------------------------
  const listOf = (rows: Row[]) => {
    const el = h(
      "div",
      { class: "lib-list" },
      rows.length
        ? rows.slice(0, st.drawn).map((p) => {
            const box = h("input", { type: "checkbox", class: "lib-check", checked: st.checked.has(p.id), title: w.selected(1) }) as HTMLInputElement;
            box.onclick = (e) => {
              e.stopPropagation();
              if (box.checked) st.checked.add(p.id);
              else st.checked.delete(p.id);
              drawBody();
            };
            const hit = st.hits?.get(p.id);
            const snippet = hit?.snippet ? h("div", { class: "lib-snippet" }) : hit?.meaning ? h("div", { class: "lib-snippet lib-by-meaning" }, w.byMeaning) : null;
            // Tantivy's snippet: the text escaped, the words matched in <b>.
            if (snippet && hit?.snippet) snippet.innerHTML = hit.snippet;
            const meta = [authorsShort(p.authors), p.year, p.venue].filter(Boolean).join(" · ");
            return h(
              "div",
              { class: `lib-item${p.id === st.selected ? " selected" : ""}`, "data-id": p.id, onclick: () => select(p.id), ondblclick: () => (p.copies ? (st.mode = "pdf") : null, select(p.id)) },
              box,
              h(
                "div",
                { class: "lib-item-body" },
                h("div", { class: "lib-t" }, p.title || "—"),
                meta ? h("div", { class: "lib-meta" }, meta) : null,
                p.tldr ? h("div", { class: "lib-tldr" }, p.tldr) : null,
                snippet,
              ),
              h(
                "div",
                { class: "lib-marks" },
                p.copies ? h("span", { title: w.pdfs }, "📄") : null,
                p.lookup === "offered" ? h("span", { class: "lib-pill", title: w.toCheck }, w.confirmMark) : null,
              ),
            );
          })
        : message(st.view!.papers.length ? w.noMatch : w.empty),
      rows.length > st.drawn ? h("button", { class: "lit-link lit-more", type: "button", onclick: () => ((st.drawn += CHUNK), drawBody()) }, w.more(rows.length - st.drawn)) : null,
    );
    // A paper's menu on a right click, for the paper (or the papers ticked, if it is one of them).
    el.oncontextmenu = (e) => {
      const row = (e.target as HTMLElement).closest<HTMLElement>(".lib-item");
      const p = row && st.view!.papers.find((x) => x.id === Number(row.dataset.id));
      if (p) openMenu(e, p);
    };
    return el;
  };

  // ---- a paper's menu -------------------------------------------------------------------------
  let menuEl: HTMLElement | null = null;
  const closeMenu = () => {
    menuEl?.remove();
    menuEl = null;
  };
  /** A literature model chosen, to write briefs with. */
  const modelSet = () => !!st.view?.model.using;
  /** Brief these papers now, whatever briefs are set to and whether they have one already. */
  const briefNow = (ids: number[]) =>
    void invoke("pro_library_brief_now", { ids })
      .then(() => (notice(bw.briefAsked(ids.length)), load()))
      .catch(fail);
  const copyBibtex = async (id: number) => {
    try {
      const c = await invoke<{ bibtex: string }>("pro_library_cite", { id });
      await copyText(c.bibtex);
      notice(w.copied("BibTeX"));
    } catch (e) {
      st.flash = String(e);
    }
    draw();
  };
  const openMenu = (e: MouseEvent, p: Row) => {
    e.preventDefault();
    closeMenu();
    const many = st.checked.has(p.id) && st.checked.size > 1 ? [...st.checked] : null;
    // frds's own menu where the app offers it: reading the paper; what is done to it; changing or removing it.
    if (ctx.contextMenu) {
      const hasModel = modelSet();
      const rows: PluginMenuItem[] = [
        { label: w.open, icon: "file", onClick: () => select(p.id) },
        ...(p.copies ? [{ label: w.readPdf, icon: "book", onClick: () => ((st.mode = "pdf"), select(p.id)) }] : []),
        ...(p.path ? [{ label: w.pdfInTab, icon: "split", onClick: () => ctx.openFile(p.path!) }] : []),
        "separator",
        ...(p.copies && hasModel ? [{ label: p.tldr ? bw.briefAgainOne : bw.briefNow, icon: "text", onClick: () => briefNow([p.id]) }] : []),
        ...(many && hasModel ? [{ label: bw.briefSelected(many.length), icon: "text", onClick: () => briefNow(many) }] : []),
        { label: w.lookUp, icon: "globe", onClick: () => ((st.panel = { lookup: many ?? [p.id] }), drawBody()) },
        { label: w.copyBibtex, icon: "quote", onClick: () => void copyBibtex(p.id) },
        "separator",
        { label: w.edit, icon: "pencil", onClick: () => (select(p.id), (st.editing = true), drawBody()) },
        ...(p.copies ? [] : [{ label: w.remove, icon: "trash", onClick: () => remove(p.id) }]),
      ];
      ctx.contextMenu(e, rows);
      return;
    }
    const item = (label: string, run: () => void) => h("button", { class: "lib-menu-item", type: "button", role: "menuitem", onclick: () => (closeMenu(), run()) }, label);
    const line = () => h("div", { class: "lib-menu-line", role: "separator" });
    const hasModel = modelSet();
    menuEl = h(
      "div",
      { class: "lib-menu", role: "menu" },
      item(w.open, () => select(p.id)),
      p.copies ? item(w.readPdf, () => ((st.mode = "pdf"), select(p.id))) : null,
      p.path ? item(w.pdfInTab, () => ctx.openFile(p.path!)) : null,
      line(),
      p.copies && hasModel ? item(p.tldr ? bw.briefAgainOne : bw.briefNow, () => briefNow([p.id])) : null,
      many && hasModel ? item(bw.briefSelected(many.length), () => briefNow(many)) : null,
      item(w.lookUp, () => ((st.panel = { lookup: many ?? [p.id] }), drawBody())),
      item(w.copyBibtex, () => void copyBibtex(p.id)),
      item(w.edit, () => (select(p.id), (st.editing = true), drawBody())),
      p.copies ? null : item(w.remove, () => remove(p.id)),
    );
    root.append(menuEl);
    // At the pointer, kept inside the window.
    const r = menuEl.getBoundingClientRect();
    menuEl.style.left = `${Math.max(4, Math.min(e.clientX, window.innerWidth - r.width - 4))}px`;
    menuEl.style.top = `${Math.max(4, Math.min(e.clientY, window.innerHeight - r.height - 4))}px`;
    (menuEl.querySelector("button") as HTMLElement | null)?.focus();
  };

  /** Above the papers: how many, ticking all those shown. */
  /** Papers added: by DOI or typed in, or a BibTeX file imported. */
  const addMenu = (e: MouseEvent) => {
    const b = (e.currentTarget as HTMLElement).getBoundingClientRect();
    closeMenu();
    if (ctx.contextMenu) {
      ctx.contextMenu({ x: b.left, y: b.bottom + 4 }, [
        { label: w.addPaper, icon: "plus", onClick: () => ((st.panel = "add"), drawBody()) },
        { label: w.importBib, icon: "quote", onClick: () => void importBib() },
      ]);
      return;
    }
    const item = (label: string, run: () => void) => h("button", { class: "lib-menu-item", type: "button", role: "menuitem", onclick: () => (closeMenu(), run()) }, label);
    menuEl = h("div", { class: "lib-menu", role: "menu" }, item(w.addPaper, () => ((st.panel = "add"), drawBody())), item(w.importBib, () => void importBib()));
    root.append(menuEl);
    const r = menuEl.getBoundingClientRect();
    menuEl.style.left = `${Math.max(4, Math.min(b.right - r.width, window.innerWidth - r.width - 4))}px`;
    menuEl.style.top = `${Math.min(b.bottom + 4, window.innerHeight - r.height - 4)}px`;
    (menuEl.querySelector("button") as HTMLElement | null)?.focus();
  };

  const listHead = (rows: Row[]) => {
    const all = h("input", { type: "checkbox", class: "lib-check", title: w.tickAll, checked: rows.length > 0 && rows.every((p) => st.checked.has(p.id)) }) as HTMLInputElement;
    all.onclick = () => {
      if (all.checked) for (const p of rows) st.checked.add(p.id);
      else for (const p of rows) st.checked.delete(p.id);
      drawBody();
    };
    const any = FACETS.some((k) => st.facets[k].size);
    return h(
      "div",
      { class: "lib-list-head" },
      h(
        "label",
        { class: "lib-row" },
        all,
        h("span", { class: "lit-muted" }, w.papers(rows.length)),
        any ? h("button", { class: "lit-link", type: "button", title: bw.matchHow, onclick: () => (FACETS.forEach((k) => st.facets[k].clear()), drawBody()) }, bw.clearFacets) : null,
      ),
      h(
        "select",
        { class: "lib-select", title: w.sort, onchange: (e: Event) => ((st.sort = (e.target as HTMLSelectElement).value as Sort), drawBody()) },
        (["relevance", "newest", "year", "title"] as Sort[]).map((s) => h("option", { value: s, ...(st.sort === s ? { selected: true } : {}) }, { relevance: w.byRelevance, newest: w.byNewest, year: w.byYear, title: w.byTitle }[s])),
      ),
    );
  };

  // ---- what is done to the papers picked ------------------------------------------------------
  const batch = () => {
    if (!st.checked.size) return null;
    const ids = [...st.checked];
    return h(
      "div",
      { class: "lib-batch" },
      h("strong", null, w.selected(ids.length)),
      h("button", { class: "lit-button", type: "button", onclick: () => ((st.panel = { lookup: ids }), drawBody()) }, w.lookUp),
      h("button", { class: "lit-button", type: "button", onclick: () => void exportBib(ids) }, w.exportBib),
      ids.length >= 2 ? h("button", { class: "lit-button", type: "button", title: w.mergeHow, onclick: () => void merge(ids) }, w.merge) : null,
      (() => {
        const without = ids.filter((id) => st.view?.papers.find((p) => p.id === id)?.copies === 0);
        if (!without.length) return null;
        const sure = w.removeManySure(without.length);
        return h(
          "button",
          {
            class: "lit-link",
            type: "button",
            title: w.removeManyHow,
            onclick: () => {
              if (!confirmInline(sure)) return;
              void invoke("pro_library_remove_many", { ids: without }).then(() => (st.checked.clear(), select(null), load())).catch(fail);
            },
          },
          w.removeMany(without.length),
        );
      })(),
      h("button", { class: "lit-link", type: "button", onclick: () => (st.checked.clear(), drawBody()) }, w.clear),
    );
  };
  const merge = async (ids: number[]) => {
    const [keep, ...rest] = ids;
    try {
      for (const gone of rest) await invoke("pro_library_merge", { keep, gone });
      st.checked.clear();
      st.selected = keep;
      await load();
      await loadDetail();
    } catch (e) {
      fail(e);
    }
  };

  // ---- panels ---------------------------------------------------------------------------------
  const panel = (): HTMLElement | null => {
    const p = st.panel;
    if (!p) return null;
    const close = () => ((st.panel = null), drawBody());
    if (p === "add") {
      const f = refForm({ title: null, authors: [], year: null, venue: null, doi: null, abstract: null, kind: "article", volume: null, issue: null, pages: null, url: null });
      // A DOI alone is enough: the paper's details are found by it.
      const doi = h("input", { type: "text", class: "lib-input lib-doi", placeholder: w.doiPlaceholder, spellcheck: false }) as HTMLInputElement;
      const addDoi = () => {
        const d = doi.value.trim().replace(/^https?:\/\/(dx\.)?doi\.org\//i, "").replace(/^doi:\s*/i, "");
        if (!d) return;
        const reference = { title: null, authors: [], year: null, venue: null, doi: d, abstract: null, kind: "article", volume: null, issue: null, pages: null, url: null };
        void invoke<number>("pro_library_add", { reference })
          .then((id) => invoke("pro_library_lookup", { ids: [id] }).catch(() => undefined).then(() => id))
          .then((id) => (close(), (st.selected = id), load(), loadDetail()))
          .catch(fail);
      };
      doi.onkeydown = (e) => e.key === "Enter" && addDoi();
      return h(
        "div",
        { class: "lib-panel" },
        h("div", { class: "lib-panel-head" }, h("h2", null, w.addPaper), h("button", { class: "lit-button lib-icon", type: "button", title: w.close, "aria-label": w.close, onclick: close }, "×")),
        h("div", { class: "lib-row" }, doi, h("button", { class: "lit-button", type: "button", onclick: addDoi }, w.addDoi)),
        h("hr", { class: "lib-or" }),
        f.el,
        h(
          "div",
          { class: "lib-row" },
          h("button", { class: "lit-button on", type: "button", onclick: () => void invoke<number>("pro_library_add", { reference: f.value() }).then((id) => (close(), (st.selected = id), load())).catch(fail) }, w.save),
          h("button", { class: "lit-button", type: "button", onclick: close }, w.cancel),
        ),
      );
    }
    const ids = p.lookup;
    const services = st.view!.lookup.services;
    const titles = (st.view?.papers ?? []).filter((x) => ids.includes(x.id)).slice(0, 5);
    return h(
      "div",
      { class: "lib-panel" },
      h("h3", null, w.lookUpN(ids.length)),
      h("p", null, services.length ? w.lookupWhat(services.join(", ")) : w.lookupNone),
      h("ul", { class: "lib-sends" }, titles.map((t) => h("li", null, t.doi ? `doi: ${t.doi}` : `${t.title ?? ""}${t.authors[0] ? ` · ${t.authors[0].split(",")[0]}` : ""}`)), ids.length > 5 ? h("li", { class: "lit-muted" }, "…") : null),
      h(
        "div",
        { class: "lib-row" },
        services.length ? h("button", { class: "lit-button on", type: "button", onclick: () => void invoke("pro_library_lookup", { ids }).then(() => (close(), st.checked.clear(), load())).catch(fail) }, w.lookUpN(ids.length)) : null,
        ctx.openSettings ? h("button", { class: "lit-button", type: "button", onclick: () => ctx.openSettings?.() }, w.lookupSettings) : null,
        h("button", { class: "lit-button", type: "button", onclick: close }, w.cancel),
      ),
    );
  };

  /** A row of settings, as frds's Settings lays them out: its name, and what it says of itself,
   * on the left; its control on the right. A row whose control is a button is not a label. */
  const row = (label: string, control: Node | null, hint: Node | string | null = null, cls = "") =>
    h(
      control instanceof HTMLInputElement ? "label" : "div",
      { class: `setting ${cls}` },
      h("div", { class: "setting-text" }, h("div", null, label), hint ? h("div", { class: "muted setting-hint" }, hint) : null),
      h("div", { class: "setting-control" }, control ?? ""),
    );
  /** A setting that is on or off: a switch. */
  const onOff = (on: boolean, set: (on: boolean) => void) => {
    const box = h("input", { type: "checkbox", checked: on }) as HTMLInputElement;
    box.onchange = () => set(box.checked);
    return box;
  };
  const group = (title: string, ...rows: (HTMLElement | null)[]) => h("section", { class: "settings-section" }, h("h2", null, title), h("div", { class: "settings-card" }, ...rows));

  /** The library's settings, each kept as it is changed. */
  const settingsBody = (): HTMLElement => {
    const box = h("div", { class: "lib-settings" });
    if (choosingModel) {
      modelPanel(box, ctx, mw, () => ((choosingModel = false), drawSettings()), () => void load());
      return box;
    }
    void invoke<Settings>("pro_library_lookup_settings").then((s) => {
      // A field kept as it is left shows a tick for a moment, so its keeping is seen.
      const save = (from?: Element) =>
        void invoke("pro_library_lookup_settings_set", { settings: { ...s, email: email.value.trim() || null, openalexKey: key.value.trim() || null } })
          .then(() => {
            const at = from?.closest(".setting");
            at?.classList.add("just-saved");
            window.setTimeout(() => at?.classList.remove("just-saved"), 1600);
          })
          .then(load)
          .catch(fail);
      const flag = (k: "auto" | "phds" | "crossref") => onOff(s[k], (on) => ((s[k] = on), save()));
      const email = h("input", { type: "email", class: "lib-input", value: s.email ?? "", placeholder: "name@example.org", title: w.lookupEmailHow }) as HTMLInputElement;
      const key = h("input", { type: "password", class: "lib-input", value: s.openalexKey ?? "", title: w.openalexKeyHow }) as HTMLInputElement;
      email.onchange = () => save(email);
      key.onchange = () => save(key);
      box.replaceChildren(
        sourcesGroup(),
        group(
          mw.setupTitle,
          row(modelLabel(mw, st.view!.model), h("button", { class: "lit-button lib-model-pick", type: "button", onclick: () => ((choosingModel = true), drawSettings()) }, w.change)),
          briefSection(),
          instructionsSection(),
        ),
        group(
          w.lookups,
          row(w.afterBrief, flag("auto")),
          row("phds.io", flag("phds")),
          row("Crossref", flag("crossref")),
          row(w.lookupEmail, email),
          row(w.openalexKey, key),
          h("p", { class: "muted setting-hint lib-sends-note" }, w.lookupWhat(["phds.io", "Crossref", "OpenAlex"].join(", "))),
        ),
        group(w.meaning, meaningSection()),
      );
    }).catch(fail);
    return box;
  };

  /** The settings drawn where they are shown; only what follows progress is drawn again after. */
  const drawSettings = () => {
    if (!settingsHost || !st.view) return;
    const key = JSON.stringify([choosingModel]);
    if (settingsDrawn?.key !== key || settingsDrawn.el.parentNode !== settingsHost) {
      settingsDrawn = { key, el: settingsBody() };
      settingsHost.replaceChildren(settingsDrawn.el);
      return;
    }
    const fresh = (sel: string, make: () => HTMLElement) => {
      const old = settingsDrawn!.el.querySelector<HTMLElement>(sel);
      if (!old) return;
      const next = make();
      if (same(old, next) !== old) old.replaceWith(next);
    };
    // Where the library's own bar is not there to say it, what went wrong is said here.
    if (only.settings) {
      const said = settingsHost.querySelector(".lib-flash");
      const flash = st.flash ?? st.view.error;
      if (!flash) said?.remove();
      else if (said?.firstChild?.textContent !== flash) {
        const el = h("div", { class: "lib-flash" }, flash);
        if (said) said.replaceWith(el);
        else settingsHost.prepend(el);
      }
    }
    fresh(".lib-meaning", meaningSection);
    fresh(".lib-briefs", briefSection);
    fresh(".lib-sources-set", sourcesGroup);
    const pick = settingsDrawn.el.querySelector<HTMLElement>(".lib-model-pick");
    if (pick) pick.textContent = `${modelLabel(mw, st.view.model)} …`;
  };

  /** A folder chosen from anywhere on this computer, added to the library. */
  const addFolder = async () => {
    try {
      const got = await invoke<{ key: string; project: string | null; already: boolean } | null>("pro_library_source_add");
      if (!got) return;
      notice(got.already ? w.alreadyIn(baseName(got.key)) : w.added(baseName(got.key), got.project));
      await load();
      draw();
    } catch (e) {
      fail(e);
    }
  };
  /** The library's sources, each with a switch to leave it out for now, a way to look through
   * it again and one to stop using it; and a folder to add from anywhere on this computer. */
  let stopping: string | null = null;
  const sourcesGroup = () => {
    const v = st.view!;
    const name = (x: Source) => sourceName(x);
    const rows = v.sources.map((x) => {
      const box = h("input", { type: "checkbox", checked: x.on, "aria-label": name(x), title: w.switchHow(x.on) }) as HTMLInputElement;
      box.onchange = () => {
        const on = box.checked;
        void invoke("pro_library_source_on", { key: x.key, on })
          .then(() => (notice(on ? w.backNow(name(x), x.papers) : w.leftOutNow(name(x), x.papers)), load()))
          .then(() => draw())
          .catch(fail);
      };
      const rescan = () => void invoke("pro_library_source_rescan", { key: x.key }).then(() => (notice(w.rescanning(name(x))), draw())).catch(fail);
      const stop = () =>
        void invoke("pro_library_source_remove", { key: x.key })
          .then(() => ((stopping = null), st.sources.delete(x.key), notice(w.stoppedUsing(name(x), x.papers)), load()))
          .then(() => draw())
          .catch(fail);
      const acts =
        x.kind === "imported"
          ? null
          : stopping === x.key
            ? h(
                "div",
                { class: "lib-src-sure", role: "alert" },
                h("span", null, w.stopUsingHow(x.papers), " ", h("b", null, w.stopUsingInstead)),
                h("button", { class: "lit-button lib-src-danger", type: "button", onclick: stop }, w.stopUsingSure),
                h("button", { class: "lit-button", type: "button", onclick: () => ((stopping = null), drawSettings()) }, w.cancel),
              )
            : h(
                "div",
                { class: "lib-src-acts" },
                h("button", { class: "lit-link", type: "button", disabled: !x.found, title: w.rescanHow, onclick: rescan }, w.rescan),
                h("button", { class: "lit-link", type: "button", onclick: () => ((stopping = x.key), drawSettings()) }, w.stopUsing),
              );
      const hint = h(
        "div",
        { class: "muted setting-hint" },
        x.kind === "imported" ? null : h("div", { class: "lib-src-path", title: x.key }, x.key),
        h("div", null, [sourceWhere(x), w.sourcePapers(x.papers), x.on ? null : w.leftOut].filter(Boolean).join(" · "), x.found ? null : h("span", { class: "lib-src-missing" }, ` · ${w.folderNotFound}`)),
        acts,
      );
      return h("div", { class: `setting lib-src-row${x.on ? "" : " off"}` }, h("div", { class: "setting-text" }, h("div", null, name(x)), hint), h("div", { class: "setting-control" }, box));
    });
    return h(
      "section",
      { class: "settings-section lib-sources-set" },
      h("h2", null, w.sources),
      h(
        "div",
        { class: "settings-card" },
        h(
          "div",
          { class: "muted setting-hint lib-sends-note lib-src-how" },
          h("p", null, w.sourcesHow),
          h("ul", null, h("li", null, h("b", null, w.offTerm), " ", w.offHow), h("li", null, h("b", null, w.stopUsing), " ", w.stopHow)),
        ),
        ...rows,
        row(w.anotherFolder, h("button", { class: "lit-button", type: "button", onclick: () => void addFolder() }, w.addFolder), w.anotherFolderHow),
      ),
    );
  };

  /** Briefs by the literature model: how far along, and on or off. */
  const briefSection = () => {
    const x = st.view!.briefs;
    const set = (on: boolean) => void invoke("pro_library_briefs", { on }).then(load).catch(fail);
    const said = h("span", null, bw.briefsDone(x.done, x.total), x.running && x.model ? h("span", { class: "lib-looking" }, " ", bw.briefsRunning(modelName(x.model))) : null, x.error ? h("span", { class: "lit-error" }, " ", x.error) : null);
    return row(bw.briefsOn, onOff(x.on, set), said, "lib-briefs");
  };

  /** The instructions the model is given for a brief, to read and change; and every brief written again. */
  const instructionsSection = () => {
    const box = h("div", { class: "lib-instructions" });
    let open = false;
    const draw = (own: string | null, frds: string, said: string | null = null) => {
      const text = h("textarea", { class: "lib-input lib-prompt", rows: 18, spellcheck: false }) as HTMLTextAreaElement;
      text.value = own ?? frds;
      const save = (value: string | null) =>
        void invoke("pro_library_brief_instructions_set", { text: value })
          .then(() => invoke<{ own: string | null; frds: string }>("pro_library_brief_instructions"))
          .then((x) => ((open = true), draw(x.own, x.frds, bw.instructionsSaved)))
          .catch(fail);
      const again = h("button", { class: "lit-button", type: "button" }, bw.briefsAgain);
      again.onclick = () => {
        if (!confirmInline("again", false)) return void (again.textContent = bw.briefsAgainSure);
        void invoke("pro_library_briefs_again").then(load).catch(fail);
        again.textContent = bw.briefsAgainStarted;
        again.setAttribute("disabled", "");
      };
      box.replaceChildren(
        row(
          bw.instructions,
          open ? null : h("button", { class: "lit-button", type: "button", onclick: () => ((open = true), draw(own, frds)) }, `${w.edit}…`),
          own ? bw.instructionsOwn : null,
        ),
        ...(open
          ? [h(
              "div",
              { class: "lib-prompt-box" },
              text,
              said ? h("div", { class: "muted setting-hint" }, said) : null,
              h(
                "div",
                { class: "lib-row" },
                h("button", { class: "lit-button on", type: "button", onclick: () => save(text.value) }, w.save),
                own ? h("button", { class: "lit-button", type: "button", onclick: () => save(null) }, bw.instructionsReset) : null,
                h("button", { class: "lit-link", type: "button", onclick: () => ((open = false), draw(own, frds)) }, w.cancel),
              ),
            )]
          : []),
        row(bw.briefsAgainTitle, again, bw.briefsAgainHow),
      );
    };
    void invoke<{ own: string | null; frds: string }>("pro_library_brief_instructions").then((x) => draw(x.own, x.frds)).catch(fail);
    return box;
  };

  /** Search by meaning: what it downloads, and on or off. */
  const meaningSection = () => {
    const m = st.view!.meaning;
    const set = (on: boolean) => void invoke("pro_library_meaning", { on }).then(load).catch(fail);
    const state = m.error ? w.meaningFailed(m.error) : m.download || m.embedding ? null : m.starting ? w.meaningStarting : m.on ? (m.ready ? w.meaningReady : w.meaningStarting) : null;
    const box = onOff(m.on || m.starting, set);
    if (m.starting) box.setAttribute("disabled", "");
    return row(w.meaningSwitch, box, h("span", null, state ?? (m.here ? w.meaningHere : w.meaningHow(m.model, mb(m.size))), meaningNote(m)), "lib-meaning");
  };

  /** A form for a paper's details. */
  const refForm = (r: Ref) => {
    const input = (v: string | number | null, type = "text") => h("input", { class: "lib-input", type, value: v ?? "" }) as HTMLInputElement;
    const title = input(r.title);
    const authors = h("textarea", { class: "lib-input", rows: 3 }) as HTMLTextAreaElement;
    authors.value = r.authors.join("\n");
    const year = input(r.year, "number");
    const venue = input(r.venue);
    const doi = input(r.doi);
    const abs = h("textarea", { class: "lib-input", rows: 5 }) as HTMLTextAreaElement;
    abs.value = r.abstract ?? "";
    const kind = h("select", { class: "lib-select" }, Object.entries(w.kinds).map(([k, v]) => h("option", { value: k, ...(r.kind === k ? { selected: true } : {}) }, v))) as HTMLSelectElement;
    const field = (label: string, el: HTMLElement, how?: string) => h("label", { class: "lib-field" }, h("span", null, label), el, how ? h("small", { class: "lit-muted" }, how) : null);
    const el = h("div", { class: "lib-form" }, field(w.title, title), field(w.authors, authors, w.authorsHow), field(w.year, year), field(w.venue, venue), field(w.kind, kind), field(w.doi, doi), field(w.abstract, abs));
    const none = (s: string) => (s.trim() ? s.trim() : null);
    return {
      el,
      value: (): Ref => ({
        ...r,
        title: none(title.value),
        authors: authors.value.split("\n").map((x) => x.trim()).filter(Boolean),
        year: year.value ? Number(year.value) : null,
        venue: none(venue.value),
        doi: none(doi.value),
        abstract: none(abs.value),
        kind: kind.value,
      }),
    };
  };

  // ---- one paper ------------------------------------------------------------------------------
  const pane = h("div", { class: "lit-pdf" });
  let viewer: EmbeddedViewer | null = null;
  let viewing: string | null = null;
  const view = (path: string | null) => {
    if (path === viewing) return;
    viewer?.dispose();
    viewer = null;
    viewing = path;
    pane.replaceChildren();
    if (!path || !ctx.viewFile) return;
    const host = h("div", { class: "lit-pdf-host" });
    pane.append(host);
    void ctx.viewFile(host, path, { line: 1 }).then((v) => {
      if (viewing === path && live) viewer = v;
      else v?.dispose();
    });
  };
  const detail = (): HTMLElement => {
    const d = st.detail;
    if (st.selected === null || !d) return h("div", { class: "lib-detail" }, message(w.pick));
    const p = d.paper;
    const parts: (HTMLElement | null)[] = [];
    if (st.editing) {
      const f = refForm(p);
      parts.push(
        f.el,
        h(
          "div",
          { class: "lib-row" },
          h("button", { class: "lit-button on", type: "button", onclick: () => void invoke("pro_library_edit", { id: p.id, reference: f.value() }).then(() => ((st.editing = false), load(), loadDetail())).catch(fail) }, w.save),
          h("button", { class: "lit-button", type: "button", onclick: () => ((st.editing = false), drawBody()) }, w.cancel),
        ),
      );
      return h("div", { class: "lib-detail" }, h("h1", null, p.title || "—"), parts);
    }
    const meta = [p.authors.join("; "), p.year, p.venue, [p.volume, p.issue && `(${p.issue})`, p.pages].filter(Boolean).join(" ")].filter(Boolean);
    parts.push(
      h("div", { class: "lib-meta" }, meta.join(" · ")),
      h(
        "div",
        { class: "lib-meta" },
        p.kind ? h("span", null, w.kinds[p.kind] ?? p.kind) : null,
        p.doi ? h("span", null, " · ", h("span", { title: p.doiChecked ? w.doiChecked : w.doiUnchecked }, `doi:${p.doi}${p.doiChecked ? " ✓" : ""}`)) : null,
      ),
      h(
        "div",
        { class: "lib-row" },
        h("button", { class: `lit-button${citing ? " on" : ""}`, type: "button", onclick: () => ((citing = !citing), drawBody()) }, w.cite),
        // What is done to the paper's record, out of the way.
        h(
          "details",
          { class: "lib-more" },
          h("summary", { class: "lit-button", title: w.moreActions }, "⋯"),
          h(
            "div",
            // Picking an item closes the menu.
            { class: "lib-more-menu", onclick: (e: Event) => (e.currentTarget as HTMLElement).closest("details")?.removeAttribute("open") },
            d.path ? h("button", { class: "lit-link", type: "button", onclick: () => ctx.openFile(d.path!) }, w.pdfInTab) : null,
            p.copies.length && modelSet() ? h("button", { class: "lit-link", type: "button", onclick: () => briefNow([p.id]) }, d.brief ? bw.briefAgainOne : bw.briefNow) : null,
            h("button", { class: "lit-link", type: "button", onclick: () => ((st.editing = true), drawBody()) }, w.edit),
            h("button", { class: "lit-link", type: "button", onclick: () => ((st.panel = { lookup: [p.id] }), drawBody()) }, w.lookUp),
            p.copies.length === 0 ? h("button", { class: "lit-link", type: "button", onclick: () => remove(p.id) }, w.remove) : null,
          ),
        ),
      ),
    );
    if (citing) {
      const copy = (what: "key" | "bibtex" | "reference", label: string) => async () => {
        try {
          const c = await invoke<{ key: string; bibtex: string; reference: string }>("pro_library_cite", { id: p.id });
          await copyText(what === "key" ? `\\cite{${c.key}}` : c[what]);
          notice(w.copied(label));
        } catch (e) {
          st.flash = String(e);
        }
        draw();
      };
      parts.push(
        h(
          "div",
          { class: "lib-row lib-cite" },
          h("span", { class: "lit-muted" }, w.copy),
          h("button", { class: "lit-button", type: "button", onclick: copy("key", "\\cite{…}") }, "\\cite{…}"),
          h("button", { class: "lit-button", type: "button", onclick: copy("bibtex", "BibTeX") }, "BibTeX"),
          h("button", { class: "lit-button", type: "button", onclick: copy("reference", w.reference) }, w.reference),
        ),
      );
    }
    const l = p.lookup;
    if (l?.outcome === "offered" && l.candidate) {
      const c = l.candidate;
      parts.push(
        h(
          "div",
          { class: "lib-offer" },
          h("div", null, w.offered(l.source ?? "")),
          h("div", { class: "lib-t" }, c.title ?? ""),
          h("div", { class: "lib-meta" }, [c.authors.join("; "), c.year, c.venue, c.doi && `doi:${c.doi}`].filter(Boolean).join(" · ")),
          h(
            "div",
            { class: "lib-row" },
            h("button", { class: "lit-button on", type: "button", onclick: () => void invoke("pro_library_candidate", { id: p.id, take: true }).then(() => (load(), loadDetail())).catch(fail) }, w.take),
            h("button", { class: "lit-button", type: "button", onclick: () => void invoke("pro_library_candidate", { id: p.id, take: false }).then(() => (load(), loadDetail())).catch(fail) }, w.notThis),
          ),
        ),
      );
    } else if (l) parts.push(h("div", { class: "lit-muted lib-small" }, l.outcome === "found" ? w.foundAt(l.source ?? "") : l.outcome === "failed" ? w.failed : w.notFound));

    // The brief: one page instead of the paper.
    const b = d.brief;
    if (b) parts.push(briefView(b));
    else {
      if (p.abstract) parts.push(h("h3", null, w.abstract), h("p", { class: "lib-abstract" }, p.abstract));
      if (p.copies.length) {
        const b = st.view!.briefs;
        const canNow = modelSet() && !b.running;
        parts.push(
          h(
            "div",
            { class: "lib-no-brief" },
            h("strong", null, bw.noBrief),
            " ",
            b.running ? bw.briefsRunning(modelName(b.model ?? "")) : "",
            canNow
              ? h("div", { class: "lib-row" }, h("button", { class: "lit-button on", type: "button", onclick: () => briefNow([p.id]) }, bw.briefNow))
              : !b.running && ctx.openSettings
                ? h("div", { class: "lib-row" }, h("button", { class: "lit-button", type: "button", onclick: () => ctx.openSettings?.() }, `${mw.setupTitle} …`))
                : null,
          ),
        );
      }
    }

    // Its PDFs, when there is more than one (or none) to say about.
    if (p.copies.length !== 1) parts.push(
      h("h3", null, w.pdfs),
      p.copies.length
        ? h(
            "div",
            null,
            p.copies.map((x) =>
              h(
                "div",
                { class: "lib-copy" },
                h("span", { class: "lib-path", title: x.path }, x.path),
                h("button", { class: "lit-link", type: "button", onclick: () => ctx.openFile(x.path) }, w.openPdf),
                p.copies.length > 1 ? h("button", { class: "lit-link", type: "button", onclick: () => void invoke<number>("pro_library_split", { path: x.path }).then(load).catch(fail) }, w.notThisPaper) : null,
              ),
            ),
          )
        : h("div", { class: "lit-muted lib-small" }, w.noPdfHere),
    );
    const main = h("div", { class: "lib-doc-main" }, h("h1", null, rich(p.title || "—")), parts);
    typesetIn(ctx, main);
    linkCites(main);
    return h("div", { class: "lib-detail" }, h("div", { class: "lib-doc" }, main, toc(main)));
  };
  /** The papers a brief cites, linked to them where the library has them (first author's family
   * name and year); the others said not to be in it. */
  const linkCites = (main: HTMLElement) => {
    const family = (a: string) => (a.includes(",") ? a.split(",")[0] : a.split(/\s+/).pop() ?? a).trim().toLowerCase();
    for (const a of main.querySelectorAll<HTMLAnchorElement>("a.lib-ref")) {
      const who = (a.dataset.author ?? "").toLowerCase();
      const year = Number(a.dataset.year);
      // Cited by its authors' initials ("BBK 2012"): matched by them, and their names spelt out.
      const initials = /^[A-Z]{2,6}$/.test(a.dataset.author ?? "");
      const p = st.view?.papers.find(
        (x) =>
          x.year === year &&
          x.authors.length > 0 &&
          x.id !== st.selected &&
          (family(x.authors[0]) === who || (initials && x.authors.length === who.length && x.authors.every((n, i) => family(n).startsWith(who[i])))),
      );
      if (p && initials) {
        const names = p.authors.map((n) => (n.includes(",") ? n.split(",")[0] : n.split(/\s+/).pop() ?? n).trim());
        const full = names.length > 3 ? `${names[0]} et al.` : names.length > 1 ? `${names.slice(0, -1).join(", ")}${names.length > 2 ? "," : ""} and ${names[names.length - 1]}` : names[0];
        a.textContent = (a.textContent ?? "").replace(a.dataset.author!, full);
      }
      a.classList.toggle("in", !!p);
      a.title = p ? `${w.inLibrary}: ${p.title ?? ""}` : w.notInLibrary;
      a.onclick = (e) => (e.preventDefault(), p ? select(p.id) : undefined);
    }
  };
  /** The brief's contents beside it, as a note app keeps them: each heading, to go to; the one
   * being read marked as the brief scrolls (`markToc`). */
  const toc = (main: HTMLElement): HTMLElement | null => {
    const heads = [...main.querySelectorAll<HTMLElement>(".lib-sec > h3")];
    if (heads.length < 3) return null;
    return h(
      "aside",
      { class: "lib-toc-side" },
      h(
        "nav",
        { class: "lib-toc", "aria-label": bw.brief },
        heads.map((x, i) =>
          h(
            "a",
            {
              href: "#",
              "data-i": i,
              onclick: (e: Event) => {
                e.preventDefault();
                const d = x.closest<HTMLElement>(".lib-detail");
                if (d) d.scrollTo({ top: x.getBoundingClientRect().top - d.getBoundingClientRect().top + d.scrollTop - 16, behavior: "smooth" });
              },
            },
            x.textContent,
          ),
        ),
      ),
    );
  };
  const markToc = (detail: HTMLElement) => {
    const links = detail.querySelectorAll<HTMLElement>(".lib-toc a");
    if (!links.length) return;
    const heads = [...detail.querySelectorAll<HTMLElement>(".lib-sec > h3")];
    const top = detail.getBoundingClientRect().top + 80;
    let at = 0;
    heads.forEach((x, i) => x.getBoundingClientRect().top <= top && (at = i));
    // At the end of the brief, the last heading is the one being read.
    if (detail.scrollTop + detail.clientHeight >= detail.scrollHeight - 4) at = heads.length - 1;
    links.forEach((a, i) => a.classList.toggle("on", i === at));
  };
  /** A paper's brief, as a note: its properties under the title (each a facet to group by), its
   * answer in a callout, then the paper's argument in one reading column. */
  const briefView = (b: Brief): HTMLElement => {
    const t = (s: string, cls?: string) => (s ? h("p", cls ? { class: cls } : null, rich(s)) : null);
    const list = (xs: string[], cls?: string) => (xs.length ? h("ul", cls ? { class: cls } : null, xs.map((x) => h("li", null, rich(x)))) : null);
    const sec = (title: string, ...body: (HTMLElement | null)[]) => {
      const kept = body.filter((x): x is HTMLElement => x !== null);
      return kept.length ? h("section", { class: "lib-sec" }, h("h3", null, title), kept) : null;
    };
    const dd = b.data;
    const period = dd.periodFrom ? (dd.periodFrom === dd.periodTo ? String(dd.periodFrom) : `${dd.periodFrom}–${dd.periodTo}`) : "";
    const chips = (k: FacetKey, xs: string[], name: (x: string) => string, cls: string) =>
      xs.length ? h("span", { class: "lib-chips" }, xs.map((x) => plainChip(name(x), { cls, title: bw.searchThis, onClick: () => pick(k, x) }))) : null;
    const th = b.theory;
    const s = b.strategy;
    const theory = b.kind === "theory";
    // The note's properties, as a note app lists them under the title.
    const prop = (label: string, value: string | HTMLElement | null) => (value ? [h("dt", null, label), h("dd", null, value)] : []);
    const props = [
      ...prop(bw.facet.kind, plainChip(bw.kindName[b.kind] ?? b.kind, { cls: "lib-kind", title: bw.searchThis, onClick: () => pick("kind", b.kind) })),
      ...prop(bw.facet.field, chips("field", [...new Set(b.jel.map((j) => j.slice(0, 2)))], (x) => fieldName(bw, x), "lib-field-chip")),
      ...prop(bw.facet.method, chips("method", s.designs, (x) => bw.designName[x] ?? x, "lib-design")),
      // Where the data come from and what they are, then the sample's years, unit and size.
      ...prop(bw.data, dd.sources.length || dd.sample ? h("span", null, dd.sources.join(", "), dd.sources.length && dd.sample ? h("span", { class: "lib-quiet" }, ` · ${dd.sample}`) : dd.sample || null) : null),
      ...prop(bw.sample, [period, dd.unit, dd.observations].filter(Boolean).join(" · ") || null),
      ...prop(bw.countries, chips("country", dd.countries, (x) => x, "lib-country")),
      ...prop(
        bw.topics,
        b.topics.length || b.jel.length
          ? h("span", { class: "lib-chips" }, b.topics.map((x) => plainChip(x, { cls: "lib-topic" })), b.jel.length ? h("span", { class: "lib-quiet" }, `JEL ${b.jel.join(", ")}`) : null)
          : null,
      ),
    ];
    return h(
      "article",
      { class: "lib-brief" },
      b.tldr ? h("div", { class: "lib-callout" }, rich(b.tldr)) : null,
      props.length ? h("dl", { class: "lib-props" }, props) : null,
      sec(bw.question, t(b.question, "lib-q"), b.motivation ? h("p", null, h("em", { class: "lib-why" }, `${bw.motivation}. `), rich(b.motivation)) : null),
      sec(bw.theory, t(th.framework), t(th.mechanism), th.hypotheses.length ? h("div", null, h("div", { class: "lib-sub" }, bw.hypotheses), list(th.hypotheses)) : null),
      theory ? null : sec(bw.strategy, t(s.identification), t(s.specification, "lib-quiet")),
      theory || !s.measures.length ? null : sec(bw.measures, h("dl", { class: "lib-props lib-measures" }, s.measures.flatMap((m) => [h("dt", null, rich(m.name)), h("dd", null, rich(m.definition))]))),
      sec(bw.results, b.results.length ? h("ol", { class: "lib-results" }, b.results.map((r) => h("li", null, rich(r.finding), r.magnitude ? [" ", h("mark", { class: "lib-mag" }, rich(r.magnitude))] : null))) : null),
      sec(bw.mechanisms, list(b.mechanisms)),
      sec(bw.robustness, list(b.robustness)),
      sec(bw.contribution, ...b.contribution.map((c) => h("p", { class: "lib-contrib" }, c.literature ? h("span", { class: "lib-contrib-lit" }, rich(c.literature), ". ") : null, rich(c.advance)))),
      sec(bw.limitations, list(b.limitations)),
      sec(bw.implications, t(b.implications)),
      h("footer", { class: "lib-brief-by" }, bw.briefBy(modelName(b.model), b.whole)),
    );
  };
  const remove = (id: number) => {
    if (!confirmInline(w.removeSure)) return;
    void invoke("pro_library_remove", { id }).then(() => (select(null), load())).catch(fail);
  };
  // The page avoids the browser's own dialogs (they stop the window); a second click confirms.
  let armed: string | null = null;
  const confirmInline = (what: string, say = true) => {
    if (armed === what) {
      armed = null;
      return true;
    }
    armed = what;
    // The button itself may say what a second click does; otherwise the message above does.
    if (say) {
      notice(what);
      draw();
    }
    setTimeout(() => (armed = null), 6000);
    return false;
  };

  // ---- import and export ----------------------------------------------------------------------
  const importBib = async () => {
    try {
      const r = await invoke<{ added: number; matched: number; skipped: number } | null>("pro_library_import");
      if (r) notice(w.imported(r.added, r.matched, r.skipped)), (st.panel = null), toList();
      await load();
      draw();
    } catch (e) {
      fail(e);
    }
  };
  const exportBib = async (ids: number[]) => {
    try {
      const where = await invoke<string | null>("pro_library_export", { papers: ids, name: "library" });
      if (where) notice(w.exported(where));
      draw();
    } catch (e) {
      fail(e);
    }
  };
  // ---- drawing --------------------------------------------------------------------------------
  let body: HTMLElement | null = null;
  let listScroll = 0;
  // A paper's details and a panel are drawn again only when what they show changes, so what is
  // typed into them stays while the library changes around them (PDFs read, a lookup running).
  let detailDrawn: { key: string; id: number | null; editing: boolean; el: HTMLElement } | null = null;
  let panelDrawn: { key: string; el: HTMLElement | null } | null = null;
  let detailScroll = { id: null as number | null, top: 0 };
  const sizes = readSizes();
  const applySizes = () => {
    body?.style.setProperty("--lib-side", `${sizes.side}px`);
    body?.style.setProperty("--lib-list", `${sizes.list}px`);
    body?.style.setProperty("--lib-list-both", `${sizes.listBoth}px`);
    body?.style.setProperty("--lib-brief", `${sizes.brief * 100}%`);
  };
  /** A bar between two columns, dragged to resize the one before it; double-click puts it back. */
  const gutter = (move: (dx: number, start: Sizes, el: HTMLElement) => void, reset: () => void) => {
    const g = h("div", { class: "lib-gutter", role: "separator", "aria-orientation": "vertical" });
    g.onpointerdown = (e: PointerEvent) => {
      e.preventDefault();
      try {
        g.setPointerCapture(e.pointerId);
      } catch {
        /* a pointer the window no longer has */
      }
      g.classList.add("on");
      const x0 = e.clientX;
      const start = { ...sizes };
      g.onpointermove = (m: PointerEvent) => (move(m.clientX - x0, start, g), applySizes());
      g.onpointerup = g.onpointercancel = () => {
        g.onpointermove = g.onpointerup = g.onpointercancel = null;
        g.classList.remove("on");
        localStorage.setItem(SIZES_KEY, JSON.stringify(sizes));
      };
    };
    g.ondblclick = () => {
      reset();
      applySizes();
      localStorage.setItem(SIZES_KEY, JSON.stringify(sizes));
    };
    return g;
  };
  const sideGutter = () => gutterSide((dx, s) => (sizes.side = clamp(s.side + dx, 140, 480)), () => (sizes.side = 220));
  const gutterSide = (...a: Parameters<typeof gutter>) => {
    const g = gutter(...a);
    g.classList.add("lib-gutter-side");
    return g;
  };
  const both = () => !!body?.classList.contains("both");
  const listGutter = () =>
    gutter(
      (dx, s) => (both() ? (sizes.listBoth = clamp(s.listBoth + dx, 200, 900)) : (sizes.list = clamp(s.list + dx, 240, 900))),
      () => (both() ? (sizes.listBoth = 280) : (sizes.list = 380)),
    );
  const briefGutter = () =>
    gutter(
      (dx, s, g) => {
        const w = g.parentElement?.getBoundingClientRect().width || 1;
        sizes.brief = clamp(s.brief + dx / w, 0.2, 0.8);
      },
      () => (sizes.brief = 0.45),
    );
  /** Where each scrolling part of the library was scrolled to, kept across a redraw. */
  const SCROLLERS = [".lib-side", ".lib-panel"];
  // What each changing part last showed, to keep it when it would show the same.
  const prev: Record<string, HTMLElement | null> = {};
  const kept = (name: string, next: HTMLElement | null) => (prev[name] = same(prev[name], next));
  // The parts of the library that stay put across redraws; what is in them changes.
  let parts: { middle: HTMLElement; open: HTMLElement; paper: HTMLElement; sideG: HTMLElement; listG: HTMLElement; briefG: HTMLElement } | null = null;
  const drawBody = () => {
    if (!body || !st.view) return;
    parts ??= {
      middle: h("div", { class: "lib-middle" }),
      open: h("div", { class: "lib-open" }),
      paper: h("div", { class: "lib-paper" }),
      sideG: sideGutter(),
      listG: listGutter(),
      briefG: briefGutter(),
    };
    const { middle, open, paper, sideG, listG, briefG } = parts;
    applySizes();
    const scrolled = SCROLLERS.map((sel) => body!.querySelector<HTMLElement>(sel)?.scrollTop ?? 0);
    const rows = shown();
    const listEl = kept("list", listOf(rows))!;
    const path = st.detail?.path ?? null;
    const reading = st.selected !== null && !st.panel;
    const hasPdf = !!path && !!st.detail?.paper.copies.length;
    view(reading && hasPdf && st.mode !== "brief" ? path : null);
    const key = JSON.stringify([st.selected, st.detail, st.editing, st.view.briefs.on, st.view.briefs.running, citing]);
    // A paper's form being filled in is kept, whatever else about the paper changes meanwhile.
    const keep = detailDrawn && (detailDrawn.key === key || (st.editing && detailDrawn.editing && detailDrawn.id === st.selected));
    const detailEl = keep ? detailDrawn!.el : detail();
    // A form is one being filled in only once the paper is there to fill it from: Edit asked of a paper still
    // being read must not keep the empty panel drawn meanwhile.
    detailDrawn = { key, id: st.selected, editing: st.editing && !!st.detail, el: detailEl };
    const panelKey = JSON.stringify([st.panel, st.view.lookup.services]);
    const p = panelDrawn?.key === panelKey ? panelDrawn.el : panel();
    panelDrawn = { key: panelKey, el: p };
    const beside = st.layout === "beside";
    if (reading) {
      // A paper open: its brief, its PDF, or both; beside the list, or on a page of its own.
      const mode = (m: typeof st.mode, label: string) =>
        h("button", { class: `lit-button${st.mode === m ? " on" : ""}`, type: "button", onclick: () => ((st.mode = m), drawBody()) }, label);
      const show = hasPdf ? st.mode : "brief";
      const layout = (to: typeof st.layout) => () => {
        st.layout = to;
        localStorage.setItem(LAYOUT_KEY, to);
        drawBody();
      };
      const paperBar = kept("paperBar", h(
          "div",
          { class: "lib-paper-bar" },
          beside ? null : h("button", { class: "lit-link lib-back", type: "button", onclick: () => (toList(), drawBody()) }, w.back),
          hasPdf ? h("div", { class: "lib-seg" }, mode("brief", w.modeBrief), mode("pdf", w.modePdf), mode("both", w.modeBoth)) : null,
          h("span", { class: "lib-grow" }),
          beside
            ? h("button", { class: "lit-button lib-icon", type: "button", title: w.asPage, "aria-label": w.asPage, onclick: layout("page") }, "⤢")
            : h("button", { class: "lit-button lib-icon", type: "button", title: w.besideList, "aria-label": w.besideList, onclick: layout("beside") }, "◫"),
          beside ? h("button", { class: "lit-button lib-icon lib-back", type: "button", title: w.close, "aria-label": w.close, onclick: () => (toList(), drawBody()) }, "×") : null,
        ));
      paper.className = `lib-paper show-${show}`;
      place(paper, [show !== "pdf" && detailEl, show === "both" && !!viewing && briefG, !!viewing && pane]);
      place(open, [paperBar, paper]);
      if (beside) {
        place(middle, [kept("batch", batch()), kept("head", listHead(rows)), listEl]);
        place(body, [kept("side", side()), sideG, middle, listG, open]);
      } else place(body, [open]);
    } else {
      place(middle, [kept("batch", batch()), p ? null : kept("head", listHead(rows)), p ?? listEl]);
      place(body, [kept("side", side()), sideG, middle]);
    }
    body.classList.toggle("reading", reading && !beside);
    body.classList.toggle("beside", reading && beside);
    // A paper's brief and PDF side by side need the room the facets would take.
    body.classList.toggle("both", reading && beside && hasPdf && st.mode === "both");
    SCROLLERS.forEach((sel, i) => {
      const el = body!.querySelector<HTMLElement>(sel);
      if (el && scrolled[i]) el.scrollTop = scrolled[i];
    });
    listEl.scrollTop = listScroll;
    listEl.onscroll = () => listEl.isConnected && (listScroll = listEl.scrollTop);
    if (detailScroll.id === st.selected) detailEl.scrollTop = detailScroll.top;
    else detailScroll = { id: st.selected, top: 0 };
    detailEl.onscroll = () => detailEl.isConnected && ((detailScroll = { id: st.selected, top: detailEl.scrollTop }), markToc(detailEl));
    requestAnimationFrame(() => markToc(detailEl));
  };
  const draw = () => {
    if (!live) return;
    drawSettings();
    if (only.settings) return;
    if (st.error && !st.view) return root.replaceChildren(message(st.error));
    if (!st.view) return root.replaceChildren(h("div", { class: "lit-empty lit-muted" }, "…"));
    if (st.view.broken) return root.replaceChildren(brokenView(st.view.broken));
    if (!st.view.folders && !st.view.papers.length)
      return root.replaceChildren(
        ...[h(
          "div",
          { class: "lib-bar" },
          h("h2", null, w.library),
          h("button", { class: "lit-button", type: "button", onclick: () => void addFolder() }, w.addFolder),
          h("button", { class: "lit-button", type: "button", onclick: () => void importBib() }, w.importBib),
        ),
        st.flash ? h("div", { class: "lib-flash" }, st.flash) : null,
        message(w.noFolder, w.noFolderHow)].filter((x): x is HTMLElement => x !== null),
      );
    const hadFocus = document.activeElement === searchBox;
    const caret = searchBox?.selectionStart ?? null;
    const flash = st.flash ?? st.view.error ?? st.view.lookup.error;
    const top = [bar(), flash ? h("div", { class: "lib-flash" }, flash, h("button", { class: "lit-link", type: "button", onclick: () => ((st.flash = null), draw()) }, "×")) : null].filter((x) => x !== null) as HTMLElement[];
    // The library's body is kept, not put back, so nothing in it loses its place or flickers:
    // only what is above it is drawn again.
    if (body && body.parentNode === root) {
      place(root, [...top.map((el) => (el.classList.contains("lib-flash") ? kept("flash", el) : el)), body, menuEl]);
    } else {
      body = h("div", { class: "lib-body" });
      root.replaceChildren(...top, body);
    }
    if (hadFocus && searchBox) {
      searchBox.focus();
      if (caret !== null) searchBox.setSelectionRange(caret, caret);
    }
    drawBody();
  };

  draw();
  void load().then(() => (only.settings ? undefined : loadDetail()));

  return {
    element: root,
    show: () => draw(),
    settings(into) {
      settingsHost = into;
      settingsDrawn = null;
      choosingModel = false;
      drawSettings();
      return () => {
        if (settingsHost === into) settingsHost = null;
        into.replaceChildren();
      };
    },
    dispose() {
      live = false;
      window.removeEventListener("frds:focused", onFocused);
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("blur", onAway);
      window.removeEventListener("resize", onAway);
      closeMenu();
      settingsHost?.replaceChildren();
      viewer?.dispose();
      if (timer) clearTimeout(timer);
      if (searchTimer) clearTimeout(searchTimer);
      for (const s of stops) s();
      root.remove();
    },
  };
}

export const LIB_STYLES = `
.lib { display: flex; flex-direction: column; height: 100%; min-height: 0; container: library / inline-size; }
.lib-bar { display: flex; align-items: center; gap: 8px; padding: 8px 12px; border-bottom: 1px solid var(--lit-line); flex-wrap: wrap; }
.lib-bar h2 { font-size: 15px; margin: 0; }
.lib-search { flex: 1; min-width: 140px; padding: 4px 8px; border: 1px solid var(--lit-line); border-radius: 5px; background: var(--bg); color: var(--fg); font: inherit; }
.lib-select, .lib-input { padding: 3px 6px; border: 1px solid var(--lit-line); border-radius: 5px; background: var(--bg); color: var(--fg); font: inherit; }
.lib-input { width: 100%; box-sizing: border-box; }
.lib-flash { padding: 6px 12px; background: var(--lit-soft); border-bottom: 1px solid var(--lit-line); display: flex; gap: 8px; align-items: center; justify-content: space-between; }
.lib-looking { display: inline-flex; gap: 6px; align-items: center; color: var(--muted); }
.lib-body { flex: 1; min-height: 0; display: grid; grid-template-columns: var(--lib-side, 220px) 5px minmax(0, 1fr); overflow: hidden; }
.lib-gutter { cursor: col-resize; background: transparent; touch-action: none; margin: 0 -2px; z-index: 2; position: relative; }
.lib-gutter:hover, .lib-gutter.on { background: var(--accent); opacity: 0.5; }
.lib-body.reading { display: flex; flex-direction: column; }
.lib-body.reading > .lib-open { flex: 1; }
.lib-body.beside { grid-template-columns: var(--lib-side, 220px) 5px minmax(220px, var(--lib-list, 380px)) 5px minmax(360px, 1fr); }
.lib-body.beside.both { grid-template-columns: minmax(200px, var(--lib-list-both, 280px)) 5px minmax(480px, 1fr); }
.lib-body.beside.both > .lib-side, .lib-body.beside.both > .lib-gutter-side { display: none; }
/* Too narrow for the facets beside a paper: the papers and the paper. Narrower still: the paper alone. */
@container library (max-width: 1050px) {
  .lib-body.beside { grid-template-columns: minmax(200px, var(--lib-list, 380px)) 5px minmax(0, 1fr); }
  .lib-body.beside > .lib-side, .lib-body.beside > .lib-gutter-side { display: none; }
}
@container library (max-width: 720px) {
  .lib-body.beside, .lib-body.beside.both { grid-template-columns: minmax(0, 1fr); }
  .lib-body.beside > :not(.lib-open) { display: none; }
  .lib-body:not(.beside):not(.reading) { grid-template-columns: minmax(0, 1fr); }
  .lib-body:not(.beside):not(.reading) > .lib-side, .lib-body:not(.beside):not(.reading) > .lib-gutter { display: none; }
}
.lib-open { min-height: 0; display: flex; flex-direction: column; overflow: hidden; }
.lib-body.beside > .lib-open { border-left: 1px solid var(--lit-line); }
.lib-grow { flex: 1; }
.lib-paper-bar { display: flex; align-items: center; gap: 12px; padding: 6px 12px; border-bottom: 1px solid var(--lit-line); }
.lib-seg { display: inline-flex; }
.lib-seg .lit-button { border-radius: 0; margin-left: -1px; }
.lib-seg .lit-button:first-child { border-radius: 5px 0 0 5px; }
.lib-seg .lit-button:last-child { border-radius: 0 5px 5px 0; }
.lib-paper { flex: 1; min-height: 0; display: grid; overflow: hidden; }
.lib-paper > * { min-width: 0; min-height: 0; }
.lib-paper.show-brief { grid-template-columns: minmax(0, 1fr); }
.lib-paper.show-pdf { grid-template-columns: minmax(0, 1fr); }
.lib-paper.show-both { grid-template-columns: minmax(0, var(--lib-brief, 45%)) 5px minmax(0, 1fr); }
.lib-paper.show-pdf .lit-pdf { border-left: 0; }
.lib-status { color: var(--muted); white-space: nowrap; }
.lib-icon { min-width: 30px; }
.lib-more { position: relative; display: inline-block; }
.lib-more > summary { list-style: none; cursor: pointer; }
.lib-more > summary::-webkit-details-marker { display: none; }
.lib-more-menu { position: absolute; left: 0; top: 110%; z-index: 5; background: var(--bg); border: 1px solid var(--lit-line); border-radius: 6px; padding: 6px; display: flex; flex-direction: column; align-items: flex-start; gap: 4px; min-width: 160px; box-shadow: 0 4px 14px rgba(0,0,0,0.12); }
.lib-body > * { min-width: 0; min-height: 0; }
.lib .lit-pdf { min-width: 0; overflow: hidden; border-left: 1px solid var(--lit-line); }
.lib-side { overflow: auto; border-right: 1px solid var(--lit-line); padding: 8px; display: flex; flex-direction: column; gap: 2px; }
.lib-side-item { display: flex; justify-content: space-between; gap: 6px; border: 0; background: none; text-align: left; padding: 3px 6px; border-radius: 4px; cursor: pointer; }
.lib-side-item:hover { background: var(--lit-soft); }
.lib-side-item.on { background: var(--accent); color: var(--accent-fg, #fff); }
.lib-side-head { margin: 10px 0 4px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
.lib-n { margin-left: auto; padding-left: 6px; color: var(--muted); font-weight: 400; font-size: 11px; font-variant-numeric: tabular-nums; }
/* Where to look: a list of places, the one shown marked by a bar as well as its colour. */
.lib-side-title { margin: 4px 6px 6px; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.lib-scopes { display: flex; flex-direction: column; gap: 1px; padding-bottom: 10px; }
.lib-scope { font-weight: 500; }
.lib-scope.on { box-shadow: inset 3px 0 0 var(--accent-fg, #fff); }
.lib-facets-title { border-top: 1px solid var(--lit-line); padding-top: 12px; margin-top: 2px; }
/* Where papers come from: each source's name with where it is beneath, and how many papers. */
.lib-sources { display: flex; flex-direction: column; gap: 1px; padding: 12px 0 10px; border-top: 1px solid var(--lit-line); margin-top: 2px; }
.lib-sources-title { display: flex; align-items: baseline; gap: 10px; }
.lib-sources-title > span { flex: 1; }
.lib-sources-title .lit-link { text-transform: none; letter-spacing: 0; font-weight: 400; font-size: 12px; }
.lib-src { align-items: flex-start; }
.lib-src-text { display: flex; flex-direction: column; min-width: 0; }
.lib-src-where { font-size: 11px; color: var(--muted); font-weight: 400; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.lib-src .lib-n { align-self: center; }
.lib-src-gone .lib-src-where, .lib-src-missing { color: var(--error, #c0392b); }
.lib-src-row.off .setting-text > div:first-child { color: var(--muted); }
.lib-src-path { font-family: var(--font-mono, ui-monospace, monospace); font-size: 11.5px; overflow-wrap: anywhere; }
.lib-src-acts { display: flex; gap: 14px; margin-top: 4px; }
/* Links that act look like links, not like the muted text around them: in the side bar (Manage…, Clear,
   a facet's other values) and under a source in its settings. */
.lib-side button.lit-link, .lib-src-acts button.lit-link { color: var(--accent); }
.lib-src-acts button.lit-link:disabled { color: var(--muted); cursor: default; text-decoration: none; }
.lib-src-sure { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 6px; }
.lib-src-sure > span { flex-basis: 100%; color: var(--fg); }
.lib-src-how p { margin: 0 0 6px; }
.lib-src-how ul { margin: 0; padding-left: 18px; display: flex; flex-direction: column; gap: 4px; }
.lib-src-how b, .lib-src-sure b { color: var(--fg); font-weight: 600; }
/* Stop using, asked: marked as Databases' Remove is when it asks. */
.lib-src-sure .lib-src-danger { border-color: var(--error, #c0392b); color: var(--error, #c0392b); }
.lib-side-item.on .lib-n { color: inherit; }
.lib-middle { display: flex; flex-direction: column; min-height: 0; border-right: 1px solid var(--lit-line); }
.lib-list { overflow: auto; flex: 1; }
.lib-item { display: flex; gap: 10px; padding: 9px 14px; border-bottom: 1px solid var(--lit-line); cursor: pointer; }
.lib-item:hover { background: var(--lit-soft); }
.lib-item.selected { background: var(--lit-soft); box-shadow: inset 3px 0 0 var(--accent); }
.lib-item-body { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 1px; }
.lib-item .lib-t { font-size: 14.5px; color: var(--accent); }
.lib-item .lib-meta { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.lib-read { font-weight: 600; }
.lib-grow { flex: 1; }
.lib-check { margin-top: 3px; }
.lib-t { font-weight: 600; line-height: 1.3; }
.lib-meta { color: var(--muted); font-size: 12px; }
.lib-snippet { font-size: 12px; color: var(--muted); }
.lib-snippet b { color: var(--fg); background: rgba(250, 204, 21, 0.35); font-weight: 600; }
.lib-marks { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; font-size: 12px; color: var(--muted); }
.lib-chips { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.lib-chip { display: inline-flex; align-items: center; height: 19px; padding: 0 7px; border-radius: 10px; font-size: 11.5px; border: 1px solid var(--lit-line); background: var(--lit-soft); white-space: nowrap; }
button.lib-chip { cursor: pointer; }
.lib-chip.on { outline: 2px solid var(--accent); outline-offset: 1px; }
.lib-design { background: #fef3c7; color: #92400e; border-color: transparent; }
.lib-db { background: #dbeafe; color: #1d4ed8; border-color: transparent; }
.dark .lib-design { background: rgba(234,179,8,0.2); color: #fde047; }
.dark .lib-db { background: rgba(59,130,246,0.22); color: #93c5fd; }
.lib-list-head { padding: 6px 14px; border-bottom: 1px solid var(--lit-line); display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.lib-list-head .lib-row { margin: 0; }
.lib-batch { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; padding: 6px 10px; border-bottom: 1px solid var(--lit-line); background: var(--lit-soft); }
.lib-detail { overflow: auto; overflow-x: hidden; padding: 26px 28px 48px; min-width: 0; overflow-wrap: anywhere; }
.lib-detail h1 { font-size: 26px; font-weight: 700; margin: 0 0 8px; line-height: 1.25; letter-spacing: -0.015em; }
.lib-detail h2.lib-card-head { font-size: 14px; margin: 18px 0 4px; border-top: 1px solid var(--lit-line); padding-top: 10px; }
.lib-detail h3 { font-size: 12px; margin: 14px 0 4px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.lib-abstract { margin: 0; line-height: 1.5; }
.lib-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin: 6px 0; }
label.lib-row { flex-wrap: nowrap; align-items: flex-start; }
label.lib-row > input[type=checkbox] { flex: none; margin-top: 0.2em; }
.lib-small { font-size: 12px; margin-top: 6px; }
.lib-offer { border: 1px solid var(--accent); border-radius: 6px; padding: 8px 10px; margin: 8px 0; display: flex; flex-direction: column; gap: 4px; }
.lib-copy { display: flex; gap: 6px; align-items: baseline; font-size: 12px; }
.lib-path { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; direction: rtl; text-align: left; flex: 1; min-width: 0; color: var(--muted); }
.lib-panel { padding: 12px 16px; overflow: auto; display: flex; flex-direction: column; gap: 8px; }
.lib-panel > * { max-width: 820px; width: 100%; box-sizing: border-box; }
.lib-panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.lib-panel-head h2 { margin: 0; }
.lib-panel h3 { margin: 0; }
.lib-field { display: flex; flex-direction: column; gap: 3px; }
.lib-form { display: flex; flex-direction: column; gap: 8px; }
.lib-by-meaning { font-style: italic; }
/* A facet: its name over its values, set in from it. A picked value is tinted in the accent, its
   count with it (any of a group's values matches); where to look, above, is filled solid. */
.lib-facet { display: flex; flex-direction: column; gap: 2px; padding: 6px 0 8px; }
.lib-facet + .lib-facet { border-top: 1px solid var(--lit-line); }
.lib-facet-head { display: flex; justify-content: space-between; align-items: baseline; margin: 2px 6px 4px; }
.lib-facet-name { font-size: 12.5px; font-weight: 650; color: var(--fg); }
.lib-fv { display: flex; align-items: center; gap: 6px; border: 0; background: none; text-align: left; padding: 3px 8px 3px 10px; border-radius: 6px; cursor: pointer; font-size: 12.5px; color: var(--fg); transition: background-color 0.12s; }
.lib-fv:hover { background: var(--lit-soft); }
.lib-fv:focus-visible, .lib-scope:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
.lib-fv-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.lib-fv.on { background: color-mix(in srgb, var(--accent) 15%, transparent); color: var(--accent); font-weight: 600; box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--accent) 30%, transparent); }
.lib-fv.on:hover { background: color-mix(in srgb, var(--accent) 22%, transparent); }
.lib-fv.on .lib-n { color: var(--accent); font-weight: 600; background: color-mix(in srgb, var(--accent) 16%, transparent); border-radius: 8px; padding: 0 6px; }
.lib-fv.zero { opacity: 0.45; }
.lib-more-values { align-self: flex-start; font-size: 12px; padding: 2px 10px; color: var(--accent); }
.lib-more-values::after { content: ""; display: inline-block; width: 5px; height: 5px; margin-left: 6px; border: solid currentColor; border-width: 0 1.5px 1.5px 0; transform: translateY(-2px) rotate(45deg); }
.lib-more-values.open::after { transform: translateY(1px) rotate(-135deg); }
.lib-pill { font-size: 11px; padding: 0 6px; border-radius: 9px; background: var(--lit-soft); color: var(--accent); white-space: nowrap; }
.lib-tldr { font-size: 13px; line-height: 1.45; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; overflow: hidden; }
/* A paper as a note: a serif title and answer, its properties, one reading column, and its
   contents beside it when the pane is wide enough. */
.lib-detail { container: detail / inline-size; position: relative; }
.lib-doc { display: grid; grid-template-columns: minmax(0, 700px); justify-content: center; gap: 0 56px; }
.lib-doc-main { min-width: 0; }
.lib-toc-side { display: none; }
@container detail (min-width: 880px) {
  .lib-doc { grid-template-columns: minmax(0, 700px) 170px; gap: 0 44px; }
  .lib-toc-side { display: block; }
}
.lib-toc { position: sticky; top: 4px; display: flex; flex-direction: column; margin-top: 150px; border-left: 1px solid var(--lit-line); font-size: 12.5px; }
.lib-toc a { color: var(--muted); text-decoration: none; padding: 4px 12px; margin-left: -1px; border-left: 2px solid transparent; line-height: 1.35; transition: color 0.15s, border-color 0.15s; }
.lib-toc a:hover { color: var(--fg); }
.lib-toc a.on { color: var(--accent); border-left-color: var(--accent); font-weight: 600; }
.lib-doc-main > h1 { font-family: Charter, "Iowan Old Style", "Source Serif 4", "Source Serif Pro", Georgia, "Noto Serif SC", "Songti SC", serif; font-size: 30px; font-weight: 700; line-height: 1.2; letter-spacing: -0.01em; margin: 6px 0 10px; }
.lib-doc-main > .lib-meta { font-size: 13.5px; }
.lib-brief { margin-top: 18px; font-size: 15px; color: color-mix(in srgb, var(--fg) 90%, var(--bg)); }
.lib-callout { font-family: Charter, "Iowan Old Style", "Source Serif 4", "Source Serif Pro", Georgia, "Noto Serif SC", "Songti SC", serif; font-size: 18px; line-height: 1.55; color: var(--fg); background: color-mix(in srgb, var(--accent) 6%, var(--bg)); border: 1px solid color-mix(in srgb, var(--accent) 16%, transparent); border-radius: 10px; padding: 16px 20px; margin: 0 0 16px; }
.lib-props { display: grid; grid-template-columns: minmax(80px, 116px) minmax(0, 1fr); gap: 0 14px; margin: 0 0 8px; padding-bottom: 14px; border-bottom: 1px solid var(--lit-line); font-size: 13.5px; }
.lib-props dt { color: var(--muted); padding: 4px 0; line-height: 1.4; }
.lib-props dd { margin: 0; padding: 3px 0; line-height: 1.45; min-width: 0; color: var(--fg); }
.lib-props dd .lib-chips { gap: 5px; }
/* Tags as a note app draws them: soft, square-ish, wrapping. */
.lib-props .lib-chip { border: 0; border-radius: 4px; height: auto; min-height: 21px; padding: 1px 7px; font-size: 12.5px; white-space: normal; line-height: 1.4; }
.lib-props .lib-kind { background: color-mix(in srgb, var(--accent) 12%, var(--bg)); color: var(--accent); font-weight: 600; }
.lib-sec { margin: 0; min-width: 0; }
.lib-detail .lib-sec h3 { font-size: 18px; font-weight: 650; color: var(--fg); text-transform: none; letter-spacing: -0.01em; margin: 34px 0 10px; scroll-margin-top: 16px; }
.lib-sec p { margin: 0 0 12px; line-height: 1.72; }
.lib-sec ul, .lib-sec ol { margin: 0 0 12px; padding-left: 22px; line-height: 1.72; }
.lib-sec li { margin-bottom: 6px; padding-left: 3px; }
.lib-sec li::marker { color: var(--muted); }
.lib-sec strong, .lib-callout strong { font-weight: 650; color: var(--fg); }
.lib-sec code, .lib-callout code { font: 0.88em ui-monospace, SFMono-Regular, Consolas, monospace; background: var(--lit-soft); border-radius: 4px; padding: 1px 5px; }
.lib-brief .fx-math-display { margin: 10px 0 14px; text-align: center; overflow-x: auto; overflow-y: hidden; }
.lib-brief .katex { font-size: 1.06em; }
.lib-q { font-size: 16.5px; font-weight: 600; color: var(--fg); line-height: 1.5 !important; }
.lib-why { color: var(--muted); font-style: normal; font-weight: 600; }
.lib-quiet { color: var(--muted); }
.lib-sub { font-size: 13px; color: var(--muted); font-weight: 600; margin: 8px 0 2px; }
.lib-measures { font-size: 14px; margin-bottom: 4px; border-bottom: 0; padding-bottom: 0; }
.lib-measures dt { color: var(--fg); font-weight: 600; }
.lib-results li { margin-bottom: 10px; }
mark.lib-mag { background: rgba(250, 204, 21, 0.32); color: inherit; border-radius: 3px; padding: 0 4px; font-weight: 600; }
.dark mark.lib-mag { background: rgba(250, 204, 21, 0.2); }
.lib-contrib { margin-bottom: 10px; }
.lib-contrib-lit { font-style: italic; color: var(--muted); }
/* A paper the brief cites: a link where the library has it, quietly underlined where not. */
a.lib-ref { color: inherit; text-decoration: underline dotted color-mix(in srgb, var(--muted) 60%, transparent); text-underline-offset: 3px; cursor: default; }
a.lib-ref.in { color: var(--accent); text-decoration: underline solid color-mix(in srgb, var(--accent) 40%, transparent); cursor: pointer; }
a.lib-ref.in:hover { text-decoration-color: var(--accent); }
/* The note's text can be selected and copied, unlike the app around it. */
.lib-detail, .lib-panel { user-select: text; -webkit-user-select: text; }
.lib-detail button, .lib-detail .lib-chip, .lib-detail summary, .lib-toc { user-select: none; -webkit-user-select: none; }
/* A paper's menu, at the pointer. */
.lib-menu { position: fixed; z-index: 50; min-width: 190px; padding: 4px; background: var(--bg); border: 1px solid var(--lit-line); border-radius: 8px; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.16); display: flex; flex-direction: column; }
.lib-menu-item { text-align: left; border: 0; background: none; color: var(--fg); font: inherit; font-size: 13px; padding: 5px 10px; border-radius: 5px; cursor: pointer; }
.lib-menu-item:hover, .lib-menu-item:focus-visible { background: var(--lit-soft); outline: none; }
.lib-menu-line { height: 1px; background: var(--lit-line); margin: 4px 2px; }
.lib-topic { background: var(--lit-soft); }
.lib-brief-by { margin-top: 40px; padding-top: 12px; border-top: 1px solid var(--lit-line); font-size: 12.5px; color: var(--muted); }
.lib-prompt { width: 100%; font: 12px/1.45 ui-monospace, SFMono-Regular, Consolas, monospace; resize: vertical; }
.lib-set { border-top: 1px solid var(--lit-line); padding-top: 10px; margin-top: 12px; display: flex; flex-direction: column; gap: 6px; }
.lib-set h3 { margin: 0 0 2px; }
/* The settings, beside the library or as a page of frds's Settings. */
/* The settings use frds's own Settings layout (cards of rows, switches): only what is theirs here. */
.lib-settings { padding: 16px; }
.lib-settings .setting-control .lib-input { width: 220px; height: 28px; }
.lib-instructions { display: contents; }
.lib-instructions > * { border-top: 1px solid var(--border); }
.lib-prompt-box { display: flex; flex-direction: column; gap: 8px; padding: 12px 16px; }
.lib-prompt-box .lib-prompt { width: 100%; box-sizing: border-box; }
.setting .lit-button { white-space: nowrap; }
.lib-or { border: 0; border-top: 1px solid var(--lit-line); margin: 4px 0; }
.lib-doi { max-width: 360px; }
.lib-kv { display: grid; grid-template-columns: max-content 1fr; gap: 2px 10px; margin: 0; }
.lib-kv dt { color: var(--muted); }
.lib-kv dd { margin: 0; min-width: 0; }
.lib-kind { background: transparent; color: var(--accent); border-color: var(--accent); font-weight: 600; }
.lib-field-chip { background: #ede9fe; color: #5b21b6; border-color: transparent; }
.dark .lib-field-chip { background: rgba(139,92,246,0.22); color: #c4b5fd; }
.lib-no-brief { margin: 12px 0; padding: 8px 10px; border: 1px dashed var(--lit-line); border-radius: 6px; color: var(--muted); }
.lib-sends { margin: 0; padding-left: 18px; font-size: 12px; color: var(--muted); }
`;

/** Put text on the clipboard, in a webview that may not allow the async way. */
async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const t = document.createElement("textarea");
    t.style.position = "fixed";
    t.style.opacity = "0";
    t.value = text;
    document.body.append(t);
    t.select();
    document.execCommand("copy");
    t.remove();
  }
}
