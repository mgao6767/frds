// Literature's library: every project's literature as one library of papers,
// searched on this computer, with lists, tags, notes and a card per paper
// (src-tauri/src/commands/library.rs). A paper is a record; its PDFs are
// copies of it, so moving a PDF keeps its notes.

import type { EmbeddedViewer, PageContext } from "../../../../src/plugins/types.ts";
import { libWords } from "./libwords.ts";
import { h, message, phrase } from "./ui.ts";

interface Evidence {
  page: number;
  sentence: string;
}
interface Design {
  id: string;
  name: string;
  mentions: number;
  evidence: Evidence[];
}
interface Card {
  summary: Evidence[];
  question: Evidence[];
  designs: Design[];
  instrument: Evidence[];
  findings: Evidence[];
  conclusion: Evidence[];
}
interface Distilled {
  kind: string | null;
  methods: { id: string; main: boolean; evidence: Evidence }[];
  identification: [string, Evidence] | null;
  unit: string | null;
  fromYear: number | null;
  toYear: number | null;
  countries: string[];
  observations: string | null;
  sources: string[];
  treatment: string | null;
  outcomes: string[];
  sample: Evidence | null;
  question: [string, Evidence] | null;
  findings: { claim: string; direction: string; size: string; evidence: Evidence }[];
  mechanism: string | null;
  contribution: string | null;
  model: string;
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
  tags: string[];
  lists: number[];
  designs: string[];
  databases: [string, string][];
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
interface View {
  papers: Row[];
  lists: List[];
  tags: [string, number][];
  folders: number;
  projectFolders: number;
  syncing: boolean;
  error: string | null;
  lookup: { running: boolean; progress: [number, number] | null; error: string | null; services: string[] };
  broken: { why: string; newer: boolean; file: string; backup: string | null } | null;
  distil: { on: boolean; running: boolean; done: number; total: number; model: string | null; error: string | null };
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
  note: string;
  card: Card | null;
  distilled: Distilled | null;
  databases: [string, string][];
  path: string | null;
}
interface Settings {
  phds: boolean;
  crossref: boolean;
  openalexKey: string | null;
  email: string | null;
}

type Scope = { kind: "all" } | { kind: "project" } | { kind: "nopdf" } | { kind: "tocheck" } | { kind: "list"; id: number } | { kind: "tag"; tag: string };
type Sort = "relevance" | "newest" | "year" | "title";
type Panel = null | "settings" | "add" | { lookup: number[] };

const CHUNK = 150;
const SETTLE_MS = 300;

export interface LibraryHandle {
  element: HTMLElement;
  /** Draw again (the page came back to the library). */
  show(): void;
  dispose(): void;
}

/** The library, drawn into its own element; `seg` is the page's switch between its views. */
export function mountLibrary(ctx: PageContext, seg: () => HTMLElement, selected: number | null, onSelect: (id: number | null) => void): LibraryHandle {
  const w = libWords(ctx.locale);
  const pro = ctx.pro!;
  const root = h("div", { class: "lib" });
  let live = true;
  const st = {
    view: null as View | null,
    error: null as string | null,
    flash: null as string | null,
    query: "",
    hits: null as Map<number, Hit> | null,
    scope: { kind: "all" } as Scope,
    designs: new Set<string>(),
    dbs: new Set<string>(),
    sort: "newest" as Sort,
    selected,
    checked: new Set<number>(),
    detail: null as Detail | null,
    editing: false,
    panel: null as Panel,
    drawn: CHUNK,
    items: null as { paper: number; note: string }[] | null,
    showPdf: true,
  };

  const invoke = <T,>(cmd: string, args: Record<string, unknown> = {}) => pro.invoke<T>(cmd, args);
  /** The paper's citations shown, to copy. */
  let citing = false;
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
      const changed = JSON.stringify(v) !== JSON.stringify(st.view);
      st.view = v;
      st.error = null;
      if (st.query) await search(false);
      if (st.scope.kind === "list") await loadItems(false);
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

  const loadItems = async (redraw = true) => {
    if (st.scope.kind !== "list") return;
    st.items = await invoke<{ paper: number; note: string }[]>("pro_library_list_items", { list: st.scope.id }).catch(() => []);
    if (redraw) drawBody();
  };

  const loadDetail = async (redraw = true) => {
    if (st.selected === null) {
      st.detail = null;
    } else {
      try {
        st.detail = await invoke<Detail>("pro_library_paper", { id: st.selected });
      } catch {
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
      case "list":
        return p.lists.includes(s.id);
      case "tag":
        return p.tags.includes(s.tag);
    }
  };
  const scoped = (): Row[] => (st.view?.papers ?? []).filter(inScope).filter((p) => !st.hits || st.hits.has(p.id));
  const shown = (): Row[] => {
    const v = scoped().filter((p) => [...st.designs].every((d) => p.designs.includes(d)) && [...st.dbs].every((d) => p.databases.some((x) => x[0] === d)));
    if (st.scope.kind === "list" && st.items && !st.hits) {
      const at = new Map(st.items.map((x, i) => [x.paper, i]));
      return v.sort((a, b) => (at.get(a.id) ?? 1e9) - (at.get(b.id) ?? 1e9));
    }
    const sort = st.hits && st.sort === "newest" ? "relevance" : st.sort;
    const title = (p: Row) => (p.title ?? "").toLowerCase();
    if (sort === "relevance" && st.hits) return v.sort((a, b) => (st.hits!.get(b.id)?.score ?? 0) - (st.hits!.get(a.id)?.score ?? 0));
    if (sort === "year") return v.sort((a, b) => (b.year ?? 0) - (a.year ?? 0) || title(a).localeCompare(title(b)));
    if (sort === "title") return v.sort((a, b) => title(a).localeCompare(title(b)));
    return v.sort((a, b) => b.added - a.added || b.id - a.id);
  };
  const count = (rows: Row[], key: (p: Row) => string[]) => {
    const m = new Map<string, number>();
    for (const p of rows) for (const k of new Set(key(p))) m.set(k, (m.get(k) ?? 0) + 1);
    return [...m.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  };

  // ---- pieces ---------------------------------------------------------------------------------
  const authorsShort = (a: string[]) => {
    const fam = a.map((x) => x.split(",")[0].trim()).filter(Boolean);
    return fam.length > 3 ? `${fam[0]} et al.` : fam.join(", ");
  };
  const designChip = (id: string, opts: { on?: boolean; onClick?: () => void; n?: number } = {}) =>
    h(opts.onClick ? "button" : "span", { class: `lib-chip lib-design${opts.on ? " on" : ""}`, type: opts.onClick ? "button" : undefined, onclick: opts.onClick }, w.designName[id] ?? id, opts.n !== undefined ? h("span", { class: "lib-n" }, opts.n) : null);
  const plainChip = (text: string, opts: { on?: boolean; onClick?: () => void; n?: number; cls?: string; title?: string } = {}) =>
    h(opts.onClick ? "button" : "span", { class: `lib-chip ${opts.cls ?? ""}${opts.on ? " on" : ""}`, type: opts.onClick ? "button" : undefined, onclick: opts.onClick, title: opts.title }, text, opts.n !== undefined ? h("span", { class: "lib-n" }, opts.n) : null);

  // ---- the bar --------------------------------------------------------------------------------
  let searchBox: HTMLInputElement | null = null;
  const bar = () => {
    const v = st.view!;
    searchBox = h("input", { type: "search", class: "lib-search", placeholder: w.search, title: w.searchHelp, value: st.query }) as HTMLInputElement;
    searchBox.oninput = () => {
      st.query = searchBox!.value;
      st.drawn = CHUNK;
      if (searchTimer) clearTimeout(searchTimer);
      searchTimer = setTimeout(() => void search(), 200);
    };
    const sort = h(
      "select",
      { class: "lib-select", title: w.sort, onchange: (e: Event) => ((st.sort = (e.target as HTMLSelectElement).value as Sort), drawBody()) },
      (["relevance", "newest", "year", "title"] as Sort[]).map((s) => h("option", { value: s, ...(st.sort === s ? { selected: true } : {}) }, { relevance: w.byRelevance, newest: w.byNewest, year: w.byYear, title: w.byTitle }[s])),
    );
    const l = v.lookup;
    return h(
      "div",
      { class: "lib-bar" },
      h("h2", null, w.library),
      h("span", { class: "lit-muted" }, v.syncing ? w.syncing : w.papers(v.papers.length)),
      searchBox,
      sort,
      seg(),
      h("button", { class: "lit-button", type: "button", onclick: () => void importBib() }, w.importBib),
      h("button", { class: "lit-button", type: "button", onclick: () => void exportNotes() }, w.exportNotes),
      h("button", { class: "lit-button", type: "button", onclick: () => ((st.panel = "add"), drawBody()) }, w.addPaper),
      l.running
        ? h("span", { class: "lib-looking" }, l.progress ? w.lookingUp(l.progress[0], l.progress[1]) : "…", h("button", { class: "lit-link", type: "button", onclick: () => void invoke("pro_library_lookup_stop").then(load) }, w.stop))
        : null,
      meaningNote(v.meaning),
      h("button", { class: "lit-button", type: "button", title: w.lookupSettings, onclick: () => ((st.panel = "settings"), drawBody()) }, "⚙"),
    );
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

  // ---- the side -------------------------------------------------------------------------------
  const side = () => {
    const v = st.view!;
    const all = v.papers;
    const item = (label: string, n: number, scope: Scope) => {
      const on = JSON.stringify(scope) === JSON.stringify(st.scope);
      return h("button", { class: `lib-side-item${on ? " on" : ""}`, type: "button", onclick: () => setScope(scope) }, h("span", null, label), h("span", { class: "lib-n" }, n));
    };
    const rows = scoped();
    const newList = h("input", { class: "lib-new-list", placeholder: w.newList }) as HTMLInputElement;
    newList.onkeydown = (e) => {
      if (e.key !== "Enter" || !newList.value.trim()) return;
      void invoke<number>("pro_library_list_create", { name: newList.value, papers: [...st.checked] })
        .then((id) => (st.checked.clear(), (st.scope = { kind: "list", id }), load()))
        .catch(fail);
    };
    const toCheck = all.filter((p) => p.lookup === "offered").length;
    const designs = count(rows, (p) => p.designs);
    const dbs = count(rows, (p) => p.databases.map((d) => d[0]));
    const dbName = new Map(all.flatMap((p) => p.databases));
    return h(
      "div",
      { class: "lib-side" },
      item(w.all, all.length, { kind: "all" }),
      v.projectFolders ? item(w.thisProject, all.filter((p) => p.inProject).length, { kind: "project" }) : null,
      item(w.noPdf, all.filter((p) => p.copies === 0).length, { kind: "nopdf" }),
      toCheck ? item(w.toCheck, toCheck, { kind: "tocheck" }) : null,
      h("div", { class: "lib-side-head" }, w.lists),
      v.lists.map((l) => item(l.name, l.papers, { kind: "list", id: l.id })),
      newList,
      v.tags.length ? h("div", { class: "lib-side-head" }, w.tags) : null,
      v.tags.length ? h("div", { class: "lib-chips" }, v.tags.slice(0, 40).map(([t, n]) => plainChip(t, { n, cls: "lib-tag", on: st.scope.kind === "tag" && st.scope.tag === t, onClick: () => setScope(st.scope.kind === "tag" && st.scope.tag === t ? { kind: "all" } : { kind: "tag", tag: t }) }))) : null,
      designs.length ? h("div", { class: "lib-side-head" }, w.designs) : null,
      designs.length ? h("div", { class: "lib-chips" }, designs.map(([d, n]) => designChip(d, { n, on: st.designs.has(d), onClick: () => toggle(st.designs, d) }))) : null,
      dbs.length ? h("div", { class: "lib-side-head" }, w.databases) : null,
      dbs.length ? h("div", { class: "lib-chips" }, dbs.slice(0, 24).map(([d, n]) => plainChip(dbName.get(d) ?? d, { n, cls: "lib-db", on: st.dbs.has(d), onClick: () => toggle(st.dbs, d) }))) : null,
    );
  };
  const toggle = (set: Set<string>, k: string) => {
    if (set.has(k)) set.delete(k);
    else set.add(k);
    st.drawn = CHUNK;
    drawBody();
  };
  const setScope = (s: Scope) => {
    st.scope = s;
    st.drawn = CHUNK;
    st.items = null;
    if (s.kind === "list") void loadItems();
    else drawBody();
  };

  // ---- the list -------------------------------------------------------------------------------
  const listOf = (rows: Row[]) => {
    const inList = st.scope.kind === "list" ? st.scope.id : null;
    const items = new Map((st.items ?? []).map((x) => [x.paper, x.note]));
    const move = (id: number, by: number) => {
      if (inList === null || !st.items) return;
      const order = st.items.map((x) => x.paper);
      const i = order.indexOf(id);
      const j = i + by;
      if (i < 0 || j < 0 || j >= order.length) return;
      [order[i], order[j]] = [order[j], order[i]];
      st.items = order.map((p) => ({ paper: p, note: items.get(p) ?? "" }));
      drawBody();
      void invoke("pro_library_list_order", { list: inList, papers: order }).catch(fail);
    };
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
            const itemNote = inList !== null ? (items.get(p.id) ?? "") : null;
            return h(
              "div",
              { class: `lib-item${p.id === st.selected ? " selected" : ""}`, onclick: () => select(p.id) },
              box,
              h(
                "div",
                { class: "lib-item-body" },
                h("div", { class: "lib-t" }, p.title || "—"),
                meta ? h("div", { class: "lib-meta" }, meta) : null,
                p.designs.length || p.tags.length || p.databases.length
                  ? h("div", { class: "lib-chips" }, p.designs.filter((d) => d !== "fe").map((d) => designChip(d)), p.databases.slice(0, 4).map((d) => plainChip(d[1].replace(/\s*\(.*\)\s*$/, ""), { cls: "lib-db" })), p.tags.map((t) => plainChip(t, { cls: "lib-tag" })))
                  : null,
                snippet,
                itemNote !== null && itemNote ? h("div", { class: "lib-item-note" }, itemNote) : null,
              ),
              h(
                "div",
                { class: "lib-marks" },
                p.copies ? h("span", { title: w.pdfs }, "📄") : null,
                p.hasNote ? h("span", { title: w.note }, "✎") : null,
                p.lookup === "offered" ? h("span", { title: w.toCheck }, "?") : null,
                inList !== null && !st.hits
                  ? h("span", { class: "lib-move" }, h("button", { class: "lit-link", type: "button", title: w.up, onclick: (e: Event) => (e.stopPropagation(), move(p.id, -1)) }, "↑"), h("button", { class: "lit-link", type: "button", title: w.down, onclick: (e: Event) => (e.stopPropagation(), move(p.id, 1)) }, "↓"))
                  : null,
              ),
            );
          })
        : message(st.view!.papers.length ? w.noMatch : w.empty),
      rows.length > st.drawn ? h("button", { class: "lit-link lit-more", type: "button", onclick: () => ((st.drawn += CHUNK), drawBody()) }, w.more(rows.length - st.drawn)) : null,
    );
    return el;
  };

  /** Above the papers: ticking all those shown, and a list's name, note and deleting it. */
  const listHead = (rows: Row[]) => {
    const all = h("input", { type: "checkbox", class: "lib-check", title: w.tickAll, checked: rows.length > 0 && rows.every((p) => st.checked.has(p.id)) }) as HTMLInputElement;
    all.onclick = () => {
      if (all.checked) for (const p of rows) st.checked.add(p.id);
      else for (const p of rows) st.checked.delete(p.id);
      drawBody();
    };
    const head = h("div", { class: "lib-list-head" }, h("label", { class: "lib-row" }, all, h("span", { class: "lit-muted" }, w.papers(rows.length))));
    const s = st.scope;
    if (s.kind !== "list") return head;
    const list = st.view!.lists.find((l) => l.id === s.id);
    if (!list) return head;
    const name = h("input", { class: "lib-input lib-list-name", value: list.name, title: w.listName }) as HTMLInputElement;
    const note = h("input", { class: "lib-input", value: list.note, placeholder: w.listNote }) as HTMLInputElement;
    const save = () => {
      if (!name.value.trim()) return;
      void invoke("pro_library_list_update", { id: list.id, name: name.value.trim(), note: note.value }).then(load).catch(fail);
    };
    name.onchange = save;
    note.onchange = save;
    const del = h("button", { class: "lit-link", type: "button" }, w.deleteList);
    del.onclick = () => {
      if (!confirmInline(w.deleteListSure(list.name))) return;
      void invoke("pro_library_list_remove", { id: list.id })
        .then(() => ((st.scope = { kind: "all" }), (st.flash = null), load()))
        .catch(fail);
    };
    head.prepend(h("div", { class: "lib-row" }, name, del), note);
    return head;
  };

  // ---- what is done to the papers picked ------------------------------------------------------
  const batch = () => {
    if (!st.checked.size) return null;
    const ids = [...st.checked];
    const lists = st.view!.lists;
    const add = h(
      "select",
      {
        class: "lib-select",
        onchange: (e: Event) => {
          const v = (e.target as HTMLSelectElement).value;
          if (!v) return;
          void invoke("pro_library_list_add", { list: Number(v), papers: ids }).then(load).catch(fail);
        },
      },
      h("option", { value: "" }, `${w.addToList}…`),
      lists.map((l) => h("option", { value: String(l.id) }, l.name)),
    );
    return h(
      "div",
      { class: "lib-batch" },
      h("strong", null, w.selected(ids.length)),
      lists.length ? add : null,
      st.scope.kind === "list" ? h("button", { class: "lit-button", type: "button", onclick: () => void invoke("pro_library_list_drop", { list: (st.scope as { id: number }).id, papers: ids }).then(() => (st.checked.clear(), load())).catch(fail) }, w.removeFromList) : null,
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
    if (p === "settings") {
      const box = h("div", { class: "lib-panel" }, h("h3", null, w.lookupSettings), h("div", { class: "lit-muted" }, "…"));
      void invoke<Settings>("pro_library_lookup_settings").then((s) => {
        const phds = h("input", { type: "checkbox", checked: s.phds }) as HTMLInputElement;
        const crossref = h("input", { type: "checkbox", checked: s.crossref }) as HTMLInputElement;
        const email = h("input", { type: "email", class: "lib-input", value: s.email ?? "", placeholder: "name@example.org" }) as HTMLInputElement;
        const key = h("input", { type: "password", class: "lib-input", value: s.openalexKey ?? "" }) as HTMLInputElement;
        box.replaceChildren(
          h("h3", null, w.lookupSettings),
          h("p", { class: "lit-muted" }, w.lookupWhat(["phds.io", "Crossref", "OpenAlex"].join(", "))),
          h("label", { class: "lib-row" }, phds, " phds.io"),
          h("label", { class: "lib-row" }, crossref, " Crossref"),
          h("label", { class: "lib-field" }, h("span", null, w.lookupEmail), email, h("small", { class: "lit-muted" }, w.lookupEmailHow)),
          h("label", { class: "lib-field" }, h("span", null, w.openalexKey), key, h("small", { class: "lit-muted" }, w.openalexKeyHow)),
          distilSection(),
          meaningSection(),
          h(
            "div",
            { class: "lib-row" },
            h(
              "button",
              {
                class: "lit-button on",
                type: "button",
                onclick: () =>
                  void invoke("pro_library_lookup_settings_set", { settings: { phds: phds.checked, crossref: crossref.checked, email: email.value || null, openalexKey: key.value || null } })
                    .then(() => (close(), load()))
                    .catch(fail),
              },
              w.save,
            ),
            h("button", { class: "lit-button", type: "button", onclick: close }, w.cancel),
          ),
        );
      });
      return box;
    }
    if (p === "add") {
      const f = refForm({ title: null, authors: [], year: null, venue: null, doi: null, abstract: null, kind: "article", volume: null, issue: null, pages: null, url: null });
      return h(
        "div",
        { class: "lib-panel" },
        h("h3", null, w.addPaper),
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
        h("button", { class: "lit-button", type: "button", onclick: () => ((st.panel = "settings"), drawBody()) }, w.lookupSettings),
        h("button", { class: "lit-button", type: "button", onclick: close }, w.cancel),
      ),
    );
  };

  /** Distilling papers with the literature model: what it does, how far it is, and on or off. */
  const distilSection = () => {
    const x = st.view!.distil;
    const set = (on: boolean) => void invoke("pro_library_distil", { on }).then(load).catch(fail);
    return h(
      "div",
      { class: "lib-distil" },
      h("h3", null, w.distil),
      h("p", { class: "lit-muted" }, w.distilHow),
      h("div", null, w.distilDone(x.done, x.total), x.running && x.model ? h("span", { class: "lib-looking" }, " ", w.distilRunning(x.model)) : null),
      x.error ? h("div", { class: "lit-error" }, x.error) : null,
      h("div", { class: "lib-row" }, x.on ? h("button", { class: "lit-button", type: "button", onclick: () => set(false) }, w.distilOff) : h("button", { class: "lit-button on", type: "button", onclick: () => set(true) }, w.distilOn)),
    );
  };

  /** Search by meaning: what it is, what it downloads, and on or off. */
  const meaningSection = () => {
    const m = st.view!.meaning;
    const set = (on: boolean) => void invoke("pro_library_meaning", { on }).then(load).catch(fail);
    const state = m.error ? w.meaningFailed(m.error) : m.download || m.embedding ? null : m.starting ? w.meaningStarting : m.on ? (m.ready ? w.meaningReady : w.meaningStarting) : null;
    return h(
      "div",
      { class: "lib-meaning" },
      h("h3", null, w.meaning),
      h("p", { class: "lit-muted" }, w.meaningHow(m.model, mb(m.size))),
      state ? h("div", null, state) : null,
      meaningNote(m),
      m.starting ? null : h("div", { class: "lib-row" }, m.on ? h("button", { class: "lit-button", type: "button", onclick: () => set(false) }, w.meaningOff) : h("button", { class: "lit-button on", type: "button", onclick: () => set(true) }, m.here ? w.meaningOnHere : w.meaningOn(mb(m.size)))),
    );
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
  const openAt = (path: string | null) => (page: number, words: string) => {
    if (!path) return;
    if (viewer && viewing === path) viewer.show(page, words);
    else ctx.openFile(path, page, words);
  };

  const detail = (): HTMLElement => {
    const d = st.detail;
    if (st.selected === null || !d) return h("div", { class: "lib-detail" }, message(w.pick));
    const p = d.paper;
    const open = openAt(d.path);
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
        h("button", { class: "lit-button", type: "button", onclick: () => ((st.editing = true), drawBody()) }, w.edit),
        h("button", { class: "lit-button", type: "button", onclick: () => ((st.panel = { lookup: [p.id] }), drawBody()) }, w.lookUp),
        d.path ? h("button", { class: "lit-button", type: "button", onclick: () => ((st.showPdf = !st.showPdf), drawBody()) }, "PDF") : null,
        h("button", { class: "lit-button", type: "button", onclick: () => ((citing = !citing), drawBody()) }, w.cite),
        p.copies.length === 0 ? h("button", { class: "lit-link", type: "button", onclick: () => remove(p.id) }, w.remove) : null,
      ),
    );
    if (citing) {
      const copy = (what: "key" | "bibtex" | "reference", label: string) => async () => {
        try {
          const c = await invoke<{ key: string; bibtex: string; reference: string }>("pro_library_cite", { id: p.id });
          await copyText(what === "key" ? `\\cite{${c.key}}` : c[what]);
          st.flash = w.copied(label);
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

    // The card.
    const c = d.card;
    const quotes = (ev: Evidence[]) => ev.map((e) => h("div", { class: "lit-quote" }, h("span", { class: "lit-quote-text" }, e.sentence), " ", h("button", { class: "lit-link", type: "button", onclick: () => open(e.page, phrase(e.sentence)) }, w.page(e.page))));
    // A sentence once on the card: an abstract's first sentence is often its question too.
    const said = new Set<string>();
    const fresh = (ev: Evidence[]) => ev.filter((e) => !said.has(e.sentence) && said.add(e.sentence));
    const section = (title: string, ev: Evidence[]) => {
      const left = fresh(ev);
      return left.length ? [h("h3", null, title), ...quotes(left)] : [];
    };
    parts.push(h("h2", { class: "lib-card-head" }, w.card));
    if (p.abstract) {
      parts.push(h("h3", null, w.summary), h("p", { class: "lib-abstract" }, p.abstract));
      for (const e of c?.summary ?? []) said.add(e.sentence);
    }
    else if (c?.summary.length) parts.push(...section(w.summaryFromPdf, c.summary));
    if (c) {
      parts.push(...section(w.question, c.question));
      if (c.designs.length)
        parts.push(
          h("h3", null, w.design),
          ...c.designs.flatMap((x) => [h("div", { class: "lib-design-line" }, designChip(x.id)), ...quotes(x.evidence.slice(0, 1))]),
        );
      parts.push(...section(w.instrument, c.instrument), ...section(w.findings, c.findings), ...section(w.conclusion, c.conclusion));
    }
    // What the literature model distilled: each part with the paper's words, a method a search.
    const x = d.distilled;
    if (x && (x.kind || x.methods.length || x.question || x.unit || x.findings.length)) {
      const searchFor = (q: string) => {
        st.query = q;
        if (searchBox) searchBox.value = q;
        void search();
      };
      const line = (label: string, value: string | null | undefined) => (value ? h("div", { class: "lib-distilled-line" }, h("span", { class: "lit-muted" }, `${label}: `), value) : null);
      const years = x.fromYear ? (x.toYear && x.toYear !== x.fromYear ? `${x.fromYear}–${x.toYear}` : String(x.fromYear)) : null;
      parts.push(
        h("h2", { class: "lib-card-head" }, w.distilled),
        line(w.paperKind, x.kind ? w.kindName[x.kind] ?? x.kind : null),
        x.question ? h("div", null, h("h3", null, w.question), h("p", null, x.question[0]), quotes([x.question[1]])) : null,
        x.methods.length
          ? h(
              "div",
              null,
              h("h3", null, w.methods),
              ...x.methods.flatMap((m) => [
                h("div", { class: "lib-design-line" }, plainChip(w.methodName[m.id] ?? m.id, { cls: m.main ? "lib-design" : "lib-design lib-minor", title: w.searchMethod, onClick: () => searchFor(`method:${m.id}`) })),
                ...quotes([m.evidence]),
              ]),
            )
          : null,
        x.identification ? h("div", null, h("h3", null, w.identification), h("p", null, x.identification[0]), quotes([x.identification[1]])) : null,
        x.unit || years || x.countries.length || x.observations
          ? h(
              "div",
              null,
              h("h3", null, w.sample),
              line(w.unit, x.unit),
              line(w.period, years),
              line(w.countries, x.countries.join(", ")),
              line(w.observations, x.observations),
              line(w.sources, x.sources.join(", ")),
              line(w.treatment, x.treatment),
              line(w.outcomes, x.outcomes.join("; ")),
              x.sample ? quotes([x.sample]) : null,
            )
          : null,
        x.findings.length
          ? h(
              "div",
              null,
              h("h3", null, w.findings),
              ...x.findings.flatMap((f) => [h("p", null, `${{ positive: "↑ ", negative: "↓ ", none: "○ ", mixed: "± " }[f.direction] ?? ""}${f.claim}${f.size ? ` (${f.size})` : ""}`), ...quotes([f.evidence])]),
            )
          : null,
        line(w.mechanism, x.mechanism),
        line(w.contribution, x.contribution),
        h("div", { class: "lit-muted lib-small" }, w.distilledWhy(x.model)),
      );
    }
    if (d.databases.length) parts.push(h("h3", null, w.dataUsed), h("div", { class: "lib-chips" }, d.databases.map((x) => plainChip(x[1], { cls: "lib-db" }))));
    if (!c && p.copies.length) parts.push(h("div", { class: "lit-muted lib-small" }, w.notRead));
    else if (c && !p.abstract && !c.summary.length && !c.question.length && !c.designs.length && !c.findings.length) parts.push(h("div", { class: "lit-muted lib-small" }, w.cardNone));
    if (c) parts.push(h("div", { class: "lit-muted lib-small" }, w.cardWhy));

    // Tags and lists.
    const tags = h("input", { class: "lib-input", placeholder: w.tagsHow, value: p.tags.join(", ") }) as HTMLInputElement;
    tags.onchange = () => void invoke("pro_library_tags", { id: p.id, tags: tags.value.split(",").map((t) => t.trim()).filter(Boolean) }).then(load).catch(fail);
    const lists = st.view!.lists;
    const addTo = h(
      "select",
      { class: "lib-select", onchange: (e: Event) => { const v = (e.target as HTMLSelectElement).value; if (v) void invoke("pro_library_list_add", { list: Number(v), papers: [p.id] }).then(() => (load(), loadDetail())).catch(fail); } },
      h("option", { value: "" }, `${w.addToList}…`),
      lists.filter((x) => !p.lists.includes(x.id)).map((x) => h("option", { value: String(x.id) }, x.name)),
    );
    parts.push(
      h("h3", null, w.tags),
      tags,
      h("h3", null, w.inLists),
      h(
        "div",
        { class: "lib-chips" },
        p.lists.map((id) => {
          const x = lists.find((y) => y.id === id);
          return x ? plainChip(`${x.name} ×`, { cls: "lib-list-chip", title: w.removeFromList, onClick: () => void invoke("pro_library_list_drop", { list: id, papers: [p.id] }).then(() => (load(), loadDetail())).catch(fail) }) : null;
        }),
        lists.length ? addTo : null,
      ),
    );
    if (st.scope.kind === "list" && p.lists.includes(st.scope.id)) {
      const list = st.scope.id;
      const note = h("input", { class: "lib-input", placeholder: w.itemNote, value: st.items?.find((x) => x.paper === p.id)?.note ?? "" }) as HTMLInputElement;
      note.onchange = () => void invoke("pro_library_item_note", { list, paper: p.id, note: note.value }).then(() => loadItems()).catch(fail);
      parts.push(note);
    }
    const note = h("textarea", { class: "lib-input lib-note", rows: 4, placeholder: w.noteHow }) as HTMLTextAreaElement;
    note.value = d.note;
    note.onchange = () => void invoke("pro_library_note", { id: p.id, body: note.value }).then(load).catch(fail);
    parts.push(h("h3", null, w.note), note);

    // Its PDFs.
    parts.push(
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
    return h("div", { class: "lib-detail" }, h("h1", null, p.title || "—"), parts);
  };
  const remove = (id: number) => {
    if (!confirmInline(w.removeSure)) return;
    void invoke("pro_library_remove", { id }).then(() => (select(null), load())).catch(fail);
  };
  // The page avoids the browser's own dialogs (they stop the window); a second click confirms.
  let armed: string | null = null;
  const confirmInline = (what: string) => {
    if (armed === what) {
      armed = null;
      return true;
    }
    armed = what;
    st.flash = `${what} ↻`;
    draw();
    setTimeout(() => (armed = null), 6000);
    return false;
  };

  // ---- import and export ----------------------------------------------------------------------
  const importBib = async () => {
    try {
      const r = await invoke<{ added: number; matched: number; skipped: number } | null>("pro_library_import");
      if (r) st.flash = w.imported(r.added, r.matched, r.skipped);
      await load();
      draw();
    } catch (e) {
      fail(e);
    }
  };
  const exportBib = async (ids: number[]) => {
    try {
      const name = st.scope.kind === "list" ? (st.view!.lists.find((l) => l.id === (st.scope as { id: number }).id)?.name ?? "library") : "library";
      const where = await invoke<string | null>("pro_library_export", { papers: ids, name });
      if (where) st.flash = w.exported(where);
      draw();
    } catch (e) {
      fail(e);
    }
  };
  const exportNotes = async () => {
    try {
      const n = await invoke<number | null>("pro_library_export_notes");
      if (n !== null) st.flash = w.notesExported(n);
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
  let detailDrawn: { key: string; el: HTMLElement } | null = null;
  let panelDrawn: { key: string; el: HTMLElement | null } | null = null;
  let detailScroll = { id: null as number | null, top: 0 };
  const drawBody = () => {
    if (!body || !st.view) return;
    const rows = shown();
    const listEl = listOf(rows);
    const path = st.detail?.path ?? null;
    view(st.showPdf ? path : null);
    const item = st.items?.find((x) => x.paper === st.selected) ?? null;
    const key = JSON.stringify([st.selected, st.detail, st.editing, st.view.lists, st.scope, item, citing]);
    const detailEl = detailDrawn?.key === key ? detailDrawn.el : detail();
    detailDrawn = { key, el: detailEl };
    const panelKey = JSON.stringify([st.panel, st.view.lookup.services]);
    const p = panelDrawn?.key === panelKey ? panelDrawn.el : panel();
    panelDrawn = { key: panelKey, el: p };
    // Only search by meaning's part of the settings follows its progress; what is typed above it stays.
    p?.querySelector(".lib-meaning")?.replaceWith(meaningSection());
    p?.querySelector(".lib-distil")?.replaceWith(distilSection());
    body.replaceChildren(...[side(), h("div", { class: "lib-middle" }, batch(), p ? null : listHead(rows), p ?? listEl), detailEl, viewing ? pane : null].filter((x): x is HTMLElement => x !== null));
    body.classList.toggle("with-pdf", !!viewing);
    listEl.scrollTop = listScroll;
    listEl.onscroll = () => listEl.isConnected && (listScroll = listEl.scrollTop);
    if (detailScroll.id === st.selected) detailEl.scrollTop = detailScroll.top;
    else detailScroll = { id: st.selected, top: 0 };
    detailEl.onscroll = () => detailEl.isConnected && (detailScroll = { id: st.selected, top: detailEl.scrollTop });
  };
  const draw = () => {
    if (!live) return;
    if (st.error && !st.view) return root.replaceChildren(message(st.error));
    if (!st.view) return root.replaceChildren(h("div", { class: "lit-empty lit-muted" }, "…"));
    if (st.view.broken) return root.replaceChildren(brokenView(st.view.broken));
    if (!st.view.folders && !st.view.papers.length) return root.replaceChildren(h("div", { class: "lib-bar" }, h("h2", null, w.library), seg(), h("button", { class: "lit-button", type: "button", onclick: () => void importBib() }, w.importBib)), message(w.noFolder, w.noFolderHow));
    const hadFocus = document.activeElement === searchBox;
    const caret = searchBox?.selectionStart ?? null;
    body = h("div", { class: "lib-body" });
    const flash = st.flash ?? st.view.error ?? st.view.lookup.error;
    root.replaceChildren(...[bar(), flash ? h("div", { class: "lib-flash" }, flash, h("button", { class: "lit-link", type: "button", onclick: () => ((st.flash = null), draw()) }, "×")) : null, body].filter((x): x is HTMLElement => x !== null));
    if (hadFocus && searchBox) {
      searchBox.focus();
      if (caret !== null) searchBox.setSelectionRange(caret, caret);
    }
    drawBody();
  };

  draw();
  void load().then(() => loadDetail());

  return {
    element: root,
    show: () => draw(),
    dispose() {
      live = false;
      viewer?.dispose();
      if (timer) clearTimeout(timer);
      if (searchTimer) clearTimeout(searchTimer);
      for (const s of stops) s();
      root.remove();
    },
  };
}

export const LIB_STYLES = `
.lib { display: flex; flex-direction: column; height: 100%; min-height: 0; }
.lib-bar { display: flex; align-items: center; gap: 8px; padding: 8px 12px; border-bottom: 1px solid var(--lit-line); flex-wrap: wrap; }
.lib-bar h2 { font-size: 15px; margin: 0; }
.lib-search { flex: 1; min-width: 140px; padding: 4px 8px; border: 1px solid var(--lit-line); border-radius: 5px; background: var(--bg); color: var(--fg); font: inherit; }
.lib-select, .lib-input { padding: 3px 6px; border: 1px solid var(--lit-line); border-radius: 5px; background: var(--bg); color: var(--fg); font: inherit; }
.lib-input { width: 100%; box-sizing: border-box; }
.lib-note { min-height: 70px; resize: vertical; }
.lib-flash { padding: 6px 12px; background: var(--lit-soft); border-bottom: 1px solid var(--lit-line); display: flex; gap: 8px; align-items: center; justify-content: space-between; }
.lib-looking { display: inline-flex; gap: 6px; align-items: center; color: var(--muted); }
.lib-body { flex: 1; min-height: 0; display: grid; grid-template-columns: 180px minmax(0, 1fr) minmax(0, 1.1fr); overflow: hidden; }
.lib-body.with-pdf { grid-template-columns: 170px minmax(0, 0.9fr) minmax(0, 1fr) minmax(0, 1.2fr); }
.lib-body > * { min-width: 0; min-height: 0; }
.lib .lit-pdf { min-width: 0; overflow: hidden; border-left: 1px solid var(--lit-line); }
.lib-side { overflow: auto; border-right: 1px solid var(--lit-line); padding: 8px; display: flex; flex-direction: column; gap: 2px; }
.lib-side-item { display: flex; justify-content: space-between; gap: 6px; border: 0; background: none; text-align: left; padding: 3px 6px; border-radius: 4px; cursor: pointer; }
.lib-side-item:hover { background: var(--lit-soft); }
.lib-side-item.on { background: var(--accent); color: var(--accent-fg, #fff); }
.lib-side-head { margin: 10px 0 4px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
.lib-new-list { margin-top: 4px; padding: 3px 6px; border: 1px dashed var(--lit-line); border-radius: 4px; background: none; color: var(--fg); font: inherit; }
.lib-n { margin-left: 4px; color: var(--muted); font-weight: 400; font-size: 11px; }
.lib-side-item.on .lib-n { color: inherit; }
.lib-middle { display: flex; flex-direction: column; min-height: 0; border-right: 1px solid var(--lit-line); }
.lib-list { overflow: auto; flex: 1; }
.lib-item { display: flex; gap: 8px; padding: 8px 10px; border-bottom: 1px solid var(--lit-line); cursor: pointer; }
.lib-item:hover { background: var(--lit-soft); }
.lib-item.selected { background: var(--lit-soft); box-shadow: inset 3px 0 0 var(--accent); }
.lib-item-body { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 3px; }
.lib-check { margin-top: 3px; }
.lib-t { font-weight: 600; line-height: 1.3; }
.lib-meta { color: var(--muted); font-size: 12px; }
.lib-snippet { font-size: 12px; color: var(--muted); }
.lib-snippet b { color: var(--fg); background: rgba(250, 204, 21, 0.35); font-weight: 600; }
.lib-item-note { font-size: 12px; font-style: italic; }
.lib-marks { display: flex; flex-direction: column; align-items: flex-end; gap: 2px; font-size: 12px; color: var(--muted); }
.lib-move { display: flex; }
.lib-chips { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.lib-chip { display: inline-flex; align-items: center; height: 19px; padding: 0 7px; border-radius: 10px; font-size: 11.5px; border: 1px solid var(--lit-line); background: var(--lit-soft); white-space: nowrap; }
button.lib-chip { cursor: pointer; }
.lib-chip.on { outline: 2px solid var(--accent); outline-offset: 1px; }
.lib-design { background: #fef3c7; color: #92400e; border-color: transparent; }
.lib-db { background: #dbeafe; color: #1d4ed8; border-color: transparent; }
.lib-tag { background: #dcfce7; color: #166534; border-color: transparent; }
.dark .lib-design { background: rgba(234,179,8,0.2); color: #fde047; }
.dark .lib-db { background: rgba(59,130,246,0.22); color: #93c5fd; }
.dark .lib-tag { background: rgba(34,197,94,0.2); color: #86efac; }
.lib-list-head { padding: 6px 10px; border-bottom: 1px solid var(--lit-line); display: flex; flex-direction: column; gap: 4px; }
.lib-list-head .lib-row { margin: 0; }
.lib-list-name { font-weight: 600; flex: 1; }
.lib-batch { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; padding: 6px 10px; border-bottom: 1px solid var(--lit-line); background: var(--lit-soft); }
.lib-detail { overflow: auto; padding: 12px 16px; min-width: 0; }
.lib-detail h1 { font-size: 17px; margin: 0 0 6px; line-height: 1.3; }
.lib-detail h2.lib-card-head { font-size: 14px; margin: 18px 0 4px; border-top: 1px solid var(--lit-line); padding-top: 10px; }
.lib-detail h3 { font-size: 12px; margin: 14px 0 4px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.lib-abstract { margin: 0; line-height: 1.5; }
.lib-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin: 6px 0; }
.lib-small { font-size: 12px; margin-top: 6px; }
.lib-offer { border: 1px solid var(--accent); border-radius: 6px; padding: 8px 10px; margin: 8px 0; display: flex; flex-direction: column; gap: 4px; }
.lib-copy { display: flex; gap: 6px; align-items: baseline; font-size: 12px; }
.lib-path { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; direction: rtl; text-align: left; flex: 1; min-width: 0; color: var(--muted); }
.lib-design-line { margin: 6px 0 2px; }
.lib-panel { padding: 12px 16px; overflow: auto; display: flex; flex-direction: column; gap: 8px; }
.lib-panel h3 { margin: 0; }
.lib-field { display: flex; flex-direction: column; gap: 3px; }
.lib-form { display: flex; flex-direction: column; gap: 8px; }
.lib-by-meaning { font-style: italic; }
.lib-distil { border-top: 1px solid var(--lit-line); padding-top: 8px; margin-top: 4px; display: flex; flex-direction: column; gap: 6px; }
.lib-distilled-line { margin: 2px 0; }
.lib-minor { opacity: 0.75; }
.lib-meaning { border-top: 1px solid var(--lit-line); padding-top: 8px; margin-top: 4px; display: flex; flex-direction: column; gap: 6px; }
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
