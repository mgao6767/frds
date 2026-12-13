// Literature's page: the papers in the literature folders, each with the data
// it uses, and one paper's findings with the sentences they come from; or a
// grid of papers by databases. The engine reads papers in the background;
// the page asks again while it does.

import type { EmbeddedViewer, PageContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { dbChip, fileName, h, message, quote, shortName, titleOf, type Findings, type NamedDb, type PaperDetail, type PaperRow, type Papers } from "./ui.ts";
import { words } from "./words.ts";
import { modelLabel, modelPanel } from "./model.ts";
import { LIB_STYLES, mountLibrary, type LibraryHandle } from "./library.ts";
import { libWords } from "./libwords.ts";

/** Changes come in bursts (papers are read many a second): asked again at most this often. */
const SETTLE_MS = 300;
/** Papers drawn at a time, in the list and the grid; more as it is scrolled (a folder may hold thousands). */
const CHUNK = 120;

interface State {
  data: Papers | null;
  error: string | null;
  selected: string | null;
  detail: PaperDetail | null;
  query: string;
  only: Set<string>;
  view: "library" | "list" | "grid";
  /** The library's paper picked. */
  libSelected: number | null;
  /** The model's set-up is open. */
  setup?: boolean;
  sortBy: string | null;
  /** How many papers are drawn, in the list or the grid. */
  drawn: number;
}

function parseArg(arg: string | null): Partial<State> {
  if (!arg) return { view: "library" };
  if (arg.startsWith("paper:")) return { selected: arg.slice(6), view: "list" };
  if (arg.startsWith("lib:")) return { view: "library", libSelected: Number(arg.slice(4)) || null };
  if (arg === "grid") return { view: "grid" };
  if (arg === "list") return { view: "list" };
  return { view: "library" };
}

export function tabTitle(arg: string | null, locale: string): string | null {
  const w = words(locale);
  return arg?.startsWith("paper:") ? `${w.title}: ${fileName(arg.slice(6))}` : w.title;
}

export function mountPage(element: HTMLElement, ctx: PageContext): ViewerHandle {
  const w = words(ctx.locale);
  const pro = ctx.pro;
  const st: State = { data: null, error: null, selected: null, detail: null, query: "", only: new Set(), view: "library", libSelected: null, sortBy: null, drawn: CHUNK, ...parseArg(ctx.arg) };
  const root = h("div", { class: "lit" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES + LIB_STYLES), root);

  let live = true;
  let timer: ReturnType<typeof setTimeout> | null = null;
  // Asked again when frds says what Literature shows has changed, or the index found new files; never on a timer.
  const soon = () => {
    if (!timer) timer = setTimeout(() => ((timer = null), void load()), SETTLE_MS);
  };
  const stopListening = [pro?.on("literature-changed", soon), pro?.on("index-done", soon)];
  let listScroll = 0;
  let gridScroll = 0;
  // Where the detail was scrolled to, for the paper it was showing.
  let detailScroll = { path: null as string | null, top: 0 };
  // The details drawn last, kept while the paper they show is unchanged: the list may change as other papers
  // are read, the open paper's details do not need drawing again.
  let detailDrawn: { key: string; el: HTMLElement } | null = null;
  // What the bar shows of how reading and the model are going, updated in place.
  let barCount: HTMLElement | null = null;
  let barProgress: HTMLElement | null = null;
  let barModel: HTMLElement | null = null;

  const keep = () => {
    const arg = st.view === "library" ? (st.libSelected !== null ? `lib:${st.libSelected}` : null) : st.view === "grid" ? "grid" : st.selected ? `paper:${st.selected}` : "list";
    ctx.setArg(arg);
    ctx.setTitle(tabTitle(arg, ctx.locale) ?? w.title);
  };

  // The library: kept while the page lives, so switching views keeps its search and place.
  const lw = libWords(ctx.locale);
  let lib: LibraryHandle | null = null;
  const seg = () =>
    h(
      "div",
      { class: "lit-seg" },
      h("button", { class: `lit-button${st.view === "library" ? " on" : ""}`, type: "button", onclick: () => switchTo("library") }, lw.library),
      h("button", { class: `lit-button${st.view === "list" ? " on" : ""}`, type: "button", onclick: () => switchTo("list") }, lw.data),
      h("button", { class: `lit-button${st.view === "grid" ? " on" : ""}`, type: "button", onclick: () => switchTo("grid") }, w.grid),
    );
  const switchTo = (v: State["view"]) => {
    st.view = v;
    keep();
    render();
  };

  const load = async () => {
    if (!pro || !live) return;
    try {
      const data = await pro.invoke<Papers>("pro_literature_papers", {});
      if (!live) return;
      // While papers are read or checked, only the counts may change: those are updated in place, and the
      // page is drawn again only when what it shows changes (so a paper's details keep their place).
      const changed = shownOf(data) !== shownOf(st.data);
      const moved = JSON.stringify(data) !== JSON.stringify(st.data);
      st.data = data;
      st.error = null;
      if (st.selected && changed) await loadDetail(false);
      if (changed) render();
      else if (moved) progress();
    } catch (e) {
      st.error = String(e);
      render();
    }
  };

  /** What the page shows of the papers, without how far reading and checking have got. */
  const shownOf = (d: Papers | null) =>
    d ? JSON.stringify({ folders: d.folders, papers: d.papers, model: d.model && { ...d.model, checking: null, download: null }, reading: !!d.reading }) : "";

  const progress = () => {
    const data = st.data;
    if (!data) return;
    const read = data.papers.filter((p) => !p.pending).length;
    if (barCount) barCount.textContent = data.reading ? w.reading(data.reading[0], data.reading[1]) : w.papers(data.papers.length);
    if (barProgress) barProgress.style.width = `${Math.round((100 * read) / Math.max(1, data.papers.length))}%`;
    if (barModel) barModel.textContent = `${data.model?.error ? "⚠ " : ""}${modelLabel(w, data.model)}`;
  };

  const loadDetail = async (draw = true) => {
    if (!pro || !st.selected) return;
    try {
      st.detail = await pro.invoke<PaperDetail>("pro_literature_paper", { path: st.selected });
    } catch {
      st.detail = null;
    }
    if (draw) render();
  };

  const select = (path: string) => {
    st.selected = path;
    st.view = "list";
    st.detail = st.detail?.row.path === path ? st.detail : null;
    keep();
    render();
    void loadDetail();
  };

  // The paper itself, in frds's own PDF viewer beside its findings: kept while the page is redrawn, so it is not
  // read again each time; a finding's page moves it there. Without one (an older frds), a finding opens the PDF's tab.
  const pane = h("div", { class: "lit-pdf" });
  let viewer: EmbeddedViewer | null = null;
  let viewing: string | null = null;
  const view = (row: PaperRow | undefined) => {
    const path = row && !(row.pending && row.cloud) ? row.path : null;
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
  const openAt = (path: string) => (page: number, phrase: string) => {
    if (viewer && viewing === path) viewer.show(page, phrase);
    else ctx.openFile(path, page, phrase);
  };

  // What is shown: the search and the databases picked.
  const shown = (): PaperRow[] => {
    const q = st.query.trim().toLowerCase();
    return (st.data?.papers ?? []).filter((p) => {
      if (st.only.size && ![...st.only].every((id) => p.databases.some((d) => d.id === id))) return false;
      if (!q) return true;
      const hay = [titleOf(p), String(p.year ?? ""), ...p.databases.map((d) => d.name)].join(" ").toLowerCase();
      return q.split(/\s+/).every((t) => hay.includes(t));
    });
  };

  // Databases papers use, most used first.
  const usedDbs = (papers: PaperRow[]): (NamedDb & { n: number })[] => {
    const m = new Map<string, NamedDb & { n: number }>();
    for (const p of papers)
      for (const d of p.databases) {
        const e = m.get(d.id) ?? { ...d, n: 0 };
        e.n += 1;
        m.set(d.id, e);
      }
    return [...m.values()].sort((a, b) => b.n - a.n || a.name.localeCompare(b.name));
  };

  const bar = () => {
    const data = st.data!;
    const read = data.papers.filter((p) => !p.pending).length;
    const search = h("input", { type: "search", placeholder: w.search, value: st.query }) as HTMLInputElement;
    search.oninput = () => {
      st.query = search.value;
      st.drawn = CHUNK;
      renderBody();
    };
    return [
      h(
        "div",
        { class: "lit-bar" },
        h("h2", null, w.title),
        (barCount = h("span", { class: "lit-muted" }, data.reading ? w.reading(data.reading[0], data.reading[1]) : w.papers(data.papers.length))),
        search,
        (barModel = h(
          "button",
          { class: `lit-button lit-model-button${st.setup ? " on" : ""}`, type: "button", title: data.model?.error ?? undefined, onclick: () => ((st.setup = !st.setup), render()) },
          `${data.model?.error ? "⚠ " : ""}${modelLabel(w, data.model)}`,
        )),
        seg(),
      ),
      data.reading || read < data.papers.length
        ? h("div", { class: "lit-progress" }, (barProgress = h("div", { style: `width: ${Math.round((100 * read) / Math.max(1, data.papers.length))}%` })))
        : ((barProgress = null), null),
    ];
  };

  const filters = () => {
    const dbs = usedDbs(st.data!.papers).slice(0, 24);
    if (!dbs.length) return null;
    return h(
      "div",
      { class: "lit-filters" },
      h("button", { class: `lit-button${st.only.size ? "" : " on"}`, type: "button", onclick: () => (st.only.clear(), (st.drawn = CHUNK), render()) }, w.allDatabases),
      dbs.map((d) => {
        const chip = dbChip(d, {
          on: st.only.has(d.id),
          title: `${d.name} · ${w.family[d.family] ?? d.family} · ${w.papers(d.n)}`,
          onClick: () => {
            if (st.only.has(d.id)) st.only.delete(d.id);
            else st.only.add(d.id);
            st.drawn = CHUNK;
            render();
          },
        });
        chip.append(h("span", { class: "lit-count" }, d.n));
        return chip;
      }),
    );
  };

  const card = (p: PaperRow) => {
    const used = p.databases;
    const facts = [p.frequency, p.size].filter(Boolean).join(" · ");
    return h(
      "button",
      { class: `lit-card${p.path === st.selected ? " selected" : ""}${p.pending ? " pending" : ""}`, type: "button", onclick: () => select(p.path), title: p.path },
      h("div", { class: "lit-t" }, titleOf(p)),
      p.year ? h("div", { class: "lit-by" }, p.year) : null,
      used.length ? h("div", { class: "lit-chips" }, used.map((d) => dbChip(d))) : null,
      p.pending ? h("div", { class: "lit-facts" }, p.cloud ? "☁ " + w.pending : w.pending) : facts ? h("div", { class: "lit-facts" }, facts) : p.scanned ? h("div", { class: "lit-facts" }, w.scanned) : null,
    );
  };

  const detail = (): HTMLElement => {
    const d = st.detail;
    if (!st.selected) return message(w.pickPaper);
    const row = d?.row ?? st.data?.papers.find((p) => p.path === st.selected);
    if (!row) return message(w.pickPaper);
    const path = row.path;
    const open = openAt(path);
    const head = h(
      "div",
      null,
      h("h1", null, titleOf(row)),
      h(
        "div",
        { class: "lit-head-meta" },
        row.year ? h("span", null, row.year) : null,
        h("button", { class: "lit-link", type: "button", onclick: () => ctx.openFile(path) }, w.openPdf),
      ),
    );
    const notes: HTMLElement[] = [];
    if (row.pending && row.cloud)
      notes.push(
        h(
          "div",
          { class: "lit-note" },
          w.cloud,
          h(
            "button",
            {
              class: "lit-button",
              type: "button",
              onclick: async () => {
                if (!pro) return;
                try {
                  st.detail = await pro.invoke<PaperDetail>("pro_literature_read_cloud", { path });
                } catch (e) {
                  st.error = String(e);
                }
                await load();
                render();
              },
            },
            w.readCloud,
          ),
        ),
      );
    else if (row.pending) notes.push(h("div", { class: "lit-note" }, w.pending));
    else if (row.scanned) notes.push(h("div", { class: "lit-note" }, w.scanned));
    else if (row.error) notes.push(h("div", { class: "lit-note" }, w.failed(row.error)));
    const f: Findings | null = d?.findings ?? null;
    if (!f) return h("div", { class: "lit-detail" }, head, notes);

    const finding = (_key: string, what: (Node | string)[], quotes: { page: number; sentence: string }[]) =>
      h(
        "div",
        { class: "lit-finding" },
        h("div", { class: "lit-finding-head" }, ...what),
        quotes.map((e) => quote(e, w.page(e.page), open)),
      );
    const used = f.databases.filter((x) => x.use === "used");
    // What the model took out: named in the paper, but not as data it uses.
    const takenOut = f.databases.filter((x) => x.use !== "used" && x.byModel);
    const parts: (HTMLElement | null)[] = [];
    if (!used.length && !f.sizes.length && !f.filters.length) parts.push(h("div", { class: "lit-note" }, w.nothingFound));
    if (used.length)
      parts.push(
        h("h3", null, w.dataUsed),
        h(
          "div",
          null,
          used.map((x) => finding(`db:${x.id}`, [dbChip(x), h("span", { class: "lit-what" }, x.name), h("span", { class: "lit-muted" }, w.family[x.family] ?? x.family)], x.evidence)),
        ),
      );
    const sample: HTMLElement[] = [];
    if (f.frequency) sample.push(finding("frequency", [h("span", { class: "lit-muted" }, w.frequency), h("span", { class: "lit-what" }, f.frequency.label)], [f.frequency.evidence]));
    for (const s of f.sizes) sample.push(finding(`size:${s.label}`, [h("span", { class: "lit-muted" }, w.size), h("span", { class: "lit-what" }, s.label)], [s.evidence]));
    if (sample.length) parts.push(h("h3", null, w.sample), h("div", null, sample));
    if (f.filters.length)
      parts.push(
        h("h3", null, w.filters),
        h(
          "div",
          null,
          f.filters.map((x) => finding(`filter:${x.id}`, [h("span", { class: "lit-what" }, x.value ? `${x.label} (${x.value})` : x.label)], [x.evidence])),
        ),
      );
    if (f.variables.length) {
      const named = new Map(f.databases.map((x) => [x.id, x]));
      parts.push(
        h("h3", null, w.variables),
        h(
          "div",
          null,
          f.variables.map((v) => {
            const db = named.get(v.database);
            return finding(`var:${v.database}:${v.mnemonic}`, [h("code", { class: "lit-what" }, v.mnemonic), db ? dbChip(db) : h("span", { class: "lit-muted" }, v.database)], [v.evidence]);
          }),
        ),
      );
    }
    if (takenOut.length)
      parts.push(h("div", { class: "lit-note lit-by-model-note" }, w.takenOut(takenOut.map((x) => x.name).join(", "))));
    parts.push(h("div", { class: "lit-note" }, f.confidence === "section" && f.dataTitle ? w.fromSection(f.dataTitle) : w.fromBody));
    return h("div", { class: "lit-detail" }, head, notes, parts);
  };

  const grid = (): HTMLElement => {
    const papers = shown();
    const dbs = usedDbs(papers);
    if (st.sortBy) {
      const by = st.sortBy;
      papers.sort((a, b) => Number(b.databases.some((d) => d.id === by)) - Number(a.databases.some((d) => d.id === by)) || titleOf(a).localeCompare(titleOf(b)));
    }
    const cell = (p: PaperRow, db: NamedDb) => {
      const d = p.databases.some((x) => x.id === db.id);
      return h("td", { class: `cell fam-${db.family}`, title: d ? db.name : undefined }, d ? h("span", { class: "lit-dot" }) : null);
    };
    return h(
      "div",
      { class: "lit-grid-wrap" },
      h(
        "table",
        { class: "lit-grid" },
        h(
          "thead",
          null,
          h(
            "tr",
            null,
            h("th", { class: "paper", onclick: () => ((st.sortBy = null), (st.drawn = CHUNK), render()) }, w.total),
            dbs.map((d) => h("th", { class: `db fam-${d.family}`, title: d.name, onclick: () => ((st.sortBy = d.id), (st.drawn = CHUNK), render()) }, h("span", { style: "color: var(--fam-fg)" }, shortName(d.name)))),
          ),
        ),
        h(
          "tbody",
          null,
          papers.slice(0, st.drawn).map((p) =>
            h(
              "tr",
              null,
              h("td", { class: "paper", title: p.path, onclick: () => select(p.path) }, `${titleOf(p)}${p.year ? ` (${p.year})` : ""}`),
              dbs.map((d) => cell(p, d)),
            ),
          ),
          papers.length > st.drawn ? h("tr", { class: "lit-more-row" }, h("td", { class: "paper" }, more(papers.length))) : null,
          h("tr", { class: "totals" }, h("td", { class: "paper" }, w.papers(papers.length)), dbs.map((d) => h("td", { class: "cell" }, d.n))),
        ),
      ),
    );
  };

  // Drawing more papers when the end of those drawn comes into view.
  let watcher: IntersectionObserver | null = null;
  const more = (total: number) => {
    const el = h("button", { class: "lit-link lit-more", type: "button", onclick: () => ((st.drawn += CHUNK), renderBody()) }, w.more(total - st.drawn));
    watcher?.disconnect();
    if (typeof IntersectionObserver !== "undefined") {
      watcher = new IntersectionObserver((seen) => {
        if (seen.some((x) => x.isIntersecting)) {
          watcher?.disconnect();
          st.drawn += CHUNK;
          renderBody();
        }
      });
      queueMicrotask(() => watcher?.observe(el));
    }
    return el;
  };

  let body: HTMLElement | null = null;
  let setupPanel: HTMLElement | null = null;
  const renderBody = () => {
    if (!body || !st.data) return;
    if (st.setup) {
      // Kept while the page refreshes, so what is typed into it stays.
      if (!setupPanel) {
        setupPanel = h("div", { style: "flex: 1; min-height: 0; overflow: auto;" });
        modelPanel(setupPanel, ctx, w, () => ((st.setup = false), (setupPanel = null), render()), () => void load());
      }
      body.replaceChildren(setupPanel);
      return;
    }
    setupPanel = null;
    if (st.view === "grid") {
      const wrap = grid();
      body.replaceChildren(wrap);
      wrap.scrollTop = gridScroll;
      wrap.onscroll = () => wrap.isConnected && (gridScroll = wrap.scrollTop);
      return;
    }
    const list = shown();
    const listEl = h("div", { class: "lit-list" }, list.length ? list.slice(0, st.drawn).map(card) : message(w.noMatch), list.length > st.drawn ? more(list.length) : null);
    const row = st.data.papers.find((p) => p.path === st.selected);
    view(row);
    const key = JSON.stringify([st.selected, st.detail, row ?? null, viewing]);
    const detailEl = detailDrawn?.key === key ? detailDrawn.el : detail();
    detailDrawn = { key, el: detailEl };
    body.replaceChildren(h("div", { class: `lit-body${viewing ? " with-pdf" : ""}` }, listEl, detailEl, viewing ? pane : null));
    listEl.scrollTop = listScroll;
    listEl.onscroll = () => listEl.isConnected && (listScroll = listEl.scrollTop);
    // The same paper keeps its place when drawn again; another starts at its top.
    if (detailScroll.path === st.selected) detailEl.scrollTop = detailScroll.top;
    else detailScroll = { path: st.selected, top: 0 };
    // An element taken off the page tells of one last scroll, to the top: that is not the reader's.
    detailEl.onscroll = () => detailEl.isConnected && (detailScroll = { path: st.selected, top: detailEl.scrollTop });
  };

  const render = () => {
    if (!live) return;
    if (!pro) return root.replaceChildren(message(w.title, "frds Pro"));
    if (st.view === "library") {
      if (!lib)
        lib = mountLibrary(ctx, seg, st.libSelected, (id) => {
          st.libSelected = id;
          keep();
        });
      else lib.show();
      root.replaceChildren(lib.element);
      return;
    }
    if (st.error && !st.data) return root.replaceChildren(message(st.error));
    if (!st.data) return root.replaceChildren(h("div", { class: "lit-empty lit-muted" }, "…"));
    if (!st.data.folders.length) return root.replaceChildren(h("div", { class: "lit-bar" }, h("h2", null, w.title), seg()), message(w.noFolder, w.noFolderHow));
    if (!st.data.papers.length) return root.replaceChildren(h("div", { class: "lit-bar" }, h("h2", null, w.title), seg()), message(w.noPdfs));
    body = h("div", { style: "flex: 1; min-height: 0; display: flex; flex-direction: column;" });
    root.replaceChildren(...([...bar(), filters(), body].filter((x) => x !== null) as HTMLElement[]));
    renderBody();
  };

  keep();
  render();
  void load();

  return {
    dispose() {
      live = false;
      lib?.dispose();
      watcher?.disconnect();
      viewer?.dispose();
      if (timer) clearTimeout(timer);
      for (const stop of stopListening) stop?.();
      stopTheme();
      root.remove();
    },
  };
}
