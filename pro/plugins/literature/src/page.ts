// Literature's page: the papers in the literature folders, each with the data
// it uses, and one paper's findings with the sentences they come from; or a
// grid of papers by databases. The engine reads papers in the background;
// the page asks again while it does.

import type { EmbeddedViewer, PageContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { authorsShort, dbChip, fileName, h, message, phrase, quote, shortName, titleOf, type Findings, type NamedDb, type PaperDetail, type PaperRow, type Papers } from "./ui.ts";
import { words } from "./words.ts";
import { modelLabel, modelPanel } from "./model.ts";

/** How often to ask again: while reading, and otherwise (for folders newly marked). */
const READING_MS = 1200;
const IDLE_MS = 8000;

interface State {
  data: Papers | null;
  error: string | null;
  selected: string | null;
  detail: PaperDetail | null;
  query: string;
  only: Set<string>;
  view: "list" | "grid";
  /** The model's set-up is open. */
  setup?: boolean;
  sortBy: string | null;
  /** Papers of these years only (by the year the paper gives). */
  from: number | null;
  to: number | null;
}

function parseArg(arg: string | null): Partial<State> {
  if (!arg) return {};
  if (arg.startsWith("paper:")) return { selected: arg.slice(6), view: "list" };
  if (arg === "grid") return { view: "grid" };
  return {};
}

export function tabTitle(arg: string | null, locale: string): string | null {
  const w = words(locale);
  return arg?.startsWith("paper:") ? `${w.title}: ${fileName(arg.slice(6))}` : w.title;
}

export function mountPage(element: HTMLElement, ctx: PageContext): ViewerHandle {
  const w = words(ctx.locale);
  const pro = ctx.pro;
  const st: State = { data: null, error: null, selected: null, detail: null, query: "", only: new Set(), view: "list", sortBy: null, from: null, to: null, ...parseArg(ctx.arg) };
  const root = h("div", { class: "lit" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES), root);

  let live = true;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let listScroll = 0;

  const keep = () => {
    ctx.setArg(st.view === "grid" ? "grid" : st.selected ? `paper:${st.selected}` : null);
    ctx.setTitle(tabTitle(st.view === "grid" ? null : st.selected ? `paper:${st.selected}` : null, ctx.locale) ?? w.title);
  };

  const load = async () => {
    if (!pro || !live) return;
    if (timer) clearTimeout(timer);
    try {
      const data = await pro.invoke<Papers>("pro_literature_papers", {});
      if (!live) return;
      const changed = JSON.stringify(data) !== JSON.stringify(st.data);
      st.data = data;
      st.error = null;
      if (st.selected && changed) await loadDetail(false);
      if (changed) render();
    } catch (e) {
      st.error = String(e);
      render();
    }
    if (!live) return;
    timer = setTimeout(load, st.data?.reading || st.data?.model?.checking ? READING_MS : IDLE_MS);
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
      const year = p.year ?? null;
      if ((st.from !== null || st.to !== null) && (year === null || (st.from !== null && year < st.from) || (st.to !== null && year > st.to))) return false;
      if (st.only.size && ![...st.only].every((id) => p.databases.some((d) => d.id === id && d.use === "used"))) return false;
      if (!q) return true;
      const hay = [titleOf(p), p.authors ?? "", p.journal ?? "", String(p.year ?? ""), ...p.databases.map((d) => d.name)].join(" ").toLowerCase();
      return q.split(/\s+/).every((t) => hay.includes(t));
    });
  };

  // Databases papers use, most used first.
  const usedDbs = (papers: PaperRow[]): (NamedDb & { n: number })[] => {
    const m = new Map<string, NamedDb & { n: number }>();
    for (const p of papers)
      for (const d of p.databases)
        if (d.use === "used") {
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
      renderBody();
    };
    return [
      h(
        "div",
        { class: "lit-bar" },
        h("h2", null, w.title),
        h("span", { class: "lit-muted" }, data.reading ? w.reading(data.reading[0], data.reading[1]) : w.papers(data.papers.length)),
        search,
        h(
          "button",
          { class: `lit-button lit-model-button${st.setup ? " on" : ""}`, type: "button", title: data.model?.error ?? undefined, onclick: () => ((st.setup = !st.setup), render()) },
          `${data.model?.error ? "⚠ " : ""}${modelLabel(w, data.model)}`,
        ),
        h(
          "div",
          { class: "lit-seg" },
          h("button", { class: `lit-button${st.view === "list" ? " on" : ""}`, type: "button", onclick: () => ((st.view = "list"), keep(), render()) }, w.list),
          h("button", { class: `lit-button${st.view === "grid" ? " on" : ""}`, type: "button", onclick: () => ((st.view = "grid"), keep(), render()) }, w.grid),
        ),
      ),
      data.reading || read < data.papers.length
        ? h("div", { class: "lit-progress" }, h("div", { style: `width: ${Math.round((100 * read) / Math.max(1, data.papers.length))}%` }))
        : null,
    ];
  };

  // From and to years, across the years the papers have.
  const years = () => {
    // The span the papers cover: their years, or their samples' first and last.
    const ys = st.data!.papers.flatMap((p) => (p.year ? [p.year] : []));
    if (!ys.length) return null;
    const lo = Math.min(...ys);
    const hi = Math.max(...ys);
    const box = (key: "from" | "to", placeholder: number) => {
      const el = h("input", { type: "number", class: "lit-year", min: lo, max: hi, placeholder, value: st[key] ?? "", "aria-label": key === "from" ? w.yearFrom : w.yearTo }) as HTMLInputElement;
      el.onchange = () => {
        const n = el.value.trim() === "" ? null : Number(el.value);
        st[key] = n !== null && Number.isFinite(n) ? n : null;
        renderBody();
      };
      return el;
    };
    return h("span", { class: "lit-years" }, h("span", { class: "lit-muted" }, w.years), box("from", lo), "–", box("to", hi));
  };

  const filters = () => {
    const dbs = usedDbs(st.data!.papers).slice(0, 24);
    if (!dbs.length) return null;
    return h(
      "div",
      { class: "lit-filters" },
      years(),
      h("button", { class: `lit-button${st.only.size ? "" : " on"}`, type: "button", onclick: () => (st.only.clear(), render()) }, w.allDatabases),
      dbs.map((d) => {
        const chip = dbChip(d, {
          on: st.only.has(d.id),
          title: `${d.name} · ${w.family[d.family] ?? d.family} · ${w.papers(d.n)}`,
          onClick: () => {
            if (st.only.has(d.id)) st.only.delete(d.id);
            else st.only.add(d.id);
            render();
          },
        });
        chip.append(h("span", { class: "lit-count" }, d.n));
        return chip;
      }),
    );
  };

  const card = (p: PaperRow) => {
    const used = p.databases.filter((d) => d.use === "used");
    const facts = [p.frequency, p.size].filter(Boolean).join(" · ");
    return h(
      "button",
      { class: `lit-card${p.path === st.selected ? " selected" : ""}${p.pending ? " pending" : ""}`, type: "button", onclick: () => select(p.path), title: p.path },
      h("div", { class: "lit-t" }, titleOf(p)),
      h("div", { class: "lit-by" }, [authorsShort(p.authors), p.year, p.journal].filter(Boolean).join(" · ")),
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
    const wrong = new Set(d?.wrong ?? []);
    const mark = (key: string) =>
      h(
        "button",
        {
          class: "lit-link lit-wrong",
          type: "button",
          title: w.wrongHint,
          onclick: async () => {
            if (!pro) return;
            st.detail = await pro.invoke<PaperDetail>("pro_literature_mark_wrong", { path, finding: key, wrong: !wrong.has(key) });
            await load();
            render();
          },
        },
        wrong.has(key) ? w.markRight : w.markWrong,
      );
    const head = h(
      "div",
      null,
      h("h1", null, titleOf(row)),
      h(
        "div",
        { class: "lit-head-meta" },
        h("span", null, [row.authors?.split(/;\s*/).join(", "), row.year, row.journal].filter(Boolean).join(" · ")),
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

    const finding = (key: string, what: (Node | string)[], quotes: { page: number; sentence: string }[]) =>
      h(
        "div",
        { class: `lit-finding${wrong.has(key) ? " wrong" : ""}` },
        h("div", { class: "lit-finding-head" }, ...what, changedByModel.has(key) ? h("span", { class: "lit-by-model" }, w.byModel) : null, mark(key)),
        quotes.map((e) => quote(e, w.page(e.page), open)),
      );
    const changedByModel = new Set(f.databases.filter((x) => x.byModel).map((x) => `db:${x.id}`));
    const used = f.databases.filter((x) => x.use === "used");
    const mentioned = f.databases.filter((x) => x.use === "mentioned");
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
    if (mentioned.length) {
      // What the model moved here is shown with its reason; the rest, as chips.
      const moved = mentioned.filter((x) => x.byModel);
      const rest = mentioned.filter((x) => !x.byModel);
      parts.push(
        h("h3", { title: w.mentionedHint }, w.mentioned),
        moved.length ? h("div", null, moved.map((x) => finding(`db:${x.id}`, [dbChip(x), h("span", { class: "lit-what" }, x.name)], x.evidence.slice(0, 1)))) : null,
        rest.length ? h("div", { class: "lit-chips", title: w.mentionedHint }, rest.map((x) => dbChip(x, { onClick: x.evidence[0] ? () => open(x.evidence[0].page, phrase(x.evidence[0].sentence)) : undefined, title: x.name }))) : null,
      );
    }
    parts.push(h("div", { class: "lit-note" }, f.confidence === "section" && f.dataTitle ? w.fromSection(f.dataTitle) : w.fromBody));
    return h("div", { class: "lit-detail" }, head, notes, parts);
  };

  const grid = (): HTMLElement => {
    const papers = shown();
    const dbs = usedDbs(papers);
    if (st.sortBy) {
      const by = st.sortBy;
      papers.sort((a, b) => Number(b.databases.some((d) => d.id === by && d.use === "used")) - Number(a.databases.some((d) => d.id === by && d.use === "used")) || titleOf(a).localeCompare(titleOf(b)));
    }
    const cell = (p: PaperRow, db: NamedDb) => {
      const d = p.databases.find((x) => x.id === db.id);
      return h("td", { class: `cell fam-${db.family}`, title: d ? `${db.name}: ${d.use === "used" ? w.used : w.mentioned}` : undefined }, d ? h("span", { class: `lit-dot${d.use === "mentioned" ? " ring" : ""}` }) : null);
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
            h("th", { class: "paper", onclick: () => ((st.sortBy = null), render()) }, w.total),
            dbs.map((d) => h("th", { class: `db fam-${d.family}`, title: d.name, onclick: () => ((st.sortBy = d.id), render()) }, h("span", { style: "color: var(--fam-fg)" }, shortName(d.name)))),
          ),
        ),
        h(
          "tbody",
          null,
          papers.map((p) =>
            h(
              "tr",
              null,
              h("td", { class: "paper", title: p.path, onclick: () => select(p.path) }, `${titleOf(p)}${p.year ? ` (${p.year})` : ""}`),
              dbs.map((d) => cell(p, d)),
            ),
          ),
          h("tr", { class: "totals" }, h("td", { class: "paper" }, w.papers(papers.length)), dbs.map((d) => h("td", { class: "cell" }, d.n))),
        ),
      ),
    );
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
      body.replaceChildren(grid());
      return;
    }
    const list = shown();
    const listEl = h("div", { class: "lit-list" }, list.length ? list.map(card) : message(w.noMatch));
    const row = st.data.papers.find((p) => p.path === st.selected);
    view(row);
    body.replaceChildren(h("div", { class: `lit-body${viewing ? " with-pdf" : ""}` }, listEl, detail(), viewing ? pane : null));
    listEl.scrollTop = listScroll;
    listEl.onscroll = () => (listScroll = listEl.scrollTop);
  };

  const render = () => {
    if (!live) return;
    if (!pro) return root.replaceChildren(message(w.title, "frds Pro"));
    if (st.error && !st.data) return root.replaceChildren(message(st.error));
    if (!st.data) return root.replaceChildren(h("div", { class: "lit-empty lit-muted" }, "…"));
    if (!st.data.folders.length) return root.replaceChildren(message(w.noFolder, w.noFolderHow));
    if (!st.data.papers.length) return root.replaceChildren(message(w.noPdfs));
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
      viewer?.dispose();
      if (timer) clearTimeout(timer);
      stopTheme();
      root.remove();
    },
  };
}
