// The tab beside a dataset's schema: which database it comes from, the papers
// in the literature that use that database (each opening where it says so),
// the filters they apply and the dataset's columns they name.

import type { DatasetContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { STYLES } from "./styles.ts";
import { dbChip, h, message, periodText, quote, titleOf, type DatasetLit } from "./ui.ts";
import { words } from "./words.ts";

export function mountPanel(element: HTMLElement, ctx: DatasetContext): ViewerHandle {
  const w = words(ctx.locale);
  const root = h("div", { class: "lit-panel" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES), root);
  let live = true;

  const draw = (lit: DatasetLit) => {
    const open = (path: string) => (page: number, p: string) => ctx.openFile?.(path, page, p);
    const parts: (HTMLElement | null)[] = [];
    if (!lit.identities.length) parts.push(h("div", { class: "lit-muted" }, w.notKnown));
    else
      parts.push(
        h("h3", null, w.looksLike),
        ...lit.identities.map((i) =>
          h(
            "div",
            { class: "lit-id" },
            dbChip({ id: i.database, name: i.name, family: i.family }),
            h("strong", null, i.name),
            i.table_name ? h("span", null, `· ${i.table_name}`) : null,
            h("span", { class: "lit-muted" }, `(${w.by} ${i.evidence.join("; ")})`),
          ),
        ),
      );
    if (lit.identities.length) {
      if (!lit.total) parts.push(message(w.noFolder, w.noFolderHow));
      else {
        parts.push(h("h3", null, lit.papers.length ? w.usedBy(lit.papers.length, lit.total) : w.noneUse(lit.total)));
        if (lit.pending) parts.push(h("div", { class: "lit-muted" }, w.notReadYet(lit.pending)));
        for (const p of lit.papers)
          parts.push(
            h(
              "div",
              { class: "lit-paper" },
              h("div", { class: "lit-t" }, titleOf(p), p.year ? h("span", { class: "lit-muted" }, ` (${p.year})`) : null),
              p.period ? h("div", { class: "lit-muted" }, periodText(p.period)) : null,
              p.sentence && p.page ? quote({ page: p.page, sentence: p.sentence }, w.page(p.page), open(p.path)) : null,
            ),
          );
        if (lit.filters.length)
          parts.push(h("h3", null, w.filtersApplied), ...lit.filters.map((f) => h("div", { class: "lit-row" }, h("span", null, f.label), h("span", { class: "lit-muted" }, w.inPapers(f.papers)))));
        if (lit.columns.length)
          parts.push(
            h("h3", null, w.columnsNamed),
            ...lit.columns.map((c) =>
              h("div", { class: "lit-row" }, h("code", null, c.column), h("span", { class: "lit-muted", title: c.papers.map((x) => x.split(/[\\/]/).pop()).join("\n") }, w.inPapers(c.papers.length))),
            ),
          );
      }
    }
    root.replaceChildren(...parts.filter((x): x is HTMLElement => !!x));
  };

  const invoke = ctx.pro?.invoke;
  if (!invoke) root.replaceChildren(message(w.panel, "frds Pro"));
  else
    invoke<DatasetLit>("pro_literature_for_dataset", { path: ctx.dataset.path })
      .then((lit) => live && draw(lit))
      .catch((e) => live && root.replaceChildren(message(String(e))));

  return {
    dispose() {
      live = false;
      stopTheme();
      root.remove();
    },
  };
}
