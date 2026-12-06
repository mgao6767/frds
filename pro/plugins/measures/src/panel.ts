// The tab beside a dataset's schema: the database the file comes from and
// the measures it can make, each opening where it is, with its code written
// for this file.

import type { DatasetContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { catalogue } from "./book.ts";
import { fit, ready, type Dataset, type Entry } from "./catalogue.ts";
import { STYLES } from "./styles.ts";
import { entryView, h, message } from "./ui.ts";
import { words } from "./words.ts";

export function mountPanel(element: HTMLElement, ctx: DatasetContext): ViewerHandle {
  const w = words(ctx.locale);
  const book = catalogue();
  const root = h("div", { class: "ms-panel" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES), root);
  let live = true;
  let open: string | null = null;

  const draw = (data: Dataset) => {
    if (!data.identities.length) {
      root.replaceChildren(message(w.notKnown, w.notKnownHow));
      return;
    }
    const fits = book.entries.map((e) => ({ e, f: fit(e.variants[0], book.tables.get(e.table)!, data) })).filter((x) => x.f.from);
    const can = fits.filter((x) => ready(x.f)).map((x) => x.e);
    const lacking = fits.filter((x) => !ready(x.f));
    const parts: HTMLElement[] = [
      h("h3", null, w.looksLike),
      ...data.identities.map((i) =>
        h("div", { class: "ms-id" }, h("strong", null, i.name), i.table_name ? h("span", null, `· ${i.table_name}`) : null, h("span", { class: "ms-muted" }, `(${w.by} ${i.evidence.join("; ")})`)),
      ),
    ];
    // A file frds knows, of a table no entry is built from, lacks no columns: there is nothing yet to make.
    if (!fits.length) {
      root.replaceChildren(...parts, h("p", { class: "ms-muted ms-none" }, w.noneForTable([...book.tables.values()].filter((t) => book.entries.some((e) => e.table === t.id)).map((t) => t.name).join("; "))));
      return;
    }
    parts.push(h("h3", null, can.length ? w.canMake(can.length) : w.noneReady));
    const row = (e: Entry) => [
      h(
        "button",
        {
          type: "button",
          class: `ms-row${open === e.id ? " open" : ""}`,
          "data-measure": e.id,
          onclick: () => {
            open = open === e.id ? null : e.id;
            draw(data);
          },
        },
        h("span", { class: "ms-name" }, e.name),
        h("span", { class: "ms-twist" }, open === e.id ? "▾" : "▸"),
        h("span", { class: "ms-sum" }, e.summary),
      ),
      open === e.id ? h("div", { class: "ms-open" }, entryView({ entry: e, book, w, locale: ctx.locale, datasets: [data], only: data, assetUrl: (r) => ctx.assetUrl(r), openDoi: (doi) => void ctx.pro?.invoke?.("pro_measures_open_doi", { doi })?.catch(() => {}) })) : null,
    ];
    for (const e of can) parts.push(...(row(e).filter(Boolean) as HTMLElement[]));
    if (lacking.length) {
      parts.push(h("h3", null, w.needsMore(lacking.length)));
      for (const { e, f } of lacking) parts.push(h("div", { class: "ms-short" }, h("span", null, e.name), h("span", { class: "ms-muted" }, w.lacks(f.missing.join(", ")))));
    }
    root.replaceChildren(...parts);
  };

  const invoke = ctx.pro?.invoke;
  if (!invoke) root.replaceChildren(message(w.panel, w.needsPro));
  else
    invoke<Dataset>("pro_measures_dataset", { path: ctx.dataset.path })
      .then((d) => {
        if (!live) return;
        // The file as open has its columns even before the index does.
        draw(d.columns.length ? d : { ...d, columns: ctx.dataset.columns.map((c) => c.name) });
      })
      .catch((e) => live && root.replaceChildren(message(String(e))));

  return {
    dispose() {
      live = false;
      stopTheme();
      root.remove();
    },
  };
}
