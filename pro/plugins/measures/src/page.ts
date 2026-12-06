// The Measures page: the book's groups down the left, as Settings lists its
// pages; the measures of the group picked, by area; and an entry on the
// right, with its code for one of the project's own datasets.

import type { PageContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { catalogue } from "./book.ts";
import { search, type Dataset, type Entry } from "./catalogue.ts";
import { STYLES } from "./styles.ts";
import { entryView, h, message, status } from "./ui.ts";
import { words } from "./words.ts";

export function mountPage(element: HTMLElement, ctx: PageContext): ViewerHandle {
  const w = words(ctx.locale);
  const book = catalogue();
  const root = h("div", { class: "ms" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES), root);

  let datasets: Dataset[] = [];
  let query = "";
  let onlyReady = false;
  let picked: string | null = ctx.arg;
  // The group shown: null for all of the book. An entry the tab opens on shows its group.
  let group: string | null = book.groups.find((g) => g.areas.includes(book.entries.find((e) => e.id === picked)?.area ?? ""))?.name ?? null;

  const nav = h("nav", { class: "ms-groups" });
  const list = h("div", { class: "ms-list" });
  const detail = h("div", { class: "ms-detail" });
  const count = h("span", { class: "ms-count" });

  const shown = (): Entry[] => search(book, query).filter((e) => !onlyReady || status(e, book, datasets) === "ready");

  const drawDetail = () => {
    const e = book.entries.find((x) => x.id === picked);
    detail.replaceChildren(
      e
        ? entryView({
            entry: e,
            book,
            w,
            locale: ctx.locale,
            datasets,
            highlight: (t, l) => ctx.highlight(t, l),
            assetUrl: (r) => ctx.assetUrl(r),
            openDoi: (doi) => void ctx.pro?.invoke("pro_measures_open_doi", { doi }).catch(() => {}),
          })
        : message(w.pick),
    );
    detail.scrollTop = 0;
  };

  const drawList = () => {
    const found = shown();
    count.textContent = w.count(found.length);
    // The groups, each with how many of the measures found are in it.
    const groupButton = (name: string | null, label: string, n: number) =>
      h(
        "button",
        {
          type: "button",
          class: `${name === group ? "on" : ""}${n ? "" : " none"}`,
          "aria-current": name === group ? "page" : undefined,
          "data-group": name ?? "",
          onclick: () => {
            group = name;
            drawList();
            list.scrollTop = 0;
          },
        },
        h("span", null, label),
        h("span", { class: "ms-n" }, String(n)),
      );
    nav.replaceChildren(groupButton(null, w.all, found.length), ...book.groups.map((g) => groupButton(g.name, g.name, found.filter((e) => g.areas.includes(e.area)).length)));
    const parts: HTMLElement[] = [];
    for (const area of group === null ? book.groups.flatMap((g) => g.areas) : (book.groups.find((g) => g.name === group)?.areas ?? [])) {
      const inArea = found.filter((e) => e.area === area);
      if (!inArea.length) continue;
      parts.push(h("div", { class: "ms-area" }, area));
      for (const e of inArea) {
        const s = status(e, book, datasets);
        parts.push(
          h(
            "button",
            {
              type: "button",
              class: `ms-card${e.id === picked ? " selected" : ""}`,
              "data-measure": e.id,
              onclick: () => {
                picked = e.id;
                ctx.setArg(e.id);
                drawList();
                drawDetail();
              },
            },
            h("span", { class: "ms-name" }, e.name),
            h("span", { class: `ms-dot ${s}`, title: s === "ready" ? w.statusReady : s === "partial" ? w.statusPartial : "" }),
            h("span", { class: "ms-sum" }, e.summary),
          ),
        );
      }
    }
    list.replaceChildren(...(parts.length ? parts : [message(w.noMatch)]));
  };

  root.append(
    h(
      "div",
      { class: "ms-bar" },
      h("h2", null, w.title),
      h("input", {
        type: "search",
        placeholder: w.search,
        oninput: (e: Event) => {
          query = (e.target as HTMLInputElement).value;
          drawList();
        },
      }),
      h(
        "label",
        null,
        h("input", {
          type: "checkbox",
          onchange: (e: Event) => {
            onlyReady = (e.target as HTMLInputElement).checked;
            drawList();
          },
        }),
        w.onlyReady,
      ),
      count,
    ),
    h("div", { class: "ms-body" }, nav, list, detail),
  );
  drawList();
  drawDetail();

  // The project's datasets, from the index: the book is there before they are,
  // and they are asked for again when indexing finishes. An entry open is
  // drawn again only when what it could be written for has changed.
  let live = true;
  const ask = () =>
    ctx.pro
      ?.invoke<Dataset[]>("pro_measures_datasets", {})
      .then((d) => {
        if (!live) return;
        const same = JSON.stringify(d) === JSON.stringify(datasets);
        datasets = d;
        if (same) return;
        drawList();
        drawDetail();
      })
      .catch(() => {});
  void ask();
  const stopIndex = ctx.pro?.on?.("index-done", () => void ask());

  return {
    dispose() {
      live = false;
      stopIndex?.();
      stopTheme();
      root.remove();
    },
  };
}
