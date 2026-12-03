// The tab beside the schema: what was found at a glance, where to look, the
// strongest findings, and the way to the full page.

import type { DatasetContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { session, type State } from "./session.ts";
import { CSS, format, groupName, h, insights, observationWhat, reasonText, statusText, strengthTag, valueStrength } from "./ui.ts";
import { words } from "./words.ts";

const TOP_VALUES = 12;
const TOP_ROWS = 5;

export function mountPanel(element: HTMLElement, ctx: DatasetContext): ViewerHandle {
  const w = words(ctx.locale);
  const s = session(ctx);
  const dtypes = new Map(ctx.dataset.columns.map((c) => [c.name, c.dtype]));
  const root = h("div", { class: "uv uv-panel" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, CSS), root);
  const page = (filter: Record<string, unknown> = {}, tab = "values") => {
    s.setFocus(filter, tab);
    ctx.openPage?.("analysis");
  };

  const render = (st: State) => {
    const a = st.analysis;
    const set = st.settings;
    const g = a?.grouping?.groups ? groupName(set) : null;
    const head = h("div", { class: "uv-head" }, h("div", { class: "uv-status", role: "status" }, statusText(st, w)));
    const parts: Node[] = [head];
    if (st.phase === "error") return root.replaceChildren(...parts);

    // Compare with: the whole column, the guessed group, or what the page chose.
    const guessed = st.guessed.within;
    const current = set.within.join("\u0001");
    const options: [string, string][] = [["", w.allRows]];
    if (guessed.length) options.push([guessed.join("\u0001"), w.sameAs(guessed)]);
    if (set.within.length && current !== guessed.join("\u0001")) options.push([current, w.sameAs(set.within)]);
    head.append(
      h(
        "label",
        { class: "uv-compare" },
        h("span", { class: "uv-muted" }, w.compareWith),
        h(
          "select",
          { onchange: (e: Event) => s.change({ within: (e.target as HTMLSelectElement).value.split("\u0001").filter(Boolean) }) },
          options.map(([v, label]) => h("option", { value: v, selected: v === current }, label)),
        ),
      ),
    );
    if (a) {
      const count = (n: number | null, label: string, tab: string) =>
        h("button", { type: "button", class: "uv-count", title: w.openPage, onclick: () => page({}, tab) }, h("b", null, n === null ? w.pending : n.toLocaleString(ctx.locale)), h("span", null, label));
      head.append(
        h(
          "div",
          { class: "uv-counts" },
          count(a.valuesTotal, w.values, "values"),
          count(a.observations ? a.observations.length : null, w.observations, "observations"),
          count((a.repeatedKeys?.sets ?? 0) + (a.repeatedRows?.sets ?? 0), w.repeatedKeys, "repeats"),
        ),
      );
    }
    if (ctx.openPage) head.append(h("button", { type: "button", class: "uv-secondary uv-open", onclick: () => page() }, `${w.openPage} ↗`));
    if (!a) return root.replaceChildren(...parts);

    const list = insights(a, set, w).slice(0, 4);
    parts.push(
      h("div", { class: "uv-section" }, w.whereToLook),
      ...(list.length
        ? [h("div", { class: "uv-legend" }, ([3, 2, 1] as const).filter((k) => list.some((i) => i.weight === k)).map((k) => h("span", null, h("span", { class: `uv-dot w${k}` }), w.legend[k])))]
        : []),
      h(
        "ul",
        { class: "uv-insights" },
        list.length
          ? list.map((i) =>
              h(
                "li",
                { class: "act", tabIndex: 0, title: w.openPage, onclick: () => page(i.filter ?? {}, i.tab ?? "values") },
                h("span", { class: `uv-dot w${i.weight}` }),
                h("span", null, i.text),
                h("span", { class: "go", "aria-hidden": "true" }, "→"),
              ),
            )
          : h("li", null, h("span", { class: "uv-dot ok" }), h("span", null, w.nothing)),
      ),
    );

    if (a.values.length) {
      parts.push(
        h("div", { class: "uv-section" }, w.values),
        h(
          "ol",
          { class: "uv-find" },
          a.values.slice(0, TOP_VALUES).map((f) => {
            const dtype = dtypes.get(f.column) ?? "";
            const go = () => ctx.showCell(f.row, f.column);
            return h(
              "li",
              { tabIndex: 0, title: w.showHint, onclick: go, onkeydown: (e: KeyboardEvent) => e.key === "Enter" && go() },
              h("div", { class: "top" }, strengthTag(valueStrength(f), w), h("span", { class: "what" }, `${f.column} = ${format(f.value, dtype, ctx.locale)}`), h("span", { class: "where" }, w.rowN(f.row + 1))),
              h("div", { class: "why" }, reasonText(f, w, g, dtype, ctx.locale)),
            );
          }),
        ),
      );
    }
    if (a.observations?.length) {
      parts.push(
        h("div", { class: "uv-section" }, w.observations),
        h(
          "ol",
          { class: "uv-find" },
          a.observations.slice(0, TOP_ROWS).map((o) => {
            const go = () => ctx.showCell(o.row, o.cells[0]?.column ?? o.because[0]?.column);
            return h(
              "li",
              { tabIndex: 0, title: w.showHint, onclick: go, onkeydown: (e: KeyboardEvent) => e.key === "Enter" && go() },
              h("div", { class: "top" }, strengthTag(o.strength, w), h("span", { class: "what" }, observationWhat(o, dtypes, ctx.locale)), h("span", { class: "where" }, w.rowN(o.row + 1))),
              h("div", { class: "why" }, o.because.length ? w.forest(o.because.map((b) => [b.column, b.share] as [string, number])) : w.unlike(o.cells.length, g)),
            );
          }),
        ),
      );
    }
    root.replaceChildren(...parts);
  };

  const unsubscribe = s.subscribe(render);
  return {
    dispose() {
      unsubscribe();
      stopTheme();
      element.replaceChildren();
    },
  };
}
