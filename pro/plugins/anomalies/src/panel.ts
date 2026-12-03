// The tab beside the schema: what was found at a glance, where to look, the
// strongest findings, and the way to the full page.

import type { DatasetContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { grownFrom, session, shownIssues, type State } from "./session.ts";
import { STYLES } from "./styles.ts";
import { describe, fineText, sinceText, format, groupName, h, issueList, observationWhat, reasonText, statusText, strengthTag, valueStrength, vn, askCard, wholeBar, type LargeActions } from "./ui.ts";
import { say as sayFor } from "./say.ts";
import { words } from "./words.ts";

const TOP_VALUES = 12;
const TOP_ROWS = 5;

export function mountPanel(element: HTMLElement, ctx: DatasetContext): ViewerHandle {
  const w = words(ctx.locale);
  const say = sayFor(ctx.locale);
  const s = session(ctx);
  const large: LargeActions = { go: (k) => s.go(k), checkWhole: () => s.checkWhole(), stopWhole: () => s.stopWhole() };
  const dtypes = new Map(ctx.dataset.columns.map((c) => [c.name, c.dtype]));
  const root = h("div", { class: "uv uv-panel" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES), root);
  const page = (filter: Record<string, unknown> = {}, tab = "values") => {
    s.setFocus(filter, tab);
    ctx.openPage?.("analysis");
  };

  const render = (st: State) => {
    const a = st.analysis;
    const set = st.settings;
    const g = a?.grouping?.groups ? groupName(set, ctx.locale) : null;
    const lines = describe(st, say, ctx.locale);
    const fine = fineText(st, say);
    const since = sinceText(st, say, ctx.locale);
    const head = h(
      "div",
      { class: "uv-head" },
      lines.length ? h("div", { class: "uv-summary" }, h("div", null, lines[0]), fine ? h("div", { class: "uv-fine" }, fine) : null, since ? h("div", { class: "uv-since" }, since) : null) : null,
      h("div", { class: "uv-status", role: "status" }, statusText(st, w)),
      wholeBar(st, w, large, !!ctx.scanColumns),
    );
    const parts: Node[] = [head];
    if (st.phase === "ask") return root.replaceChildren(askCard(st, w, large)!);
    if (st.phase === "error") return root.replaceChildren(...parts);

    // Compare with: the whole column, the guessed group, or what the page chose.
    const guessed = st.guessed.within;
    const current = set.within.join("\u0001");
    const options: [string, string][] = [["", w.allRows]];
    if (guessed.length) options.push([guessed.join("\u0001"), w.sameAs(guessed.map(vn))]);
    if (set.within.length && current !== guessed.join("\u0001")) options.push([current, w.sameAs(set.within.map(vn))]);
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
      // How many things to look at, by how likely each is a mistake.
      const count = (k: 1 | 2 | 3) =>
        h(
          "button",
          { type: "button", class: `uv-count w${k}`, title: w.openPage, onclick: () => page({}, "values") },
          h("b", null, shownIssues(st).filter((i) => i.weight === k).length.toLocaleString(ctx.locale)),
          h("span", null, h("span", { class: `uv-dot w${k}` }), w.legend[k]),
        );
      head.append(h("div", { class: "uv-counts" }, count(3), count(2), count(1)));
    }
    if (ctx.openPage) head.append(h("button", { type: "button", class: "uv-secondary uv-open", onclick: () => page() }, `${w.openPage} ↗`));
    if (!a) return root.replaceChildren(...parts);

    // What to look at: the most pressing few, each opening the page at it.
    const issues = shownIssues(st).slice(0, 5);
    parts.push(h("div", { class: "uv-section" }, issues.length ? say.issuesFound(shownIssues(st).length) : w.whereToLook));
    if (issues.length) {
      parts.push(
        h("div", { class: "uv-legend" }, ([3, 2, 1] as const).filter((k) => issues.some((i) => i.weight === k)).map((k) => h("span", null, h("span", { class: `uv-dot w${k}` }), w.legend[k]))),
        h(
          "div",
          { class: "uv-pad" },
          issueList(issues, { say, state: st, locale: ctx.locale, show: (row, column) => ctx.showCell(row, column), select: (_, index) => page({ index }, "issue"), was: (i) => grownFrom(st, i) }),
        ),
      );
    } else parts.push(h("div", { class: "uv-pad uv-muted" }, say.nothingStoodOut));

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
              h("div", { class: "top" }, strengthTag(valueStrength(f), w), h("span", { class: "what" }, `${vn(f.column)} = ${format(f.value, dtype, ctx.locale)}`), h("span", { class: "where" }, w.rowN(f.row + 1))),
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
              h("div", { class: "why" }, o.because.length ? w.forest(o.because.map((b) => [vn(b.column), b.share] as [string, number])) : w.unlike(o.cells.length, g)),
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
