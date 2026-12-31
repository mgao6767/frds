// The page of its own: what the dataset is, what to look at (each issue
// with what to do, examples and a condition), every setting, where findings
// gather, and the full lists.

import type { DatasetContext, ViewerHandle } from "../../../../src/plugins/types.ts";
import { COSTLY, type Analysis, type Issue, type Level, type Role, type RuleGroup } from "./types.ts";
import { defaultOff, grownFrom, isMarked, sameRules, session, shownIssues, type ColumnInfo, type State } from "./session.ts";
import { STYLES } from "./styles.ts";
import {
  describe,
  copyText,
  issueText,
  fineText,
  sinceText,
  notCheckedText,
  format,
  groupName,
  h,
  issueList,
  type IssueListOptions,
  matches,
  segmented,
  statusText,
  shortReason,
  strengthTag,
  usualText,
  valueStrength,
  type Filter,
  vn,
  vns,
  askCard,
  wholeBar,
  type LargeActions,
  plain as unmarked,
} from "./ui.ts";
import { words } from "./words.ts";
import { say as sayFor } from "./say.ts";

type Tab = "values" | "observations" | "repeats";
const PAGE = 100;

export function mountPage(element: HTMLElement, ctx: DatasetContext): ViewerHandle {
  const w = words(ctx.locale);
  const say = sayFor(ctx.locale);
  const s = session(ctx);
  const dtypes = new Map(ctx.dataset.columns.map((c) => [c.name, c.dtype]));
  const fmt = (v: number, column: string) => format(v, dtypes.get(column) ?? "", ctx.locale);

  let tab: Tab = "values";
  let filter: Filter = {};
  let shown = PAGE;
  let picking = false;
  /** Whether the list of checks is open, to turn rules on and off. */
  let choosing = false;
  let custom = false;
  let lastFocus = 0;
  // Issues unfolded, for the analysis they belong to.
  let openIssues = new Set<number>();
  let openFor: unknown = null;
  let scrollTo: number | null = null;
  let dismissedBefore = s.state.dismissed.length;

  const root = h("div", { class: "uv uv-page" });
  const setTheme = (t: "light" | "dark") => root.classList.toggle("dark", t === "dark");
  setTheme(ctx.theme());
  const stopTheme = ctx.onThemeChange(setTheme);
  element.replaceChildren(h("style", null, STYLES), root);

  const render = (st: State) => {
    if (st.focus && st.focus.nonce !== lastFocus) {
      lastFocus = st.focus.nonce;
      if (st.focus.tab === "issue") {
        // An issue chosen in the narrow tab: unfold it here.
        const k = Number(st.focus.filter.index);
        openIssues = new Set([k]);
        openFor = st.analysis;
        scrollTo = k;
      } else {
        filter = st.focus.filter as Filter;
        tab = st.focus.tab as Tab;
        shown = PAGE;
      }
    }
    // An issue marked fine, or shown again: the list's places move, so nothing stays open.
    if (st.dismissed.length !== dismissedBefore) {
      dismissedBefore = st.dismissed.length;
      openIssues = new Set();
    }
    if (st.analysis !== openFor && openFor !== null && st.analysis && st.analysis.issues.length !== (openFor as { issues: unknown[] }).issues?.length) openIssues = new Set();
    openFor = st.analysis;
    const scroll = element.closest(".dataset-page-host")?.scrollTop ?? 0;
    root.replaceChildren(...build(st));
    const host = element.closest(".dataset-page-host");
    if (host) host.scrollTop = scroll;
    if (scrollTo !== null) {
      root.querySelector(`.uv-issue[data-index="${scrollTo}"]`)?.scrollIntoView({ block: "center" });
      scrollTo = null;
    }
  };
  const again = () => render(s.state);
  const large: LargeActions = { go: (k) => s.go(k), checkWhole: () => s.checkWhole(), stopWhole: () => s.stopWhole() };
  // The groups' name, when rows were grouped: a key of tiny groups compares with the column.
  const grouped = (st: State) => (st.analysis?.grouping?.groups ? groupName(st.settings, ctx.locale) : null);

  const build = (st: State): Node[] => {
    const a = st.analysis;
    const lines = describe(st, say, ctx.locale);
    const fine = fineText(st, say);
    const since = sinceText(st, say, ctx.locale);
    const notChecked = notCheckedText(st, say, w.ruleNames);
    const out: Node[] = [
      h(
        "div",
        { class: "uv-top" },
        h("h1", null, w.title, h("span", { class: "uv-muted" }, ctx.dataset.name)),
        lines.length ? h("div", { class: "uv-summary" }, h("div", { class: "lead" }, lines[0]), lines.length > 1 ? h("div", { class: "more" }, lines.slice(1).join(" ")) : null, fine ? h("div", { class: "uv-fine" }, fine) : null, notChecked ? h("div", { class: "uv-since uv-not-checked" }, notChecked) : null, since ? h("div", { class: "uv-since" }, since) : null) : null,
        h(
          "div",
          { class: "uv-status-line" },
          h("span", { class: "uv-status", role: "status" }, statusText(st, w)),
          (st.phase === "done" || st.phase === "error") && st.whole?.phase !== "running" ? h("button", { type: "button", class: "uv-link", title: w.againHint, onclick: () => s.reload() }, w.again) : null,
        ),
        wholeBar(st, w, large, !!ctx.scanColumns),
      ),
    ];
    if (st.phase === "ask") return [...out, askCard(st, w, large)!];
    if (st.phase === "error") return out;
    if (a) out.push(issuesCard(st, a));
    out.push(controls(st));
    if (!a) return out;
    out.push(overview(a), whereToLook(st, a), lists(st, a));
    return out;
  };

  // --- What to look at ----------------------------------------------------------

  /** What the dataset is and what to look at in it, as plain text to paste in a note or an email. */
  const copySummary = async (st: State, button: HTMLButtonElement) => {
    // What the file is, what held and what could not be checked, what changed: as the page says them.
    const plain = (x: string | null) => (x ? x.replace(/`/g, "") : null);
    const fine = plain(fineText(st, say));
    const lines = [ctx.dataset.name, ...describe(st, say, ctx.locale), ...[fine ? `✓ ${fine}` : null, plain(notCheckedText(st, say, w.ruleNames)), plain(sinceText(st, say, ctx.locale))].filter((x): x is string => !!x), ""];
    for (const k of [3, 2, 1] as const) {
      const of = shownIssues(st).filter((i) => i.weight === k);
      if (!of.length) continue;
      lines.push(`${w.legend[k]}:`);
      for (const i of of) lines.push(`- ${issueText(i, say, st, ctx.locale).replace(/`/g, "")}`);
      lines.push("");
    }
    // Without the marks that set a column's name apart on the page: pasted, they are boxes around each name.
    await copyText(unmarked(lines.join("\n")).trim() + "\n");
    const was = button.textContent;
    button.textContent = say.copied;
    setTimeout(() => (button.textContent = was), 1500);
  };

  const issuesCard = (st: State, a: NonNullable<State["analysis"]>): HTMLElement => {
    const issues = shownIssues(st);
    const fine = a.issues.filter((i) => isMarked(st, i));
    const weights = issues.map((i) => i.weight);
    return h(
      "section",
      { class: "uv-card uv-look" },
      h(
        "div",
        { class: "uv-card-head" },
        h("h2", null, issues.length ? say.issuesFound(issues.length) : w.whereToLook),
        issues.length ? h("button", { type: "button", class: "uv-secondary uv-copy-summary", onclick: (e: Event) => copySummary(st, e.currentTarget as HTMLButtonElement) }, say.copySummary) : null,
      ),
      issues.length ? legend(weights) : null,
      issues.length ? lists(issues) : h("ul", { class: "uv-insights" }, h("li", null, h("span", { class: "uv-dot ok" }), h("span", null, say.nothingStoodOut))),
      // Marked fine by the person: apart, closed, each can be shown again.
      fine.length
        ? h(
            "details",
            { class: "uv-context uv-fine-list" },
            h("summary", null, say.markedFine(fine.length)),
            issueList(fine, {
              say,
              state: st,
              locale: ctx.locale,
              open: new Set(),
              index: fine.map((_, k) => 100_000 + k),
              show: (row, column) => ctx.showCell(row, column),
              dismiss: (i: Issue, yes: boolean) => s.dismiss(i, yes),
            was: (i: Issue) => grownFrom(st, i),
              dismissed: true,
            }),
          )
        : null,
    );
    // Likely errors and things worth checking in full; those only for context
    // folded under one line, so a long file's list stays one to read.
    function lists(all: Issue[]): HTMLElement {
      const main = all.filter((i) => i.weight > 1);
      const context = all.slice(main.length);
      const options = (open: Set<number>): IssueListOptions => ({
            say,
            state: st,
            locale: ctx.locale,
            open,
            show: (row, column) => ctx.showCell(row, column),
            filter: ctx.filterRows ? (c) => ctx.filterRows!(c) : undefined,
            dismiss: (i: Issue, yes: boolean) => s.dismiss(i, yes),
            was: (i: Issue) => grownFrom(st, i),
            drill: (i: Issue) => {
              tab = i.drill!.tab;
              filter = (i.drill!.filter ?? {}) as Filter;
              shown = PAGE;
              again();
              root.querySelector(".uv-tabs")?.scrollIntoView({ block: "start" });
            },
          });
      // The first three of each kind in full; more of the same kind under one line.
      const seen = new Map<string, number>();
      const first: number[] = [];
      const same: number[] = [];
      main.forEach((i, k) => {
        const kind = `${i.kind}|${String((i.p as { reason?: string }).reason ?? "")}|${i.weight}`;
        const c = (seen.get(kind) ?? 0) + 1;
        seen.set(kind, c);
        (c <= 3 ? first : same).push(k);
      });
      const folded = context.length >= 4 && main.length > 0 ? all.map((_, k) => k).slice(main.length) : [];
      const top = folded.length ? first : [...first, ...all.map((_, k) => k).slice(main.length)];
      // A part of the list: the issues at these places, open as the page has them.
      const part = (at: number[]) => {
        // Opened and closed in this part, kept in the page's own set by place among all.
        const open = { has: (j: number) => openIssues.has(at[j]), add: (j: number) => openIssues.add(at[j]), delete: (j: number) => openIssues.delete(at[j]) } as unknown as Set<number>;
        return issueList(
          at.map((k) => all[k]),
          { ...options(open), index: at },
        );
      };
      const fold = (at: number[], label: string) =>
        at.length ? h("details", { class: "uv-context", open: at.some((k) => openIssues.has(k)) || null }, h("summary", null, label), part(at)) : null;
      return h("div", null, part(top), fold(same, say.moreAlike(same.length)), fold(folded, say.forContext(folded.length)));
    }
  };

  // --- Settings ---------------------------------------------------------------

  const controls = (st: State): HTMLElement => {
    const set = st.settings;
    const guessed = st.guessed.within;
    const same = (x: string[], y: string[]) => x.length === y.length && x.every((v, i) => v === y[i]);
    const mode = set.within.length === 0 && !custom ? "all" : same(set.within, guessed) && guessed.length && !custom ? "guessed" : "custom";
    const choices: { value: string; label: string; title?: string }[] = [{ value: "all", label: w.allRows }];
    if (guessed.length) choices.push({ value: "guessed", label: w.sameAs(guessed.map(vn)) });
    choices.push({ value: "custom", label: w.custom, title: w.chooseKey });
    const compare = segmented(choices, mode, (v) => {
      custom = v === "custom";
      if (v === "all") s.change({ within: [] });
      else if (v === "guessed") s.change({ within: guessed });
      else again();
    }, w.compareWith);

    const keyChoices = (exclude: string[]) => {
      const order: ColumnInfo["role"][] = ["id", "category", "code", "time", "text", "unread", "measure"];
      return st.columns.filter((c) => !exclude.includes(c.name)).sort((x, y) => order.indexOf(x.role) - order.indexOf(y.role));
    };
    const chips =
      mode === "custom"
        ? h(
            "div",
            { class: "ctl" },
            set.within.map((k) => h("span", { class: "uv-chip" }, k, h("button", { type: "button", title: w.removeKey(k), "aria-label": w.removeKey(k), onclick: () => s.change({ within: set.within.filter((x) => x !== k) }) }, "×"))),
            h(
              "select",
              {
                "aria-label": w.addKey,
                onchange: (e: Event) => {
                  const v = (e.target as HTMLSelectElement).value;
                  if (v) s.change({ within: [...set.within, v] });
                },
              },
              h("option", { value: "" }, w.addKey),
              keyChoices(set.within).map((c) => h("option", { value: c.name }, c.name)),
            ),
          )
        : null;

    const g = st.analysis?.grouping;
    const groupNote = set.within.length ? (g ? (g.groups ? w.grouping(g.groups, g.typical, g.ungrouped) : w.tooSmall) : "") : w.noGroups;

    const timeSelect = h(
      "select",
      { "aria-label": w.timeOrder, onchange: (e: Event) => s.change({ time: (e.target as HTMLSelectElement).value || null }) },
      h("option", { value: "", selected: !set.time }, w.noOrder),
      st.columns
        .filter((c) => c.role === "time" || c.role === "measure" || c.role === "id" || c.role === "code")
        .sort((x, y) => (x.role === "time" ? 0 : 1) - (y.role === "time" ? 0 : 1))
        .map((c) => h("option", { value: c.name, selected: c.name === set.time }, c.name)),
    );

    // Every column read, with what it holds (as guessed, or as set here) and whether it is checked.
    const read = st.columns.filter((c) => c.role !== "unread");
    const roleOf = (c: ColumnInfo) => set.roles[c.name] ?? c.role;
    const checkedCount = read.filter((c) => roleOf(c) !== "id" && !set.exclude.includes(c.name)).length;
    const ROLES: Role[] = ["measure", "code", "category", "time", "id", "text"];

    return h(
      "section",
      { class: "uv-card uv-controls" },
      st.remembered
        ? h("div", { class: "uv-remembered uv-muted" }, w.remembered, " ", h("button", { type: "button", class: "uv-link", onclick: () => s.forget() }, w.useGuesses))
        : null,
      h("div", { class: "lbl" }, w.compareWith),
      h("div", { class: "ctl" }, compare),
      chips ? h("div", { class: "lbl" }) : null,
      chips,
      groupNote ? h("div", { class: g && !g.groups ? "note uv-warn" : "note" }, groupNote) : null,
      h("div", { class: "lbl" }, w.timeOrder),
      h("div", { class: "ctl" }, timeSelect, set.time && set.time === st.guessed.time ? h("span", { class: "uv-tag" }, w.guessed) : null, h("span", { class: "uv-muted" }, w.timeHint)),
      h("div", { class: "lbl" }, w.show),
      h(
        "div",
        { class: "ctl" },
        segmented<Level>(
          (["fewer", "balanced", "more"] as Level[]).map((l) => ({ value: l, label: w.levels[l] })),
          set.level,
          (level) => s.change({ level }),
          w.show,
        ),
        h("span", { class: "uv-muted" }, w.levelHint),
      ),
      h("div", { class: "lbl" }, w.columns),
      h(
        "div",
        { class: "ctl" },
        h("span", null, w.columnsChecked(checkedCount, read.length)),
        h("button", { type: "button", class: "uv-link", "aria-expanded": String(picking), onclick: () => ((picking = !picking), again()) }, picking ? w.done : w.choose),
      ),
      picking
        ? h(
            "div",
            { class: "uv-picks" },
            h("div", { class: "uv-picks-note uv-muted" }, w.rolesNote),
            read.map((c) =>
              h(
                "div",
                { class: "uv-pick", title: `${c.name} (${c.dtype})` },
                h("input", {
                  type: "checkbox",
                  "aria-label": c.name,
                  checked: roleOf(c) !== "id" && !set.exclude.includes(c.name),
                  disabled: roleOf(c) === "id",
                  onchange: (e: Event) => {
                    const on = (e.target as HTMLInputElement).checked;
                    s.change({ exclude: on ? set.exclude.filter((x) => x !== c.name) : [...set.exclude, c.name] });
                  },
                }),
                h("span", { class: "uv-pick-name" }, c.name),
                h(
                  "select",
                  {
                    "aria-label": w.roleOf(c.name),
                    class: set.roles[c.name] ? "set" : "",
                    onchange: (e: Event) => s.change({ roles: { ...set.roles, [c.name]: (e.target as HTMLSelectElement).value as Role } }),
                  },
                  ROLES.map((r) => h("option", { value: r, selected: r === roleOf(c) }, w.roleNames[r])),
                ),
                // Why the role was guessed: unless the person set it.
                (() => {
                  const p = set.roles[c.name] ? null : st.plan?.roles.find((r) => r.name === c.name);
                  return p?.because ? h("span", { class: "uv-pick-why" }, w.because(p.because, p.distinct.toLocaleString(ctx.locale))) : null;
                })(),
              ),
            ),
          )
        : null,
      ...rulesControl(st, set),
    );
  };

  // The checks as rules: how many are on, and, opened, each by what it looks at, with a box to turn
  // it off; one that cannot apply to this file says why in place of the box's effect.
  const rulesControl = (st: State, set: State["settings"]): (HTMLElement | null)[] => {
    const ran = st.analysis?.ran ?? [];
    if (!ran.length) return [];
    const apply = ran.filter((r) => r.state !== "skipped");
    const groups: RuleGroup[] = ["values", "text", "time", "between", "rows"];
    const toggle = (id: string, on: boolean) => s.change({ off: on ? set.off.filter((x) => x !== id) : [...set.off, id] });
    return [
      h("div", { class: "lbl" }, w.checks),
      h(
        "div",
        { class: "ctl" },
        h("span", null, w.checksOn(apply.filter((r) => r.state === "ran").length, apply.length)),
        h("button", { type: "button", class: "uv-link uv-rules-toggle", "aria-expanded": String(choosing), onclick: () => ((choosing = !choosing), again()) }, choosing ? w.done : w.choose),
      ),
      choosing
        ? h(
            "div",
            { class: "uv-picks uv-rules" },
            h("div", { class: "uv-picks-note uv-muted" }, w.checksNote),
            groups.map((g) =>
              h(
                "div",
                { class: "uv-rule-group" },
                h("div", { class: "uv-rule-group-name" }, w.ruleGroups[g]),
                ran
                  .filter((r) => r.group === g)
                  .map((r) =>
                    h(
                      "label",
                      { class: `uv-rule${r.state === "skipped" ? " skipped" : ""}`, "data-rule": r.id },
                      h("input", { type: "checkbox", checked: r.state !== "off", disabled: r.state === "skipped", onchange: (e: Event) => toggle(r.id, (e.target as HTMLInputElement).checked) }),
                      h("span", null, w.ruleNames[r.id] ?? r.id),
                      r.state === "skipped" && r.unmet
                        ? h("span", { class: "uv-pick-why" }, w.unmet[r.unmet] ?? r.unmet)
                        : r.state === "ran" && r.fromRowsRead
                          ? h("span", { class: "uv-pick-why" }, w.fromRowsRead)
                          : (COSTLY as readonly string[]).includes(r.id)
                            ? h("span", { class: "uv-pick-why" }, w.takesLonger)
                            : null,
                    ),
                  ),
              ),
            ),
            // The default for every file: followed until a file's own checks are chosen.
            h(
              "div",
              { class: "uv-picks-note uv-rules-default uv-muted" },
              sameRules(set.off, defaultOff())
                ? w.checksDefault
                : [
                    w.checksOwn,
                    " ",
                    h("button", { type: "button", class: "uv-link uv-rules-make-default", onclick: () => s.makeDefault() }, w.makeDefault),
                    " · ",
                    h("button", { type: "button", class: "uv-link uv-rules-use-default", onclick: () => s.useDefault() }, w.useDefault),
                  ],
            ),
          )
        : null,
    ];
  };

  // --- Overview ---------------------------------------------------------------

  const overview = (a: Analysis): HTMLElement => {
    // A count, "…" while it is worked out, or "Not checked" when it will not be.
    const stat = (t: Tab, n: number | null | "skipped", title: string, sub: string) =>
      h(
        "button",
        { type: "button", class: `uv-stat${tab === t ? " on" : ""}`, onclick: () => ((tab = t), (shown = PAGE), again()) },
        h("b", { class: n === 0 ? "zero" : n === "skipped" ? "none" : "" }, n === null ? w.pending : n === "skipped" ? w.notChecked : n.toLocaleString(ctx.locale)),
        h("span", { class: "t" }, title),
        h("span", { class: "s" }, sub),
      );
    const cols = new Set(a.values.map((f) => f.column)).size;
    return h(
      "section",
      { class: "uv-stats" },
      stat("values", a.valuesTotal, w.values, w.valuesSub(cols)),
      stat("observations", a.observations ? a.observations.length : null, w.observations, w.observationsSub(a.forestRows || a.rows, a.rows)),
      stat("repeats", a.repeatedKeys ? a.repeatedKeys.sets : "skipped", w.repeatedKeys, a.repeatedKeys ? w.repeatedKeysSub(a.repeatedKeys.key.map(vn)) : w.repeatedKeysNone),
      stat("repeats", a.repeatedRows ? a.repeatedRows.rows : "skipped", w.repeatedRows, a.repeatedRows ? w.repeatedRowsSub : w.repeatedRowsSkipped),
    );
  };

  /** Where value findings gather: by column, and by group. */
  const whereToLook = (st: State, a: Analysis): HTMLElement => {
    const bars = (title: string, rows: { key: string; label: string; n: number; on: boolean; pick: () => void }[]) => {
      const max = Math.max(1, ...rows.map((r) => r.n));
      return h(
        "section",
        { class: "uv-card" },
        h("h2", null, title),
        rows.length
          ? h(
              "div",
              { class: "uv-bars" },
              rows.map((r) =>
                h(
                  "button",
                  { type: "button", class: `uv-bar${r.on ? " on" : ""}`, title: w.filterBy(r.label), onclick: r.pick },
                  h("span", { class: "n" }, r.label),
                  h("span", { class: "b" }, h("span", { style: { width: `${(100 * r.n) / max}%` } })),
                  h("span", { class: "c" }, r.n.toLocaleString(ctx.locale)),
                ),
              ),
            )
          : h("div", { class: "uv-muted" }, w.noneHere),
      );
    };
    const byCol = bars(
      w.byColumn,
      a.byColumn.slice(0, 10).map((c) => ({
        key: c.column,
        label: c.column,
        n: c.values,
        on: filter.column === c.column,
        pick: () => ((filter = filter.column === c.column ? {} : { column: c.column }), (tab = "values"), (shown = PAGE), again()),
      })),
    );
    const g = grouped(st);
    const byGroup = g
      ? bars(
          w.byGroup(g),
          a.byGroup.slice(0, 10).map((x) => ({
            key: String(x.group),
            label: x.label,
            n: x.values + x.observations,
            on: filter.group === x.group,
            pick: () => ((filter = filter.group === x.group ? {} : { group: x.group }), (tab = "values"), (shown = PAGE), again()),
          })),
        )
      : null;
    return h("div", { class: `uv-two${byGroup ? "" : " one"}` }, byCol, byGroup);
  };

  // --- Lists ------------------------------------------------------------------

  const lists = (st: State, a: Analysis): HTMLElement => {
    const g = grouped(st);
    const values = a.values.filter((f) => matches(f, filter));
    const active = filter.column || filter.columns || filter.group !== undefined || filter.kind;
    const filterLabel = [filter.column ? vn(filter.column) : null, filter.columns ? vns(filter.columns, ", ") : null, filter.group !== undefined ? a.groupLabels[filter.group] : null, filter.kind].filter(Boolean).join(" · ");
    const tabButton = (t: Tab, label: string, n: number | null) =>
      h("button", { type: "button", role: "tab", "aria-selected": String(tab === t), class: tab === t ? "on" : "", onclick: () => ((tab = t), (shown = PAGE), again()) }, `${label} ${n === null ? "" : n.toLocaleString(ctx.locale)}`);
    const repeats = (a.repeatedKeys?.sets ?? 0) + (a.repeatedRows?.sets ?? 0);
    const head = h(
      "div",
      { class: "uv-tabs", role: "tablist" },
      tabButton("values", w.values, active ? values.length : a.valuesTotal),
      tabButton("observations", w.observations, a.observations ? a.observations.length : null),
      tabButton("repeats", w.repeatedKeys, repeats),
      active && tab === "values"
        ? h("span", { class: "uv-filter uv-chip" }, w.filterBy(filterLabel), h("button", { type: "button", title: w.clearFilter, "aria-label": w.clearFilter, onclick: () => ((filter = {}), again()) }, "×"))
        : null,
    );
    let body: Node;
    if (tab === "values") body = valueTable(values, st, a, g);
    else if (tab === "observations") body = st.rowsError ? h("div", { class: "uv-empty" }, w.failed(st.rowsError)) : observationTable(a, g);
    else body = repeatList(a);
    return h("section", null, head, body);
  };

  const more = (total: number) =>
    total > shown ? h("div", { class: "uv-more" }, h("button", { type: "button", class: "uv-link", onclick: () => ((shown += PAGE), again()) }, w.more(Math.min(PAGE, total - shown)))) : null;

  const valueTable = (values: Analysis["values"], st: State, a: Analysis, g: string | null): Node => {
    if (!values.length) return h("div", { class: "uv-empty" }, st.phase === "checking" ? w.checking : w.nothing);
    return h(
      "div",
      null,
      h(
        "table",
        null,
        h("thead", null, h("tr", null, h("th", null, w.row), h("th", null, w.strength), h("th", null, w.column), h("th", null, w.value), h("th", null, w.usual), h("th", null, w.why), g ? h("th", null, g) : null)),
        h(
          "tbody",
          null,
          values.slice(0, shown).map((f) =>
            h(
              "tr",
              { title: w.showHint, tabIndex: 0, onclick: () => ctx.showCell(f.row, f.column), onkeydown: (e: KeyboardEvent) => e.key === "Enter" && ctx.showCell(f.row, f.column) },
              h("td", { class: "row" }, (f.row + 1).toLocaleString(ctx.locale)),
              h("td", null, strengthTag(valueStrength(f), w)),
              h("td", null, vn(f.column)),
              h("td", { class: "mono" }, fmt(f.value, f.column)),
              h("td", { class: "mono" }, usualText(f, dtypes.get(f.column) ?? "", ctx.locale)),
              h("td", { class: "why" }, shortReason(f, w, g, dtypes.get(f.column) ?? "")),
              g ? h("td", { class: "mono" }, f.group >= 0 ? (a.groupLabels[f.group] ?? "") : "—") : null,
            ),
          ),
        ),
      ),
      more(values.length),
    );
  };

  const observationTable = (a: Analysis, g: string | null): Node => {
    if (!a.observations) return h("div", { class: "uv-empty" }, w.lookingAtRows);
    if (!a.observations.length) return h("div", { class: "uv-empty" }, w.nothing);
    return h(
      "div",
      null,
      h("p", { class: "uv-muted", title: w.forestTip }, w.forestNote, " ", h("span", { class: "uv-info", "aria-label": w.forestTip }, "ⓘ")),
      h(
        "table",
        null,
        h("thead", null, h("tr", null, h("th", null, w.row), h("th", null, w.strength), g ? h("th", null, g) : null, h("th", null, w.pastExtremes), h("th", null, w.standsOutIn))),
        h(
          "tbody",
          null,
          a.observations.slice(0, shown).map((o) => {
            const first = o.cells[0]?.column ?? o.because[0]?.column;
            return h(
              "tr",
              { title: w.showHint, tabIndex: 0, onclick: () => ctx.showCell(o.row, first), onkeydown: (e: KeyboardEvent) => e.key === "Enter" && ctx.showCell(o.row, first) },
              h("td", { class: "row" }, (o.row + 1).toLocaleString(ctx.locale)),
              h("td", null, strengthTag(o.strength, w)),
              g ? h("td", { class: "mono" }, o.group >= 0 ? (a.groupLabels[o.group] ?? "") : "—") : null,
              h("td", null, h("div", { class: "uv-cells" }, o.cells.slice(0, 6).map((c) => h("span", null, `${vn(c.column)} = ${fmt(c.value, c.column)}`)))),
              h(
                "td",
                { class: "why" },
                o.cells.length >= 2 ? h("div", null, w.unlike(o.cells.length, g)) : null,
                o.because.length ? h("div", null, w.forest(o.because.map((b) => [vn(b.column), b.share] as [string, number]))) : null,
                o.because.length ? h("div", { class: "uv-shares" }, o.because.map((b) => h("span", { style: { width: `${b.share * 100}%` }, title: b.column }))) : null,
              ),
            );
          }),
        ),
      ),
      more(a.observations.length),
    );
  };

  const repeatList = (a: Analysis): Node => {
    const block = (title: string, sets: number[][], total: number, column?: string) =>
      h(
        "div",
        { class: "uv-card", style: { marginTop: "12px" } },
        h("h2", null, `${title} · ${total.toLocaleString(ctx.locale)}`),
        sets.length
          ? h(
              "ul",
              { class: "uv-find" },
              sets.map((rows) =>
                h(
                  "li",
                  { title: w.showHint, tabIndex: 0, onclick: () => ctx.showCell(rows[0], column) },
                  h("div", { class: "top" }, h("span", { class: "what" }, w.rowsList(rows))),
                ),
              ),
            )
          : h("div", { class: "uv-muted" }, w.noneHere),
      );
    const out: Node[] = [];
    if (a.repeatedKeys) out.push(block(w.sameKey(vns(a.repeatedKeys.key)), a.repeatedKeys.examples, a.repeatedKeys.sets, a.repeatedKeys.key[a.repeatedKeys.key.length - 1]));
    else out.push(h("div", { class: "uv-empty" }, w.repeatedKeysNone));
    if (a.repeatedRows) out.push(block(w.sameRow, a.repeatedRows.examples, a.repeatedRows.sets));
    return h("div", null, out);
  };

  /** What the coloured dots mean, for those shown. */
  const legend = (weights: number[]) =>
    h(
      "div",
      { class: "uv-legend" },
      ([3, 2, 1] as const).filter((k) => weights.includes(k)).map((k) => h("span", null, h("span", { class: `uv-dot w${k}` }), w.legend[k])),
    );

  const unsubscribe = s.subscribe(render);
  return {
    dispose() {
      unsubscribe();
      stopTheme();
      element.replaceChildren();
    },
  };
}
