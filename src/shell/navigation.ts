// Tabs, split panes and the back/forward history.
//
// The window holds one or more groups of tabs side by side; one group has
// the focus, and new tabs open there. A location is anything a tab can show:
// a file (optionally at a line), a folder, or one of the app's own pages.
// Every visit is recorded in one history, so Back can return to a tab that
// has since been closed.

import { useCallback, useMemo, useReducer } from "react";

export type TabKind = "file" | "folder" | "lineage" | "query" | "manifest" | "timeline" | "changes" | "follow" | "search" | "settings" | "about" | "shortcuts" | "dataset-page" | "file-page" | "plugin-page" | "roles" | "match";

export interface Location {
  kind: TabKind;
  path?: string;
  query?: string;
  line?: number | null;
  /** Words to highlight in the file, e.g. from a search. */
  find?: string | null;
}

export interface Tab extends Location {
  id: string;
  /** A preview tab is replaced by the next preview instead of staying open. */
  preview: boolean;
  /** Bumped when the same tab is asked to show a new line. */
  nonce: number;
  /** Brought back from the last session: shown as it was, nothing run again until asked. */
  restored?: boolean;
}

export interface Group {
  id: string;
  tabs: Tab[];
  active: string | null;
}

export interface NavState {
  groups: Group[];
  focus: string;
  history: Location[];
  /** Position in `history` of the location shown now. */
  at: number;
  closed: Location[];
}

export const MAX_GROUPS = 3;

/** Tabs that show the same thing share a key; pages have one tab each. */
export function keyOf(l: Location): string {
  // A file as it was at a commit has a tab of its own: `query` names the commit.
  if (l.kind === "file" && l.query) return `file:${(l.path ?? "").toLowerCase()}@${l.query}`; // i18n-ignore: a key
  if (l.kind === "file" || l.kind === "folder") return `${l.kind}:${(l.path ?? "").toLowerCase()}`;
  if (l.kind === "search") return "search";
  // A plugin's page about a dataset: `query` is "plugin/page".
  if (l.kind === "dataset-page") return `dataset-page:${l.query ?? ""}:${(l.path ?? "").toLowerCase()}`; // i18n-ignore: a key
  // A plugin's page about a file: `query` is "plugin/page", then "|" and the page's own state.
  if (l.kind === "plugin-page") return `plugin-page:${(l.query ?? "").split("|")[0]}`; // i18n-ignore: a key
  if (l.kind === "file-page") return `file-page:${(l.query ?? "").split("|")[0]}:${(l.path ?? "").toLowerCase()}`; // i18n-ignore: a key
  // A role's files: `query` is the role.
  // A role's files: `query` is the role, and the type when one is shown.
  if (l.kind === "roles") return `roles:${l.query ?? ""}`; // i18n-ignore: a key
  return l.kind;
}

/** Where a tab is dropped: before another tab, or at the end of a group. */
export interface Drop {
  group: string;
  before: string | null;
  /** Make a new group to the right of `group` and drop there instead. */
  split?: boolean;
}

/** Resolve a drop target, adding the new group a split asks for. */
function target(s: NavState, d: Drop): [NavState, string] {
  if (!d.split) return [s, d.group];
  if (s.groups.length >= MAX_GROUPS) {
    // No room for another group: use the one to the right, or this one.
    const i = s.groups.findIndex((g) => g.id === d.group);
    return [s, (s.groups[i + 1] ?? s.groups[i] ?? s.groups[0]).id];
  }
  const g = newGroup();
  const i = s.groups.findIndex((x) => x.id === d.group);
  return [{ ...s, groups: [...s.groups.slice(0, i + 1), g, ...s.groups.slice(i + 1)] }, g.id];
}

type Action =
  | { type: "open"; loc: Location; preview: boolean; maxTabs: number; group?: string; drop?: Drop }
  | { type: "activate"; group: string; id: string }
  | { type: "focus"; group: string }
  | { type: "pin"; id: string }
  | { type: "close"; group: string; id: string }
  | { type: "closeOthers"; group: string; id: string; right?: boolean }
  | { type: "move"; from: string; id: string; to: Drop }
  | { type: "split"; group: string; id: string }
  | { type: "reset" }
  | { type: "load"; saved: SavedTabs }
  | { type: "back" }
  | { type: "forward" }
  | { type: "reopen" }
  | { type: "cycle"; step: number }
  | { type: "retitle"; key: string; query: string };

let seq = 0;
const newGroup = (): Group => ({ id: `g${++seq}`, tabs: [], active: null });
const first = newGroup();
const initial: NavState = { groups: [first], focus: first.id, history: [], at: -1, closed: [] };

const groupOf = (s: NavState, id: string) => s.groups.find((g) => g.id === id) ?? s.groups[0];
const withGroup = (s: NavState, g: Group): NavState => ({ ...s, groups: s.groups.map((x) => (x.id === g.id ? g : x)) });

/** Where a location points, without what belongs to a tab (its id, preview, nonce): a tab is often passed as a location. */
function placeOf(loc: Location): Location {
  const { id: _id, preview: _preview, nonce: _nonce, restored: _restored, ...place } = loc as Partial<Tab> & Location;
  return place;
}

/** Adds a visit. Another value followed is a visit of its own, though its tab is the same. */
function record(s: NavState, loc: Location): NavState {
  const here = s.history[s.at];
  if (here && keyOf(here) === keyOf(loc) && here.line === loc.line && (loc.kind !== "follow" || here.query === loc.query)) return s;
  const history = [...s.history.slice(0, s.at + 1), placeOf(loc)].slice(-200);
  return { ...s, history, at: history.length - 1 };
}

/** Whether a location asks for a page itself, naming nothing for it to show: the activity bar's icon, a menu
 * item or a shortcut. Such a page keeps what was typed or done in it, and one already open is only brought
 * to the front. */
function asksForPage(loc: Location): boolean {
  if (loc.kind === "query" || loc.kind === "follow") return !loc.query;
  // A file's Compare with… command explicitly asks for the picker, even if
  // the tab already shows a comparison with a particular revision.
  if (loc.kind === "plugin-page") return !loc.query?.includes("|");
  return false;
}

/** Show `loc` in a group: the tab already showing it, or a new one. `again`: a tab already open is
 * opened anew (its view drawn again, at the new line or query); a click on a tab only brings it to
 * the front, keeping what it shows. */
function show(s: NavState, loc: Location, preview: boolean, maxTabs: number, target?: string, rec = true, again = !asksForPage(loc)): NavState {
  const key = keyOf(loc);
  // Without a group named, a tab already open in another group is reused.
  let g = groupOf(s, target ?? s.focus);
  if (!target && !g.tabs.some((t) => keyOf(t) === key)) {
    const elsewhere = s.groups.find((x) => x.tabs.some((t) => keyOf(t) === key));
    if (elsewhere) g = elsewhere;
  }
  let tabs = g.tabs;
  let tab = tabs.find((t) => keyOf(t) === key);
  if (tab) {
    // Same tab: show the new line or query; opening it for real pins it.
    // Keep this tab's own id: `loc` may be another tab of the same file (split, reopen, history).
    tab = again ? { ...tab, ...placeOf(loc), preview: tab.preview && preview, nonce: tab.nonce + 1, restored: false } : tab;
    tabs = tabs.map((t) => (t.id === tab!.id ? tab! : t));
  } else {
    tab = { ...placeOf(loc), id: `t${++seq}`, preview, nonce: 0 };
    const replace = preview ? tabs.findIndex((t) => t.preview) : -1;
    if (replace >= 0) {
      tabs = tabs.map((t, i) => (i === replace ? tab! : t));
    } else {
      const i = tabs.findIndex((t) => t.id === g.active);
      tabs = [...tabs.slice(0, i + 1), tab, ...tabs.slice(i + 1)];
    }
    // Keep the number of tabs in a group bounded: close the oldest others first.
    while (tabs.length > maxTabs) {
      const victim = tabs.find((t) => t.id !== tab!.id);
      if (!victim) break;
      tabs = tabs.filter((t) => t.id !== victim.id);
    }
  }
  const next = { ...withGroup(s, { ...g, tabs, active: tab.id }), focus: g.id };
  return rec ? record(next, loc) : next;
}

/** Remove a group that has no tabs left, unless it is the only one. */
function prune(s: NavState): NavState {
  if (s.groups.length === 1) return s;
  const groups = s.groups.filter((g) => g.tabs.length > 0);
  if (groups.length === 0) return { ...s, groups: [s.groups[0]], focus: s.groups[0].id };
  const focus = groups.some((g) => g.id === s.focus)
    ? s.focus
    : groups[Math.max(0, s.groups.findIndex((g) => g.id === s.focus) - 1)]?.id ?? groups[0].id;
  return { ...s, groups, focus };
}

function close(s: NavState, gid: string, id: string): NavState {
  const g = groupOf(s, gid);
  const i = g.tabs.findIndex((t) => t.id === id);
  if (i < 0) return s;
  const closing = g.tabs[i];
  const tabs = g.tabs.filter((t) => t.id !== id);
  const closed = [...s.closed, closing].slice(-30);
  if (g.active !== id) return { ...withGroup(s, { ...g, tabs }), closed };
  const next = tabs[i] ?? tabs[i - 1];
  const after = { ...withGroup(s, { ...g, tabs, active: next?.id ?? null }), closed };
  // Showing the neighbour is a visit, so Back returns to the closed tab.
  if (next && s.focus === g.id) return record(after, next);
  return prune(after);
}

function reducer(s: NavState, a: Action): NavState {
  switch (a.type) {
    case "open": {
      if (!a.drop) return show(s, a.loc, a.preview, a.maxTabs, a.group);
      const [s2, gid] = target(s, a.drop);
      const s3 = show(s2, a.loc, a.preview, a.maxTabs, gid);
      // Put the new tab where it was dropped.
      const g = groupOf(s3, gid);
      const tab = g.tabs.find((t) => t.id === g.active);
      if (!tab || !a.drop.before) return s3;
      const rest = g.tabs.filter((t) => t.id !== tab.id);
      const at = rest.findIndex((t) => t.id === a.drop!.before);
      return withGroup(s3, { ...g, tabs: at < 0 ? [...rest, tab] : [...rest.slice(0, at), tab, ...rest.slice(at)] });
    }
    case "activate": {
      const t = groupOf(s, a.group).tabs.find((t) => t.id === a.id);
      return t ? show(s, t, t.preview, Infinity, a.group, true, false) : s;
    }
    case "focus":
      return s.groups.some((g) => g.id === a.group) ? { ...s, focus: a.group } : s;
    case "pin":
      return { ...s, groups: s.groups.map((g) => ({ ...g, tabs: g.tabs.map((t) => (t.id === a.id ? { ...t, preview: false } : t)) })) };
    case "close":
      return close(s, a.group, a.id);
    case "closeOthers": {
      const g = groupOf(s, a.group);
      const i = g.tabs.findIndex((t) => t.id === a.id);
      const gone = g.tabs.filter((t, j) => (a.right ? j > i : t.id !== a.id));
      return {
        ...withGroup(s, { ...g, tabs: g.tabs.filter((t) => !gone.includes(t)), active: a.id }),
        closed: [...s.closed, ...gone].slice(-30),
      };
    }
    case "move": {
      if (a.to.split) {
        // Dragging a group's only tab into a split of itself changes nothing.
        if (a.from === a.to.group && groupOf(s, a.from).tabs.length < 2) return s;
        const [s1, gid] = target(s, a.to);
        return reducer(s1, { ...a, to: { group: gid, before: null } });
      }
      const from = groupOf(s, a.from);
      const tab = from.tabs.find((t) => t.id === a.id);
      if (!tab || (a.from === a.to.group && a.to.before === a.id)) return s;
      // A group may hold one tab per key: drop a duplicate already there.
      let s2 = withGroup(s, {
        ...from,
        tabs: from.tabs.filter((t) => t.id !== a.id),
        active: from.active === a.id ? (from.tabs.find((t) => t.id !== a.id)?.id ?? null) : from.active,
      });
      const to = groupOf(s2, a.to.group);
      const rest = to.tabs.filter((t) => keyOf(t) !== keyOf(tab) || t.id === tab.id);
      const at = a.to.before ? rest.findIndex((t) => t.id === a.to.before) : -1;
      const tabs = at < 0 ? [...rest, tab] : [...rest.slice(0, at), tab, ...rest.slice(at)];
      s2 = withGroup(s2, { ...to, tabs, active: tab.id });
      return prune({ ...s2, focus: to.id });
    }
    case "split": {
      const g = groupOf(s, a.group);
      const tab = g.tabs.find((t) => t.id === a.id);
      if (!tab) return s;
      const i = s.groups.findIndex((x) => x.id === g.id);
      // Into the group on the right, or a new one if there is room.
      let right = s.groups[i + 1];
      let groups = s.groups;
      if (!right) {
        if (s.groups.length >= MAX_GROUPS) return s;
        right = newGroup();
        groups = [...groups.slice(0, i + 1), right, ...groups.slice(i + 1)];
      }
      return show({ ...s, groups }, { ...tab }, false, Infinity, right.id);
    }
    case "reset": {
      const g = newGroup();
      return { groups: [g], focus: g.id, history: [], at: -1, closed: [] };
    }
    case "load": {
      const groups = a.saved.groups
        .slice(0, MAX_GROUPS)
        .map((saved) => {
          const g = newGroup();
          const tabs = saved.tabs.filter((l) => KINDS.includes(l.kind)).map((l) => ({ ...l, id: `t${++seq}`, preview: false, nonce: 0, restored: true }));
          return { ...g, tabs, active: (tabs[saved.active] ?? tabs[0])?.id ?? null };
        })
        .filter((g) => g.tabs.length);
      if (!groups.length) return reducer(s, { type: "reset" });
      const focus = groups[Math.min(a.saved.focus, groups.length - 1)] ?? groups[0];
      const here = focus.tabs.find((t) => t.id === focus.active);
      const history = here ? [{ kind: here.kind, path: here.path, query: here.query, line: here.line }] : [];
      return { groups, focus: focus.id, history, at: history.length - 1, closed: [] };
    }
    case "back":
    case "forward": {
      const at = s.at + (a.type === "back" ? -1 : 1);
      const loc = s.history[at];
      // A page that keeps what was typed or done in it (a query rewritten, a search typed since, a plugin's page)
      // is only brought to the front: the place as first opened would undo that.
      // So is a value still followed: another one is followed anew.
      const same = loc?.kind === "follow" && s.groups.some((g) => g.tabs.some((t) => t.kind === "follow" && t.query === loc.query));
      const keeps = loc && (["query", "search", "plugin-page", "file-page", "dataset-page", "match"].includes(loc.kind) || same);
      return loc ? { ...show(s, loc, false, Infinity, undefined, false, !keeps), at } : s;
    }
    case "reopen": {
      const loc = s.closed[s.closed.length - 1];
      return loc ? show({ ...s, closed: s.closed.slice(0, -1) }, loc, false, Infinity) : s;
    }
    case "cycle": {
      const g = groupOf(s, s.focus);
      if (!g.tabs.length) return s;
      const i = g.tabs.findIndex((t) => t.id === g.active);
      const next = g.tabs[(i + a.step + g.tabs.length) % g.tabs.length];
      // As a click on the tab: brought to the front, not opened anew.
      return show(s, next, next.preview, Infinity, g.id, true, false);
    }
    case "retitle":
      return {
        ...s,
        groups: s.groups.map((g) => ({ ...g, tabs: g.tabs.map((t) => (keyOf(t) === a.key ? { ...t, query: a.query } : t)) })),
      };
  }
}

const KINDS: TabKind[] = ["file", "folder", "lineage", "query", "manifest", "timeline", "changes", "follow", "search", "settings", "about", "shortcuts", "dataset-page", "file-page", "plugin-page", "roles", "match"];

/** The tabs kept between sessions: each group's tabs, its active one, and
 * the group with the focus. Lines and searches are kept; highlighted words
 * and previews are not. */
export interface SavedTabs {
  groups: { tabs: Location[]; active: number }[];
  focus: number;
}

export function savedTabs(s: NavState): SavedTabs {
  return {
    groups: s.groups.map((g) => ({
      tabs: g.tabs.map(({ kind, path, query, line }) => ({ kind, path, query, line })),
      active: Math.max(0, g.tabs.findIndex((t) => t.id === g.active)),
    })),
    focus: Math.max(0, s.groups.findIndex((g) => g.id === s.focus)),
  };
}

export function useNavigation(maxTabs: number) {
  const [state, dispatch] = useReducer(reducer, initial);
  const focused = groupOf(state, state.focus);
  const actions = useMemo(
    () => ({
      activate: (group: string, id: string) => dispatch({ type: "activate", group, id }),
      focus: (group: string) => dispatch({ type: "focus", group }),
      pin: (id: string) => dispatch({ type: "pin", id }),
      close: (group: string, id: string) => dispatch({ type: "close", group, id }),
      closeOthers: (group: string, id: string, right = false) => dispatch({ type: "closeOthers", group, id, right }),
      move: (from: string, id: string, to: Drop) => dispatch({ type: "move", from, id, to }),
      split: (group: string, id: string) => dispatch({ type: "split", group, id }),
      reset: () => dispatch({ type: "reset" }),
      load: (saved: SavedTabs) => dispatch({ type: "load", saved }),
      back: () => dispatch({ type: "back" }),
      forward: () => dispatch({ type: "forward" }),
      reopen: () => dispatch({ type: "reopen" }),
      cycle: (step: number) => dispatch({ type: "cycle", step }),
      setQuery: (key: string, query: string) => dispatch({ type: "retitle", key, query }),
    }),
    [],
  );
  const open = useCallback(
    (loc: Location, opts: { preview?: boolean; group?: string; drop?: Drop } = {}) =>
      dispatch({ type: "open", loc, preview: opts.preview ?? false, maxTabs, group: opts.group, drop: opts.drop }),
    [maxTabs],
  );
  return {
    state,
    focused,
    /** The tab the person is looking at: the focused group's active tab. */
    active: focused.tabs.find((t) => t.id === focused.active) ?? null,
    allTabs: state.groups.flatMap((g) => g.tabs),
    open,
    ...actions,
    canBack: state.at > 0,
    canForward: state.at < state.history.length - 1,
  };
}
