// Tabs and the back/forward history.
//
// A location is anything that can be shown in a tab: a file (optionally at
// a line), a folder, or one of the app's own pages. Every visit is recorded
// in one history, so Back can return to a tab that has since been closed.

import { useCallback, useReducer } from "react";

export type TabKind = "file" | "folder" | "lineage" | "query" | "search" | "settings" | "about" | "shortcuts";

export interface Location {
  kind: TabKind;
  path?: string;
  query?: string;
  line?: number | null;
}

export interface Tab extends Location {
  id: string;
  /** A preview tab is replaced by the next preview instead of staying open. */
  preview: boolean;
  /** Bumped when the same tab is asked to show a new line. */
  nonce: number;
}

export interface NavState {
  tabs: Tab[];
  active: string | null;
  history: Location[];
  /** Position in `history` of the location shown now. */
  at: number;
  closed: Location[];
}

/** Tabs that show the same thing share a key; pages have one tab each. */
export function keyOf(l: Location): string {
  if (l.kind === "file" || l.kind === "folder") return `${l.kind}:${(l.path ?? "").toLowerCase()}`;
  if (l.kind === "search") return "search";
  return l.kind;
}

type Action =
  | { type: "open"; loc: Location; preview: boolean; record: boolean; maxTabs: number }
  | { type: "activate"; id: string }
  | { type: "pin"; id: string }
  | { type: "close"; id: string }
  | { type: "closeAll" }
  | { type: "reset" }
  | { type: "back" }
  | { type: "forward" }
  | { type: "reopen" }
  | { type: "cycle"; step: number }
  | { type: "retitle"; key: string; query: string };

let seq = 0;

function open(s: NavState, loc: Location, preview: boolean, record: boolean, maxTabs: number): NavState {
  const key = keyOf(loc);
  let tabs = s.tabs;
  let tab = tabs.find((t) => keyOf(t) === key);
  if (tab) {
    // Same tab: show the new line or query; opening it for real pins it.
    tab = { ...tab, ...loc, preview: tab.preview && preview, nonce: tab.nonce + 1 };
    tabs = tabs.map((t) => (t.id === tab!.id ? tab! : t));
  } else {
    tab = { ...loc, id: `t${++seq}`, preview, nonce: 0 };
    const replace = preview ? tabs.findIndex((t) => t.preview) : -1;
    if (replace >= 0) {
      tabs = tabs.map((t, i) => (i === replace ? tab! : t));
    } else {
      const i = tabs.findIndex((t) => t.id === s.active);
      tabs = [...tabs.slice(0, i + 1), tab, ...tabs.slice(i + 1)];
    }
    // Keep the number of tabs bounded: close the oldest others first.
    while (tabs.length > maxTabs) {
      const victim = tabs.find((t) => t.id !== tab!.id);
      if (!victim) break;
      tabs = tabs.filter((t) => t.id !== victim.id);
    }
  }
  let { history, at } = s;
  if (record) {
    const here = history[at];
    if (!here || keyOf(here) !== key || here.line !== loc.line) {
      history = [...history.slice(0, at + 1), { ...loc }].slice(-200);
      at = history.length - 1;
    }
  }
  return { ...s, tabs, active: tab.id, history, at };
}

function reducer(s: NavState, a: Action): NavState {
  switch (a.type) {
    case "open":
      return open(s, a.loc, a.preview, a.record, a.maxTabs);
    case "activate": {
      const t = s.tabs.find((t) => t.id === a.id);
      return t ? open(s, t, t.preview, true, Infinity) : s;
    }
    case "pin":
      return { ...s, tabs: s.tabs.map((t) => (t.id === a.id ? { ...t, preview: false } : t)) };
    case "close": {
      const i = s.tabs.findIndex((t) => t.id === a.id);
      if (i < 0) return s;
      const closing = s.tabs[i];
      const tabs = s.tabs.filter((t) => t.id !== a.id);
      const closed = [...s.closed, closing].slice(-30);
      if (s.active !== a.id) return { ...s, tabs, closed };
      const next = tabs[i] ?? tabs[i - 1];
      if (!next) return { ...s, tabs, active: null, closed };
      // Showing the neighbour is a visit, so Back returns to the closed tab.
      return open({ ...s, tabs, closed }, next, next.preview, true, Infinity);
    }
    case "closeAll":
      return { ...s, tabs: [], active: null, closed: [...s.closed, ...s.tabs].slice(-30) };
    case "reset":
      return initial;
    case "back":
    case "forward": {
      const at = s.at + (a.type === "back" ? -1 : 1);
      const loc = s.history[at];
      return loc ? { ...open(s, loc, false, false, Infinity), at } : s;
    }
    case "reopen": {
      const loc = s.closed[s.closed.length - 1];
      return loc ? { ...open({ ...s, closed: s.closed.slice(0, -1) }, loc, false, true, Infinity) } : s;
    }
    case "cycle": {
      if (!s.tabs.length) return s;
      const i = s.tabs.findIndex((t) => t.id === s.active);
      const next = s.tabs[(i + a.step + s.tabs.length) % s.tabs.length];
      return open(s, next, next.preview, true, Infinity);
    }
    case "retitle":
      return { ...s, tabs: s.tabs.map((t) => (keyOf(t) === a.key ? { ...t, query: a.query } : t)) };
  }
}

const initial: NavState = { tabs: [], active: null, history: [], at: -1, closed: [] };

export function useNavigation(maxTabs: number) {
  const [state, dispatch] = useReducer(reducer, initial);
  return {
    state,
    open: useCallback(
      (loc: Location, opts: { preview?: boolean } = {}) =>
        dispatch({ type: "open", loc, preview: opts.preview ?? false, record: true, maxTabs }),
      [maxTabs],
    ),
    activate: useCallback((id: string) => dispatch({ type: "activate", id }), []),
    pin: useCallback((id: string) => dispatch({ type: "pin", id }), []),
    close: useCallback((id: string) => dispatch({ type: "close", id }), []),
    closeAll: useCallback(() => dispatch({ type: "closeAll" }), []),
    reset: useCallback(() => dispatch({ type: "reset" }), []),
    back: useCallback(() => dispatch({ type: "back" }), []),
    forward: useCallback(() => dispatch({ type: "forward" }), []),
    reopen: useCallback(() => dispatch({ type: "reopen" }), []),
    cycle: useCallback((step: number) => dispatch({ type: "cycle", step }), []),
    setQuery: useCallback((key: string, query: string) => dispatch({ type: "retitle", key, query }), []),
    canBack: state.at > 0,
    canForward: state.at < state.history.length - 1,
  };
}
