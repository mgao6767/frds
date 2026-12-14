// What ⚙ beside a group's tabs shows for the tab in front: the settings of a plugin's page that is
// open (drawn by the page itself), or a page of frds's own Settings for one of frds's views.

import type { Tab } from "./navigation";

type Draw = (element: HTMLElement) => () => void;

const drawn = new Map<string, Draw>();
const listeners = new Set<() => void>();
const told = () => listeners.forEach((f) => f());

/** A plugin page open in a tab draws its settings itself. */
export function setTabSettings(tab: string, draw: Draw | null) {
  if (draw) drawn.set(tab, draw);
  else drawn.delete(tab);
  told();
}

export function onTabSettings(f: () => void): () => void {
  listeners.add(f);
  return () => listeners.delete(f);
}

/** frds's views and the page of Settings that governs each: what is searched and found (the
 * index), how datasets are read, how files are shown. */
const CORE: Partial<Record<Tab["kind"], string>> = {
  search: "indexing",
  lineage: "indexing",
  timeline: "indexing",
  query: "data",
  "dataset-page": "data",
};

export type ViewSettings = { kind: "page"; draw: Draw; section: string } | { kind: "core"; section: string };

export function settingsOf(tab: Tab | undefined): ViewSettings | null {
  if (!tab) return null;
  const draw = drawn.get(tab.id);
  if (draw) return { kind: "page", draw, section: `plugin:${(tab.query ?? "").split("|")[0]}` }; // i18n-ignore: an id
  const section = CORE[tab.kind];
  return section ? { kind: "core", section } : null;
}

/** Ask the group showing this tab to show its settings. */
export function openTabSettings(tab: string) {
  window.dispatchEvent(new CustomEvent("frds:view-settings", { detail: { tab } }));
}
