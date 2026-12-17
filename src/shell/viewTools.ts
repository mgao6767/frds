// What ⚙ beside a group's tabs shows for the tab in front: the settings of a plugin's page that is
// open (drawn by the page itself), or a page of frds's own Settings for one of frds's views.

import type { Tab } from "./navigation";
import { kindOf } from "../api";

type Draw = (element: HTMLElement) => () => void;

const drawn = new Map<string, { draw: Draw; section?: string }>();
const listeners = new Set<() => void>();
const told = () => listeners.forEach((f) => f());

/** A plugin page, or a plugin viewer, open in a tab draws its settings itself; `section` is its page of
 * Settings, when not the page's own. */
export function setTabSettings(tab: string, draw: Draw | null, section?: string) {
  if (draw) drawn.set(tab, { draw, section });
  else drawn.delete(tab);
  told();
}

export function onTabSettings(f: () => void): () => void {
  listeners.add(f);
  return () => listeners.delete(f);
}

/** frds's views whose own behaviour a page of Settings governs: what Search looks inside, and how
 * datasets are read. Lineage and Timeline have none of their own. */
const CORE: Partial<Record<Tab["kind"], string>> = {
  search: "indexing",
  query: "data",
  "dataset-page": "data",
};

/** The name of each such page, which the settings beside a tab are titled with. */
export const CORE_TITLE: Record<string, string> = { indexing: "settings.indexing", data: "settings.datasets" };

export type ViewSettings = { kind: "page"; draw: Draw; section: string } | { kind: "core"; section: string };

export function settingsOf(tab: Tab | undefined): ViewSettings | null {
  if (!tab) return null;
  const own = drawn.get(tab.id);
  if (own) return { kind: "page", draw: own.draw, section: own.section ?? `plugin:${(tab.query ?? "").split("|")[0]}` }; // i18n-ignore: an id
  // A dataset open in a tab is governed by how datasets are read, as a page of them is.
  const section = tab.kind === "file" && tab.path && kindOf(tab.path) === "data" ? "data" : CORE[tab.kind];
  return section ? { kind: "core", section } : null;
}

/** Ask the group showing this tab to show its settings. */
export function openTabSettings(tab: string) {
  window.dispatchEvent(new CustomEvent("frds:view-settings", { detail: { tab } }));
}
