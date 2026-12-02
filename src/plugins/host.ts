// Loads plugins and keeps the viewers and highlighters they register.

import { useEffect, useState } from "react";
import { locale } from "../i18n";
import { invoke } from "@tauri-apps/api/core";
import { getVersion } from "@tauri-apps/api/app";
import { readFileBytes } from "../api";
import type { BlockRenderer, FileRef, Highlighter, PluginApi, PluginModule, Token, Viewer, ViewerContext } from "./types";

export interface PluginInfo {
  id: string;
  name: string;
  version: string;
  description: string;
  main: string;
  source: "builtin" | "user";
  enabled: boolean;
  problem: string | null;
  replaces: string[];
  /** Set after loading when the plugin failed to start. */
  error?: string;
}

interface Registered<T> {
  plugin: string;
  item: T;
}

const viewers: Registered<Viewer>[] = [];
const highlighters: Registered<Highlighter>[] = [];
const blockRenderers: Registered<BlockRenderer>[] = [];
let plugins: PluginInfo[] = [];
let loaded: Promise<void> | null = null;
const listeners = new Set<() => void>();

/** The base URL plugin files are served from (see the `frds-plugin` scheme). */
export function pluginBase(): string {
  return navigator.userAgent.includes("Windows") ? "http://frds-plugin.localhost/" : "frds-plugin://localhost/";
}

export function pluginUrl(id: string, file: string): string {
  return `${pluginBase()}${encodeURIComponent(id)}/${file.split("/").map(encodeURIComponent).join("/")}`;
}

async function load(): Promise<void> {
  const appVersion = await getVersion();
  plugins = await invoke<PluginInfo[]>("list_plugins");
  for (const p of plugins.filter((p) => p.enabled)) {
    const api: PluginApi = {
      appVersion,
      registerViewer: (item) => viewers.push({ plugin: p.id, item }),
      registerHighlighter: (item) => highlighters.push({ plugin: p.id, item }),
      registerBlockRenderer: (item) => blockRenderers.push({ plugin: p.id, item }),
    };
    try {
      // The version in the URL makes the webview fetch a replaced plugin anew.
      const mod = (await import(/* @vite-ignore */ `${pluginUrl(p.id, p.main)}?v=${p.version}`)) as PluginModule;
      await mod.activate(api);
    } catch (e) {
      // A broken plugin must not break the app; its file types fall back to the plain view.
      p.error = e instanceof Error ? e.message : String(e);
      for (const list of [viewers, highlighters, blockRenderers] as Registered<unknown>[][]) {
        for (let i = list.length - 1; i >= 0; i--) if (list[i].plugin === p.id) list.splice(i, 1);
      }
      console.error(`plugin ${p.id} failed to load`, e);
    }
  }
  listeners.forEach((l) => l());
}

/** Load the plugins once; later calls wait for the same load. */
export function loadPlugins(): Promise<void> {
  loaded ??= load();
  return loaded;
}

export function onPluginsChanged(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function pluginList(): PluginInfo[] {
  return plugins;
}

export function extOf(path: string): string {
  const name = path.split(/[\\/]/).pop() ?? path;
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
}

/** The best viewer for a file, if any plugin handles it. */
export function viewerFor(path: string): { plugin: string; viewer: Viewer } | null {
  const ext = extOf(path);
  const matches = viewers.filter((v) => v.item.extensions.includes(ext));
  matches.sort((a, b) => (b.item.priority ?? 0) - (a.item.priority ?? 0));
  return matches[0] ? { plugin: matches[0].plugin, viewer: matches[0].item } : null;
}

export function languageOf(path: string): string {
  const ext = extOf(path);
  for (const h of highlighters) if (h.item.extensions[ext]) return h.item.extensions[ext];
  return "plain";
}

export function highlight(text: string, language: string): Token[][] | null {
  const h = highlighters.find((h) => h.item.languages.includes(language));
  if (!h) return null;
  try {
    return h.item.highlight(text, language);
  } catch (e) {
    console.error(`highlighter ${h.plugin} failed`, e);
    return null;
  }
}

export function fileRef(path: string): FileRef {
  return { path, name: path.split(/[\\/]/).pop() ?? path, ext: extOf(path) };
}

/** The theme in use: the one chosen in settings, or the system's. */
export function currentTheme(): "light" | "dark" {
  const forced = document.documentElement.dataset.theme;
  if (forced === "light" || forced === "dark") return forced;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

const themeListeners = new Set<(t: "light" | "dark") => void>();
export function notifyThemeChanged() {
  const t = currentTheme();
  themeListeners.forEach((l) => l(t));
}
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", notifyThemeChanged);

export function onThemeChange(l: (t: "light" | "dark") => void): () => void {
  themeListeners.add(l);
  return () => themeListeners.delete(l);
}

/** The theme in use, updated when it changes. */
export function useTheme(): "light" | "dark" {
  const [theme, setTheme] = useState(currentTheme);
  useEffect(() => onThemeChange(setTheme), []);
  return theme;
}

export function makeContext(
  plugin: string,
  path: string,
  opts: {
    focusLine?: number | null;
    marks?: Map<number, "read" | "write">;
    find?: string[];
    openFile: (path: string, line?: number) => void;
  },
): ViewerContext {
  const ctx: ViewerContext = {
    readBytes: async () => new Uint8Array(await readFileBytes(path)),
    readText: async () => new TextDecoder().decode(await readFileBytes(path)),
    assetUrl: (relative) => pluginUrl(plugin, relative),
    theme: currentTheme,
    onThemeChange,
    highlight,
    languageOf,
    openFile: opts.openFile,
    focusLine: opts.focusLine ?? null,
    marks: opts.marks ?? new Map(),
    find: opts.find ?? [],
    locale: locale(),
    renderBlock(element, language, source) {
      const r = blockRenderers.find((b) => b.item.languages.includes(language.toLowerCase()));
      if (!r) return null;
      // The drawing plugin's own files, with the viewer's file and theme.
      const own: ViewerContext = { ...ctx, assetUrl: (relative) => pluginUrl(r.plugin, relative) };
      return Promise.resolve()
        .then(() => r.item.render(element, source, own))
        .catch((e) => {
          console.error(`block renderer ${r.plugin} failed`, e);
          throw e;
        });
    },
  };
  return ctx;
}
