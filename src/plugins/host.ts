// Loads plugins and keeps the viewers and highlighters they register.

import { useEffect, useState } from "react";
import { locale } from "../i18n";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getVersion } from "@tauri-apps/api/app";
import { listDir, readFileBytes } from "../api";
import { showMenuAt } from "../shell/ContextMenu";
import { ICON_NAMES, type IconName } from "../shell/Icon";
import type {
  BlockRenderer,
  ColumnData,
  ColumnScan,
  DatasetContext,
  DatasetInfo,
  DatasetPage,
  DatasetPanel,
  FilePage,
  FilePageContext,
  FileRef,
  FolderRole,
  PaperInfo,
  PaperInfoContext,
  PageContext,
  PluginPage,
  Highlighter,
  PluginApi,
  PluginModule,
  ProEngine,
  Token,
  Viewer,
  ViewerContext,
} from "./types";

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
const datasetPanels: Registered<DatasetPanel>[] = [];
const datasetPages: Registered<DatasetPage>[] = [];
const filePages: Registered<FilePage>[] = [];
const pages: Registered<PluginPage>[] = [];
const folderRoles: Registered<FolderRole>[] = [];
const paperInfos: Registered<PaperInfo>[] = [];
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

// Plugins started in this window: each is started once.
const started = new Set<string>();

function unregister(plugin: string) {
  for (const list of [viewers, highlighters, blockRenderers, datasetPanels, datasetPages, filePages, pages, folderRoles, paperInfos] as Registered<unknown>[][]) {
    for (let i = list.length - 1; i >= 0; i--) if (list[i].plugin === plugin) list.splice(i, 1);
  }
}

async function load(): Promise<void> {
  const appVersion = await getVersion();
  const before = new Map(plugins.map((p) => [p.id, p]));
  plugins = await invoke<PluginInfo[]>("list_plugins");
  // Started before but no longer to run (frds Pro's licence lapsed): what they added goes.
  const on = new Set(plugins.filter((p) => p.enabled).map((p) => p.id));
  for (const id of [...started]) {
    if (!on.has(id)) {
      unregister(id);
      started.delete(id);
    }
  }
  for (const p of plugins.filter((p) => p.enabled)) {
    if (started.has(p.id)) {
      p.error = before.get(p.id)?.error;
      continue;
    }
    const api: PluginApi = {
      appVersion,
      registerViewer: (item) => viewers.push({ plugin: p.id, item }),
      registerHighlighter: (item) => highlighters.push({ plugin: p.id, item }),
      registerBlockRenderer: (item) => blockRenderers.push({ plugin: p.id, item }),
      registerDatasetPanel: (item) => datasetPanels.push({ plugin: p.id, item }),
      registerDatasetPage: (item) => datasetPages.push({ plugin: p.id, item }),
      registerFilePage: (item) => filePages.push({ plugin: p.id, item }),
      registerPage: (item) => pages.push({ plugin: p.id, item }),
      registerFolderRole: (item) => folderRoles.push({ plugin: p.id, item }),
      registerPaperInfo: (item) => paperInfos.push({ plugin: p.id, item }),
      pro: proCommands(p.id),
      assetUrl: (relative) => pluginUrl(p.id, relative),
    };
    try {
      // The version in the URL makes the webview fetch a replaced plugin anew.
      const mod = (await import(/* @vite-ignore */ `${pluginUrl(p.id, p.main)}?v=${p.version}`)) as PluginModule;
      await mod.activate(api);
      started.add(p.id);
    } catch (e) {
      // A broken plugin must not break the app; its file types fall back to the plain view.
      p.error = e instanceof Error ? e.message : String(e);
      unregister(p.id);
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

/** Load the plugins again after the licence changed: those now allowed start, those no longer
 * allowed are let go, and the rest stay as they are. */
export function reloadPlugins(): Promise<void> {
  loaded = (loaded ?? Promise.resolve()).catch(() => {}).then(load);
  return loaded;
}

export function onPluginsChanged(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function pluginList(): PluginInfo[] {
  return plugins;
}

/** The panels plugins add to the dataset view. */
export function datasetPanelList(): { plugin: string; panel: DatasetPanel }[] {
  return datasetPanels.map((p) => ({ plugin: p.plugin, panel: p.item }));
}

/** A plugin's dataset page, if that plugin is loaded and registered it. */
export function datasetPage(plugin: string, id: string): DatasetPage | null {
  return datasetPages.find((p) => p.plugin === plugin && p.item.id === id)?.item ?? null;
}

/** A plugin's file page, if that plugin is loaded and registered it. */
export function filePage(plugin: string, id: string): FilePage | null {
  return filePages.find((p) => p.plugin === plugin && p.item.id === id)?.item ?? null;
}

/** The folder roles plugins offer. */
export function folderRoleList(): FolderRole[] {
  return folderRoles.map((r) => r.item);
}

/** Plugins' pages of their own, for the toolbar. */
export function pageList(): { plugin: string; page: PluginPage }[] {
  return pages.map((p) => ({ plugin: p.plugin, page: p.item }));
}

/** A plugin's page of its own, if that plugin is loaded and registered it. */
export function pluginPage(plugin: string, id: string): PluginPage | null {
  return pages.find((p) => p.plugin === plugin && p.item.id === id)?.item ?? null;
}

/** Open a plugin's page of its own in a tab, with its state if given. */
export function openPluginPage(plugin: string, page: string, arg?: string) {
  window.dispatchEvent(new CustomEvent("frds:open-plugin-page", { detail: { query: arg === undefined ? `${plugin}/${page}` : `${plugin}/${page}|${arg}` } }));
}

/** The lines plugins add under a paper's title. */
export function paperInfoList(): { plugin: string; info: PaperInfo }[] {
  return paperInfos.map((p) => ({ plugin: p.plugin, info: p.item }));
}

function proCommands(plugin: string): PageContext["pro"] {
  return plugin.startsWith("frds.pro.")
    ? {
        invoke: <T,>(command: string, args: Record<string, unknown>) => (command.startsWith("pro_") ? invoke<T>(command, args) : Promise.reject(new Error(`not a Pro command: ${command}`))),
        on: (event, listener) => {
          // Stopped before listening began: let go as soon as it has.
          let stop: (() => void) | null = null;
          let stopped = false;
          void listen(event, (e) => listener(e.payload)).then((un) => (stopped ? un() : (stop = un)));
          return () => {
            stopped = true;
            stop?.();
          };
        },
      }
    : undefined;
}

export function makePaperInfoContext(plugin: string, path: string, showInPaper: (page: number, phrase?: string) => void): PaperInfoContext {
  return {
    path,
    pro: proCommands(plugin),
    openPage: (page, arg) => openPluginPage(plugin, page, arg),
    showInPaper,
    theme: currentTheme,
    onThemeChange,
    locale: locale(),
  };
}

/** The file pages offered for a file. */
export function filePagesFor(path: string): { plugin: string; page: FilePage }[] {
  const ext = extOf(path);
  return filePages.filter((p) => p.item.extensions.includes(ext)).map((p) => ({ plugin: p.plugin, page: p.item }));
}

/** A file page's menu entry, in the language frds shows. */
export function localCommand(page: FilePage): string {
  return page.commands?.[locale()] ?? page.commands?.[locale().split("-")[0]] ?? page.command;
}

// Names file pages gave their tabs, by "plugin/page" and lower-case path.
const filePageTitles = new Map<string, string>();

/** The name a file page gave its tab, if any. */
export function filePageTitle(query: string, path: string): string | null {
  return filePageTitles.get(`${query.split("|")[0]}:${path.toLowerCase()}`) ?? null;
}

export function setFilePageTitle(query: string, path: string, title: string) {
  filePageTitles.set(`${query.split("|")[0]}:${path.toLowerCase()}`, title);
  listeners.forEach((l) => l());
}

/** Open a plugin's page about a file in a tab of its own, with the page's own state (`arg`) if given. */
export function openFilePage(path: string, plugin: string, page: string, arg?: string) {
  window.dispatchEvent(new CustomEvent("frds:open-file-page", { detail: { path, query: `${plugin}/${page}${arg ? `|${arg}` : ""}` } }));
}

/** A plugin's name for something, in the language frds shows. */
export function localTitle(item: { title: string; titles?: Record<string, string> }): string {
  return item.titles?.[locale()] ?? item.titles?.[locale().split("-")[0]] ?? item.title;
}

// Cells asked for from a dataset page, waiting for the dataset's tab to
// show them: by lower-case path. The tab takes one when it opens, or when
// told one is waiting.
const pendingCells = new Map<string, { row: number; column?: string }>();

/** Show a cell in a dataset's own tab, opening it if need be. */
export function showCellInTab(path: string, row: number, column?: string) {
  pendingCells.set(path.toLowerCase(), { row, column });
  window.dispatchEvent(new CustomEvent("frds:open-file", { detail: { path } }));
  window.dispatchEvent(new CustomEvent("frds:show-cell", { detail: { path } }));
}

/** The cell waiting for a dataset's tab, once. */
export function takePendingCell(path: string): { row: number; column?: string } | null {
  const c = pendingCells.get(path.toLowerCase()) ?? null;
  pendingCells.delete(path.toLowerCase());
  return c;
}

// Filters asked for from a panel or page, waiting for the dataset's tab: by lower-case path.
const pendingFilters = new Map<string, string>();

/** Filter a dataset's own tab to the rows a condition picks out, opening it if need be. */
export function filterInTab(path: string, condition: string) {
  pendingFilters.set(path.toLowerCase(), condition);
  window.dispatchEvent(new CustomEvent("frds:open-file", { detail: { path } }));
  window.dispatchEvent(new CustomEvent("frds:filter", { detail: { path } }));
}

/** The filter waiting for a dataset's tab, once. */
export function takePendingFilter(path: string): string | null {
  const f = pendingFilters.get(path.toLowerCase()) ?? null;
  pendingFilters.delete(path.toLowerCase());
  return f;
}

/** Open a plugin's page about a dataset in a tab of its own. */
export function openDatasetPage(path: string, plugin: string, page: string) {
  window.dispatchEvent(new CustomEvent("frds:open-dataset-page", { detail: { path, query: `${plugin}/${page}` } }));
}

/** Columns of an open dataset, decoded from the binary message described in
 * src-tauri/src/columns.rs. */
export async function readDatasetColumns(path: string, columns: string[], offset?: number, limit?: number, direct?: boolean): Promise<ColumnData> {
  return decodeColumns(await invoke<ArrayBuffer>("dataset_columns", { path, columns, offset, limit, direct }));
}

/** Columns of an open dataset read through once, a chunk at a time (see `DatasetContext.scanColumns`). */
export async function scanDatasetColumns(path: string, columns: string[], chunk: number): Promise<ColumnScan> {
  const id = await invoke<number>("dataset_scan", { path, columns, chunk });
  let done = false;
  return {
    next: async () => {
      if (done) return null;
      const c = decodeColumns(await invoke<ArrayBuffer>("dataset_scan_next", { id }));
      if (c.rows === 0) done = true;
      return done ? null : c;
    },
    close: () => {
      if (done) return;
      done = true;
      invoke("dataset_scan_close", { id }).catch(() => {});
    },
  };
}

function decodeColumns(buf: ArrayBuffer): ColumnData {
  const view = new DataView(buf);
  const len = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, len))) as {
    rows: number;
    columns: ({ name: string; kind: "number" } | { name: string; kind: "text"; values: (string | null)[] })[];
  };
  const out: ColumnData = { rows: header.rows, numbers: {}, texts: {} };
  let at = 4 + len;
  for (const c of header.columns) {
    if (c.kind === "number") {
      // A copy, so each column owns its buffer and can be transferred to a worker.
      out.numbers[c.name] = new Float64Array(buf.slice(at, at + header.rows * 8));
      at += header.rows * 8;
    } else {
      out.texts[c.name] = c.values;
    }
  }
  return out;
}

export function extOf(path: string): string {
  const name = path.split(/[\\/]/).pop() ?? path;
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
}

/** The best viewer for a file, if any plugin handles it. */
/** The viewers plugins registered. */
export function viewerList(): { plugin: string; viewer: Viewer }[] {
  return viewers.map((v) => ({ plugin: v.plugin, viewer: v.item }));
}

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

/** What a dataset panel is given. */
// Each Data check's steps, by its number: the engine sends them all as one
// kind of event. Steps that come before their check's number is known (the
// first can) wait for it.
type ProEvent = { id: number; kind: string; [k: string]: unknown };
const proListeners = new Map<number, (e: ProEvent) => void>();
const proWaiting = new Map<number, ProEvent[]>();
let proListening: Promise<unknown> | null = null;

/** frds Pro's engine for a dataset, for Pro plugins when a licence key is in place. */
function proEngine(path: string): ProEngine {
  proListening ??= listen<ProEvent>("pro-check", (e) => {
    const on = proListeners.get(e.payload.id);
    if (on) on(e.payload);
    else proWaiting.set(e.payload.id, [...(proWaiting.get(e.payload.id) ?? []), e.payload]);
  });
  return {
    invoke: proCommands("frds.pro.")!.invoke,
    estimate: (off) => invoke("pro_estimate", { path, off: off ?? [] }),
    check: async (request, whole, on) => {
      await proListening;
      const id = await invoke<number>("pro_check", { path, request: request ?? {}, whole });
      proListeners.set(id, on);
      for (const e of proWaiting.get(id) ?? []) on(e);
      proWaiting.delete(id);
      return id;
    },
    recheck: (id, request, levelOnly) => invoke("pro_recheck", { id, request, levelOnly }),
    stop: (id) => void invoke("pro_check_stop", { id }).catch(() => {}),
    close: (id) => {
      proListeners.delete(id);
      proWaiting.delete(id);
      void invoke("pro_check_close", { id }).catch(() => {});
    },
  };
}

export function makeDatasetContext(plugin: string, dataset: DatasetInfo, showCell: (row: number, column?: string) => void): DatasetContext {
  return {
    pro: plugin.startsWith("frds.pro.") ? proEngine(dataset.path) : undefined,
    dataset,
    openFile: (path, line, find) => window.dispatchEvent(new CustomEvent("frds:open-file", { detail: { path, line, find } })),
    readColumns: (columns, o) => readDatasetColumns(dataset.path, columns, o?.offset, o?.limit, o?.direct),
    scanColumns: (columns, o) => scanDatasetColumns(dataset.path, columns, o?.chunk ?? 100_000),
    showCell,
    openPage: (page) => openDatasetPage(dataset.path, plugin, page),
    filterRows: (condition) => filterInTab(dataset.path, condition),
    assetUrl: (relative) => pluginUrl(plugin, relative),
    theme: currentTheme,
    onThemeChange,
    locale: locale(),
  };
}

export interface PageOptions {
  setArg(arg: string | null): void;
  setTitle(title: string): void;
  openFile(path: string, line?: number, find?: string): void;
  folders: string[];
  fileTree?: PageContext["fileTree"];
  openSettings?: () => void;
  sqlEditor?: PageContext["sqlEditor"];
  dataView?: PageContext["dataView"];
}

export function makePageContext(plugin: string, arg: string | null, opts: PageOptions): PageContext {
  return {
    arg,
    setArg: opts.setArg,
    setTitle: opts.setTitle,
    pro: proCommands(plugin),
    pickFile: async (extensions) => {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const picked = await open({ multiple: false, directory: false, filters: extensions.length ? [{ name: extensions.join(", "), extensions }] : undefined });
      return typeof picked === "string" ? picked : null;
    },
    openFile: opts.openFile,
    highlight,
    languageOf,
    assetUrl: (relative) => pluginUrl(plugin, relative),
    theme: currentTheme,
    onThemeChange,
    locale: locale(),
    folders: opts.folders,
    fileTree: opts.fileTree,
    openSettings: opts.openSettings,
    contextMenu: (at, items) => {
      const x = "clientX" in at ? at.clientX : at.x;
      const y = "clientY" in at ? at.clientY : at.y;
      if ("preventDefault" in at) at.preventDefault();
      // Only icons frds has are drawn; another name leaves the row's icon place empty.
      showMenuAt?.(x, y, items.map((it) => (it === "separator" ? it : { ...it, icon: ICON_NAMES.has(it.icon ?? "") ? (it.icon as IconName) : undefined })));
    },
    sqlEditor: opts.sqlEditor,
    dataView: opts.dataView,
    viewFile: async (element, path, at) => {
      await loadPlugins();
      const found = viewerFor(path);
      if (!found) return null;
      const ctx = makeContext(found.plugin, path, { focusLine: at?.line ?? null, find: at?.find ? [at.find] : [], openFile: opts.openFile });
      const handle = await found.viewer.mount(element, fileRef(path), ctx);
      return {
        show: (line, find) => {
          handle.setFocusLine?.(line);
          if (find !== undefined) handle.setFind?.([find]);
        },
        dispose: () => handle.dispose(),
      };
    },
    openFileAt: (path, version) => window.dispatchEvent(new CustomEvent("frds:open-version", { detail: { path, version: JSON.stringify(version) } })),
    listDir: async (dir) =>
      (await listDir(dir)).map((e) => ({ name: e.name, path: e.path, dir: e.kind === "dir", ext: e.ext, size: e.size, modified: e.modified === null ? null : e.modified * 1000, cloud: e.cloud })),
  };
}

export function makeFilePageContext(plugin: string, path: string, arg: string | null, opts: PageOptions): FilePageContext {
  return { ...makePageContext(plugin, arg, opts), file: fileRef(path) };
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
    async readNearby(relative) {
      // A file beside the viewed one or in a folder under it, read as the viewed one is; null when it is not there.
      if (!relative || /^([a-z]:|[\\/])/i.test(relative) || relative.split(/[\\/]/).includes("..")) return null;
      const sep = path.includes("\\") ? "\\" : "/";
      const dir = path.slice(0, Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\")));
      try {
        return new TextDecoder().decode(await readFileBytes(`${dir}${sep}${relative.split(/[\\/]/).join(sep)}`));
      } catch {
        return null;
      }
    },
    assetUrl: (relative) => pluginUrl(plugin, relative),
    theme: currentTheme,
    onThemeChange,
    highlight,
    languageOf,
    openFile: opts.openFile,
    loadImage: (url) => invoke<string>("fetch_web_image", { url }),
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
