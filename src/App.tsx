import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { getVersion } from "@tauri-apps/api/app";
import { checkLicenceLater, useEdition } from "./shell/edition";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import * as api from "./api";
import { Followed, followQuery } from "./follow";
import { baseName, Entry, errorMessage, IndexProgress, Project, rootOf, Settings, Summary } from "./api";
import { resolveLocale, setLocale, t } from "./i18n";
import { FileIcon } from "./icons";
import { loadPlugins, localTitle, notifyThemeChanged, onPluginsChanged, openPluginPage, pageList } from "./plugins/host";
import FileTab from "./shell/FileTab";
import FolderView from "./shell/FolderView";
import RoleView from "./shell/RoleView";
import { parseRoleTab } from "./shell/fileRoles";
import { ContextMenuProvider } from "./shell/ContextMenu";
import { keyOf, SavedTabs, savedTabs, Tab, TabKind, useNavigation } from "./shell/navigation";
import Pane from "./shell/Pane";
import { ALONE, makeShow, OpenOptions, ProjectContext, ProjectProvider } from "./shell/project";
import VersionView, { parseVersion } from "./components/VersionView";
import Sidebar from "./shell/Sidebar";
import StatusBar from "./shell/StatusBar";
import { tabTitle } from "./shell/TabBar";
import Welcome from "./shell/Welcome";
import { openTabSettings } from "./shell/viewTools";
import { GLYPH_ICON, Icon } from "./shell/Icon";
import ActivityBar, { Activity } from "./shell/ActivityBar";
import { zoomViewer } from "./components/zoom";
// With the window rather than the page: it has the icon a Follow tab shows before the page is loaded.
import "./components/follow.css";

// Views not needed to start are loaded when first opened, so the window starts on less code.
const LineageView = lazy(() => import("./components/LineageView"));
const QueryView = lazy(() => import("./components/QueryView"));
const ManifestView = lazy(() => import("./components/ManifestView"));
const TimelineView = lazy(() => import("./components/TimelineView"));
const ChangesView = lazy(() => import("./components/ChangesView"));
const FollowView = lazy(() => import("./components/FollowView"));
const MatchView = lazy(() => import("./components/MatchView"));
const SearchView = lazy(() => import("./shell/SearchView"));
const SettingsView = lazy(() => import("./shell/SettingsView"));
const DatasetPageView = lazy(() => import("./components/DatasetPageView"));
const FilePageView = lazy(() => import("./components/FilePageView"));
const Shortcuts = lazy(() => import("./shell/Shortcuts"));
const AboutDialog = lazy(() => import("./shell/AboutDialog"));
const CloseDialog = lazy(() => import("./shell/CloseDialog"));

interface Notice {
  id: number;
  text: string;
  action?: { label: string; run: () => void };
}

let noticeSeq = 0;

const IS_MAC = navigator.userAgent.includes("Mac");

/** Whether keys typed at `target` edit text. */
function editable(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && !!target.closest("input, textarea, [contenteditable='true']");
}

/** Pick a folder; frds only ever reads it. */
async function chooseFolder(title: string): Promise<string | null> {
  const dir = await openDialog({ directory: true, multiple: false, title });
  return typeof dir === "string" ? dir : null;
}

export default function App() {
  const [version, setVersion] = useState("");
  const [settings, setSettings] = useState<Settings | null>(null);
  // A newer frds that is out, when frds is set to look: asked of frds.io at most once a day.
  // The window was closed while frds is working in the background: asked whether to keep it running.
  const [closing, setClosing] = useState(false);
  useEffect(() => {
    const off = listen("close-asked", () => setClosing(true));
    return () => void off.then((f) => f());
  }, []);
  const [update, setUpdate] = useState<string | null>(null);
  // What is new in it, in the site's line, when it gave one.
  const [updateNote, setUpdateNote] = useState<string | null>(null);
  const checkUpdates = settings?.checkUpdates;
  useEffect(() => {
    if (!checkUpdates) return setUpdate(null);
    let live = true;
    const look = (fresh: boolean) =>
      void api
        .checkUpdate(fresh)
        .then((v) => {
          if (!live) return;
          setUpdate(v);
          if (v) void api.updateNote().then((n) => live && setUpdateNote(n)).catch(() => {});
        })
        .catch(() => {});
    // The site is asked each time frds starts.
    look(true);
    // Again every hour, for a window left open for days: frds keeps the site's answer for
    // a day, so most of these ask nothing of it.
    const every = window.setInterval(() => look(false), 3600_000);
    return () => {
      live = false;
      window.clearInterval(every);
    };
  }, [checkUpdates]);
  // The language, from the settings, set before anything below works out
  // text; changing it redraws the window.
  const lang = resolveLocale(settings?.language);
  setLocale(lang);
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  // A file opened on its own (Open with frds on a file outside every project): no project is
  // opened, made or indexed for it, and the project last open stays the one to start with.
  const [loose, setLoose] = useState<string | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [progress, setProgress] = useState<IndexProgress | null>(null);
  const [paused, setPaused] = useState(false);
  const [indexVersion, setIndexVersion] = useState(0);
  const [notesVersion, setNotesVersion] = useState(0);
  const [disk, setDisk] = useState<Record<string, number>>({});
  const [notices, setNotices] = useState<Notice[]>([]);
  const [sidebar, setSidebar] = useState(true);
  // Focus: a page alone in the window, without the toolbar, sidebar, tabs and status bar.
  const [focus, setFocus] = useState(false);
  const [starting, setStarting] = useState(true);
  const [about, setAbout] = useState(false);
  // With no project open there are no tabs: Settings and the shortcuts open over the welcome screen.
  const [home, setHome] = useState<{ kind: "settings" | "shortcuts"; query?: string } | null>(null);
  useEffect(() => {
    if (!home) return;
    const esc = (e: KeyboardEvent) => e.key === "Escape" && !e.defaultPrevented && setHome(null);
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [home]);
  useEffect(() => {
    // A page asks for the window to itself (`frds:focus`, on or off, or toggled); Escape gives it back.
    const ask = (e: Event) => setFocus((f) => (e as CustomEvent<{ on?: boolean }>).detail?.on ?? !f);
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented) setFocus(false);
    };
    window.addEventListener("frds:focus", ask);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("frds:focus", ask);
      window.removeEventListener("keydown", key);
    };
  }, []);
  useEffect(() => {
    window.dispatchEvent(new CustomEvent("frds:focused", { detail: { on: focus } }));
  }, [focus]);
  // Plugins' pages of their own get buttons once the plugins have loaded.
  const [pluginPages, setPluginPages] = useState(pageList);
  useEffect(() => onPluginsChanged(() => setPluginPages(pageList())), []);
  const [error, setError] = useState<string | null>(null);
  const nav = useNavigation(settings?.maxTabs ?? 12);
  const { state } = nav;
  // These keep their identity between renders; `nav` itself does not.
  const { open: navOpen, reset: resetNav, load: loadNav } = nav;
  const projectId = useRef<number | null>(null);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const stateRef = useRef(state);
  stateRef.current = state;
  const active = nav.active;
  // The dataset looked at last, which the Query tab suggests a query over; else one open in a tab.
  const [seenDataset, setSeenDataset] = useState<string | null>(null);
  const queryable = (t: Tab | null | undefined) => !!t && t.kind === "file" && !!t.path && api.kindOf(t.path) === "data" && api.QUERYABLE.has(api.extOf(t.path));
  useEffect(() => {
    if (queryable(active)) setSeenDataset(active!.path!);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active?.kind, active?.path]);
  const lastDataset = (seenDataset && nav.allTabs.some((t) => t.path === seenDataset) ? seenDataset : null) ?? nav.allTabs.find(queryable)?.path ?? null;
  // The latest groups, for callbacks that must not change on every render.
  const groupsRef = useRef(state.groups);
  groupsRef.current = state.groups;
  const focusRef = useRef(state.focus);
  focusRef.current = state.focus;

  const notify = useCallback((text: string, action?: Notice["action"]) => {
    const n = { id: ++noticeSeq, text, action };
    // The same message again replaces the old one rather than stacking.
    setNotices((x) => [n, ...x.filter((y) => y.text !== text)].slice(0, 4));
    setTimeout(() => setNotices((x) => x.filter((y) => y.id !== n.id)), action ? 12000 : 8000);
  }, []);

  // --- Settings and theme ---------------------------------------------------

  useEffect(() => {
    getVersion().then(setVersion).catch(() => {});
    api.getSettings().then(setSettings).catch((e) => setError(errorMessage(e)));
    // Told of its own save while a later one is on its way, the page keeps what it has: the later answer says.
    const un = api.onSettingsChanged((s) => waiting.current === 0 && setSettings(s));
    (window as unknown as { __frdsMark?: (n: string) => void }).__frdsMark?.("first render"); // i18n-ignore: a startup trace mark
    loadPlugins()
      .then(() => (window as unknown as { __frdsMark?: (n: string) => void }).__frdsMark?.("plugins loaded")) // i18n-ignore: a startup trace mark
      .catch(() => {});
    return () => {
      un.then((f) => f());
    };
  }, []);

  // Whoever saves a setting sends all of them as it last saw them drawn. Two changed in quick succession
  // (the second before the page drew the first) would have the second undo the first: only what the caller
  // changed from what was drawn is taken, and laid over the settings as they stand.
  const drawn = useRef<Settings | null>(null);
  const standing = useRef<Settings | null>(null);
  const saves = useRef(0);
  const waiting = useRef(0);
  drawn.current = settings;
  standing.current = settings;
  const saveSettings = useCallback((asked: Settings) => {
    const seen = drawn.current as Record<string, unknown> | null;
    const s = { ...(standing.current ?? asked) } as Record<string, unknown>;
    for (const [k, v] of Object.entries(asked)) {
      if (!seen || JSON.stringify(v) !== JSON.stringify(seen[k])) s[k] = v;
    }
    const next = s as unknown as Settings;
    standing.current = next;
    setSettings(next);
    // The answer to an earlier save, come after a later one was asked for, is not what stands.
    const mine = ++saves.current;
    waiting.current++;
    api
      .setSettings(next)
      .then((saved) => mine === saves.current && setSettings(saved))
      .catch((e) => notify(t("app.saveSettingsFailed", errorMessage(e))))
      .finally(() => waiting.current--);
  }, [notify]);

  useEffect(() => {
    if (!settings) return;
    const root = document.documentElement;
    if (settings.theme === "system") delete root.dataset.theme;
    else root.dataset.theme = settings.theme;
    root.style.setProperty("--font-size", `${settings.fontSize}px`);
    // Read by the app's and the plugins' styles for code and text.
    root.toggleAttribute("data-wrap", settings.wrapLines);
    // The title bar and menus follow through the backend (set_settings).
    notifyThemeChanged();
  }, [settings]);

  // The version is always in the title, with the open project, and "Pro" with a licence.
  const edition = useEdition();
  useEffect(() => checkLicenceLater(), []);
  useEffect(() => {
    const shown = edition === "pro" ? `${version} ${t("app.about.editionPro")}` : version;
    const name = project?.name ?? (loose ? baseName(loose) : null);
    const title = name ? `${name} — frds ${shown}` : `frds ${shown}`; // i18n-ignore
    document.title = title;
    getCurrentWindow().setTitle(title).catch(() => {});
  }, [project, loose, version, edition]);

  // --- Projects --------------------------------------------------------------

  const refreshProjects = useCallback(() => api.listProjects().then(setProjects).catch(() => {}), []);

  /** Keep the open project's tabs, to open them again next time. */
  const saveTabsNow = useCallback(() => {
    const id = projectId.current;
    if (id !== null) api.saveTabs(id, JSON.stringify(savedTabs(stateRef.current))).catch(() => {});
  }, []);

  const openProject = useCallback(
    async (id: number, file?: string | null) => {
      try {
        if (projectId.current !== id) saveTabsNow();
        const opened = await api.openProject(id);
        // Another project starts with the tabs it had, or none if frds is
        // set to start fresh; its history starts empty.
        if (projectId.current !== id) {
          let saved: SavedTabs | null = null;
          try {
            saved = settingsRef.current?.startup !== "fresh" && opened.tabs ? JSON.parse(opened.tabs) : null;
          } catch {
            saved = null;
          }
          if (saved) loadNav(saved);
          else resetNav();
        }
        projectId.current = id;
        setLoose(null);
        setProject(opened.project);
        setSummary(opened.summary);
        setProgress(null);
        setIndexVersion((v) => v + 1);
        refreshProjects();
        if (file) navOpen({ kind: "file", path: file });
      } catch (e) {
        notify(t("app.openProjectFailed", errorMessage(e)));
      }
    },
    [navOpen, resetNav, loadNav, saveTabsNow, notify, refreshProjects],
  );

  /** Open a file on its own, in a window of its own tabs; nothing of a project is kept. */
  const openLoose = useCallback(
    (file: string) => {
      resetNav();
      api.openAlone(file).catch(() => {});
      setLoose(file);
      navOpen({ kind: "file", path: file });
    },
    [resetNav, navOpen],
  );

  /** The file opened on its own, made part of the project of its folder (found, or made). */
  const projectOfLoose = useCallback(async () => {
    if (!loose) return;
    try {
      const p = await api.projectForFile(loose);
      await openProject(p.id, loose);
    } catch (e) {
      notify(errorMessage(e));
    }
  }, [loose, openProject, notify]);

  const closeProject = useCallback(async () => {
    // A file on its own closes to the welcome screen, and the project to start with next time is kept.
    if (loose) {
      setLoose(null);
      resetNav();
      return;
    }
    saveTabsNow();
    try {
      await api.closeProject();
    } catch (e) {
      notify(errorMessage(e));
      return;
    }
    projectId.current = null;
    setProject(null);
    setSummary(null);
    setProgress(null);
    resetNav();
    refreshProjects();
  }, [loose, saveTabsNow, resetNav, notify, refreshProjects]);

  // Tabs are kept as they change, a moment after the last change.
  useEffect(() => {
    if (projectId.current === null) return;
    const timer = setTimeout(saveTabsNow, 400);
    return () => clearTimeout(timer);
  }, [state.groups, state.focus, saveTabsNow]);

  // Opening projects at start and for files opened from the Finder (macOS)
  // runs one at a time, in order, so a later one is never overwritten.
  const launches = useRef<Promise<void>>(Promise.resolve());
  const openProjectRef = useRef(openProject);
  openProjectRef.current = openProject;
  const openLooseRef = useRef(openLoose);
  openLooseRef.current = openLoose;
  const navOpenRef = useRef(navOpen);
  navOpenRef.current = navOpen;
  useEffect(() => {
    const un = api.onLaunch(() => {
      launches.current = launches.current.then(async () => {
        const target = await api.launchTarget().catch(() => null);
        if (target?.project) await openProjectRef.current(target.project.id, target.file);
        // A file outside every project: a tab in the project open now, else on its own.
        else if (target?.file) {
          if (projectId.current !== null) navOpenRef.current({ kind: "file", path: target.file });
          else openLooseRef.current(target.file);
        }
      });
    });
    return () => {
      un.then((f) => f());
    };
  }, []);

  // On start: a folder or file passed on the command line or opened from the
  // Finder; else, unless frds is set to start fresh, the project that was
  // open when it quit.
  useEffect(() => {
    launches.current = launches.current.then(async () => {
      const mk = (window as unknown as { __frdsMark?: (n: string) => void }).__frdsMark;
      try {
        await refreshProjects();
        mk?.("projects listed"); // i18n-ignore: a startup trace mark
        const target = await api.launchTarget().catch(() => null);
        mk?.("launch target"); // i18n-ignore: a startup trace mark
        if (target?.project) await openProject(target.project.id, target.file);
        // Opened with a file outside every project: that file alone, never the last project.
        else if (target?.file) openLoose(target.file);
        else {
          const s = await api.getSettings().catch(() => null);
          const last = s?.startup === "fresh" ? null : await api.lastProject().catch(() => null);
          if (last !== null) await openProject(last);
        }
      } finally {
        setStarting(false);
        const mark = (window as unknown as { __frdsMark?: (n: string) => void }).__frdsMark;
        mark?.("project open"); // i18n-ignore: a startup trace mark
        // After the project's first paint.
        requestAnimationFrame(() => setTimeout(() => (mark?.("painted"), mark?.("done")), 0)); // i18n-ignore: a startup trace mark
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const newProject = useCallback(async () => {
    const dir = await chooseFolder(t("app.chooseNewProjectFolder"));
    if (!dir) return;
    try {
      const p = await api.createProject(baseName(dir));
      await api.addFolder(p.id, dir);
      await openProject(p.id);
    } catch (e) {
      notify(errorMessage(e));
    }
  }, [openProject, notify]);

  const addFolder = useCallback(async () => {
    if (!project) return newProject();
    const dir = await chooseFolder(t("app.addFolderTo", project.name));
    if (!dir) return;
    try {
      const p = await api.addFolder(project.id, dir);
      // Another project may have been opened since.
      if (projectId.current === p.id) setProject(p);
      refreshProjects();
      if (p.folders.length === project.folders.length) notify(t("app.folderAlreadyInProject", baseName(dir), project.name));
    } catch (e) {
      notify(errorMessage(e));
    }
  }, [project, newProject, notify, refreshProjects]);

  const removeFolder = useCallback(
    async (path: string) => {
      if (!project) return;
      try {
        const p = await api.removeFolder(project.id, path);
        if (projectId.current === p.id) setProject(p);
        refreshProjects();
        notify(t("app.folderRemoved", baseName(path), p.name), {
          label: t("app.undo"),
          run: () =>
            api
              .addFolder(p.id, path)
              .then((back) => {
                // Another project may have been opened since.
                if (projectId.current === back.id) setProject(back);
                refreshProjects();
              })
              .catch((e) => notify(errorMessage(e))),
        });
      } catch (e) {
        notify(errorMessage(e));
      }
    },
    [project, notify, refreshProjects],
  );

  // --- Index events -------------------------------------------------------------

  const folders = useMemo(() => project?.folders ?? [], [project]);
  const show = useMemo(() => makeShow(folders), [folders]);

  // A bulk folder found: said once, with the offer to read its files' contents too.
  const toldBulk = useRef(new Set<string>());
  useEffect(() => {
    for (const b of summary?.bulk ?? []) {
      if (b.indexed || toldBulk.current.has(b.path)) continue;
      toldBulk.current.add(b.path);
      notify(t("app.bulk.found", show(b.path), b.files, b.ext), {
        label: t("app.bulk.index"),
        run: () => void api.indexBulkFolder(b.path, true).then(() => notify(t("app.bulk.indexing", show(b.path)))),
      });
    }
  }, [summary, show, notify]);

  useEffect(() => {
    const a = api.onIndexProgress(setProgress);
    // Lineage and the counts are ready before the texts and papers are read.
    const linked = api.onIndexLinked((summary) => {
      setSummary(summary);
      setIndexVersion((v) => v + 1);
    });
    const b = api.onIndexDone(async ({ summary, changed }) => {
      setSummary(summary);
      setProgress(null);
      setIndexVersion((v) => v + 1);
      if (!changed.length) return;
      setDisk((d) => {
        const next = { ...d };
        for (const p of changed) next[p.toLowerCase()] = (next[p.toLowerCase()] ?? 0) + 1;
        return next;
      });
      // Warn when a dataset that other files depend on changes.
      try {
        const g = await api.projectGraph();
        const lower = new Set(changed.map((p) => p.toLowerCase()));
        const nodes = g.nodes.filter((n) => n.kind === "dataset" && lower.has(n.path.toLowerCase()));
        const counts = api.downstreamCounts(g, nodes.map((n) => n.id));
        for (const n of nodes) {
          const c = counts.get(n.id)!;
          if (c.scripts + c.outputs === 0) continue;
          notify(
            t("app.datasetChanged", baseName(n.path), c.scripts, c.outputs),
            { label: t("app.showLineage"), run: () => navOpen({ kind: "lineage", query: n.path }) },
          );
        }
      } catch {
        // The warning is a convenience; the index is already up to date.
      }
    });
    return () => {
      a.then((f) => f());
      b.then((f) => f());
      linked.then((f) => f());
    };
  }, [navOpen, notify]);

  // Free the memory of datasets whose last tab closed (a split can show one twice).
  const lastTabs = useRef<Tab[]>([]);
  const allTabs = nav.allTabs;
  useEffect(() => {
    const ids = new Set(allTabs.map((t) => t.id));
    const paths = new Set(allTabs.filter((t) => t.path).map((t) => t.path!.toLowerCase()));
    for (const t of lastTabs.current) {
      if (!ids.has(t.id) && (t.kind === "file" || t.kind === "dataset-page") && t.path && api.kindOf(t.path) === "data" && !paths.has(t.path.toLowerCase())) {
        api.closeDataset(t.path).catch(() => {});
      }
    }
    lastTabs.current = allTabs;
  }, [allTabs]);

  // --- Actions, from the menu bar and the keyboard -----------------------------

  const openFile = useCallback(
    (path: string, opts: OpenOptions = {}) => {
      const loc = { kind: "file" as const, path, line: opts.line ?? null, find: opts.find ?? null };
      const preview = !!opts.preview && !!settings?.previewTabs;
      if (!opts.side) return navOpen(loc, { preview });
      // To the side: the pane on the right, or a new one.
      const groups = groupsRef.current;
      const right = groups[groups.findIndex((g) => g.id === focusRef.current) + 1];
      if (right) navOpen(loc, { preview, group: right.id });
      else navOpen(loc, { preview, drop: { group: focusRef.current, before: null, split: true } });
    },
    [navOpen, settings?.previewTabs],
  );
  const openPage = useCallback((kind: TabKind, query?: string) => navOpen({ kind, query }), [navOpen]);

  // Plugins' dataset pages open in tabs of their own, and show cells in the
  // dataset's own tab.
  useEffect(() => {
    const page = (e: Event) => {
      const { path, query } = (e as CustomEvent<{ path: string; query: string }>).detail;
      navOpen({ kind: "dataset-page", path, query });
    };
    const filePage = (e: Event) => {
      const { path, query } = (e as CustomEvent<{ path: string; query: string }>).detail;
      navOpen({ kind: "file-page", path, query });
    };
    const pluginPage = (e: Event) => navOpen({ kind: "plugin-page", query: (e as CustomEvent<{ query: string }>).detail.query });
    const file = (e: Event) => {
      const { path, line, find } = (e as CustomEvent<{ path: string; line?: number; find?: string }>).detail;
      openFile(path, { line, find: find ? `"${find.replace(/"/g, "")}"` : undefined });
    };
    // A file as it was at a commit, from a plugin (Compare's history).
    const version = (e: Event) => {
      const { path, version: v } = (e as CustomEvent<{ path: string; version: string }>).detail;
      navOpen({ kind: "file", path, query: v });
    };
    window.addEventListener("frds:open-version", version);
    window.addEventListener("frds:open-dataset-page", page);
    window.addEventListener("frds:open-file-page", filePage);
    window.addEventListener("frds:open-plugin-page", pluginPage);
    window.addEventListener("frds:open-file", file);
    return () => {
      window.removeEventListener("frds:open-dataset-page", page);
      window.removeEventListener("frds:open-file-page", filePage);
      window.removeEventListener("frds:open-plugin-page", pluginPage);
      window.removeEventListener("frds:open-version", version);
      window.removeEventListener("frds:open-file", file);
    };
  }, [navOpen, openFile]);
  // A cell's value to follow through the project; a file open on its own has none.
  useEffect(() => {
    if (!project) return;
    const follow = (e: Event) => navOpen({ kind: "follow", query: followQuery((e as CustomEvent<Followed>).detail) });
    window.addEventListener("frds:follow", follow);
    return () => window.removeEventListener("frds:follow", follow);
  }, [navOpen, project]);
  const openFolder = useCallback((path: string) => navOpen({ kind: "folder", path }), [navOpen]);
  const openSearch = useCallback((query: string) => navOpen({ kind: "search", query }), [navOpen]);
  const openSettings = useCallback(
    (section?: string) => (!project && !loose ? setHome({ kind: "settings", query: section }) : navOpen({ kind: "settings", query: section })),
    [navOpen, project, loose],
  );
  // A page asking for a part of Settings (Changes, for what a mark keeps).
  useEffect(() => {
    const open = (e: Event) => openSettings((e as CustomEvent<{ section?: string }>).detail?.section);
    window.addEventListener("frds:open-settings", open);
    return () => window.removeEventListener("frds:open-settings", open);
  }, [openSettings]);

  // The viewer in front zooms its file; where there is none, the app's text changes size.
  const zoom = useCallback(
    (d: number) =>
      zoomViewer(d) || (settings && saveSettings({ ...settings, fontSize: d === 0 ? 13 : Math.min(20, Math.max(10, settings.fontSize + d)) })),
    [settings, saveSettings],
  );

  const actions = useMemo<Record<string, () => void>>(
    () => ({
      "new-project": newProject,
      "add-folder": addFolder,
      "close-project": closeProject,
      "close-tab": () => active && nav.close(nav.focused.id, active.id),
      "reopen-tab": nav.reopen,
      settings: () => openSettings(),
      "copy-path": () => active?.path && navigator.clipboard.writeText(active.path).then(() => notify(t("app.pathCopied"))),
      find: () => openSearch(""),
      "go-to-file": () => openSearch(""),
      "theme-system": () => settings && saveSettings({ ...settings, theme: "system" }),
      "theme-light": () => settings && saveSettings({ ...settings, theme: "light" }),
      "theme-dark": () => settings && saveSettings({ ...settings, theme: "dark" }),
      "toggle-sidebar": () => setSidebar((s) => !s),
      "focus-mode": () => setFocus((f) => !f),
      "tab-settings": () => active && openTabSettings(active.id),
      "toggle-schema": () => window.dispatchEvent(new Event("frds:toggle-schema")),
      "open-search": () => openSearch(""),
      // Around the file in the active tab, if there is one.
      "open-lineage": () => nav.open({ kind: "lineage", query: active?.kind === "file" ? active.path : undefined }),
      "open-query": () => nav.open({ kind: "query" }),
      "split-right": () => active && nav.split(nav.focused.id, active.id),
      "zoom-in": () => zoom(1),
      "zoom-out": () => zoom(-1),
      "zoom-reset": () => zoom(0),
      back: nav.back,
      forward: nav.forward,
      "next-tab": () => nav.cycle(1),
      "prev-tab": () => nav.cycle(-1),
      rescan: () => api.rescan().then(() => notify(t("app.rescanning"))),
      "pause-indexing": () => api.pauseIndexing(true).then(() => setPaused(true)),
      "resume-indexing": () => api.pauseIndexing(false).then(() => setPaused(false)),
      plugins: () => openSettings("plugins"),
      licence: () => openSettings("licence"),
      "path-variables": () => openSettings("project"),
      "open-manifest": () => nav.open({ kind: "manifest" }),
      "open-timeline": () => nav.open({ kind: "timeline" }),
      about: () => setAbout(true),
      shortcuts: () => (!project && !loose ? setHome({ kind: "shortcuts" }) : nav.open({ kind: "shortcuts" })),
    }),
    [newProject, addFolder, closeProject, nav, openSettings, active, notify, openSearch, settings, saveSettings, zoom, project, loose],
  );

  // A shortcut can arrive both from the menu bar's accelerator and from the
  // page's own key handler; run it once. Repeats from one source all run.
  const lastRun = useRef<Record<string, { at: number; from: string }>>({});
  const run = useCallback(
    (id: string, from: "menu" | "page" = "page") => {
      const now = Date.now();
      const last = lastRun.current[id];
      if (last && last.from !== from && now - last.at < 250) return;
      lastRun.current[id] = { at: now, from };
      if (id.startsWith("open-project-")) {
        openProject(Number(id.slice("open-project-".length)));
        return;
      }
      if (!project && !(loose ? LOOSE_ACTIONS : NO_PROJECT_ACTIONS).includes(id)) return;
      actions[id]?.();
    },
    [actions, openProject, project, loose],
  );

  // Listen once; the latest `run` is read through a ref.
  const runRef = useRef(run);
  runRef.current = run;

  useEffect(() => {
    const un = api.onMenu((id) => runRef.current(id, "menu"));
    return () => {
      un.then((f) => f());
    };
  }, []);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      let id: string | null = null;
      if (e.key === "F5" || (mod && k === "r")) id = "rescan"; // never reload the page
      // On macOS, Option+arrow moves by word in text fields; Cmd+[ and Cmd+] go back and forward.
      else if (e.altKey && e.key === "ArrowLeft" && !(IS_MAC && editable(e.target))) id = "back";
      else if (e.altKey && e.key === "ArrowRight" && !(IS_MAC && editable(e.target))) id = "forward";
      else if (IS_MAC && e.metaKey && e.key === "[") id = "back";
      else if (IS_MAC && e.metaKey && e.key === "]") id = "forward";
      else if (mod && e.key === "Tab") id = e.shiftKey ? "prev-tab" : "next-tab";
      else if (mod && e.shiftKey && k === "t") id = "reopen-tab";
      else if (mod && e.shiftKey && k === "f") id = "find";
      else if (mod && e.shiftKey && k === "l") id = "open-lineage";
      else if (mod && e.shiftKey && k === "q") id = "open-query";
      else if (mod && e.shiftKey && k === "n") id = "new-project";
      else if (mod && e.shiftKey && k === "c") id = "copy-path";
      else if (mod && !e.shiftKey && k === "w") id = "close-tab";
      else if (e.key === "F11") id = "focus-mode";
      else if (mod && !e.shiftKey && k === "p") id = "go-to-file";
      else if (mod && !e.shiftKey && k === "b") id = "toggle-sidebar";
      // Not with Alt: AltGr, which types the backslash on many keyboards, is Ctrl and Alt together.
      else if (mod && !e.altKey && e.key === "\\") id = "split-right";
      else if (mod && k === ",") id = "settings";
      else if (mod && (k === "=" || k === "+")) id = "zoom-in";
      else if (mod && k === "-") id = "zoom-out";
      else if (mod && k === "0") id = "zoom-reset";
      if (!id) return;
      e.preventDefault();
      runRef.current(id);
    };
    // The mouse's back and forward buttons.
    const mouse = (e: MouseEvent) => {
      if (e.button === 3 || e.button === 4) {
        e.preventDefault();
        runRef.current(e.button === 3 ? "back" : "forward");
      }
    };
    // Links in documents (Markdown, notebook output, plugins) must never
    // navigate the window away from the app. The event's path is searched so
    // that links inside a plugin's shadow root are caught too.
    const link = (e: MouseEvent) => {
      // <area> in image maps and SVG <a> are links too.
      const a = e
        .composedPath()
        .find((n): n is Element => n instanceof Element && (n.matches("a[href], area[href]") || (n instanceof SVGAElement && !!n.href.baseVal)));
      const href = a instanceof SVGAElement ? a.href.baseVal : a?.getAttribute("href");
      if (href && !href.startsWith("#")) e.preventDefault();
    };
    window.addEventListener("click", link, true);
    window.addEventListener("auxclick", link, true);
    // The browser's own menu offers Reload, which would lose every tab. Keep
    // it only where it helps: in text fields and on selected text.
    const contextMenu = (e: MouseEvent) => {
      const t = e.target as HTMLElement | null;
      const editable = !!t?.closest("input, textarea, [contenteditable='true']");
      const selected = !!window.getSelection()?.toString();
      if (!editable && !selected) e.preventDefault();
    };
    // Files dragged in from Explorer are refused: the window's own drag and
    // drop (tabs, the file tree) is for frds's own items.
    const outsideFiles = (e: DragEvent) => {
      if (!e.dataTransfer?.types.includes("Files")) return;
      e.preventDefault();
      e.dataTransfer.dropEffect = "none";
    };
    window.addEventListener("keydown", key);
    window.addEventListener("mouseup", mouse);
    window.addEventListener("contextmenu", contextMenu);
    window.addEventListener("dragover", outsideFiles);
    window.addEventListener("drop", outsideFiles);
    return () => {
      window.removeEventListener("dragover", outsideFiles);
      window.removeEventListener("drop", outsideFiles);
      window.removeEventListener("keydown", key);
      window.removeEventListener("mouseup", mouse);
      window.removeEventListener("contextmenu", contextMenu);
      window.removeEventListener("click", link, true);
      window.removeEventListener("auxclick", link, true);
    };
  }, []);

  // --- Rendering ------------------------------------------------------------------

  // A file on its own is shown in a project of no folders, so every view of a file works as in a project.
  const shown = useMemo(() => project ?? (loose ? { id: ALONE, name: baseName(loose), folders: [], opened: 0 } : null), [project, loose]);
  const ctx: ProjectContext | null = useMemo(
    () =>
      shown && settings
        ? {
            project: shown,
            folders,
            scope: folders.join("|"),
            indexVersion,
            bulk: summary?.bulk ?? [],
            notesVersion,
            bumpNotes: () => setNotesVersion((v) => v + 1),
            settings,
            show,
            openFile,
            openFolder,
            openSearch,
            openPage,
            notify,
          }
        : null,
    [shown, settings, folders, indexVersion, summary, notesVersion, show, openFile, openFolder, openSearch, openPage, notify],
  );

  if (!settings || starting) return <div className="message">{error ?? t("app.starting")}</div>;

  // Dialogs over the window, whichever of its views is shown.
  const aboutDialog = (about || closing) && (
    <Suspense fallback={null}>
      {about && <AboutDialog version={version} onClose={() => setAbout(false)} />}
      {closing && <CloseDialog onClose={() => setClosing(false)} />}
    </Suspense>
  );

  if ((!shown || !ctx) && home) {
    return (
      <div className="home-page">
        {aboutDialog}
        <div className="home-page-bar">
          <button className="icon-button" onClick={() => setHome(null)} title={t("app.backToStart")} aria-label={t("app.backToStart")}>
            ←
          </button>
          <span>{home.kind === "settings" ? t("app.settings") : t("app.shortcuts.title")}</span>
        </div>
        <div className="home-page-body">
          <Suspense fallback={null}>
            {home.kind === "settings" ? (
              <SettingsView settings={settings} onChange={saveSettings} version={version} update={update} section={home.query} onPage={(s) => setHome({ kind: "settings", query: s })} />
            ) : (
              <Shortcuts />
            )}
          </Suspense>
        </div>
      </div>
    );
  }

  if (!shown || !ctx) {
    return (
      <>
      {aboutDialog}
      <Welcome
        version={version}
        projects={projects}
        onOpen={(id) => openProject(id)}
        onNew={newProject}
        onDelete={(id) => api.deleteProject(id).then(refreshProjects)}
        onAction={run}
        notices={notices}
      />
      </>
    );
  }

  const renderTab = (t: Tab) => <Suspense fallback={null}>{renderTabNow(t)}</Suspense>;
  const renderTabNow = (t: Tab) => {
    const diskVersion = t.path ? (disk[t.path.toLowerCase()] ?? 0) : 0;
    switch (t.kind) {
      case "file": {
        const version = parseVersion(t.query);
        if (version) return <VersionView path={t.path!} version={version} />;
        return <FileTab tab={t.id} path={t.path!} line={t.line ?? null} find={t.find ?? null} nonce={t.nonce} diskVersion={diskVersion} />;
      }
      case "folder":
        return <FolderView path={t.path!} diskVersion={indexVersion} />;
      case "lineage":
        return (
          <LineageView
            focus={t.query ?? null}
            focusNonce={t.nonce}
            indexVersion={indexVersion}
            onOpen={(node, line) => (node.kind === "missing" || node.kind === "source" ? undefined : openFile(node.path, { line }))}
          />
        );
      case "query":
        return <QueryView sql={t.query ?? null} nonce={t.nonce} run={!t.restored} suggest={lastDataset} />;
      case "manifest":
        return <ManifestView indexVersion={indexVersion} />;
      case "timeline":
        return <TimelineView indexVersion={indexVersion} />;
      case "changes":
        return <ChangesView indexVersion={indexVersion} />;
      case "follow":
        return <FollowView query={t.query ?? null} run={!t.restored} shown={nav.state.groups.some((g) => g.active === t.id)} indexVersion={indexVersion} indexing={!!progress} disk={disk} />;
      case "match":
        return <MatchView key={t.id} start={t.query ?? null} />;
      case "roles": {
        const tab = parseRoleTab(t.query);
        return tab ? <RoleView role={tab.role} ext={tab.ext} /> : null;
      }
      case "search":
        return <SearchView query={t.query ?? ""} nonce={t.nonce} onQuery={(q) => nav.setQuery(keyOf(t), q)} />;
      case "settings":
        return <SettingsView settings={settings} onChange={saveSettings} version={version} update={update} section={t.query} onPage={openSettings} />;
      case "shortcuts":
        return <Shortcuts />;
      case "dataset-page":
        return <DatasetPageView path={t.path!} query={t.query ?? ""} />;
      case "file-page":
        return <FilePageView tab={t.id} path={t.path!} query={t.query ?? ""} nonce={t.nonce} onQuery={(q) => nav.setQuery(keyOf(t), q)} openFile={(p, line, find) => openFile(p, { line, find: find ? `"${find.replace(/"/g, "")}"` : undefined })} />;
      case "plugin-page":
        return <FilePageView tab={t.id} path={null} query={t.query ?? ""} nonce={t.nonce} onQuery={(q) => nav.setQuery(keyOf(t), q)} openFile={(p, line, find) => openFile(p, { line, find: find ? `"${find.replace(/"/g, "")}"` : undefined })} />;
      default:
        return null;
    }
  };

  // The views down the left edge. Search, Lineage, the Timeline and Match are about a project's
  // files: not for a file on its own.
  const pageOf = active?.kind === "plugin-page" ? (active.query ?? "").split("|")[0] : null;
  const activities: Activity[] = [
    ...(!loose
      ? [
          { id: "explorer", label: t("app.explorer"), hint: t("app.explorerHint"), icon: "explorer" as const, panel: true, group: t("app.railProject"), active: sidebar, run: () => setSidebar((s) => !s) },
          { id: "search", label: t("app.search"), hint: t("app.searchProject"), icon: "search" as const, active: active?.kind === "search", run: () => openSearch("") },
          { id: "lineage", label: t("app.lineage"), hint: t("app.lineageHint"), icon: "lineage" as const, active: active?.kind === "lineage", run: () => run("open-lineage") },
        ]
      : []),
    { id: "query", label: t("app.query"), hint: t("app.queryHint"), icon: "query" as const, group: loose ? t("app.railProject") : undefined, active: active?.kind === "query", run: () => openPage("query") },
    ...(!loose ? [{ id: "timeline", label: t("timeline.title"), hint: t("app.timelineHint"), icon: "timeline" as const, active: active?.kind === "timeline", run: () => openPage("timeline") }] : []),
    ...(!loose ? [{ id: "changes", label: t("changes.title"), hint: t("app.changesHint"), icon: "changes" as const, active: active?.kind === "changes", run: () => openPage("changes") }] : []),
    // The tools that work on their own rather than on the project's files: Match, and plugins' pages
    // such as Compare and Literature.
    ...(!loose ? [{ id: "match", label: t("match.title"), hint: t("match.hint"), icon: "match" as const, active: active?.kind === "match", run: () => openPage("match") }] : []),
    ...pluginPages.map(({ plugin, page }) => ({
      id: `${plugin}/${page.id}`,
      label: localTitle(page),
      hint: page.hints?.[lang] ?? page.hints?.[lang.split("-")[0]] ?? page.hint,
      icon: page.glyph ? GLYPH_ICON[page.glyph] : undefined,
      glyph: page.glyph,
      active: pageOf === `${plugin}/${page.id}`,
      run: () => openPluginPage(plugin, page.id),
    })),
  ];
  {
    const tools = activities.findIndex((a) => a.id === "match" || a.id.includes("/"));
    if (tools >= 0) activities[tools] = { ...activities[tools], group: t("app.railTools") };
  }

  return (
    <ProjectProvider value={ctx}>
      <ContextMenuProvider>
      {aboutDialog}
      <div className={`app${focus ? " focus" : ""}`} key={lang}>
        <header className="toolbar">
          <button className="icon-button" onClick={nav.back} disabled={!nav.canBack} title={t("app.back")}>
            ←
          </button>
          <button className="icon-button" onClick={nav.forward} disabled={!nav.canForward} title={t("app.forward")}>
            →
          </button>
          <Breadcrumbs tab={active} folders={folders} onFolder={openFolder} />
          {!loose && <input
            className="search toolbar-search"
            placeholder={t("app.searchProject")}
            onKeyDown={(e) => {
              if (e.key === "Enter" && e.currentTarget.value.trim()) {
                openSearch(e.currentTarget.value.trim());
                e.currentTarget.value = "";
              }
            }}
            spellCheck={false}
          />}
        </header>
        {loose && (
          <div className="loose-bar">
            <span title={loose}>{t("app.loose.note", baseName(loose))}</span>
            <button className="link" onClick={() => void projectOfLoose()}>
              {t("app.loose.makeProject")}
            </button>
            <button className="link" onClick={() => void closeProject()}>
              {t("app.loose.projects")}
            </button>
          </div>
        )}
        <main className="main">
          <ActivityBar items={activities} names={settings.railLabels !== "icons"} size={settings.railSize ?? "normal"} />
          <Sidebar
            hidden={!sidebar || !!loose}
            projects={projects}
            selected={active?.kind === "file" ? (active.path ?? null) : null}
            searchQuery={active?.kind === "search" ? (active.query ?? "") : ""}
            unavailable={summary?.unavailable ?? []}
            onSwitchProject={(id) => openProject(id)}
            onCloseProject={closeProject}
            onNewProject={newProject}
            onAddFolder={addFolder}
            onRescan={() => run("rescan")}
            onRemoveFolder={removeFolder}
            onOpen={(e: Entry, o) => openFile(e.path, o)}
          />
          <section className="content">
            {state.groups.map((g, i) => (
              <Pane
                key={g.id}
                group={g}
                groups={state.groups.length}
                isLast={i === state.groups.length - 1}
                focused={g.id === state.focus && state.groups.length > 1}
                current={g.id === state.focus}
                inFocus={focus}
                onFocusMode={() => setFocus((f) => !f)}
                settingsPage={(section) => <SettingsView settings={settings} onChange={saveSettings} version={version} update={update} section={section} onPage={openSettings} embedded />}
                onSettingsPage={openSettings}
                render={renderTab}
                empty={i === 0 ? (loose ? <p className="message">{t("app.loose.empty")}</p> : <EmptyProject summary={summary} onOpen={openPage} />) : null}
                onFocus={() => g.id !== state.focus && nav.focus(g.id)}
                onActivate={(id) => nav.activate(g.id, id)}
                onClose={(id) => nav.close(g.id, id)}
                onCloseOthers={(id, right) => nav.closeOthers(g.id, id, right)}
                onPin={nav.pin}
                onSplit={(id) => nav.split(g.id, id)}
                onMove={nav.move}
                onDropPath={(path, drop) => navOpen({ kind: kindOfPath(path), path }, { drop })}
              />
            ))}
          </section>
        </main>
        <StatusBar
          summary={summary}
          progress={progress}
          paused={paused}
          onPause={(p) => run(p ? "pause-indexing" : "resume-indexing")}
          onJobFinished={(m) => notify(m)}
          show={show}
          update={update && settings?.updateSkipped !== update ? update : null}
          alone={!!loose}
        />
        {/* A newer release, announced once: afterwards the status bar goes on naming it, unless it was skipped. */}
        {update && settings && settings.updateSkipped !== update && settings.updateTold !== update && (
          <div className="alerts update-alert">
            <div className="alert">
              <div>
                <strong>{t("app.status.update", update)}</strong>
                {updateNote && <span className="update-note"> {updateNote}</span>}
              </div>
              <div className="alert-actions">
                <button
                  className="link"
                  onClick={() => {
                    saveSettings({ ...settings, updateTold: update });
                    void api.openDownloadPage().catch(() => {});
                  }}
                >
                  {t("app.update.see")}
                </button>
                <button className="link" onClick={() => saveSettings({ ...settings, updateTold: update })}>
                  {t("app.update.later")}
                </button>
                <button className="link" onClick={() => saveSettings({ ...settings, updateTold: update, updateSkipped: update })}>
                  {t("app.update.skip")}
                </button>
              </div>
            </div>
          </div>
        )}
        <Notices notices={notices} onDismiss={(id) => setNotices((x) => x.filter((n) => n.id !== id))} />
      </div>
      </ContextMenuProvider>
    </ProjectProvider>
  );
}

function Breadcrumbs({ tab, folders, onFolder }: { tab: Tab | null; folders: string[]; onFolder: (p: string) => void }) {
  if (!tab?.path) return <div className="breadcrumbs muted">{tab ? tabTitle(tab) : ""}</div>;
  const path = tab.path;
  const root = rootOf(folders, path);
  if (!root) return <div className="breadcrumbs muted">{path}</div>;
  const sep = path.includes("\\") ? "\\" : "/";
  const parts = path.slice(root.length).split(/[\\/]/).filter(Boolean);
  const crumbs: { name: string; path: string }[] = [{ name: baseName(root), path: root }];
  let cur = root;
  for (const p of parts) {
    cur = `${cur.replace(/[\\/]$/, "")}${sep}${p}`;
    crumbs.push({ name: p, path: cur });
  }
  return (
    <div className="breadcrumbs" title={path}>
      <FileIcon name={crumbs[0].name} dir />
      {crumbs.map((c, i) => (
        <span key={c.path}>
          {i > 0 && <span className="crumb-sep">›</span>}
          {i < crumbs.length - 1 || tab.kind === "folder" ? (
            <button className="crumb" onClick={() => onFolder(c.path)}>
              {c.name}
            </button>
          ) : (
            <span className="crumb current">{c.name}</span>
          )}
        </span>
      ))}
    </div>
  );
}

/** What the menu and shortcuts may do with no project open, and with a file open on its own. */
const NO_PROJECT_ACTIONS = ["new-project", "add-folder", "settings", "about", "plugins", "licence", "shortcuts", "theme-system", "theme-light", "theme-dark", "zoom-in", "zoom-out", "zoom-reset"];
const LOOSE_ACTIONS = [...NO_PROJECT_ACTIONS, "close-project", "close-tab", "reopen-tab", "copy-path", "toggle-schema", "open-query", "split-right", "next-tab", "prev-tab", "back", "forward"];

/** A path dragged in from the side bar: a folder when it has no extension. */
const kindOfPath = (path: string): "file" | "folder" => (api.kindOf(path) === "other" && !api.extOf(path) ? "folder" : "file");

// The pages a project starts from, with the icons their tabs and the menus use.
const STARTS = [
  { kind: "search", icon: "search", titleKey: "app.search", textKey: "app.start.search" },
  { kind: "lineage", icon: "lineage", titleKey: "app.lineage", textKey: "app.start.lineage" },
  { kind: "query", icon: "query", titleKey: "app.query", textKey: "app.start.query" },
  { kind: "timeline", icon: "timeline", titleKey: "timeline.title", textKey: "app.start.timeline" },
  { kind: "changes", icon: "changes", titleKey: "changes.title", textKey: "app.start.changes" },
  { kind: "match", icon: "match", titleKey: "match.title", textKey: "match.startText" },
] as const;

function EmptyProject({ summary, onOpen }: { summary: Summary | null; onOpen: (kind: TabKind) => void }) {
  return (
    <div className="empty-project">
      <p>{t("app.empty.intro")}</p>
      <div className="start-cards">
        {STARTS.map((s) => (
          <button key={s.kind} className="start-card" onClick={() => onOpen(s.kind)}>
            <span className="start-glyph">
              <Icon name={s.icon} />
            </span>
            <span className="start-words">
              <strong>{t(s.titleKey)}</strong>
              <span className="muted">{t(s.textKey)}</span>
            </span>
          </button>
        ))}
      </div>
      {summary && (
        <p className="muted">{t("app.empty.hint", summary.files)}</p>
      )}
    </div>
  );
}

function Notices({ notices, onDismiss }: { notices: Notice[]; onDismiss: (id: number) => void }) {
  if (!notices.length) return null;
  return (
    <div className="alerts">
      {notices.map((n) => (
        <div key={n.id} className="alert">
          <div>{n.text}</div>
          <div className="alert-actions">
            {n.action && (
              <button
                className="link"
                onClick={() => {
                  n.action!.run();
                  onDismiss(n.id);
                }}
              >
                {n.action.label}
              </button>
            )}
            <button className="link" onClick={() => onDismiss(n.id)}>
              {t("app.dismiss")}
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}
