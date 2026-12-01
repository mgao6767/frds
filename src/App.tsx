import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getVersion } from "@tauri-apps/api/app";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import * as api from "./api";
import { baseName, Entry, errorMessage, IndexProgress, Project, Settings, Summary } from "./api";
import LineageView from "./components/LineageView";
import QueryView from "./components/QueryView";
import { loadPlugins, notifyThemeChanged } from "./plugins/host";
import FileTab from "./shell/FileTab";
import FolderView from "./shell/FolderView";
import { keyOf, Tab, useNavigation } from "./shell/navigation";
import { makeShow, ProjectContext, ProjectProvider } from "./shell/project";
import SearchView from "./shell/SearchView";
import SettingsView from "./shell/SettingsView";
import Shortcuts from "./shell/Shortcuts";
import Sidebar from "./shell/Sidebar";
import StatusBar from "./shell/StatusBar";
import TabBar, { tabTitle } from "./shell/TabBar";
import Welcome from "./shell/Welcome";

interface Notice {
  id: number;
  text: string;
  action?: { label: string; run: () => void };
}

let noticeSeq = 0;

/** Pick a folder; frds only ever reads it. */
async function chooseFolder(title: string): Promise<string | null> {
  const dir = await openDialog({ directory: true, multiple: false, title });
  return typeof dir === "string" ? dir : null;
}

export default function App() {
  const [version, setVersion] = useState("");
  const [settings, setSettings] = useState<Settings | null>(null);
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [progress, setProgress] = useState<IndexProgress | null>(null);
  const [paused, setPaused] = useState(false);
  const [indexVersion, setIndexVersion] = useState(0);
  const [notesVersion, setNotesVersion] = useState(0);
  const [disk, setDisk] = useState<Record<string, number>>({});
  const [notices, setNotices] = useState<Notice[]>([]);
  const [sidebar, setSidebar] = useState(true);
  const [starting, setStarting] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const nav = useNavigation(settings?.maxTabs ?? 12);
  const { state } = nav;
  // These keep their identity between renders; `nav` itself does not.
  const { open: navOpen, reset: resetNav } = nav;
  const projectId = useRef<number | null>(null);
  const active = state.tabs.find((t) => t.id === state.active) ?? null;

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
    const un = api.onSettingsChanged(setSettings);
    loadPlugins().catch(() => {});
    return () => {
      un.then((f) => f());
    };
  }, []);

  const saveSettings = useCallback((s: Settings) => {
    setSettings(s);
    api.setSettings(s).then(setSettings).catch((e) => notify(`Could not save settings: ${errorMessage(e)}`));
  }, [notify]);

  useEffect(() => {
    if (!settings) return;
    const root = document.documentElement;
    if (settings.theme === "system") delete root.dataset.theme;
    else root.dataset.theme = settings.theme;
    root.style.setProperty("--font-size", `${settings.fontSize}px`);
    getCurrentWindow()
      .setTheme(settings.theme === "system" ? null : settings.theme)
      .catch(() => {});
    notifyThemeChanged();
  }, [settings]);

  // The version is always in the title, with the open project.
  useEffect(() => {
    const title = project ? `${project.name} — frds ${version}` : `frds ${version}`;
    document.title = title;
    getCurrentWindow().setTitle(title).catch(() => {});
  }, [project, version]);

  // --- Projects --------------------------------------------------------------

  const refreshProjects = useCallback(() => api.listProjects().then(setProjects).catch(() => {}), []);

  const openProject = useCallback(
    async (id: number, file?: string | null) => {
      try {
        const opened = await api.openProject(id);
        // Another project starts with no tabs and no history.
        if (projectId.current !== id) resetNav();
        projectId.current = id;
        setProject(opened.project);
        setSummary(opened.summary);
        setProgress(null);
        setIndexVersion((v) => v + 1);
        refreshProjects();
        if (file) navOpen({ kind: "file", path: file });
      } catch (e) {
        notify(`Could not open the project: ${errorMessage(e)}`);
      }
    },
    [navOpen, resetNav, notify, refreshProjects],
  );

  // On start: a folder or file passed on the command line, else the project
  // opened last (the library lists the most recently opened first).
  useEffect(() => {
    (async () => {
      try {
        await refreshProjects();
        const target = await api.launchTarget().catch(() => null);
        if (target) await openProject(target.project.id, target.file);
        else {
          const [last] = await api.listProjects();
          if (last) await openProject(last.id);
        }
      } finally {
        setStarting(false);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const newProject = useCallback(async () => {
    const dir = await chooseFolder("Choose a folder for the new project");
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
    const dir = await chooseFolder(`Add a folder to ${project.name}`);
    if (!dir) return;
    try {
      const p = await api.addFolder(project.id, dir);
      setProject(p);
      refreshProjects();
      if (p.folders.length === project.folders.length) notify(`${baseName(dir)} is already part of ${project.name}.`);
    } catch (e) {
      notify(errorMessage(e));
    }
  }, [project, newProject, notify, refreshProjects]);

  const removeFolder = useCallback(
    async (path: string) => {
      if (!project) return;
      try {
        const p = await api.removeFolder(project.id, path);
        setProject(p);
        refreshProjects();
        notify(`Removed ${baseName(path)} from ${p.name}. Nothing on disk was changed.`, {
          label: "Undo",
          run: () => api.addFolder(p.id, path).then(setProject).then(refreshProjects),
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

  useEffect(() => {
    const a = api.onIndexProgress(setProgress);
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
            `${baseName(n.path)} changed. ${c.scripts} script${c.scripts === 1 ? "" : "s"} and ${c.outputs} other file${c.outputs === 1 ? "" : "s"} depend on it.`,
            { label: "Show lineage", run: () => navOpen({ kind: "lineage" }) },
          );
        }
      } catch {
        // The warning is a convenience; the index is already up to date.
      }
    });
    return () => {
      a.then((f) => f());
      b.then((f) => f());
    };
  }, [navOpen, notify]);

  // Free the memory of datasets whose tabs closed.
  const lastTabs = useRef<Tab[]>([]);
  useEffect(() => {
    const now = new Set(state.tabs.map((t) => t.id));
    for (const t of lastTabs.current) {
      if (!now.has(t.id) && t.kind === "file" && t.path && api.kindOf(t.path) === "data") {
        api.closeDataset(t.path).catch(() => {});
      }
    }
    lastTabs.current = state.tabs;
  }, [state.tabs]);

  // --- Actions, from the menu bar and the keyboard -----------------------------

  const openFile = useCallback(
    (path: string, opts: { line?: number | null; preview?: boolean } = {}) =>
      navOpen({ kind: "file", path, line: opts.line ?? null }, { preview: !!opts.preview && !!settings?.previewTabs }),
    [navOpen, settings?.previewTabs],
  );
  const openFolder = useCallback((path: string) => navOpen({ kind: "folder", path }), [navOpen]);
  const openSearch = useCallback((query: string) => navOpen({ kind: "search", query }), [navOpen]);
  const openSettings = useCallback((section?: string) => navOpen({ kind: "settings", query: section }), [navOpen]);

  const zoom = useCallback(
    (d: number) => settings && saveSettings({ ...settings, fontSize: d === 0 ? 13 : Math.min(20, Math.max(10, settings.fontSize + d)) }),
    [settings, saveSettings],
  );

  const actions = useMemo<Record<string, () => void>>(
    () => ({
      "new-project": newProject,
      "add-folder": addFolder,
      "close-tab": () => state.active && nav.close(state.active),
      "reopen-tab": nav.reopen,
      settings: () => openSettings(),
      "copy-path": () => active?.path && navigator.clipboard.writeText(active.path).then(() => notify("Path copied.")),
      find: () => openSearch(""),
      "go-to-file": () => openSearch(""),
      "theme-system": () => settings && saveSettings({ ...settings, theme: "system" }),
      "theme-light": () => settings && saveSettings({ ...settings, theme: "light" }),
      "theme-dark": () => settings && saveSettings({ ...settings, theme: "dark" }),
      "toggle-sidebar": () => setSidebar((s) => !s),
      "toggle-schema": () => window.dispatchEvent(new Event("frds:toggle-schema")),
      "open-search": () => openSearch(""),
      "open-lineage": () => nav.open({ kind: "lineage" }),
      "open-query": () => nav.open({ kind: "query" }),
      "zoom-in": () => zoom(1),
      "zoom-out": () => zoom(-1),
      "zoom-reset": () => zoom(0),
      back: nav.back,
      forward: nav.forward,
      "next-tab": () => nav.cycle(1),
      "prev-tab": () => nav.cycle(-1),
      rescan: () => api.rescan().then(() => notify("Looking for changes in every folder…")),
      "pause-indexing": () => api.pauseIndexing(true).then(() => setPaused(true)),
      "resume-indexing": () => api.pauseIndexing(false).then(() => setPaused(false)),
      plugins: () => openSettings("plugins"),
      about: () => openSettings("about"),
      shortcuts: () => nav.open({ kind: "shortcuts" }),
    }),
    [newProject, addFolder, state.active, nav, openSettings, active, notify, openSearch, settings, saveSettings, zoom],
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
      if (!project && !["new-project", "add-folder", "settings", "about", "plugins", "shortcuts", "theme-system", "theme-light", "theme-dark", "zoom-in", "zoom-out", "zoom-reset"].includes(id)) return;
      actions[id]?.();
    },
    [actions, openProject, project],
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
      else if (e.altKey && e.key === "ArrowLeft") id = "back";
      else if (e.altKey && e.key === "ArrowRight") id = "forward";
      else if (mod && e.key === "Tab") id = e.shiftKey ? "prev-tab" : "next-tab";
      else if (mod && e.shiftKey && k === "t") id = "reopen-tab";
      else if (mod && e.shiftKey && k === "f") id = "find";
      else if (mod && e.shiftKey && k === "l") id = "open-lineage";
      else if (mod && e.shiftKey && k === "q") id = "open-query";
      else if (mod && e.shiftKey && k === "n") id = "new-project";
      else if (mod && e.shiftKey && k === "c") id = "copy-path";
      else if (mod && !e.shiftKey && k === "w") id = "close-tab";
      else if (mod && !e.shiftKey && k === "p") id = "go-to-file";
      else if (mod && !e.shiftKey && k === "b") id = "toggle-sidebar";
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
    // navigate the window away from the app.
    const link = (e: MouseEvent) => {
      const a = (e.target as HTMLElement | null)?.closest?.("a[href]");
      if (a && !a.getAttribute("href")!.startsWith("#")) e.preventDefault();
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
    window.addEventListener("keydown", key);
    window.addEventListener("mouseup", mouse);
    window.addEventListener("contextmenu", contextMenu);
    return () => {
      window.removeEventListener("keydown", key);
      window.removeEventListener("mouseup", mouse);
      window.removeEventListener("contextmenu", contextMenu);
      window.removeEventListener("click", link, true);
      window.removeEventListener("auxclick", link, true);
    };
  }, []);

  // --- Rendering ------------------------------------------------------------------

  const ctx: ProjectContext | null = useMemo(
    () =>
      project && settings
        ? {
            project,
            folders,
            scope: folders.join("|"),
            indexVersion,
            notesVersion,
            bumpNotes: () => setNotesVersion((v) => v + 1),
            settings,
            show,
            openFile,
            openFolder,
            openSearch,
          }
        : null,
    [project, settings, folders, indexVersion, notesVersion, show, openFile, openFolder, openSearch],
  );

  if (!settings || starting) return <div className="message">{error ?? "Starting…"}</div>;

  if (!project || !ctx) {
    return (
      <Welcome
        version={version}
        projects={projects}
        onOpen={(id) => openProject(id)}
        onNew={newProject}
        onDelete={(id) => api.deleteProject(id).then(refreshProjects)}
        notices={notices}
      />
    );
  }

  const renderTab = (t: Tab) => {
    const diskVersion = t.path ? (disk[t.path.toLowerCase()] ?? 0) : 0;
    switch (t.kind) {
      case "file":
        return <FileTab path={t.path!} line={t.line ?? null} nonce={t.nonce} diskVersion={diskVersion} />;
      case "folder":
        return <FolderView path={t.path!} diskVersion={indexVersion} />;
      case "lineage":
        return (
          <LineageView
            indexVersion={indexVersion}
            onOpen={(node, line) => (node.kind === "missing" ? undefined : openFile(node.path, { line }))}
          />
        );
      case "query":
        return <QueryView />;
      case "search":
        return <SearchView query={t.query ?? ""} onQuery={(q) => nav.setQuery(keyOf(t), q)} />;
      case "settings":
        return <SettingsView settings={settings} onChange={saveSettings} version={version} section={t.query} />;
      case "shortcuts":
        return <Shortcuts />;
      default:
        return null;
    }
  };

  return (
    <ProjectProvider value={ctx}>
      <div className="app">
        <header className="toolbar">
          <button className="icon-button" onClick={nav.back} disabled={!nav.canBack} title="Back (Alt+Left)">
            ←
          </button>
          <button className="icon-button" onClick={nav.forward} disabled={!nav.canForward} title="Forward (Alt+Right)">
            →
          </button>
          <Breadcrumbs tab={active} folders={folders} onFolder={openFolder} />
          <input
            className="search toolbar-search"
            placeholder="Search the project (Ctrl+Shift+F)"
            onKeyDown={(e) => {
              if (e.key === "Enter" && e.currentTarget.value.trim()) {
                openSearch(e.currentTarget.value.trim());
                e.currentTarget.value = "";
              }
            }}
            spellCheck={false}
          />
        </header>
        <main className="main">
          <Sidebar
            hidden={!sidebar}
            projects={projects}
            selected={active?.kind === "file" ? (active.path ?? null) : null}
            searchQuery={active?.kind === "search" ? (active.query ?? "") : ""}
            unavailable={summary?.unavailable ?? []}
            onSwitchProject={(id) => openProject(id)}
            onNewProject={newProject}
            onAddFolder={addFolder}
            onRemoveFolder={removeFolder}
            onOpen={(e: Entry, o) => openFile(e.path, o)}
          />
          <section className="content">
            <TabBar
              tabs={state.tabs}
              active={state.active}
              icons={settings.fileIcons}
              onActivate={nav.activate}
              onClose={nav.close}
              onPin={nav.pin}
            />
            <div className="tab-bodies">
              {state.tabs.length === 0 && <EmptyProject summary={summary} onSearch={() => openSearch("")} />}
              {state.tabs.map((t) => (
                <div key={t.id} className="tab-body" hidden={t.id !== state.active} aria-label={tabTitle(t)}>
                  {renderTab(t)}
                </div>
              ))}
            </div>
          </section>
        </main>
        <StatusBar
          summary={summary}
          progress={progress}
          paused={paused}
          onRescan={() => run("rescan")}
          onPause={(p) => run(p ? "pause-indexing" : "resume-indexing")}
          onJobFinished={(m) => notify(m)}
          version={version}
          show={show}
        />
        <Notices notices={notices} onDismiss={(id) => setNotices((x) => x.filter((n) => n.id !== id))} />
      </div>
    </ProjectProvider>
  );
}

function Breadcrumbs({ tab, folders, onFolder }: { tab: Tab | null; folders: string[]; onFolder: (p: string) => void }) {
  if (!tab?.path) return <div className="breadcrumbs muted">{tab ? tabTitle(tab) : ""}</div>;
  const path = tab.path;
  const root = folders
    .filter((f) => path.toLowerCase().startsWith(f.toLowerCase()))
    .sort((a, b) => b.length - a.length)[0];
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

function EmptyProject({ summary, onSearch }: { summary: Summary | null; onSearch: () => void }) {
  return (
    <div className="message empty-project">
      <p>Open a file from the side bar, or search the whole project.</p>
      <button className="primary" onClick={onSearch}>
        Search
      </button>
      {summary && (
        <p className="muted">
          {summary.files.toLocaleString()} files indexed. Single-click previews a file; double-click keeps it open.
        </p>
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
              Dismiss
            </button>
          </div>
        </div>
      ))}
    </div>
  );
}
