import { useEffect, useState } from "react";
import RoleGroups from "../components/RoleGroups";
import { baseName, Entry, kindOf, Project } from "../api";
import FileTree from "../components/FileTree";
import SmartFolders from "../components/SmartFolders";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { useContextMenu } from "./ContextMenu";
import { fileMenu } from "./menus";
import { useProject } from "./project";

interface Props {
  /** Hidden rather than removed, so open folders stay open. */
  hidden: boolean;
  projects: Project[];
  selected: string | null;
  searchQuery: string;
  unavailable: string[];
  onSwitchProject: (id: number) => void;
  onNewProject: () => void;
  onCloseProject: () => void;
  onAddFolder: () => void;
  onRescan: () => void;
  onRemoveFolder: (path: string) => void;
  onOpen: (entry: Entry, opts: { preview: boolean }) => void;
}

export default function Sidebar(p: Props) {
  const ctx = useProject();
  const { project, folders, indexVersion, notesVersion, openFolder, openSearch, settings } = ctx;
  const contextMenu = useContextMenu();
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [menu, setMenu] = useState(false);
  const [view, setViewState] = useState<View>(() => savedView(project.id));
  const setView = (v: View) => {
    setViewState(v);
    try {
      localStorage.setItem(viewKey(project.id), v);
    } catch {
      // Remembered only where storage works.
    }
  };
  useEffect(() => setViewState(savedView(project.id)), [project.id]);
  const grouped = folders.length > 0 && view !== "folders";
  const tabs: [View, string, JSX.Element][] = [
    ["folders", t("files.roles.folders"), FOLDER_ICON],
    ["roles", t("files.roles.roles"), LAYERS_ICON],
  ];

  return (
    <nav className="sidebar" hidden={p.hidden}>
      <div className="project-header">
        <button className="project-name" onClick={() => setMenu((m) => !m)} title={t("files.sidebar.switchProject")}>
          {project.name} <span className="muted">▾</span>
        </button>
        <button className="icon-button" onClick={p.onRescan} title={t("files.sidebar.rescan")}>
          ↻
        </button>
        <button className="icon-button" onClick={p.onAddFolder} title={t("files.sidebar.addFolder")}>
          +
        </button>
        {menu && (
          <div className="popover project-menu" onMouseLeave={() => setMenu(false)}>
            {p.projects.map((x) => (
              <div
                key={x.id}
                className={`menu-row${x.id === project.id ? " selected" : ""}`}
                onClick={() => {
                  setMenu(false);
                  p.onSwitchProject(x.id);
                }}
              >
                {x.name}
                <span className="muted"> · {t("files.sidebar.folderCount", x.folders.length, formatNumber(x.folders.length))}</span>
              </div>
            ))}
            <div className="menu-sep" />
            <div
              className="menu-row"
              onClick={() => {
                setMenu(false);
                p.onNewProject();
              }}
            >
              {t("files.sidebar.newProject")}
            </div>
            <div
              className="menu-row"
              onClick={() => {
                setMenu(false);
                p.onCloseProject();
              }}
            >
              {t("files.sidebar.closeProject")}
            </div>
          </div>
        )}
      </div>
      {folders.length > 0 && (
        <div className="sidebar-switch" role="tablist">
          {tabs.map(([v, label, icon]) => (
            <button key={v} role="tab" aria-label={label} title={label} aria-selected={view === v} className={view === v ? "on" : ""} onClick={() => setView(v)}>
              {icon}
            </button>
          ))}
        </div>
      )}
      <div className="sidebar-scroll">
        {grouped && <RoleGroups selected={p.selected} onOpen={(path, o) => p.onOpen(entryOf(path), o)} />}
        {folders.length === 0 && (
          <div className="tree-note">
            {t("files.sidebar.noFolders")}
            <br />
            <button className="link" onClick={p.onAddFolder}>
              {t("files.sidebar.addFolderLink")}
            </button>
          </div>
        )}
        {/* Hidden rather than removed while by role, so open folders stay open. */}
        <div hidden={grouped}>
        {folders.map((f) => {
          const closed = collapsed.has(f);
          const missing = p.unavailable.includes(f);
          return (
            <div key={f} className="root-folder">
              <div
                className="sidebar-title root-title"
                title={missing ? t("files.sidebar.unavailableTitle", f) : f}
                onClick={() =>
                  setCollapsed((c) => {
                    const n = new Set(c);
                    if (n.has(f)) n.delete(f);
                    else n.add(f);
                    return n;
                  })
                }
                onDoubleClick={() => openFolder(f)}
                onContextMenu={(e) =>
                  contextMenu.show(e, [
                    ...fileMenu(ctx, f, "dir"),
                    "separator",
                    // The project's folders: another added, this one taken out (the folder itself stays on disk).
                    { label: t("files.sidebar.addAnother"), icon: "folder-plus", onClick: p.onAddFolder },
                    { label: t("files.sidebar.remove"), icon: "remove", hint: t("files.sidebar.removeHint"), onClick: () => p.onRemoveFolder(f) },
                  ])
                }
              >
                <span className="tree-caret">{closed ? "▸" : "▾"}</span>
                {settings.fileIcons && <FileIcon name={baseName(f)} dir open={!closed} />}
                <span className="tree-name">{baseName(f)}</span>
                {missing && <span className="badge error">{t("files.sidebar.unavailable")}</span>}
                <span className="root-actions">
                  <button
                    className="icon-button"
                    title={t("files.sidebar.searchFolder")}
                    onClick={(e) => {
                      e.stopPropagation();
                      openSearch(`in:"${f.replace(/\\/g, "/")}/" `);
                    }}
                  >
                    ⌕
                  </button>
                  <button
                    className="icon-button"
                    title={t("files.sidebar.removeTitle")}
                    onClick={(e) => {
                      e.stopPropagation();
                      p.onRemoveFolder(f);
                    }}
                  >
                    ×
                  </button>
                </span>
              </div>
              {!closed && !missing && (
                <FileTree
                  root={f}
                  selected={p.selected}
                  onOpen={p.onOpen}
                  onOpenFolder={openFolder}
                  version={indexVersion}
                  icons={settings.fileIcons}
                  showHidden={settings.showHiddenFiles}
                />
              )}
            </div>
          );
        })}
        </div>
        <SmartFolders query={p.searchQuery} onQuery={openSearch} version={notesVersion} />
      </div>
    </nav>
  );
}

type View = "folders" | "roles";

// The switch's two views, drawn rather than named.
const FOLDER_ICON = (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" aria-hidden="true">
    <path d="M1.5 4.5v8h13v-6.5h-6.5l-1.5-1.5h-5z" />
  </svg>
);
const LAYERS_ICON = (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" aria-hidden="true">
    <path d="M8 2l6 3-6 3-6-3z" />
    <path d="M2 8l6 3 6-3" />
    <path d="M2 11l6 3 6-3" />
  </svg>
);

const viewKey = (project: number) => `frds.sidebar.view.${project}`; // i18n-ignore: a storage key

/** The view last chosen for a project: by folder unless Roles was. */
function savedView(project: number): View {
  try {
    return localStorage.getItem(viewKey(project)) === "roles" ? "roles" : "folders";
  } catch {
    return "folders";
  }
}

/** A file as the tree would hand it to be opened. */
function entryOf(path: string): Entry {
  const name = baseName(path);
  const dot = name.lastIndexOf(".");
  return { name, path, kind: kindOf(path), previewable: false, size: 0, modified: null, ext: dot > 0 ? name.slice(dot + 1).toLowerCase() : "", cloud: false };
}
