import { useState } from "react";
import { baseName, Entry, Project } from "../api";
import FileTree from "../components/FileTree";
import SmartFolders from "../components/SmartFolders";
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
  onAddFolder: () => void;
  onRemoveFolder: (path: string) => void;
  onOpen: (entry: Entry, opts: { preview: boolean }) => void;
}

export default function Sidebar(p: Props) {
  const ctx = useProject();
  const { project, folders, indexVersion, notesVersion, openFolder, openSearch, settings } = ctx;
  const contextMenu = useContextMenu();
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [menu, setMenu] = useState(false);

  return (
    <nav className="sidebar" hidden={p.hidden}>
      <div className="project-header">
        <button className="project-name" onClick={() => setMenu((m) => !m)} title="Switch project">
          {project.name} <span className="muted">▾</span>
        </button>
        <button className="icon-button" onClick={p.onAddFolder} title="Add a folder to this project">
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
                <span className="muted"> · {x.folders.length} folder{x.folders.length === 1 ? "" : "s"}</span>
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
              New project…
            </div>
          </div>
        )}
      </div>
      <div className="sidebar-scroll">
        {folders.length === 0 && (
          <div className="tree-note">
            This project has no folders yet.
            <br />
            <button className="link" onClick={p.onAddFolder}>
              Add a folder…
            </button>
          </div>
        )}
        {folders.map((f) => {
          const closed = collapsed.has(f);
          const missing = p.unavailable.includes(f);
          return (
            <div key={f} className="root-folder">
              <div
                className="sidebar-title root-title"
                title={missing ? `${f}\nNot available right now (unplugged or offline?)` : f}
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
                    { label: "Add another folder…", onClick: p.onAddFolder },
                    { label: "Remove from project", hint: "Nothing on disk is changed", onClick: () => p.onRemoveFolder(f) },
                  ])
                }
              >
                <span className="tree-caret">{closed ? "▸" : "▾"}</span>
                {settings.fileIcons && <FileIcon name={baseName(f)} dir open={!closed} />}
                <span className="tree-name">{baseName(f)}</span>
                {missing && <span className="badge error">unavailable</span>}
                <span className="root-actions">
                  <button
                    className="icon-button"
                    title="Search in this folder"
                    onClick={(e) => {
                      e.stopPropagation();
                      openSearch(`in:"${f.replace(/\\/g, "/")}/" `);
                    }}
                  >
                    ⌕
                  </button>
                  <button
                    className="icon-button"
                    title="Remove this folder from the project (nothing is deleted)"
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
        <SmartFolders query={p.searchQuery} onQuery={openSearch} version={notesVersion} />
      </div>
    </nav>
  );
}
