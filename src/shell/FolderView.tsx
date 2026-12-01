import { useEffect, useMemo, useState } from "react";
import { Entry, errorMessage, formatBytes, formatDate, listDir } from "../api";
import { FileIcon } from "../icons";
import { useContextMenu } from "./ContextMenu";
import { fileMenu } from "./menus";
import { useProject } from "./project";
import { PATH_DRAG } from "./TabBar";

const KIND: Record<Entry["kind"], string> = {
  dir: "Folder",
  data: "Dataset",
  code: "Script",
  paper: "PDF",
  text: "Text",
  other: "File",
};

type SortKey = "name" | "kind" | "size" | "modified";

/** A folder's contents as a sortable list, like a file manager's details view. */
export default function FolderView({ path, diskVersion }: { path: string; diskVersion: number }) {
  const ctx = useProject();
  const { openFile, openFolder, settings } = ctx;
  const menu = useContextMenu();
  const [entries, setEntries] = useState<Entry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: "name", desc: false });
  const [filter, setFilter] = useState("");

  useEffect(() => {
    let live = true;
    setError(null);
    listDir(path)
      .then((e) => live && setEntries(e))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [path, diskVersion, settings.showHiddenFiles]);

  const shown = useMemo(() => {
    const f = filter.trim().toLowerCase();
    const list = (entries ?? []).filter((e) => !f || e.name.toLowerCase().includes(f));
    const value = (e: Entry): string | number =>
      sort.key === "name" ? e.name.toLowerCase() : sort.key === "kind" ? KIND[e.kind] + e.ext : sort.key === "size" ? e.size : (e.modified ?? 0);
    return list.sort((a, b) => {
      // Folders first, as file managers do.
      if ((a.kind === "dir") !== (b.kind === "dir")) return a.kind === "dir" ? -1 : 1;
      const x = value(a);
      const y = value(b);
      const c = x < y ? -1 : x > y ? 1 : 0;
      return sort.desc ? -c : c;
    });
  }, [entries, sort, filter]);

  if (error) return <div className="message error">{error}</div>;
  if (!entries) return <div className="message">Loading…</div>;

  const header = (key: SortKey, label: string) => (
    <th onClick={() => setSort((s) => ({ key, desc: s.key === key ? !s.desc : false }))} className={sort.key === key ? "sorted" : ""}>
      {label}
      {sort.key === key && (sort.desc ? " ▾" : " ▴")}
    </th>
  );
  const open = (e: Entry) => (e.kind === "dir" ? openFolder(e.path) : openFile(e.path));
  const files = entries.filter((e) => e.kind !== "dir");
  const cloud = entries.filter((e) => e.cloud).length;

  return (
    <div className="folder-view">
      <div className="folder-bar">
        <input className="search" placeholder="Filter this folder" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <span className="muted">
          {entries.length - files.length} folders · {files.length} files · {formatBytes(files.reduce((n, e) => n + e.size, 0))}
          {cloud > 0 && ` · ${cloud} only in the cloud`}
        </span>
      </div>
      <div className="folder-table-wrap">
        <table className="folder-table">
          <thead>
            <tr>
              {header("name", "Name")}
              {header("modified", "Modified")}
              {header("kind", "Kind")}
              {header("size", "Size")}
            </tr>
          </thead>
          <tbody>
            {shown.map((e) => (
              <tr
                key={e.path}
                className={selected === e.path ? "selected" : ""}
                onClick={() => setSelected(e.path)}
                onDoubleClick={() => open(e)}
                onContextMenu={(ev) => {
                  setSelected(e.path);
                  menu.show(ev, fileMenu(ctx, e.path, e.kind));
                }}
                draggable
                onDragStart={(ev) => {
                  ev.dataTransfer.setData(PATH_DRAG, e.path);
                  ev.dataTransfer.setData("text/plain", e.path);
                }}
                onKeyDown={(k) => k.key === "Enter" && open(e)}
                tabIndex={0}
                title={e.path}
              >
                <td className="folder-name">
                  {settings.fileIcons && <FileIcon name={e.name} dir={e.kind === "dir"} cloud={e.cloud} />}
                  <span>{e.name}</span>
                  {!settings.fileIcons && e.cloud && <span className="cloud-badge">☁</span>}
                </td>
                <td className="muted">{formatDate(e.modified)}</td>
                <td className="muted">{e.kind === "dir" ? "Folder" : `${KIND[e.kind]}${e.ext ? ` (.${e.ext})` : ""}`}</td>
                <td className="muted num">{e.kind === "dir" ? "" : formatBytes(e.size)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {shown.length === 0 && <div className="message">{filter ? "Nothing matches." : "This folder is empty."}</div>}
      </div>
    </div>
  );
}
