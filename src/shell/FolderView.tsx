import { useEffect, useMemo, useState } from "react";
import { Entry, errorMessage, formatBytes, formatDate, indexBulkFolder, listDir } from "../api";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { useContextMenu } from "./ContextMenu";
import { fileMenu } from "./menus";
import { useProject } from "./project";
import { PATH_DRAG } from "./TabBar";
import { GitBadge, RoleBadge } from "../components/FileTree";
import { useFolderRoles } from "./roles";
import { gitKey, useGitStatus } from "./git";

export const KIND = {
  dir: "files.kind.dir",
  data: "files.kind.data",
  code: "files.kind.code",
  paper: "files.kind.paper",
  text: "files.kind.text", // i18n-ignore
  other: "files.kind.other",
} as const satisfies Record<Entry["kind"], string>;

type SortKey = "name" | "kind" | "size" | "modified";

/** A folder's contents as a sortable list, like a file manager's details view. */
export default function FolderView({ path, diskVersion }: { path: string; diskVersion: number }) {
  const ctx = useProject();
  const git = useGitStatus();
  const roles = useFolderRoles();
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
      sort.key === "name" ? e.name.toLowerCase() : sort.key === "kind" ? t(KIND[e.kind]) + e.ext : sort.key === "size" ? e.size : (e.modified ?? 0);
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
  if (!entries) return <div className="message">{t("files.loading")}</div>;

  const header = (key: SortKey, label: string) => (
    <th onClick={() => setSort((s) => ({ key, desc: s.key === key ? !s.desc : false }))} className={sort.key === key ? "sorted" : ""}>
      {label}
      {sort.key === key && (sort.desc ? " ▾" : " ▴")}
    </th>
  );
  const open = (e: Entry) => (e.kind === "dir" ? openFolder(e.path) : openFile(e.path));
  const files = entries.filter((e) => e.kind !== "dir");
  const cloud = entries.filter((e) => e.cloud).length;

  // In a bulk folder (thousands of texts): their contents are indexed only when asked.
  const key = (p: string) => p.replace(/\\/g, "/").toLowerCase();
  const bulk = ctx.bulk.find((b) => key(path) === key(b.path) || key(path).startsWith(key(b.path) + "/"));
  return (
    <div className="folder-view">
      {bulk && (
        <div className="banner bulk-banner">
          <span>{bulk.indexed ? t("files.bulk.indexed", formatNumber(bulk.files), bulk.ext) : t("files.bulk.names", formatNumber(bulk.files), bulk.ext)}</span>
          <button className="link" onClick={() => void indexBulkFolder(bulk.path, !bulk.indexed)}>
            {bulk.indexed ? t("files.bulk.stop") : t("files.bulk.index")}
          </button>
        </div>
      )}
      <div className="folder-bar">
        <input className="search" placeholder={t("files.folder.filter")} value={filter} onChange={(e) => setFilter(e.target.value)} />
        <span className="muted">
          {t("files.folder.summary", formatNumber(entries.length - files.length), formatNumber(files.length), formatBytes(files.reduce((n, e) => n + e.size, 0)))}
          {cloud > 0 && t("files.folder.cloud", formatNumber(cloud))}
        </span>
      </div>
      <div className="folder-table-wrap">
        <table className="folder-table">
          <thead>
            <tr>
              {header("name", t("files.folder.name"))}
              {header("modified", t("files.folder.modified"))}
              {header("kind", t("files.folder.kind"))}
              {header("size", t("files.folder.size"))}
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
                  {e.kind === "dir" && <RoleBadge path={e.path} roles={roles} />}
                  <GitBadge status={e.kind === "dir" ? undefined : git.files.get(gitKey(e.path))} folder={e.kind === "dir" && git.dirs.has(gitKey(e.path))} />
                </td>
                <td className="muted">{formatDate(e.modified)}</td>
                <td className="muted">{e.kind === "dir" ? t("files.kind.dir") : e.ext ? t("files.kind.withExt", t(KIND[e.kind]), e.ext) : t(KIND[e.kind])}</td>
                <td className="muted num">{e.kind === "dir" ? "" : formatBytes(e.size)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {shown.length === 0 && <div className="message">{filter ? t("files.folder.noMatch") : t("files.folder.empty")}</div>}
      </div>
    </div>
  );
}
