// A role's files, or a type's, across every folder of the project, as a sortable list like
// a folder's, drawn a screenful at a time and sorted by the index.

import { useEffect, useState } from "react";
import { baseName, FileRole, fileRolePage, formatBytes, formatDate, RoleFile, RoleSort } from "../api";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { GitBadge } from "../components/FileTree";
import WindowedList from "../components/WindowedList";
import { useContextMenu } from "./ContextMenu";
import { roleLabel, typeLabel, useRolesVersion } from "./fileRoles";
import { KIND } from "./FolderView";
import { gitKey, useGitStatus } from "./git";
import { fileMenu } from "./menus";
import { useProject } from "./project";
import { PATH_DRAG } from "./TabBar";

const ROW = 26;

/** A role's files (`role`), or a type's (`ext`). */
export default function RoleView({ role, ext }: { role?: FileRole; ext?: string }) {
  const ctx = useProject();
  const menu = useContextMenu();
  const git = useGitStatus();
  const version = useRolesVersion(true);
  const [sort, setSort] = useState<{ key: RoleSort; desc: boolean }>({ key: "name", desc: false });
  const [typed, setTyped] = useState("");
  const [filter, setFilter] = useState("");
  const [summary, setSummary] = useState<{ total: number; size: number } | null>(null);
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    const id = setTimeout(() => setFilter(typed.trim()), 200);
    return () => clearTimeout(id);
  }, [typed]);

  const query = { ...(ext !== undefined ? { ext } : { role }), sort: sort.key, desc: sort.desc, filter };
  const reset = `${role}|${ext}|${sort.key}|${sort.desc}|${filter}|${version}`;

  useEffect(() => {
    let live = true;
    fileRolePage({ ...query, offset: 0, limit: 0 })
      .then((p) => live && setSummary({ total: p.total, size: p.size }))
      .catch(() => {});
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reset]);

  const header = (key: RoleSort, label: string, cls = "") => (
    <div
      className={`role-th ${cls}${sort.key === key ? " sorted" : ""}`}
      onClick={() => setSort((s) => ({ key, desc: s.key === key ? !s.desc : key === "size" || key === "modified" }))}
    >
      {label}
      {sort.key === key && (sort.desc ? " ▾" : " ▴")}
    </div>
  );

  const row = (f: RoleFile | undefined) => {
    if (!f) return <div className="role-tr" />;
    const name = baseName(f.path);
    const folder = ctx.show(f.path).slice(0, -name.length).replace(/[\\/]$/, "");
    const dot = name.lastIndexOf(".");
    const ext = dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
    return (
      <div
        className={`role-tr${selected === f.path ? " selected" : ""}`}
        data-path={f.path}
        title={f.path}
        tabIndex={0}
        draggable
        onDragStart={(ev) => {
          ev.dataTransfer.setData(PATH_DRAG, f.path);
          ev.dataTransfer.setData("text/plain", f.path);
        }}
        onClick={() => setSelected(f.path)}
        onDoubleClick={() => ctx.openFile(f.path)}
        onKeyDown={(k) => k.key === "Enter" && ctx.openFile(f.path)}
        onContextMenu={(ev) => {
          setSelected(f.path);
          menu.show(ev, fileMenu(ctx, f.path, f.kind));
        }}
      >
        <div className="role-td folder-name">
          {ctx.settings.fileIcons && <FileIcon name={name} />}
          <span>{name}</span>
          {f.set && (
            <span className="role-set" title={t("files.roles.set")}>
              •
            </span>
          )}
          <GitBadge status={git.files.get(gitKey(f.path))} />
        </div>
        <div className="role-td muted">{folder}</div>
        <div className="role-td muted">{formatDate(Math.round(f.mtime / 1000))}</div>
        <div className="role-td muted">{ext ? t("files.kind.withExt", t(KIND[f.kind]), ext) : t(KIND[f.kind])}</div>
        <div className="role-td muted num">{formatBytes(f.size)}</div>
      </div>
    );
  };

  return (
    <div className="folder-view role-view" data-role={role} data-ext={ext}>
      <div className="folder-bar">
        <strong>{ext !== undefined ? typeLabel(ext) : role ? roleLabel(role) : ""}</strong>
        <input className="search" placeholder={t("files.roles.filter")} value={typed} onChange={(e) => setTyped(e.target.value)} />
        {summary && <span className="muted">{t("files.roles.summary", summary.total, formatNumber(summary.total), formatBytes(summary.size))}</span>}
      </div>
      <div className="role-table">
        <div className="role-tr role-head">
          {header("name", t("files.folder.name"))}
          {header("folder", t("files.folder.folder"))}
          {header("modified", t("files.folder.modified"))}
          {header("kind", t("files.folder.kind"))}
          {header("size", t("files.folder.size"), "num")}
        </div>
        {summary?.total === 0 ? (
          <div className="message">{filter ? t("files.folder.noMatch") : t("files.roles.empty")}</div>
        ) : (
          <WindowedList<RoleFile>
            total={summary?.total ?? 0}
            rowHeight={ROW}
            resetKey={reset}
            fetch={(offset, limit) => fileRolePage({ ...query, offset, limit }).then((p) => p.files)}
            render={row}
          />
        )}
      </div>
    </div>
  );
}
