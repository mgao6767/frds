// The side bar's Roles view: the project's files by what they are for, each
// role with its count, opened in place a page at a time.

import { useState } from "react";
import { baseName, FileRole, fileRolePage, RoleFile } from "../api";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { useContextMenu } from "../shell/ContextMenu";
import { roleLabel, ROLES, useRoleCounts } from "../shell/fileRoles";
import { gitKey, useGitStatus } from "../shell/git";
import { fileMenu } from "../shell/menus";
import { useProject } from "../shell/project";
import { PATH_DRAG } from "../shell/TabBar";
import { GitBadge } from "./FileTree";
import WindowedList from "./WindowedList";

export const ROW_HEIGHT = 24;

interface Props {
  selected: string | null;
  onOpen: (path: string, opts: { preview: boolean }) => void;
}

export default function RoleGroups({ selected, onOpen }: Props) {
  const ctx = useProject();
  const { counts, version } = useRoleCounts(true);
  const [open, setOpen] = useState<Set<FileRole>>(new Set());

  if (!counts) return <div className="tree-note">{t("files.roles.loading")}</div>;

  const toggle = (r: FileRole) =>
    setOpen((o) => {
      const n = new Set(o);
      if (n.has(r)) n.delete(r);
      else n.add(r);
      return n;
    });

  return (
    <div className="role-groups">
      {ROLES.map((r) => {
        const n = counts.counts[r] ?? 0;
        const expanded = open.has(r) && n > 0;
        return (
          <div key={r} className="role-group" data-role={r}>
            <div className="sidebar-title root-title role-title" onClick={() => toggle(r)}>
              <span className="tree-caret">{n === 0 ? "" : expanded ? "▾" : "▸"}</span>
              <span
                className="tree-name role-name"
                title={t("files.roles.openList")}
                onClick={(e) => {
                  e.stopPropagation();
                  ctx.openPage("roles", r);
                }}
              >
                {roleLabel(r)}
              </span>
              <span className="muted role-count">{formatNumber(n)}</span>
            </div>
            {expanded && (
              <WindowedList<RoleFile>
                total={n}
                rowHeight={ROW_HEIGHT}
                maxHeight="60vh"
                resetKey={`${r}:${version}`}
                fetch={(offset, limit) => fileRolePage({ role: r, sort: "name", desc: false, filter: "", offset, limit }).then((p) => p.files)}
                render={(f) => (f ? <RoleRow file={f} selected={selected === f.path} onOpen={onOpen} /> : <div className="tree-row" />)}
              />
            )}
          </div>
        );
      })}
      {counts.bulk > 0 && <div className="tree-note muted">{t("files.roles.bulk", formatNumber(counts.bulk))}</div>}
    </div>
  );
}

function RoleRow({ file, selected, onOpen }: { file: RoleFile; selected: boolean; onOpen: Props["onOpen"] }) {
  const ctx = useProject();
  const menu = useContextMenu();
  const git = useGitStatus();
  const name = baseName(file.path);
  const folder = ctx.show(file.path).slice(0, -name.length).replace(/[\\/]$/, "");
  return (
    <div
      className={`tree-row kind-${file.kind}${selected ? " selected" : ""}`}
      data-path={file.path}
      style={{ paddingLeft: 20 }}
      title={file.path}
      draggable
      onDragStart={(ev) => {
        ev.dataTransfer.setData(PATH_DRAG, file.path);
        ev.dataTransfer.setData("text/plain", file.path);
        ev.dataTransfer.effectAllowed = "copy";
      }}
      onClick={() => onOpen(file.path, { preview: true })}
      onDoubleClick={() => onOpen(file.path, { preview: false })}
      onContextMenu={(ev) => menu.show(ev, fileMenu(ctx, file.path, file.kind))}
    >
      {ctx.settings.fileIcons && <FileIcon name={name} />}
      <span className="tree-name">{name}</span>
      {folder && <span className="muted role-folder">{folder}</span>}
      {file.set && (
        <span className="role-set" title={t("files.roles.set")}>
          •
        </span>
      )}
      <GitBadge status={git.files.get(gitKey(file.path))} />
    </div>
  );
}
