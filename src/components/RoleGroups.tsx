// The side bar's view by role: the project's files by what they are for, each
// role split by type (extension), with counts, opened in place a page at a time.

import { useState } from "react";
import { baseName, FileRole, fileRolePage, RoleFile } from "../api";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { useContextMenu } from "../shell/ContextMenu";
import { roleLabel, ROLES, roleTabQuery, typeLabel, useRoleCounts } from "../shell/fileRoles";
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
  // Open roles by role, open types by "role|ext".
  const [open, setOpen] = useState<Set<string>>(new Set());
  if (!counts) return <div className="tree-note">{t("files.roles.loading")}</div>;

  const toggle = (id: string) =>
    setOpen((o) => {
      const n = new Set(o);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  const files = (role: FileRole, ext: string | undefined, total: number, indent: number) => (
    <WindowedList<RoleFile>
      total={total}
      rowHeight={ROW_HEIGHT}
      maxHeight="60vh"
      resetKey={`${roleTabQuery(role, ext)}:${version}`}
      fetch={(offset, limit) => fileRolePage({ role, ...(ext !== undefined ? { ext } : {}), sort: "name", desc: false, filter: "", offset, limit }).then((r) => r.files)}
      render={(f) => (f ? <RoleRow file={f} selected={selected === f.path} onOpen={onOpen} indent={indent} /> : <div className="tree-row" />)}
    />
  );

  return (
    <div className="role-groups">
      {ROLES.map((r) => {
        const n = counts.counts[r] ?? 0;
        const types = counts.types[r] ?? [];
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
            {/* A role of one type lists its files at once; otherwise its types come first. */}
            {expanded && types.length <= 1 && files(r, undefined, n, 20)}
            {expanded &&
              types.length > 1 &&
              types.map((x) => {
                const id = `${r}|${x.ext}`;
                const on = open.has(id);
                return (
                  <div key={id} className="type-group" data-ext={x.ext}>
                    <div className="tree-row type-row" style={{ paddingLeft: 20 }} onClick={() => toggle(id)}>
                      <span className="tree-caret">{on ? "▾" : "▸"}</span>
                      <span
                        className="tree-name type-name"
                        title={t("files.roles.openList")}
                        onClick={(e) => {
                          e.stopPropagation();
                          ctx.openPage("roles", roleTabQuery(r, x.ext));
                        }}
                      >
                        {typeLabel(x.ext)}
                      </span>
                      <span className="muted role-count">{formatNumber(x.count)}</span>
                    </div>
                    {on && files(r, x.ext, x.count, 34)}
                  </div>
                );
              })}
          </div>
        );
      })}
      {counts.bulk > 0 && <div className="tree-note muted">{t("files.roles.bulk", formatNumber(counts.bulk))}</div>}
    </div>
  );
}

function RoleRow({ file, selected, onOpen, indent }: { file: RoleFile; selected: boolean; onOpen: Props["onOpen"]; indent: number }) {
  const ctx = useProject();
  const menu = useContextMenu();
  const git = useGitStatus();
  const name = baseName(file.path);
  const folder = ctx.show(file.path).slice(0, -name.length).replace(/[\\/]$/, "");
  return (
    <div
      className={`tree-row kind-${file.kind}${selected ? " selected" : ""}`}
      data-path={file.path}
      style={{ paddingLeft: indent }}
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
