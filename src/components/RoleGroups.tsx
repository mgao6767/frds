// The side bar's Roles and Types views: the project's files by what they are
// for, or by their extension, each group with its count, opened in place a
// page at a time.

import { ReactNode, useState } from "react";
import { baseName, fileRolePage, RoleFile, RolePageQuery } from "../api";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { useContextMenu } from "../shell/ContextMenu";
import { KIND } from "../shell/FolderView";
import { roleLabel, ROLES, typeLabel, useRoleCounts, useTypeCounts } from "../shell/fileRoles";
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

/** One group: its key, name, count, the files it asks for, and the tab it opens as. */
interface Group {
  id: string;
  label: ReactNode;
  count: number;
  query: Pick<RolePageQuery, "role" | "ext">;
  openTab: () => void;
}

export default function RoleGroups(p: Props) {
  const ctx = useProject();
  const { counts, version } = useRoleCounts(true);
  if (!counts) return <div className="tree-note">{t("files.roles.loading")}</div>;
  const groups = ROLES.map(
    (r): Group => ({ id: r, label: roleLabel(r), count: counts.counts[r] ?? 0, query: { role: r }, openTab: () => ctx.openPage("roles", r) }),
  );
  return <Groups {...p} kind="role" groups={groups} bulk={counts.bulk} version={version} />;
}

export function TypeGroups(p: Props) {
  const ctx = useProject();
  const { counts, version } = useTypeCounts(true);
  if (!counts) return <div className="tree-note">{t("files.roles.loading")}</div>;
  const groups = counts.types.map(
    (x): Group => ({
      id: x.ext,
      label: (
        <>
          {typeLabel(x.ext)} <span className="muted type-kind">{t(KIND[x.kind])}</span>
        </>
      ),
      count: x.count,
      query: { ext: x.ext },
      openTab: () => ctx.openPage("types", x.ext),
    }),
  );
  return <Groups {...p} kind="type" groups={groups} bulk={counts.bulk} version={version} />;
}

function Groups({ selected, onOpen, kind, groups, bulk, version }: Props & { kind: "role" | "type"; groups: Group[]; bulk: number; version: number }) {
  const [open, setOpen] = useState<Set<string>>(new Set());
  const toggle = (id: string) =>
    setOpen((o) => {
      const n = new Set(o);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  return (
    <div className={`role-groups ${kind}-groups`}>
      {groups.map((g) => {
        const expanded = open.has(g.id) && g.count > 0;
        return (
          <div key={g.id} className="role-group" data-role={kind === "role" ? g.id : undefined} data-ext={kind === "type" ? g.id : undefined}>
            <div className="sidebar-title root-title role-title" onClick={() => toggle(g.id)}>
              <span className="tree-caret">{g.count === 0 ? "" : expanded ? "▾" : "▸"}</span>
              <span
                className="tree-name role-name"
                title={t("files.roles.openList")}
                onClick={(e) => {
                  e.stopPropagation();
                  g.openTab();
                }}
              >
                {g.label}
              </span>
              <span className="muted role-count">{formatNumber(g.count)}</span>
            </div>
            {expanded && (
              <WindowedList<RoleFile>
                total={g.count}
                rowHeight={ROW_HEIGHT}
                maxHeight="60vh"
                resetKey={`${g.id}:${version}`}
                fetch={(offset, limit) => fileRolePage({ ...g.query, sort: "name", desc: false, filter: "", offset, limit }).then((r) => r.files)}
                render={(f) => (f ? <RoleRow file={f} selected={selected === f.path} onOpen={onOpen} /> : <div className="tree-row" />)}
              />
            )}
          </div>
        );
      })}
      {bulk > 0 && <div className="tree-note muted">{t("files.roles.bulk", formatNumber(bulk))}</div>}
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
