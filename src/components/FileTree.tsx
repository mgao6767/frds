import { KeyboardEvent, useCallback, useEffect, useRef, useState } from "react";
import { Entry, errorMessage, listDir } from "../api";
import { t } from "../i18n";
import { FileIcon } from "../icons";
import { useContextMenu } from "../shell/ContextMenu";
import { fileMenu } from "../shell/menus";
import { useProject } from "../shell/project";
import { PATH_DRAG } from "../shell/TabBar";
import { gitKey, useGitStatus } from "../shell/git";
import { offeredRoles, roleWithin, useFolderRoles } from "../shell/roles";
import { localTitle } from "../plugins/host";
import type { GitStatus } from "../api";

const GIT_LETTER: Record<GitStatus, string> = { modified: "M", added: "A", untracked: "U" };

/** A file's Git badge, or a dot on a folder holding changed files. */
export function GitBadge({ status, folder }: { status?: GitStatus; folder?: boolean }) {
  if (status) return <span className={`git-badge git-${status}`} title={t(`files.git.${status}`)}>{GIT_LETTER[status]}</span>;
  if (folder) return <span className="git-dot" title={t("files.git.folder")} />;
  return null;
}

/** The mark beside a folder with a role (a literature folder), faint on its subfolders. */
export function RoleBadge({ path, roles }: { path: string; roles: Map<string, string> }) {
  const within = roleWithin(path, roles);
  const role = within && offeredRoles().find((r) => r.id === within.role);
  if (!within || !role) return null;
  const name = localTitle(role);
  return (
    <span className={`role-badge${within.own ? "" : " inherited"}`} title={within.own ? name : t("files.role.inherited", name.toLowerCase())}>
      {role.glyph}
    </span>
  );
}

interface Props {
  root: string;
  /** Changes when files may have been added or removed. */
  version?: number;
  selected: string | null;
  /** A single click previews a file; a double click keeps it open. */
  onOpen: (entry: Entry, opts: { preview: boolean }) => void;
  onOpenFolder: (path: string) => void;
  icons: boolean;
  /** Re-list folders when hidden files are shown or hidden. */
  showHidden: boolean;
  /** Files shown greyed out, which cannot be opened from here. */
  dim?: (entry: Entry) => boolean;
  /** A file whose folders are opened down to it at first. */
  reveal?: string | null;
}

interface Row {
  entry: Entry;
  depth: number;
}

/** One project folder as an expandable tree, like the side bar of a code editor. */
export default function FileTree({ root, selected, onOpen, onOpenFolder, version = 0, icons, showHidden, dim, reveal }: Props) {
  const [children, setChildren] = useState<Record<string, Entry[]>>({});
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [cursor, setCursor] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const ctx = useProject();
  const menu = useContextMenu();
  const git = useGitStatus();
  const roles = useFolderRoles();

  const load = useCallback(async (dir: string) => {
    try {
      const entries = await listDir(dir);
      setChildren((c) => ({ ...c, [dir]: entries }));
      setErrors((x) => {
        const { [dir]: _, ...rest } = x;
        return rest;
      });
    } catch (e) {
      setErrors((x) => ({ ...x, [dir]: errorMessage(e) }));
    }
  }, []);

  useEffect(() => {
    setChildren({});
    setErrors({});
    load(root);
    // The folders down to the file to reveal, open.
    const open = new Set<string>();
    const sep = root.includes("\\") ? "\\" : "/";
    const base = root.replace(/[\\/]$/, "");
    if (reveal && reveal.toLowerCase().startsWith(base.toLowerCase() + sep)) {
      let at = base;
      for (const part of reveal.slice(base.length + 1).split(/[\\/]/).slice(0, -1)) {
        at += sep + part;
        open.add(at);
        load(at);
      }
    }
    setExpanded(open);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [root, load]);

  // Re-list the folders already shown, keeping which ones are open.
  const firstVersion = useRef(true);
  useEffect(() => {
    if (firstVersion.current) {
      firstVersion.current = false;
      return;
    }
    for (const dir of Object.keys(children)) load(dir);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version, showHidden]);

  const toggle = (path: string, open?: boolean) => {
    const next = new Set(expanded);
    const willOpen = open ?? !next.has(path);
    if (willOpen) {
      next.add(path);
      if (!children[path]) load(path);
    } else {
      next.delete(path);
    }
    setExpanded(next);
  };

  // The rows on screen, in order, for keyboard navigation.
  const rows: Row[] = [];
  const walk = (dir: string, depth: number) => {
    for (const e of children[dir] ?? []) {
      rows.push({ entry: e, depth });
      if (e.kind === "dir" && expanded.has(e.path)) walk(e.path, depth + 1);
    }
  };
  walk(root, 0);

  const onKey = (ev: KeyboardEvent) => {
    const i = rows.findIndex((r) => r.entry.path === (cursor ?? selected));
    const row = rows[i];
    const move = (j: number) => {
      const r = rows[Math.max(0, Math.min(rows.length - 1, j))];
      if (!r) return;
      setCursor(r.entry.path);
      if (r.entry.kind !== "dir" && !dim?.(r.entry)) onOpen(r.entry, { preview: true });
      box.current?.querySelector(`[data-path="${CSS.escape(r.entry.path)}"]`)?.scrollIntoView({ block: "nearest" });
    };
    if (ev.key === "ArrowDown") move(i + 1);
    else if (ev.key === "ArrowUp") move(i < 0 ? 0 : i - 1);
    else if (ev.key === "Home") move(0);
    else if (ev.key === "End") move(rows.length - 1);
    else if (ev.key === "ArrowRight" && row?.entry.kind === "dir") toggle(row.entry.path, true);
    else if (ev.key === "ArrowLeft" && row) {
      if (row.entry.kind === "dir" && expanded.has(row.entry.path)) toggle(row.entry.path, false);
      else {
        const parent = rows.slice(0, i).reverse().find((r) => r.depth === row.depth - 1);
        if (parent) setCursor(parent.entry.path);
      }
    } else if (ev.key === "Enter" && row) {
      if (row.entry.kind === "dir") onOpenFolder(row.entry.path);
      else if (!dim?.(row.entry)) onOpen(row.entry, { preview: false });
    } else return;
    ev.preventDefault();
  };

  const renderDir = (dir: string, depth: number): JSX.Element => {
    const pad = { paddingLeft: 40 + depth * 14 };
    if (errors[dir]) return <div className="tree-note error" style={pad}>{errors[dir]}</div>;
    const entries = children[dir];
    if (!entries) return <div className="tree-note" style={pad}>{t("files.loading")}</div>;
    if (entries.length === 0) return <div className="tree-note" style={pad}>{t("files.tree.empty")}</div>;
    return (
      <>
        {entries.map((e) => {
          const isDir = e.kind === "dir";
          const open = expanded.has(e.path);
          const cls = [
            "tree-row",
            `kind-${e.kind}`,
            selected === e.path ? "selected" : "",
            cursor === e.path ? "cursor" : "",
            e.cloud ? "cloud" : "",
            e.kind !== "dir" && dim?.(e) ? "dimmed" : "",
          ].join(" ");
          return (
            <div key={e.path}>
              <div
                className={cls}
                data-path={e.path}
                draggable
                onDragStart={(ev) => {
                  // Drop it on the tabs to open it there, or on a pane's right edge to split.
                  ev.dataTransfer.setData(PATH_DRAG, e.path);
                  ev.dataTransfer.setData("text/plain", e.path);
                  ev.dataTransfer.effectAllowed = "copy";
                }}
                onContextMenu={(ev) => {
                  setCursor(e.path);
                  menu.show(ev, fileMenu(ctx, e.path, e.kind));
                }}
                // One step in from the project folder heading above.
                style={{ paddingLeft: 20 + depth * 14 }}
                onClick={() => {
                  setCursor(e.path);
                  if (isDir) toggle(e.path);
                  else if (!dim?.(e)) onOpen(e, { preview: true });
                }}
                onDoubleClick={() => (isDir ? onOpenFolder(e.path) : !dim?.(e) && onOpen(e, { preview: false }))}
                title={e.cloud ? t("files.tree.cloudTitle", e.path) : e.path}
              >
                <span className="tree-caret">{isDir ? (open ? "▾" : "▸") : ""}</span>
                {icons && <FileIcon name={e.name} dir={isDir} open={open} cloud={e.cloud} />}
                <span className="tree-name">{e.name}</span>
                {!icons && e.cloud && <span className="cloud-badge">☁</span>}
                {isDir && <RoleBadge path={e.path} roles={roles} />}
                <GitBadge status={isDir ? undefined : git.files.get(gitKey(e.path))} folder={isDir && git.dirs.has(gitKey(e.path))} />
              </div>
              {isDir && open && renderDir(e.path, depth + 1)}
            </div>
          );
        })}
      </>
    );
  };

  return (
    <div className="tree" tabIndex={0} ref={box} onKeyDown={onKey}>
      {renderDir(root, 0)}
    </div>
  );
}
