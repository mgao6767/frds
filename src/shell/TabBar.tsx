import { DragEvent, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { baseName, errorMessage } from "../api";
import { locale, t as tr } from "../i18n";
import { FileIcon } from "../icons";
import { MenuItem, useContextMenu } from "./ContextMenu";
import { pageIcon } from "./menus";
import { Drop, MAX_GROUPS, Tab } from "./navigation";
import { datasetPage, filePage, fileRef, pluginPage, filePagesFor, filePageTitle, localCommand, localTitle, onPluginsChanged, openFilePage } from "../plugins/host";
import { useProject } from "./project";
import { parseFollow } from "../follow";
import { parseVersion } from "../components/VersionView";
import { roleTabTitle } from "./fileRoles";
import { GLYPH_ICON, Icon, IconName } from "./Icon";

const TITLES = {
  lineage: "app.lineage",
  query: "app.query",
  manifest: "manifest.title",
  timeline: "timeline.title",
  changes: "changes.title",
  follow: "follow.title",
  match: "match.title",
  search: "app.search",
  settings: "app.settings",
  shortcuts: "app.shortcuts.title",
} as const;

export function tabTitle(t: Tab): string {
  if (t.kind === "file" && t.query) {
    const v = parseVersion(t.query);
    if (v) return `${baseName(t.path ?? "")} @ ${v.short}`;
  }
  if (t.kind === "file" || t.kind === "folder") return baseName(t.path ?? "");
  if (t.kind === "search" && t.query) return tr("app.tab.search", t.query);
  if (t.kind === "follow") {
    const f = parseFollow(t.query);
    if (f) return tr("follow.tab", f.column, f.value);
  }
  if (t.kind === "dataset-page") {
    const [plugin, id] = (t.query ?? "").split("/");
    const page = datasetPage(plugin, id);
    return page ? `${localTitle(page)} · ${baseName(t.path ?? "")}` : baseName(t.path ?? "");
  }
  if (t.kind === "plugin-page") {
    const q = t.query ?? "";
    const own = filePageTitle(q, "");
    if (own) return own;
    const [plugin, id] = q.split("|")[0].split("/");
    const page = pluginPage(plugin, id);
    const bar = q.indexOf("|");
    return (page && (page.tabTitle?.(bar < 0 ? null : q.slice(bar + 1), locale()) || localTitle(page))) || id || "";
  }
  if (t.kind === "file-page") {
    const own = filePageTitle(t.query ?? "", t.path ?? "");
    if (own) return own;
    const q = t.query ?? "";
    const [plugin, id] = q.split("|")[0].split("/");
    const page = filePage(plugin, id);
    const bar = q.indexOf("|");
    const named = page?.tabTitle?.(fileRef(t.path ?? ""), bar < 0 ? null : q.slice(bar + 1), locale());
    return named || (page ? `${localTitle(page)} · ${baseName(t.path ?? "")}` : baseName(t.path ?? ""));
  }
  if (t.kind === "roles") return roleTabTitle(t.query);
  const key = TITLES[t.kind as keyof typeof TITLES];
  return key ? tr(key) : t.kind;
}

const ICONS: Record<string, IconName> = { lineage: "lineage", query: "query", timeline: "timeline", changes: "changes", follow: "follow", match: "match", search: "search", settings: "gear", shortcuts: "keyboard", "dataset-page": "database", "file-page": "file", "plugin-page": "file", roles: "roles" };

/** A tab's icon: what kind of page it is (a plugin's page by its own glyph). */
export function TabIcon({ tab }: { tab: Tab }) {
  if (tab.kind === "plugin-page") {
    const [plugin, id] = (tab.query ?? "").split("|")[0].split("/");
    const glyph = pluginPage(plugin, id)?.glyph;
    if (glyph && !GLYPH_ICON[glyph]) return <span className="tab-glyph">{glyph}</span>;
    if (glyph) return <Icon name={GLYPH_ICON[glyph]} small />;
  }
  return <Icon name={ICONS[tab.kind] ?? "file"} small />;
}

/** What is being dragged: a tab, or a file from the side bar. */
export const TAB_DRAG = "application/x-frds-tab";
export const PATH_DRAG = "application/x-frds-path";

interface Props {
  group: string;
  groups: number;
  isLast: boolean;
  tabs: Tab[];
  active: string | null;
  focused: boolean;
  onActivate: (id: string) => void;
  onClose: (id: string) => void;
  onCloseOthers: (id: string, right?: boolean) => void;
  onPin: (id: string) => void;
  onSplit: (id: string) => void;
  onMove: (from: string, id: string, to: Drop) => void;
  onDropPath: (path: string, to: Drop) => void;
}

export default function TabBar(p: Props) {
  const ctx = useProject();
  // Pages from plugins are named once the plugins have loaded.
  const [, setPlugins] = useState(0);
  useEffect(() => onPluginsChanged(() => setPlugins((n) => n + 1)), []);
  const menu = useContextMenu();
  const [over, setOver] = useState<string | "end" | null>(null);
  const bar = useRef<HTMLDivElement>(null);

  // Keep the active tab in view.
  useEffect(() => {
    bar.current?.querySelector(".tab.active")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [p.active, p.tabs.length]);

  const dropAt = (e: DragEvent, before: string | null) => {
    e.preventDefault();
    setOver(null);
    const tab = e.dataTransfer.getData(TAB_DRAG);
    const path = e.dataTransfer.getData(PATH_DRAG);
    if (tab) {
      const { group, id } = JSON.parse(tab) as { group: string; id: string };
      p.onMove(group, id, { group: p.group, before });
    } else if (path) {
      p.onDropPath(path, { group: p.group, before });
    }
  };
  const accepts = (e: DragEvent) => e.dataTransfer.types.includes(TAB_DRAG) || e.dataTransfer.types.includes(PATH_DRAG);

  // A tab's commands in groups: closing tabs; where the tab is; pages plugins add for its file; its file on disk.
  const tabMenu = (t: Tab, i: number): MenuItem[] => [
    { label: tr("app.tab.close"), icon: "close", shortcut: "Ctrl+W", onClick: () => p.onClose(t.id) },
    { label: tr("app.tab.closeOthers"), icon: "tabs", disabled: p.tabs.length < 2, onClick: () => p.onCloseOthers(t.id) },
    { label: tr("app.tab.closeRight"), icon: "close-right", disabled: i === p.tabs.length - 1, onClick: () => p.onCloseOthers(t.id, true) },
    "separator",
    { label: tr("app.tab.keepOpen"), icon: "pin", disabled: !t.preview, onClick: () => p.onPin(t.id) },
    { label: tr("app.tab.splitRight"), icon: "split", disabled: p.groups >= MAX_GROUPS && p.isLast, onClick: () => p.onSplit(t.id) },
    "separator",
    ...(t.kind === "file" && t.path
      ? filePagesFor(t.path).map((f): MenuItem => ({ label: localCommand(f.page), icon: pageIcon(f.plugin), onClick: () => openFilePage(t.path!, f.plugin, f.page.id) }))
      : []),
    "separator",
    ...(t.path
      ? ([
          {
            label: navigator.userAgent.includes("Mac") ? tr("app.tab.revealFinder") : navigator.userAgent.includes("Windows") ? tr("app.tab.revealExplorer") : tr("app.tab.revealFolder"),
            icon: "explorer",
            onClick: () => invoke("reveal_in_folder", { path: t.path }).catch((e) => ctx.notify(errorMessage(e))),
          },
          { label: tr("app.tab.copyPath"), icon: "copy", onClick: () => navigator.clipboard.writeText(t.path!).then(() => ctx.notify(tr("app.pathCopied"))) },
        ] as MenuItem[])
      : []),
  ];

  return (
    <div
      ref={bar}
      className={`tab-bar${p.focused ? " focused" : ""}${over === "end" ? " drop-end" : ""}`}
      role="tablist"
      onDragOver={(e) => {
        if (!accepts(e)) return;
        e.preventDefault();
        if (e.target === e.currentTarget) setOver("end");
      }}
      onDragLeave={(e) => e.target === e.currentTarget && setOver(null)}
      onWheel={(e) => {
        if (e.deltaY && !e.deltaX) e.currentTarget.scrollLeft += e.deltaY;
      }}
      onDrop={(e) => dropAt(e, null)}
    >
      {p.tabs.map((t, i) => (
        <div
          key={t.id}
          role="tab"
          aria-selected={t.id === p.active}
          draggable
          className={`tab${t.id === p.active ? " active" : ""}${t.preview ? " preview" : ""}${over === t.id ? " drop-before" : ""}`}
          title={t.path ?? tabTitle(t)}
          onDragStart={(e) => {
            e.dataTransfer.setData(TAB_DRAG, JSON.stringify({ group: p.group, id: t.id }));
            if (t.path) e.dataTransfer.setData("text/plain", t.path);
            e.dataTransfer.effectAllowed = "move";
          }}
          onDragOver={(e) => {
            if (!accepts(e)) return;
            e.preventDefault();
            e.stopPropagation();
            setOver(t.id);
          }}
          onDrop={(e) => {
            e.stopPropagation();
            dropAt(e, t.id);
          }}
          onMouseDown={(e) => {
            // Middle click closes, as in browsers and editors.
            if (e.button === 1) {
              e.preventDefault();
              p.onClose(t.id);
            }
          }}
          onClick={() => p.onActivate(t.id)}
          onDoubleClick={() => p.onPin(t.id)}
          onContextMenu={(e) => menu.show(e, tabMenu(t, i))}
        >
          {t.kind === "file" || t.kind === "folder" ? (
            ctx.settings.fileIcons && <FileIcon name={baseName(t.path ?? "")} dir={t.kind === "folder"} />
          ) : (
            <TabIcon tab={t} />
          )}
          <span className="tab-title">{tabTitle(t)}</span>
          <button
            className="tab-close"
            title={tr("app.tab.closeHint")}
            onClick={(e) => {
              e.stopPropagation();
              p.onClose(t.id);
            }}
          >
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
