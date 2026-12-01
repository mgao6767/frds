import { DragEvent, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { baseName, errorMessage } from "../api";
import { FileIcon } from "../icons";
import { useContextMenu } from "./ContextMenu";
import { Drop, MAX_GROUPS, Tab } from "./navigation";
import { useProject } from "./project";

const TITLES: Record<string, string> = {
  lineage: "Lineage",
  query: "Query",
  search: "Search",
  settings: "Settings",
  shortcuts: "Keyboard shortcuts",
};

export function tabTitle(t: Tab): string {
  if (t.kind === "file" || t.kind === "folder") return baseName(t.path ?? "");
  if (t.kind === "search" && t.query) return `Search: ${t.query}`;
  return TITLES[t.kind] ?? t.kind;
}

const GLYPH: Record<string, string> = { lineage: "⇄", query: "⌨", search: "⌕", settings: "⚙", shortcuts: "⌘" };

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

  const tabMenu = (t: Tab, i: number) => [
    { label: "Close", shortcut: "Ctrl+W", onClick: () => p.onClose(t.id) },
    { label: "Close others", disabled: p.tabs.length < 2, onClick: () => p.onCloseOthers(t.id) },
    { label: "Close to the right", disabled: i === p.tabs.length - 1, onClick: () => p.onCloseOthers(t.id, true) },
    "separator" as const,
    { label: "Keep open", disabled: !t.preview, onClick: () => p.onPin(t.id) },
    { label: "Split right", disabled: p.groups >= MAX_GROUPS && p.isLast, onClick: () => p.onSplit(t.id) },
    ...(t.path
      ? [
          "separator" as const,
          { label: "Copy path", onClick: () => navigator.clipboard.writeText(t.path!).then(() => ctx.notify("Path copied.")) },
          {
            label: navigator.userAgent.includes("Mac") ? "Reveal in Finder" : "Reveal in File Explorer",
            onClick: () => invoke("reveal_in_folder", { path: t.path }).catch((e) => ctx.notify(errorMessage(e))),
          },
        ]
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
            <span className="tab-glyph">{GLYPH[t.kind] ?? "•"}</span>
          )}
          <span className="tab-title">{tabTitle(t)}</span>
          <button
            className="tab-close"
            title="Close (Ctrl+W)"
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
