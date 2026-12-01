import { baseName } from "../api";
import { FileIcon } from "../icons";
import { Tab } from "./navigation";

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

interface Props {
  tabs: Tab[];
  active: string | null;
  icons: boolean;
  onActivate: (id: string) => void;
  onClose: (id: string) => void;
  onPin: (id: string) => void;
}

export default function TabBar({ tabs, active, icons, onActivate, onClose, onPin }: Props) {
  return (
    <div className="tab-bar" role="tablist">
      {tabs.map((t) => (
        <div
          key={t.id}
          role="tab"
          aria-selected={t.id === active}
          className={`tab${t.id === active ? " active" : ""}${t.preview ? " preview" : ""}`}
          title={t.path ?? tabTitle(t)}
          onMouseDown={(e) => {
            // Middle click closes, as in browsers and editors.
            if (e.button === 1) {
              e.preventDefault();
              onClose(t.id);
            }
          }}
          onClick={() => onActivate(t.id)}
          onDoubleClick={() => onPin(t.id)}
        >
          {t.kind === "file" || t.kind === "folder" ? (
            icons && <FileIcon name={baseName(t.path ?? "")} dir={t.kind === "folder"} />
          ) : (
            <span className="tab-glyph">{GLYPH[t.kind] ?? "•"}</span>
          )}
          <span className="tab-title">{tabTitle(t)}</span>
          <button
            className="tab-close"
            title="Close (Ctrl+W)"
            onClick={(e) => {
              e.stopPropagation();
              onClose(t.id);
            }}
          >
            ×
          </button>
        </div>
      ))}
    </div>
  );
}
