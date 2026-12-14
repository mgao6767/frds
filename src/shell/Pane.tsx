import { DragEvent, ReactNode, Suspense, useEffect, useRef, useState } from "react";
import { t as tr } from "../i18n";
import { Drop, Group, MAX_GROUPS, Tab } from "./navigation";
import TabBar, { PATH_DRAG, TAB_DRAG, TabIcon, tabTitle } from "./TabBar";
import { Icon } from "./Icon";
import { CORE_TITLE, onTabSettings, settingsOf, ViewSettings } from "./viewTools";

interface Props {
  group: Group;
  groups: number;
  isLast: boolean;
  focused: boolean;
  /** The group last used: the one shown in focus. */
  current: boolean;
  /** frds in focus: one group, without the toolbar, side bar, tabs and status bar. */
  inFocus: boolean;
  onFocusMode: () => void;
  /** A page of frds's Settings, drawn beside the tab. */
  settingsPage: (section: string) => ReactNode;
  /** Open frds's Settings at a page. */
  onSettingsPage: (section: string) => void;
  render: (t: Tab) => ReactNode;
  empty: ReactNode;
  onFocus: () => void;
  onActivate: (id: string) => void;
  onClose: (id: string) => void;
  onCloseOthers: (id: string, right?: boolean) => void;
  onPin: (id: string) => void;
  onSplit: (id: string) => void;
  onMove: (from: string, id: string, to: Drop) => void;
  onDropPath: (path: string, to: Drop) => void;
}

/** One group of tabs. Dropping a tab or a file on its right edge splits it. */
export default function Pane(p: Props) {
  const [zone, setZone] = useState<"split" | "here" | null>(null);
  const canSplit = p.groups < MAX_GROUPS || !p.isLast;
  // The tab in front's settings, and whether they are shown beside it.
  const front = p.group.tabs.find((t) => t.id === p.group.active);
  const [, bump] = useState(0);
  useEffect(() => onTabSettings(() => bump((n) => n + 1)), []);
  const has = settingsOf(front);
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [p.group.active]);
  // A page asks for its settings (its own link to them).
  useEffect(() => {
    const ask = (e: Event) => {
      const tab = (e as CustomEvent<{ tab: string }>).detail?.tab;
      if (p.group.tabs.some((t) => t.id === tab)) setOpen(true);
    };
    window.addEventListener("frds:view-settings", ask);
    return () => window.removeEventListener("frds:view-settings", ask);
  }, [p.group.tabs]);

  const where = (e: DragEvent): "split" | "here" => {
    const r = e.currentTarget.getBoundingClientRect();
    return canSplit && e.clientX > r.right - Math.min(160, r.width / 3) ? "split" : "here";
  };
  const accepts = (e: DragEvent) => e.dataTransfer.types.includes(TAB_DRAG) || e.dataTransfer.types.includes(PATH_DRAG);

  return (
    <div className={`pane${p.focused ? " focused" : ""}${p.current ? " current" : ""}`} onMouseDownCapture={p.onFocus} onFocusCapture={p.onFocus}>
      <div className="tab-strip">
      <TabBar
        group={p.group.id}
        groups={p.groups}
        isLast={p.isLast}
        tabs={p.group.tabs}
        active={p.group.active}
        focused={p.focused}
        onActivate={p.onActivate}
        onClose={p.onClose}
        onCloseOthers={p.onCloseOthers}
        onPin={p.onPin}
        onSplit={p.onSplit}
        onMove={p.onMove}
        onDropPath={p.onDropPath}
      />
        {front && !p.inFocus && (
          <div className="tab-actions">
            <button className="icon-button" title={tr("app.focusKey")} aria-label={tr("app.focus")} onClick={p.onFocusMode}>
              <Icon name="focus" />
            </button>
            <span className="tab-actions-rule" />
            <button
              className={`icon-button tab-gear${open ? " on" : ""}`}
              title={has ? tr("app.viewSettings") : tr("app.viewSettingsNone")}
              aria-label={tr("app.viewSettings")}
              aria-pressed={open}
              disabled={!has}
              onClick={() => setOpen((o) => !o)}
            >
              <Icon name="gear" />
            </button>
          </div>
        )}
      </div>
      {/* In focus, the tab's name and the way out, where the tabs were. */}
      {front && p.inFocus && p.current && (
        <div className="focus-bar">
          <TabIcon tab={front} />
          <span className="focus-title">{tabTitle(front)}</span>
          <span className="spacer" />
          <div className="tab-actions">
            <button
              className={`icon-button tab-gear${open ? " on" : ""}`}
              title={has ? tr("app.viewSettings") : tr("app.viewSettingsNone")}
              aria-label={tr("app.viewSettings")}
              aria-pressed={open}
              disabled={!has}
              onClick={() => setOpen((o) => !o)}
            >
              <Icon name="gear" />
            </button>
          </div>
          <button className="focus-exit" onClick={p.onFocusMode}>
            <Icon name="unfocus" small />
            {tr("app.focusLeave")}
            <kbd>Esc</kbd>{/* i18n-ignore: a key */}
          </button>
        </div>
      )}
      <div
        className="tab-bodies"
        onDragOver={(e) => {
          if (!accepts(e)) return;
          e.preventDefault();
          setZone(where(e));
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node)) setZone(null);
        }}
        onDrop={(e) => {
          if (!accepts(e)) return;
          e.preventDefault();
          const drop: Drop = { group: p.group.id, before: null, split: where(e) === "split" };
          setZone(null);
          const tab = e.dataTransfer.getData(TAB_DRAG);
          const path = e.dataTransfer.getData(PATH_DRAG);
          if (tab) {
            const { group, id } = JSON.parse(tab) as { group: string; id: string };
            p.onMove(group, id, drop);
          } else if (path) p.onDropPath(path, drop);
        }}
      >
        {p.group.tabs.length === 0 && p.empty}
        {p.group.tabs.map((t) => (
          <div key={t.id} className="tab-body" hidden={t.id !== p.group.active} aria-label={tabTitle(t)}>
            {p.render(t)}
          </div>
        ))}
        {zone && <div className={`drop-zone ${zone}`} />}
        {open && has && front && <Drawer key={front.id} title={has.kind === "core" ? String(tr(CORE_TITLE[has.section] as never)) : tabTitle(front)} has={has} page={p.settingsPage} onCentral={p.onSettingsPage} onClose={() => setOpen(false)} />}
      </div>
    </div>
  );
}

/** A tab's settings beside it: its own (a plugin's page draws them) or its page of frds's Settings. */
function Drawer({ title, has, page, onCentral, onClose }: { title: string; has: ViewSettings; page: (s: string) => ReactNode; onCentral: (s: string) => void; onClose: () => void }) {
  const host = useRef<HTMLDivElement>(null);
  // Drawn once while open: the page keeps them up to date itself, and what is typed in them stays.
  const draw = has.kind === "page" ? has.draw : null;
  useEffect(() => {
    if (!draw || !host.current) return;
    return draw(host.current);
  }, [draw]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !e.defaultPrevented) {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [onClose]);
  return (
    <aside className="view-settings" role="dialog" aria-label={tr("app.viewSettings")}>
      <header className="view-settings-head">
        <strong>{title}</strong>
        <span className="spacer" />
        <button className="icon-button" title={tr("app.settingsAll")} aria-label={tr("app.settings")} onClick={() => (onCentral(has.section), onClose())}>
          <Icon name="external" />
        </button>
        <button className="icon-button" title={tr("app.close")} aria-label={tr("app.close")} onClick={onClose}>
          <Icon name="close" />
        </button>
      </header>
      {/* Settings' page is loaded when first shown. */}
      <div className="view-settings-body">{has.kind === "core" ? <Suspense fallback={null}>{page(has.section)}</Suspense> : <div ref={host} />}</div>
    </aside>
  );
}
