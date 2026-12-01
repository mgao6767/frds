import { DragEvent, ReactNode, useState } from "react";
import { Drop, Group, MAX_GROUPS, Tab } from "./navigation";
import TabBar, { PATH_DRAG, TAB_DRAG, tabTitle } from "./TabBar";

interface Props {
  group: Group;
  groups: number;
  isLast: boolean;
  focused: boolean;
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

  const where = (e: DragEvent): "split" | "here" => {
    const r = e.currentTarget.getBoundingClientRect();
    return canSplit && e.clientX > r.right - Math.min(160, r.width / 3) ? "split" : "here";
  };
  const accepts = (e: DragEvent) => e.dataTransfer.types.includes(TAB_DRAG) || e.dataTransfer.types.includes(PATH_DRAG);

  return (
    <div className={`pane${p.focused ? " focused" : ""}`} onMouseDownCapture={p.onFocus} onFocusCapture={p.onFocus}>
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
      </div>
    </div>
  );
}
