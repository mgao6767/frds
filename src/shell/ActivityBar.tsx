import { t } from "../i18n";
import { Icon, IconName } from "./Icon";

export interface Activity {
  id: string;
  label: string;
  hint?: string;
  icon?: IconName;
  /** A plugin's own mark when frds has no icon for it. */
  glyph?: string;
  active: boolean;
  /** A panel shown beside the views (the files), rather than a view in front. */
  panel?: boolean;
  /** Starts a group of the rail, named: the views of the open project, then the tools that work on
   * their own (Match, Compare, Literature), after a hairline. */
  group?: string;
  run: () => void;
}

/** The views, one icon each down the window's left edge, as editors keep theirs: the rail grows
 * downwards as plugins add pages, and the bar at the top keeps to where you are. Its groups are
 * named over their first item when the rail shows names, and parted by a hairline. */
export default function ActivityBar({ items, names, size }: { items: Activity[]; names: boolean; size: "compact" | "normal" | "large" }) {
  return (
    <nav className={`activity-bar ${size}${names ? " named" : ""}`} aria-label={t("settings.rail")}>
      {items.map((a, i) => (
        <div key={a.id} className="activity-slot" role={a.group ? "group" : undefined} aria-label={a.group}>
          {a.group && i > 0 && <div className="activity-rule" />}
          {a.group && <span className={names ? "activity-group" : "sr-only"}>{a.group}</span>}
          <button
            className={`activity-item${a.active ? (a.panel ? " open" : " on") : ""}`}
            title={a.hint ? `${a.label}: ${a.hint}` : a.label}
            aria-label={a.label}
            aria-current={a.active && !a.panel ? "page" : undefined}
            aria-pressed={a.panel ? a.active : undefined}
            onClick={a.run}
          >
            {a.icon ? <Icon name={a.icon} /> : <span className="activity-glyph">{a.glyph || a.label.slice(0, 1)}</span>}
            {/* Its name under it: an icon alone does not say what a view is for. */}
            <span className={names ? "activity-label" : "sr-only"}>{a.label}</span>
          </button>
        </div>
      ))}
    </nav>
  );
}
