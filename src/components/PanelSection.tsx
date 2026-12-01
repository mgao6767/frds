import { ReactNode, useState } from "react";
import { formatNumber } from "../i18n";
import { FileIcon } from "../icons";

const KEY = "frds.panelClosed."; // i18n-ignore: a localStorage key prefix

function wasClosed(id: string): boolean {
  try {
    return localStorage.getItem(KEY + id) === "1";
  } catch {
    return false;
  }
}

/** A section of a side panel, headed like the side bar's sections. Clicking
 * the heading folds it away; that is remembered per section. */
export function PanelSection({ id, title, count, children }: { id: string; title: ReactNode; count?: number; children: ReactNode }) {
  const [closed, setClosed] = useState(() => wasClosed(id));
  const toggle = () => {
    setClosed(!closed);
    try {
      if (closed) localStorage.removeItem(KEY + id);
      else localStorage.setItem(KEY + id, "1");
    } catch {
      // Only a convenience.
    }
  };
  return (
    <section className={`panel-section${closed ? " closed" : ""}`}>
      <div className="panel-head" onClick={toggle} role="button" aria-expanded={!closed}>
        <span className="panel-caret">{closed ? "▸" : "▾"}</span>
        <span className="panel-title">{title}</span>
        {count !== undefined && <span className="panel-count">{formatNumber(count)}</span>}
      </div>
      {!closed && <div className="panel-body">{children}</div>}
    </section>
  );
}

/** A file in a side panel, as in the file tree: its icon and name, the
 * folder it is in, and something at the end such as a line number. */
export function FileRow({
  path,
  shown,
  end,
  className = "",
  title,
  onClick,
}: {
  path: string;
  /** The path as shown, relative to the project. */
  shown: string;
  end?: ReactNode;
  className?: string;
  title?: string;
  onClick?: () => void;
}) {
  const cut = Math.max(shown.lastIndexOf("/"), shown.lastIndexOf("\\"));
  const name = cut >= 0 ? shown.slice(cut + 1) : shown;
  const dir = cut >= 0 ? shown.slice(0, cut) : "";
  return (
    <div className={`io-item file-row ${className}`} onClick={onClick} title={title ?? path}>
      <FileIcon name={name} />
      <span className="file-row-name">{name}</span>
      {dir && <span className="file-row-dir muted">{dir}</span>}
      {end}
    </div>
  );
}
