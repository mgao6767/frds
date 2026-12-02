import { PointerEvent as ReactPointerEvent, ReactNode, useState } from "react";
import { t } from "../i18n";

const MIN = 220;

function stored(key: string, fallback: number): number {
  try {
    const n = Number(localStorage.getItem(key));
    return n >= MIN ? n : fallback;
  } catch {
    return fallback;
  }
}

/** A panel on the right of a view, widened or narrowed by dragging its left
 * edge. Its width is remembered per kind of panel. */
export default function SidePanel({ className, name, width = 320, children }: { className: string; name: string; width?: number; children: ReactNode }) {
  const key = `frds.panelWidth.${name}`; // i18n-ignore: a localStorage key
  const [w, setW] = useState(() => stored(key, width));

  const drag = (e: ReactPointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const handle = e.currentTarget;
    handle.setPointerCapture(e.pointerId);
    const x0 = e.clientX;
    const w0 = w;
    const max = () => Math.max(MIN, (handle.parentElement?.parentElement?.clientWidth ?? 1200) - 240);
    let last = w0;
    const move = (m: PointerEvent) => {
      last = Math.min(max(), Math.max(MIN, w0 + x0 - m.clientX));
      setW(last);
    };
    const up = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      handle.removeEventListener("pointercancel", up);
      try {
        localStorage.setItem(key, String(Math.round(last)));
      } catch {
        // Only a convenience; the width resets next time.
      }
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
    handle.addEventListener("pointercancel", up);
  };

  return (
    // A width remembered from a wider window or a single pane must still leave
    // room for the view beside it.
    <aside className={`${className} side-panel`} style={{ width: w, maxWidth: "calc(100% - 240px)" }}>
      <div className="side-panel-handle" onPointerDown={drag} onDoubleClick={() => setW(width)} title={t("common.dragToResize")} />
      {children}
    </aside>
  );
}
