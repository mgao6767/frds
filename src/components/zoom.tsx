import { useCallback, useEffect, useRef, useState } from "react";
import { t } from "../i18n";

// A viewer's own zoom: Ctrl (Cmd) with the wheel or a trackpad pinch over it, and View ▸
// Zoom In, Zoom Out and Actual Size (Ctrl+=, Ctrl+-, Ctrl+0) when its tab is in front.
// The app sends those to the first element marked data-zoomable in the tab in front of
// the focused pane, as a "frds:zoom" event whose detail is 1, -1 or 0 (back to how it
// opened); a viewer that takes it cancels the event. Where no viewer does, they change
// the size of the app's text.

const STEPS = [0.5, 0.67, 0.75, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3];

/** The next zoom from `z`: a step larger (1), smaller (-1), or 100% (0). */
export const stepZoom = (z: number, d: number) =>
  d === 0 ? 1 : d > 0 ? (STEPS.find((s) => s > z + 0.001) ?? z) : ([...STEPS].reverse().find((s) => s < z - 0.001) ?? z);

/** Wheel movement, summed, that makes one step: a mouse wheel's notch is about 100. */
const WHEEL_STEP = 60;

/**
 * Marks an element as zoomable and calls `onStep` with 1, -1 or 0 for each zoom asked of
 * it. Returns a ref to put on the element. `wheel: false` leaves the wheel to a view
 * that zooms with it already.
 */
export function useZoomInput<T extends HTMLElement>(onStep: (d: number) => void, { wheel: useWheel = true } = {}) {
  const step = useRef(onStep);
  step.current = onStep;
  const [el, setEl] = useState<T | null>(null);
  useEffect(() => {
    if (!el) return;
    el.dataset.zoomable = "";
    let sum = 0;
    let last = 0;
    const wheel = (e: WheelEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      e.preventDefault();
      // A pinch gives many small movements: they add up to a step.
      if (e.timeStamp - last > 400) sum = 0;
      last = e.timeStamp;
      sum += e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY;
      if (Math.abs(sum) >= WHEEL_STEP) {
        step.current(sum < 0 ? 1 : -1);
        sum = 0;
      }
    };
    const asked = (e: Event) => {
      e.preventDefault();
      step.current((e as CustomEvent<number>).detail);
    };
    if (useWheel) el.addEventListener("wheel", wheel, { passive: false });
    el.addEventListener("frds:zoom", asked);
    return () => {
      delete el.dataset.zoomable;
      el.removeEventListener("wheel", wheel);
      el.removeEventListener("frds:zoom", asked);
    };
  }, [el, useWheel]);
  return setEl;
}

/** A zoom level kept by the viewer, from 50% to 300%, and the ref for its element. */
export function useZoom<T extends HTMLElement>() {
  const [zoom, setZoom] = useState(1);
  const ref = useZoomInput<T>(useCallback((d: number) => setZoom((z) => stepZoom(z, d)), []));
  return { zoom, setZoom, ref };
}

/** Sends a zoom to the viewer in front; false when there is none to take it. */
export function zoomViewer(d: number): boolean {
  // The focused pane's tab in front; with one pane, it is not marked focused. Of its
  // viewers, the first shown: a plugin's box is kept, hidden, where the file falls back.
  const body = document.querySelector(".pane.focused .tab-body:not([hidden])") ?? (document.querySelectorAll(".pane").length <= 1 ? document.querySelector(".tab-body:not([hidden])") : null);
  const target = [...(body?.querySelectorAll<HTMLElement>("[data-zoomable]") ?? [])].find((e) => e.getClientRects().length > 0);
  if (!target) return false;
  return !target.dispatchEvent(new CustomEvent("frds:zoom", { detail: d, cancelable: true }));
}

/** The zoom, shown in a corner while it is not 100%; a click puts it back. */
export function ZoomBadge({ zoom, onReset }: { zoom: number; onReset: () => void }) {
  if (Math.abs(zoom - 1) < 0.001) return null;
  return (
    <button type="button" className="zoom-badge" onClick={onReset} title={t("app.zoomReset")}>
      {Math.round(zoom * 100)}%
    </button>
  );
}
