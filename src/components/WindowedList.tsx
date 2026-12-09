// A long list that draws only the rows on screen and asks for its rows a page
// at a time, so a list of 100,000 files costs what one screenful does.

import { ReactNode, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

const PAGE = 200;
/** Rows drawn beyond each edge of the view, so a quick scroll shows no gap. */
const MARGIN = 10;

interface Props<T> {
  total: number;
  rowHeight: number;
  /** Rows `offset` to `offset + limit`. */
  fetch: (offset: number, limit: number) => Promise<T[]>;
  /** A row, or `undefined` while its page is loading. */
  render: (item: T | undefined, index: number) => ReactNode;
  /** When it changes, rows are asked for again; those shown stay until the new ones come. */
  resetKey: string;
  /** Without it, the list fills its parent, which must give it a height. */
  maxHeight?: string;
  className?: string;
}

export default function WindowedList<T>({ total, rowHeight, fetch, render, resetKey, maxHeight, className }: Props<T>) {
  const box = useRef<HTMLDivElement>(null);
  const [view, setView] = useState({ top: 0, height: 0 });
  const [pages, setPages] = useState<Map<number, T[]>>(new Map());
  // What was shown before the last reset, until its pages are replaced.
  const stale = useRef<Map<number, T[]>>(new Map());
  const asked = useRef<Set<number>>(new Set());
  const generation = useRef(0);
  const fetchRef = useRef(fetch);
  fetchRef.current = fetch;

  useEffect(() => {
    generation.current++;
    asked.current = new Set();
    setPages((p) => {
      stale.current = new Map([...stale.current, ...p]);
      return new Map();
    });
  }, [resetKey]);

  const measure = useCallback(() => {
    const b = box.current;
    if (b) setView({ top: b.scrollTop, height: b.clientHeight });
  }, []);

  useLayoutEffect(() => {
    measure();
    const b = box.current;
    if (!b) return;
    const ro = new ResizeObserver(measure);
    ro.observe(b);
    return () => ro.disconnect();
  }, [measure]);

  const first = Math.max(0, Math.floor(view.top / rowHeight) - MARGIN);
  const last = Math.min(total, Math.ceil((view.top + Math.max(view.height, rowHeight * 20)) / rowHeight) + MARGIN);

  useEffect(() => {
    const gen = generation.current;
    for (let p = Math.floor(first / PAGE); p * PAGE < last; p++) {
      if (asked.current.has(p) || pages.has(p)) continue;
      asked.current.add(p);
      fetchRef.current(p * PAGE, PAGE)
        .then((rows) => {
          if (gen !== generation.current) return;
          stale.current.delete(p);
          setPages((m) => new Map(m).set(p, rows));
        })
        .catch(() => {
          if (gen === generation.current) asked.current.delete(p);
        });
    }
  }, [first, last, pages, resetKey]);

  const rows: ReactNode[] = [];
  for (let i = first; i < last; i++) {
    const p = Math.floor(i / PAGE);
    const item = (pages.get(p) ?? stale.current.get(p))?.[i - p * PAGE];
    rows.push(
      <div key={i} className="windowed-row" style={{ top: i * rowHeight, height: rowHeight }}>
        {render(item, i)}
      </div>,
    );
  }

  return (
    <div
      ref={box}
      className={`windowed${className ? ` ${className}` : ""}`}
      style={maxHeight ? { maxHeight, height: total * rowHeight } : undefined}
      onScroll={measure}
    >
      <div className="windowed-space" style={{ height: total * rowHeight }}>
        {rows}
      </div>
    </div>
  );
}
