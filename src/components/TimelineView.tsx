// The Timeline: the project's scripts, datasets, outputs and documents by when they last
// changed, in lanes; Git commits on the axis; a file's inputs and what is made from it
// linked on a click; and the changes grouped into sessions, newest first.

import { PointerEvent as ReactPointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { errorMessage, FileRole, formatDate, ProjectGraph, projectGraph, Stale, timeline, Timeline } from "../api";
import { FileIcon } from "../icons";
import { formatNumber, locale, t } from "../i18n";
import { useContextMenu } from "../shell/ContextMenu";
import { fileMenu } from "../shell/menus";
import { useProject } from "../shell/project";
import { useZoomInput } from "./zoom";

type Lane = "scripts" | "data" | "outputs" | "documents";
const LANES: Lane[] = ["scripts", "data", "outputs", "documents"];

interface Item {
  path: string;
  name: string;
  folder: string;
  lane: Lane;
  /** Last changed, ms. */
  time: number;
  /** A dataset no script writes. */
  raw: boolean;
  stale: Stale | null;
}

/** How the files are linked: scripts' reads and writes, by path key. */
interface Links {
  writers: Map<string, Set<string>>;
  readers: Map<string, Set<string>>;
  reads: Map<string, Set<string>>;
  writes: Map<string, Set<string>>;
}

const MINUTE = 60_000;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;
/** A gap longer than this between changes starts a new session. */
const SESSION_GAP = 30 * MINUTE;
const LABEL_W = 92;
const AXIS_H = 30;
const LANE_H = 62;
const DOT = 8;
/** Dots stacked in one place before a count is shown instead. */
const STACK = Math.floor((LANE_H - 10) / DOT);
/** The tallest column, in a lane drawn as columns. */
const COLUMN_H = LANE_H - 14;

/** The files of one lane in one stretch of the strip, drawn as a column. */
interface Column {
  lane: Lane;
  cx: number;
  bottom: number;
  top: number;
  items: Item[];
}
const SESSIONS_SHOWN = 60;

const key = (p: string) => p.replace(/\//g, "\\").toLowerCase();
const fileName = (p: string) => p.split(/[\\/]/).pop() ?? p;
const folderOf = (p: string) => p.split(/[\\/]/).slice(0, -1).join("\\");
const add = (m: Map<string, Set<string>>, k: string, v: string) => (m.get(k) ?? m.set(k, new Set()).get(k)!).add(v);

/** The files linked by scripts, from the lineage graph. */
function linksOf(g: ProjectGraph): Links {
  const byId = new Map(g.nodes.map((n) => [n.id, n]));
  const l: Links = { writers: new Map(), readers: new Map(), reads: new Map(), writes: new Map() };
  for (const e of g.edges) {
    const a = byId.get(e.from);
    const b = byId.get(e.to);
    if (!a || !b || a.kind === "missing" || b.kind === "missing") continue;
    // A LaTeX table a script writes is a script node too: the edge says which way it goes.
    if (e.write) {
      add(l.writers, key(b.path), a.path);
      add(l.writes, key(a.path), b.path);
    } else {
      add(l.readers, key(a.path), b.path);
      add(l.reads, key(b.path), a.path);
    }
  }
  return l;
}

/** The lane of each role; other files are left out. */
const LANE: Partial<Record<FileRole, Lane>> = { raw: "data", derived: "data", script: "scripts", output: "outputs", document: "documents" };

/** The files of the Timeline, in their lanes, by the role the index gives each. */
function itemsOf(data: Timeline, stale: Map<string, Stale>): Item[] {
  const out: Item[] = [];
  for (const f of data.files) {
    const lane = f.role ? LANE[f.role] : undefined;
    if (!lane) continue;
    out.push({ path: f.path, name: fileName(f.path), folder: folderOf(f.path), lane, time: f.mtime, raw: f.role === "raw", stale: stale.get(key(f.path)) ?? null });
  }
  return out;
}

/** A length of time as a person says it: 3 days, 5 hours, 12 minutes. */
function duration(ms: number): string {
  const a = Math.abs(ms);
  if (a >= 2 * DAY) return t("timeline.days", formatNumber(Math.round(a / DAY)));
  if (a >= 2 * HOUR) return t("timeline.hours", formatNumber(Math.round(a / HOUR)));
  return t("timeline.minutes", formatNumber(Math.max(1, Math.round(a / MINUTE))));
}

/** Marks on the time axis for a span: a step a person counts in, and how to write each. */
function ticks(t0: number, t1: number, width: number): { at: number; label: string }[] {
  const span = t1 - t0;
  const want = Math.max(2, Math.floor(width / 110));
  const steps = [MINUTE, 5 * MINUTE, 15 * MINUTE, HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 7 * DAY, 30 * DAY, 91 * DAY, 365 * DAY];
  const step = steps.find((s) => span / s <= want) ?? 365 * DAY;
  const out: { at: number; label: string }[] = [];
  const loc = locale();
  if (step >= 30 * DAY) {
    // Months and years start on the first.
    const months = step >= 365 * DAY ? 12 : step >= 91 * DAY ? 3 : 1;
    const d = new Date(t0);
    d.setDate(1);
    d.setHours(0, 0, 0, 0);
    d.setMonth(Math.floor(d.getMonth() / months) * months);
    const f = new Intl.DateTimeFormat(loc, months === 12 ? { year: "numeric" } : { year: "numeric", month: "short" });
    while (d.getTime() <= t1 && out.length < 200) {
      if (d.getTime() >= t0) out.push({ at: d.getTime(), label: f.format(d) });
      d.setMonth(d.getMonth() + months);
    }
    return out;
  }
  const offset = new Date(t0).getTimezoneOffset() * MINUTE;
  const first = Math.ceil((t0 - offset) / step) * step + offset;
  const f = new Intl.DateTimeFormat(loc, step >= DAY ? { month: "short", day: "numeric" } : { hour: "2-digit", minute: "2-digit" });
  const fd = new Intl.DateTimeFormat(loc, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  for (let at = first; at <= t1 && out.length < 200; at += step) {
    const midnight = new Date(at).getHours() === 0 && new Date(at).getMinutes() === 0;
    out.push({ at, label: step < DAY && midnight ? fd.format(new Date(at)) : f.format(new Date(at)) });
  }
  return out;
}

interface Session {
  start: number;
  end: number;
  items: Item[];
}

/** Changes with no gap longer than SESSION_GAP between them, newest first. */
function sessionsOf(items: Item[]): Session[] {
  const sorted = [...items].sort((a, b) => b.time - a.time);
  const out: Session[] = [];
  for (const it of sorted) {
    const s = out[out.length - 1];
    if (s && s.start - it.time <= SESSION_GAP) {
      s.start = it.time;
      s.items.push(it);
    } else out.push({ start: it.time, end: it.time, items: [it] });
  }
  return out;
}

type Range = "week" | "month" | "year" | "all";
const RANGES: Range[] = ["week", "month", "year", "all"];
const RANGE_MS: Record<Exclude<Range, "all">, number> = { week: 7 * DAY, month: 30 * DAY, year: 365 * DAY };

export default function TimelineView({ indexVersion }: { indexVersion: number }) {
  const project = useProject();
  const { openFile, openPage, show } = project;
  const menu = useContextMenu();
  const [data, setData] = useState<Timeline | null>(null);
  const [graph, setGraph] = useState<ProjectGraph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<[number, number] | null>(null);
  const [lanesOn, setLanesOn] = useState<Set<Lane>>(new Set(LANES));
  const [filter, setFilter] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [hoverSession, setHoverSession] = useState<Session | null>(null);
  const [shown, setShown] = useState(SESSIONS_SHOWN);
  const [width, setWidth] = useState(800);
  const chart = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let live = true;
    setError(null);
    Promise.all([timeline(), projectGraph()])
      .then(([d, g]) => {
        if (!live) return;
        setData(d);
        setGraph(g);
      })
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [indexVersion]);

  useEffect(() => {
    const el = chart.current;
    if (!el) return;
    const seen = new ResizeObserver(() => setWidth(el.clientWidth));
    seen.observe(el);
    setWidth(el.clientWidth);
    return () => seen.disconnect();
  }, [data]);

  const links = useMemo(() => (graph ? linksOf(graph) : null), [graph]);
  const staleBy = useMemo(() => new Map((graph?.stale ?? []).map((s) => [key(s.path), s])), [graph]);
  const items = useMemo(() => (data && links ? itemsOf(data, staleBy) : []), [data, links, staleBy]);
  const byKey = useMemo(() => new Map(items.map((i) => [key(i.path), i])), [items]);

  // All of it, a little padded; at first, the newest 95% of the files, so a few old raw files
  // do not squeeze the work into a corner.
  const [all, first] = useMemo((): [[number, number], [number, number]] => {
    if (!items.length) {
      const now = Date.now();
      return [[now - 7 * DAY, now], [now - 7 * DAY, now]];
    }
    const times = items.map((i) => i.time).sort((a, b) => a - b);
    const padded = (lo: number, hi: number): [number, number] => {
      const pad = Math.max(HOUR, (hi - lo) * 0.03);
      return [lo - pad, hi + pad];
    };
    const hi = times[times.length - 1];
    const whole = padded(times[0], hi);
    const most = times[Math.floor(times.length * 0.05)];
    return [whole, hi - most < (hi - times[0]) / 2 ? padded(most, hi) : whole];
  }, [items]);
  const [range, setRange] = useState<Range | null>(null);
  const [t0, t1] = view ?? first;

  const needle = filter.trim().toLowerCase();
  const visible = useMemo(() => items.filter((i) => lanesOn.has(i.lane) && (!needle || i.path.toLowerCase().includes(needle))), [items, lanesOn, needle]);
  const inView = useMemo(() => visible.filter((i) => i.time >= t0 && i.time <= t1), [visible, t0, t1]);
  const sessions = useMemo(() => sessionsOf(inView), [inView]);
  const commits = useMemo(() => (data?.commits ?? []).filter((c) => c.time >= t0 && c.time <= t1), [data, t0, t1]);

  // What the file in focus is made from and what is made from it.
  const related = useMemo(() => {
    const r = new Set<string>();
    if (!selected || !links) return r;
    const k = key(selected);
    const near = (m: Map<string, Set<string>>, at: string) => m.get(at) ?? new Set<string>();
    for (const p of [...near(links.reads, k), ...near(links.writes, k)]) r.add(key(p));
    for (const s of near(links.writers, k)) {
      r.add(key(s));
      for (const p of near(links.reads, key(s))) r.add(key(p));
    }
    for (const s of near(links.readers, k)) {
      r.add(key(s));
      for (const p of near(links.writes, key(s))) r.add(key(p));
    }
    r.delete(k);
    return r;
  }, [selected, links]);

  const plotW = Math.max(100, width - LABEL_W - 12);
  const x = (time: number) => LABEL_W + ((time - t0) / (t1 - t0)) * plotW;
  const laneOn = LANES.filter((l) => lanesOn.has(l));
  const laneY = (l: Lane) => AXIS_H + laneOn.indexOf(l) * LANE_H;
  const height = AXIS_H + laneOn.length * LANE_H + 8;

  // A lane's files are dots, stacked where they would overlap; a lane with more in one
  // place than a stack holds is drawn as columns instead, one a stretch of DOT pixels, as
  // tall as the log of its files, which a click zooms into.
  const placed = useMemo(() => {
    const dots: { item: Item; cx: number; cy: number }[] = [];
    const columns: Column[] = [];
    for (const l of laneOn) {
      const buckets = new Map<number, Item[]>();
      for (const item of inView) {
        if (item.lane !== l) continue;
        const b = Math.floor((x(item.time) - LABEL_W) / DOT);
        (buckets.get(b) ?? buckets.set(b, []).get(b)!).push(item);
      }
      const bottom = AXIS_H + laneOn.indexOf(l) * LANE_H + LANE_H - 8;
      const sizes = [...buckets.values()].map((b) => b.length);
      const most = Math.max(0, ...sizes);
      // Columns throughout when most places stack up (a wall of dots reads as nothing); else
      // dots, and a full column for a pile too tall to stack.
      const crowded = sizes.filter((n) => n * 2 >= STACK).length * 2 > sizes.length;
      for (const [b, its] of buckets) {
        const cx = LABEL_W + b * DOT + DOT / 2;
        if (its.length <= STACK && !crowded) {
          its.sort((a, c) => a.time - c.time).forEach((item, k) => dots.push({ item, cx, cy: bottom - k * DOT }));
          continue;
        }
        const h = crowded ? 3 + (COLUMN_H - 3) * (Math.log1p(its.length) / Math.log1p(most)) : COLUMN_H;
        columns.push({ lane: l, cx, bottom, top: bottom + 3 - h, items: its });
      }
    }
    return { dots, columns };
    // x depends on t0, t1 and plotW.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inView, laneOn.join(","), t0, t1, plotW]);
  // Where each file is drawn: its dot, or the top of its column.
  const where = useMemo(() => {
    const m = new Map<string, { cx: number; cy: number }>(placed.dots.map((d) => [key(d.item.path), d]));
    for (const c of placed.columns) for (const i of c.items) m.set(key(i.path), { cx: c.cx, cy: c.top });
    return m;
  }, [placed]);
  const zoomTo = (c: Column) => {
    const times = c.items.map((i) => i.time);
    const mid = (Math.min(...times) + Math.max(...times)) / 2;
    const span = Math.max(((t1 - t0) * DOT * 8) / plotW, 10 * MINUTE);
    setRange(null);
    setView([mid - span / 2, mid + span / 2]);
  };

  // Zoom In and Out about the middle; Actual Size is the whole span again. The wheel zooms already.
  const zoomKeys = useZoomInput<HTMLDivElement>(
    (d) => {
      if (d === 0) {
        setRange(null);
        setView(null);
        return;
      }
      const [a, b] = view ?? first;
      const mid = (a + b) / 2;
      const next = Math.min(Math.max((b - a) * (d > 0 ? 2 / 3 : 3 / 2), 10 * MINUTE), 50 * 365 * DAY);
      setRange(null);
      setView([mid - next / 2, mid + next / 2]);
    },
    { wheel: false },
  );

  // The wheel pans; with Ctrl (Cmd) it zooms about the pointer.
  useEffect(() => {
    const el = chart.current;
    if (!el) return;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const [a, b] = view ?? first;
      setRange(null);
      const span = b - a;
      if (e.ctrlKey || e.metaKey) {
        const at = a + ((e.offsetX - LABEL_W) / plotW) * span;
        const f = Math.exp(e.deltaY * 0.002);
        const next = Math.min(Math.max(span * f, 10 * MINUTE), 50 * 365 * DAY);
        const left = (at - a) / span;
        setView([at - left * next, at - left * next + next]);
      } else {
        const d = (Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY) * (span / plotW);
        setView([a + d, b + d]);
      }
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, [view, first, plotW]);

  // Dragging pans.
  const drag = useRef<{ x: number; view: [number, number]; moved: boolean } | null>(null);
  const onPointerDown = (e: ReactPointerEvent) => {
    drag.current = { x: e.clientX, view: [t0, t1], moved: false };
  };
  const onPointerMove = (e: ReactPointerEvent) => {
    const d = drag.current;
    if (!d || !(e.buttons & 1)) return;
    const dx = e.clientX - d.x;
    if (Math.abs(dx) > 3) d.moved = true;
    if (!d.moved) return;
    setRange(null);
    const shift = (-dx / plotW) * (d.view[1] - d.view[0]);
    setView([d.view[0] + shift, d.view[1] + shift]);
  };

  const preset = (r: Range) => {
    setRange(r);
    if (r === "all") return setView(all);
    const end = Math.max(Date.now(), all[1]);
    setView([end - RANGE_MS[r], end]);
  };

  const sel = selected ? byKey.get(key(selected)) ?? null : null;
  // The file in focus, in the list too.
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    list.current?.querySelector(".timeline-row.selected")?.scrollIntoView({ block: "nearest" });
  }, [selected]);
  const pick = (p: string | null) => setSelected((s) => (p && s && key(s) === key(p) ? null : p));
  const onMenu = (e: React.MouseEvent, path: string) => {
    e.preventDefault();
    menu.show(e, [{ label: t("timeline.focus"), onClick: () => setSelected(path) }, "separator", ...fileMenu(project, path)]);
  };

  if (error) return <div className="message error">{error}</div>;
  if (!data || !graph) return <div className="message">{t("timeline.loading")}</div>;

  const writersOf = (p: string) => [...(links?.writers.get(key(p)) ?? [])];
  const readersOf = (p: string) => [...(links?.readers.get(key(p)) ?? [])];
  const readsOf = (p: string) => [...(links?.reads.get(key(p)) ?? [])];
  const writesOf = (p: string) => [...(links?.writes.get(key(p)) ?? [])];
  const when = (p: string) => byKey.get(key(p))?.time;

  return (
    <div className="timeline-view">
      <div className="data-header timeline-header">
        <div className="data-title">
          <strong>{t("timeline.title")}</strong>
          <span className="muted">{t("timeline.hint")}</span>
        </div>
        <div className="timeline-controls">
          <span className="segmented">
            {RANGES.map((r) => (
              <button key={r} onClick={() => preset(r)} className={r === range ? "active" : ""}>
                {t(`timeline.range.${r}` as "timeline.range.week")}
              </button>
            ))}
          </span>
          <input className="timeline-filter" placeholder={t("timeline.filter")} value={filter} onChange={(e) => setFilter(e.target.value)} />
        </div>
      </div>
      <div className="timeline-legend">
        {LANES.map((l) => (
          <label key={l} className={`timeline-lane-toggle lane-${l}`}>
            <input
              type="checkbox"
              checked={lanesOn.has(l)}
              onChange={(e) =>
                setLanesOn((s) => {
                  const n = new Set(s);
                  if (e.target.checked) n.add(l);
                  else n.delete(l);
                  return n;
                })
              }
            />
            <span className="timeline-swatch" />
            {t(`timeline.lane.${l}` as "timeline.lane.scripts")}
            <span className="muted">{formatNumber(items.filter((i) => i.lane === l).length)}</span>
          </label>
        ))}
        <span className="timeline-key">
          <svg width="12" height="12" aria-hidden="true">
            <circle cx="6" cy="6" r="3.5" className="raw" />
          </svg>
          {t("timeline.raw")}
        </span>
        <span className="timeline-key">
          <svg width="12" height="12" aria-hidden="true">
            <circle cx="6" cy="6" r="3" className="dot" />
            <circle cx="6" cy="6" r="5" className="stale-ring" />
          </svg>
          {t("timeline.mayBeStale")}
        </span>
        <span className="timeline-key">
          <svg width="12" height="12" aria-hidden="true">
            <line x1="6" y1="1" x2="6" y2="11" className="commit" />
          </svg>
          {t("timeline.commit")}
        </span>
        <span className="muted timeline-help">{t("timeline.help")}</span>
      </div>

      <div
        className="timeline-chart"
        ref={(e) => {
          chart.current = e;
          zoomKeys(e);
        }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onClick={(e) => {
          if (drag.current?.moved) return;
          if (!(e.target as Element).closest(".timeline-dot")) setSelected(null);
        }}
      >
        <svg width={width} height={height}>
          {/* The axis, its marks and the commits. */}
          {ticks(t0, t1, plotW).map((tk) => (
            <g key={tk.at} className="timeline-tick">
              <line x1={x(tk.at)} y1={AXIS_H - 6} x2={x(tk.at)} y2={height - 8} />
              <text x={x(tk.at) + 3} y={12}>
                {tk.label}
              </text>
            </g>
          ))}
          {commits.map((c) => (
            <line key={c.repo + c.id} className="commit" x1={x(c.time)} y1={16} x2={x(c.time)} y2={AXIS_H - 2}>
              <title>{`${c.short} ${c.summary}\n${c.author} · ${formatDate(c.time / 1000)}`}</title>
            </line>
          ))}
          {laneOn.map((l, i) => (
            <g key={l} className={`timeline-lane lane-${l}`}>
              <rect x={0} y={laneY(l)} width={width} height={LANE_H} className={i % 2 ? "odd" : "even"} />
              <text x={8} y={laneY(l) + LANE_H / 2 + 4}>
                {t(`timeline.lane.${l}` as "timeline.lane.scripts")}
              </text>
            </g>
          ))}
          {hoverSession && (
            <rect
              className="timeline-session-band"
              x={x(hoverSession.start) - 3}
              y={AXIS_H}
              width={Math.max(6, x(hoverSession.end) - x(hoverSession.start) + 6)}
              height={height - AXIS_H - 8}
            />
          )}
          {/* What the file in focus is made from and made into. */}
          {sel &&
            where.get(key(sel.path)) &&
            [...related].map((k) => {
              const a = where.get(key(sel.path))!;
              const b = where.get(k);
              if (!b) return null;
              return <line key={k} className="timeline-link" x1={a.cx} y1={a.cy} x2={b.cx} y2={b.cy} />;
            })}
          {placed.dots.map(({ item, cx, cy }) => {
            const k = key(item.path);
            const on = !selected || k === key(selected) || related.has(k);
            return (
              <g
                key={item.path}
                className={`timeline-dot lane-${item.lane}${on ? "" : " faded"}${selected && k === key(selected) ? " selected" : ""}`}
                onClick={() => !drag.current?.moved && pick(item.path)}
                onDoubleClick={() => openFile(item.path)}
                onContextMenu={(e) => onMenu(e, item.path)}
              >
                <title>{`${item.name}\n${formatDate(item.time / 1000)}${item.stale ? `\n${t("timeline.mayBeStale")}` : ""}`}</title>
                {item.stale && <circle cx={cx} cy={cy} r={5} className="stale-ring" />}
                <circle cx={cx} cy={cy} r={item.raw ? 3.5 : 3} className={item.raw ? "raw" : "dot"} />
              </g>
            );
          })}
          {placed.columns.map((c) => {
            const n = c.items.length;
            const raw = c.items.filter((i) => i.raw).length;
            const stale = c.items.filter((i) => i.stale).length;
            const times = c.items.map((i) => i.time);
            const [from, to] = [Math.min(...times), Math.max(...times)];
            const has = (k: string) => c.items.some((i) => key(i.path) === k);
            const on = !selected || has(key(selected)) || c.items.some((i) => related.has(key(i.path)));
            const h = c.bottom + 3 - c.top;
            // Bottom up: raw data, made, may be out of date.
            const parts: [string, number][] = [
              ["raw", raw],
              ["made", n - raw - stale],
              ["stale", stale],
            ];
            let y = c.bottom + 3;
            return (
              <g
                key={`${c.lane}${c.cx}`}
                className={`timeline-column lane-${c.lane}${on ? "" : " faded"}${selected && has(key(selected)) ? " selected" : ""}`}
                onClick={(e) => {
                  e.stopPropagation();
                  if (!drag.current?.moved) zoomTo(c);
                }}
              >
                <title>
                  {[
                    t(`timeline.count.${c.lane}` as "timeline.count.data", formatNumber(n)),
                    from === to ? formatDate(from / 1000) : `${formatDate(from / 1000)} – ${formatDate(to / 1000)}`,
                    raw ? `${formatNumber(raw)} ${t("timeline.raw")}` : "",
                    stale ? `${formatNumber(stale)} ${t("timeline.mayBeStale")}` : "",
                    t("timeline.zoomIn"),
                  ]
                    .filter(Boolean)
                    .join("\n")}
                </title>
                <rect className="hit" x={c.cx - DOT / 2} y={c.bottom + 3 - COLUMN_H} width={DOT} height={COLUMN_H} />
                {parts.map(([cls, k]) => {
                  if (!k) return null;
                  const ph = (h * k) / n;
                  y -= ph;
                  return <rect key={cls} className={cls} x={c.cx - DOT / 2 + 1} y={y} width={DOT - 2} height={ph} />;
                })}
              </g>
            );
          })}
        </svg>
      </div>

      <div className="timeline-below">
        <div className="timeline-sessions" ref={list}>
          <div className="timeline-sessions-head muted">
            {t("timeline.sessions", formatNumber(sessions.length), formatNumber(inView.length))}
            {data.leftOut > 0 && <span> · {t("timeline.leftOut", formatNumber(data.leftOut))}</span>}
          </div>
          {sessions.length === 0 && <div className="message">{items.length ? t("timeline.nothingInView") : t("timeline.empty")}</div>}
          {sessions.slice(0, shown).map((s) => (
            <section key={s.start + s.items[0].path} className="timeline-session" onMouseEnter={() => setHoverSession(s)} onMouseLeave={() => setHoverSession(null)}>
              <header>
                <strong>{formatDate(s.end / 1000)}</strong>
                {s.end - s.start >= MINUTE && <span className="muted"> – {duration(s.end - s.start)}</span>}
                <span className="muted timeline-summary">
                  {LANES.map((l) => [l, s.items.filter((i) => i.lane === l).length] as const)
                    .filter(([, n]) => n > 0)
                    .map(([l, n]) => t(`timeline.count.${l}` as "timeline.count.scripts", formatNumber(n)))
                    .join(" · ")}
                </span>
              </header>
              {s.items.slice(0, 30).map((it) => (
                <div
                  key={it.path}
                  className={`timeline-row${selected && key(selected) === key(it.path) ? " selected" : ""}${selected && related.has(key(it.path)) ? " related" : ""}`}
                  onClick={() => pick(it.path)}
                  onDoubleClick={() => openFile(it.path)}
                  onContextMenu={(e) => onMenu(e, it.path)}
                  title={show(it.path)}
                >
                  <span className={`timeline-swatch lane-${it.lane}`} />
                  <FileIcon name={it.name} />
                  <span className="timeline-name">{it.name}</span>
                  <span className="muted timeline-folder">{show(it.folder)}</span>
                  {it.stale && <span className="timeline-stale">{t("timeline.mayBeStale")}</span>}
                  <span className="muted timeline-time">{new Intl.DateTimeFormat(locale(), { hour: "2-digit", minute: "2-digit" }).format(new Date(it.time))}</span>
                </div>
              ))}
              {s.items.length > 30 && <div className="muted timeline-more">{t("timeline.moreFiles", formatNumber(s.items.length - 30))}</div>}
            </section>
          ))}
          {sessions.length > shown && (
            <button className="link timeline-more" onClick={() => setShown((n) => n + SESSIONS_SHOWN)}>
              {t("timeline.moreSessions", formatNumber(sessions.length - shown))}
            </button>
          )}
          <p className="muted timeline-limit">{t("timeline.limit")}</p>
        </div>

        {sel && (
          <aside className="timeline-detail">
            <div className="timeline-detail-head">
              <FileIcon name={sel.name} />
              <strong>{sel.name}</strong>
            </div>
            <div className="muted">{show(sel.folder)}</div>
            <div>
              {t(`timeline.lane.${sel.lane}` as "timeline.lane.scripts")}
              {sel.raw ? ` · ${t("timeline.raw")}` : ""} · {t("timeline.changed", formatDate(sel.time / 1000))}
            </div>
            {sel.stale && (
              <div className="timeline-stale-note">
                {sel.stale.upstream
                  ? t("timeline.staleUpstream", fileName(sel.stale.because))
                  : t("timeline.staleBecause", fileName(sel.stale.because), duration(sel.stale.newerBy * 1000))}
              </div>
            )}
            <Related title={t("timeline.madeBy")} paths={writersOf(sel.path)} when={when} base={sel.time} onPick={setSelected} />
            <Related
              title={t("timeline.madeFrom")}
              paths={[...new Set(writersOf(sel.path).flatMap(readsOf))].filter((p) => key(p) !== key(sel.path))}
              when={when}
              base={sel.time}
              onPick={setSelected}
            />
            <Related title={t("timeline.reads")} paths={readsOf(sel.path)} when={when} base={sel.time} onPick={setSelected} />
            <Related title={t("timeline.writes")} paths={writesOf(sel.path)} when={when} base={sel.time} onPick={setSelected} />
            <Related title={t("timeline.readBy")} paths={readersOf(sel.path)} when={when} base={sel.time} onPick={setSelected} />
            <div className="timeline-detail-actions">
              <button onClick={() => openFile(sel.path)}>{t("timeline.open")}</button>
              <button onClick={() => openPage("lineage", sel.path)}>{t("timeline.showLineage")}</button>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}

/** Files linked to the one in focus, each with when it changed, before or after it. */
function Related({ title, paths, when, base, onPick }: { title: string; paths: string[]; when: (p: string) => number | undefined; base: number; onPick: (p: string) => void }) {
  if (!paths.length) return null;
  return (
    <div className="timeline-related">
      <div className="muted">{title}</div>
      {paths.map((p) => {
        const at = when(p);
        return (
          <button key={p} className="link timeline-related-row" onClick={() => onPick(p)}>
            <FileIcon name={fileName(p)} />
            <span>{fileName(p)}</span>
            <span className="muted">
              {at === undefined ? "" : Math.abs(at - base) < MINUTE ? t("timeline.sameTime") : at > base ? t("timeline.after", duration(at - base)) : t("timeline.before", duration(base - at))}
            </span>
          </button>
        );
      })}
    </div>
  );
}
