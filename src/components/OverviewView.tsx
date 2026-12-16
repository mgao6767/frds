import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  ColumnStats,
  columnStats,
  onSettingsChanged,
  datasetOverview,
  datasetPanel,
  DatasetInfo,
  errorMessage,
  onStatsReady,
  OvColumn,
  Overview,
  OvHist,
  OvKind,
  OvPanel,
} from "../api";
import { formatNumber, t } from "../i18n";
import "./overview.css";

// A dataset at a glance: what its columns hold, what is missing, what moves together, and how
// its rows cover time. Worked out when this view is first shown, never before.

const int = (n: number) => formatNumber(Math.round(n));
const share = (x: number) => formatNumber(x, { style: "percent", maximumFractionDigits: x > 0 && x < 0.1 ? 1 : 0 });
const num = (x: number | null | undefined) => {
  if (x === null || x === undefined || !Number.isFinite(x)) return "–";
  const a = Math.abs(x);
  if (a >= 1e6) return formatNumber(x, { notation: "compact", maximumSignificantDigits: 3 });
  if (Number.isInteger(x)) return formatNumber(x);
  return formatNumber(x, { maximumSignificantDigits: a < 1 ? 3 : 4 });
};
const corr = (r: number) => formatNumber(r, { minimumFractionDigits: 2, maximumFractionDigits: 2 });

/** The stretch of time bar `k` covers. */
const stretch = (by: string, step: number, start: number, k: number) => {
  if (by === "month") {
    const m = start + k;
    return `${Math.floor(m / 12)}-${String((((m % 12) + 12) % 12) + 1).padStart(2, "0")}`;
  }
  const y = start + k * step;
  return step > 1 ? `${y}–${y + step - 1}` : `${y}`;
};

/** What bar `k` of a histogram covers. */
const bin = (h: OvHist, k: number, log: boolean) => {
  const w = (h.hi - h.lo) / h.counts.length;
  const [a, b] = [h.lo + k * w, h.lo + (k + 1) * w];
  if (log) return `${num(10 ** a)} – ${num(10 ** b)}`;
  return w === 1 || h.hi === h.lo ? num(Math.round(a)) : `${num(a)} – ${num(b)}`;
};

/** Upright bars, each telling what it is when pointed at. */
function Bars({ counts, tips, height, wide, label }: { counts: number[]; tips: (k: number) => string; height: number; wide?: boolean; label: string }) {
  const most = Math.max(1, ...counts);
  const n = counts.length;
  const w = 100 / n;
  return (
    <svg className={wide ? "ov-bars wide" : "ov-bars"} viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" role="img" aria-label={label}>
      {counts.map((c, k) => {
        const h = c > 0 ? Math.max(1, (c / most) * (height - 1)) : 0;
        return (
          <g key={k} data-tip={tips(k)}>
            <rect className="ov-hit" x={k * w} y={0} width={w} height={height} />
            <rect className="ov-bar" x={k * w + (n > 60 ? 0 : w * 0.08)} y={height - h} width={n > 60 ? w : w * 0.84} height={h} />
          </g>
        );
      })}
    </svg>
  );
}

function Histogram({ h, log, height, wide, name }: { h: OvHist; log?: boolean; height: number; wide?: boolean; name: string }) {
  const total = h.counts.reduce((a, b) => a + b, 0) + h.below + h.above;
  return (
    <div className="ov-hist">
      <Bars counts={h.counts} height={height} wide={wide} label={name} tips={(k) => `${bin(h, k, !!log)}\n${t("ov.values", int(h.counts[k]))} · ${share(h.counts[k] / Math.max(1, total))}`} />
      <div className="ov-axis">
        <span>
          {h.below > 0 && <span className="ov-off" data-tip={t("ov.smaller", int(h.below))}>◂ {int(h.below)}</span>} {num(log ? 10 ** h.lo : h.lo)}
        </span>
        <span>
          {num(log ? 10 ** h.hi : h.hi)} {h.above > 0 && <span className="ov-off" data-tip={t("ov.larger", int(h.above))}>{int(h.above)} ▸</span>}
        </span>
      </div>
    </div>
  );
}

/** A column's most common values, as lines with a bar each. */
function Tops({ c, most }: { c: OvColumn; most: number }) {
  const top = (c.top ?? []).slice(0, most);
  const shown = top.reduce((a, [, k]) => a + k, 0);
  const rest = c.n - shown;
  return (
    <div className="ov-tops">
      {top.map(([v, k]) => (
        <div key={v} className="ov-top" data-tip={`${v}\n${t("ov.values", int(k))} · ${share(k / Math.max(1, c.n))}`}>
          <span className="ov-top-name">{v}</span>
          <span className="ov-meter"><i style={{ width: `${(k / Math.max(1, c.n)) * 100}%` }} /></span>
          <span className="ov-top-n">{share(k / Math.max(1, c.n))}</span>
        </div>
      ))}
      {rest > 0 && top.length > 0 && <div className="ov-top rest">{t("ov.other", int(rest))}</div>}
    </div>
  );
}

function Coverage({ c, height, wide }: { c: OvColumn; height: number; wide?: boolean }) {
  const s = c.time!;
  return (
    <div className="ov-hist">
      <Bars counts={s.counts} height={height} wide={wide} label={c.name} tips={(k) => `${stretch(s.by, s.step, s.start, k)}\n${t("ov.values", int(s.counts[k]))}`} />
      <div className="ov-axis">
        <span>{s.first}</span>
        <span>{s.last}</span>
      </div>
    </div>
  );
}

function Chart({ c, big }: { c: OvColumn; big?: boolean }) {
  const height = big ? 34 : 26;
  if (c.n === 0) return <div className="ov-empty-chart" />;
  if (c.time) return <Coverage c={c} height={height} wide={big} />;
  if (c.num && (c.kind === "number" || c.kind === "id" || !c.top?.length)) return <Histogram h={c.num.hist} height={height} wide={big} name={c.name} />;
  return <Tops c={c} most={big ? 12 : 4} />;
}

/** One line under a card's chart: the few figures that say most. */
function gist(c: OvColumn): string {
  if (c.n === 0) return "";
  if (c.kind === "number" && c.num) return `${t("ov.stat", "median").toLowerCase()} ${num(c.num.q[3])} · ${t("ov.stat", "mean").toLowerCase()} ${num(c.num.mean)}`;
  if (c.kind === "time" && c.time) return t("ov.range", c.time.first, c.time.last);
  const d = t("ov.distinct", int(c.distinct), c.distinctMore);
  return c.kind === "text" && c.text ? `${d} · ${t("ov.chars", c.text.shortest, c.text.longest)}` : d;
}

function Card({ c, read, flagged, open, onOpen }: { c: OvColumn; read: number; flagged: boolean; open: boolean; onOpen: () => void }) {
  const gone = c.missing / Math.max(1, read);
  return (
    <div
      role="button"
      tabIndex={0}
      className={open ? "ov-card open" : "ov-card"}
      data-column={c.name}
      aria-expanded={open}
      onClick={onOpen}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onOpen();
        }
      }}
    >
      <span className="ov-card-head">
        <strong className="mono">{c.name}</strong>
        {flagged && <span className="ov-flag" aria-hidden="true" />}
        <span className="ov-kind">{t("ov.kind", c.kind)}</span>
      </span>
      {c.label && <span className="ov-label">{c.label}</span>}
      <Chart c={c} />
      <span className="ov-gist">{gist(c)}</span>
      <span className="ov-gone">
        <span className="ov-meter gone"><i style={{ width: `${gone * 100}%` }} /></span>
        {c.missing > 0 ? t("ov.missing", share(gone)) : t("ov.noMissing")}
      </span>
    </div>
  );
}

/** A box plot lying down: the middle half, the 5th to 95th percentiles, and the 1st and 99th. */
function Box({ q, lo, hi }: { q: number[]; lo: number; hi: number }) {
  const x = (v: number) => (hi > lo ? Math.min(100, Math.max(0, ((v - lo) / (hi - lo)) * 100)) : 50);
  return (
    <svg className="ov-box" viewBox="0 0 100 10" preserveAspectRatio="none" aria-hidden="true">
      <line className="ov-whisker" x1={x(q[0])} x2={x(q[6])} y1={5} y2={5} />
      <rect className="ov-mid" x={x(q[1])} y={3.5} width={Math.max(0.5, x(q[5]) - x(q[1]))} height={3} />
      <rect className="ov-half" x={x(q[2])} y={1.5} width={Math.max(0.5, x(q[4]) - x(q[2]))} height={7} />
      <line className="ov-median" x1={x(q[3])} x2={x(q[3])} y1={0.5} y2={9.5} />
    </svg>
  );
}

function Detail({ c, read, whole, exact, notes, onClose }: { c: OvColumn; read: number; whole: boolean; exact?: ColumnStats; notes: ReactNode[]; onClose: () => void }) {
  const [log, setLog] = useState(false);
  const n = c.num;
  const facts: [string, string][] = [
    [t("ov.stat", "missing"), `${int(c.missing)} (${share(c.missing / Math.max(1, read))})`],
    [t("ov.stat", "distinct"), `${int(c.distinct)}${c.distinctMore ? "+" : ""}`],
  ];
  if (n && c.kind !== "time") {
    facts.push(
      [t("ov.stat", "min"), num(n.min)],
      ["p1", num(n.q[0])],
      ["p5", num(n.q[1])],
      ["p25", num(n.q[2])],
      [t("ov.stat", "median"), num(n.q[3])],
      ["p75", num(n.q[4])],
      ["p95", num(n.q[5])],
      ["p99", num(n.q[6])],
      [t("ov.stat", "max"), num(n.max)],
      [t("ov.stat", "mean"), num(n.mean)],
      [t("ov.stat", "sd"), num(n.sd)],
      [t("ov.stat", "skew"), num(n.skew)],
      [t("ov.stat", "kurtosis"), num(n.kurtosis)],
      [t("ov.stat", "zeros"), `${int(n.zeros)} (${share(n.zeros / Math.max(1, c.n))})`],
      [t("ov.stat", "negatives"), `${int(n.negatives)} (${share(n.negatives / Math.max(1, c.n))})`],
    );
  }
  if (c.text) facts.push(["", t("ov.chars", c.text.shortest, c.text.longest)]);
  const shown = n && c.kind === "number" ? (log && n.log ? n.log : n.hist) : null;
  return (
    <div className="ov-detail" data-detail={c.name}>
      <div className="ov-detail-head">
        <strong className="mono">{c.name}</strong>
        <span className="muted">{t("ov.kind", c.kind)} · {c.dtype}{c.label ? ` · ${c.label}` : ""}</span>
        <span className="ov-spring" />
        {n?.log && c.kind === "number" && (
          <span className="segmented-control" role="radiogroup" aria-label={t("ov.scale")}>
            <button type="button" role="radio" aria-checked={!log} className={log ? "" : "on"} onClick={() => setLog(false)}>{t("ov.linear")}</button>
            <button type="button" role="radio" aria-checked={log} className={log ? "on" : ""} onClick={() => setLog(true)}>{t("ov.log")}</button>
          </span>
        )}
        <button type="button" className="link" onClick={onClose}>{t("ov.close")}</button>
      </div>
      <div className="ov-detail-body">
        <div className="ov-detail-chart">
          {shown ? <Histogram h={shown} log={log && !!n?.log} height={34} wide name={c.name} /> : <Chart c={c} big />}
          {shown && n && !(log && n.log) && <Box q={n.q} lo={shown.lo} hi={shown.hi} />}
          {n && c.kind === "number" && (
            <p className="ov-say">
              {n.low + n.high > 0 ? t("ov.outliers", share((n.low + n.high) / Math.max(1, c.n)), int(n.low), int(n.high)) : t("ov.noOutliers")}
            </p>
          )}
          {notes.map((x, i) => (
            <p key={i} className="ov-say noted">{x}</p>
          ))}
          {shown && (c.top?.length ?? 0) > 0 && <Tops c={c} most={6} />}
        </div>
        <dl className="ov-facts">
          {facts.map(([k, v], i) => (
            <div key={i}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
          {!whole && exact && (
            <>
              <div className="ov-facts-head">{t("ov.wholeFile")}</div>
              {(
                [
                  ["min", exact.min],
                  ["max", exact.max],
                  ["mean", exact.mean],
                  ["sd", exact.std],
                ] as [string, string | null][]
              )
                .filter(([, v]) => v !== null && c.kind === "number")
                .map(([k, v]) => (
                  <div key={k}>
                    <dt>{t("ov.stat", k)}</dt>
                    <dd>{num(Number(v))}</dd>
                  </div>
                ))}
              {exact.nullPercentage !== null && (
                <div>
                  <dt>{t("ov.stat", "missing")}</dt>
                  <dd>{share(Number(exact.nullPercentage) / 100)}</dd>
                </div>
              )}
            </>
          )}
        </dl>
      </div>
    </div>
  );
}

/** A grid of cells, darker for more: columns down the side, stretches of time across. */
function Absent({ o }: { o: Overview }) {
  const a = o.absent!;
  const k = a.rows.length;
  return (
    <div className="ov-absent">
      {a.columns.map((c, r) => (
        <div key={c} className="ov-absent-row">
          <span className="mono ov-absent-name" title={o.columns[c].name}>{o.columns[c].name}</span>
          <svg viewBox={`0 0 ${k} 1`} preserveAspectRatio="none" role="img" aria-label={o.columns[c].name}>
            {a.share[r].map((s, i) =>
              s === null ? null : (
                <rect key={i} x={i} y={0} width={1.02} height={1} className="ov-cell" style={{ fillOpacity: 0.06 + s * 0.94 }} data-tip={`${o.columns[c].name} · ${stretch(a.by, a.step, a.start, i)}\n${t("ov.missing", share(s))}`} />
              ),
            )}
          </svg>
        </div>
      ))}
      <div className="ov-absent-row">
        <span />
        <div className="ov-axis">
          <span>{stretch(a.by, a.step, a.start, 0)}</span>
          <span>{stretch(a.by, a.step, a.start, k - 1)}</span>
        </div>
      </div>
    </div>
  );
}

function Related({ o }: { o: Overview }) {
  const [ranks, setRanks] = useState(false);
  const r = o.related;
  if (!r)
    return (
      <>
        <h3>{t("ov.relatedHead")}</h3>
        <p className="muted">{t("ov.relatedNone")}</p>
      </>
    );
  const k = r.columns.length;
  const m = ranks ? r.spearman : r.pearson;
  const names = r.columns.map((i) => o.columns[i].name);
  const pairs: [number, number, number][] = [];
  for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) if (m[a * k + b] !== null) pairs.push([a, b, m[a * k + b]!]);
  pairs.sort((x, y) => Math.abs(y[2]) - Math.abs(x[2]));
  const size = Math.max(10, Math.min(36, Math.floor(440 / k)));
  return (
    <>
      <div className="ov-row">
        <h3>{t("ov.relatedHead")}</h3>
        <span className="ov-spring" />
        <span className="segmented-control" role="radiogroup">
          <button type="button" role="radio" aria-checked={!ranks} className={ranks ? "" : "on"} onClick={() => setRanks(false)}>{t("ov.pearson")}</button>
          <button type="button" role="radio" aria-checked={ranks} className={ranks ? "on" : ""} onClick={() => setRanks(true)}>{t("ov.spearman")}</button>
        </span>
      </div>
      <p className="muted">{t("ov.relatedHint")}{r.more > 0 ? ` ${t("ov.relatedMore", r.more)}` : ""}</p>
      <div className="ov-related">
        <div className="ov-panel">
        <h4>{t(ranks ? "ov.spearman" : "ov.pearson")}</h4>
        <div className="ov-matrix" style={{ gridTemplateColumns: `minmax(60px, 140px) repeat(${k}, ${size}px)` }}>
          {names.map((name, a) => (
            <div key={a} className="ov-matrix-row">
              <span className="mono ov-matrix-name" title={name}>{name}</span>
              {names.map((other, b) => {
                const v = m[a * k + b];
                return (
                  <span
                    key={b}
                    className={v === null ? "ov-corr none" : v < 0 ? "ov-corr neg" : "ov-corr"}
                    style={{ height: size, ["--strength" as string]: `${Math.round(Math.abs(v ?? 0) * 100)}%` }}
                    data-tip={a === b ? name : `${name} × ${other}\n${v === null ? "–" : corr(v)}`}
                  >
                    {size >= 26 && v !== null && a !== b ? corr(v).replace(/^(-?)0/, "$1") : ""}
                  </span>
                );
              })}
            </div>
          ))}
          <div className="ov-legend">
            <span><i className="ov-corr neg" style={{ ["--strength" as string]: "100%" }} /> {t("ov.negative")}</span>
            <span><i className="ov-corr" style={{ ["--strength" as string]: "100%" }} /> {t("ov.positive")}</span>
          </div>
        </div>
        </div>
        <div className="ov-pairs ov-panel">
          <h4>{t("ov.strongest")}</h4>
          {pairs.slice(0, 10).map(([a, b, v]) => (
            <div key={`${a}-${b}`} className="ov-pair">
              <span className="mono" title={`${names[a]} × ${names[b]}`}>{names[a]} × {names[b]}</span>
              <span className={v < 0 ? "ov-meter neg" : "ov-meter"}><i style={{ width: `${Math.abs(v) * 100}%` }} /></span>
              <span className="ov-top-n">{corr(v)}</span>
            </div>
          ))}
        </div>
      </div>
    </>
  );
}

function Tile({ name, value, hint }: { name: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="ov-tile">
      <span className="ov-tile-name">{name}</span>
      <span className="ov-tile-value">{value}</span>
      {hint && <span className="ov-tile-hint">{hint}</span>}
    </div>
  );
}

function Panel({ path, o }: { path: string; o: Overview }) {
  const [p, setP] = useState<OvPanel | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { id, time } = o.keys;
  useEffect(() => {
    if (!time) return;
    let live = true;
    setP(null);
    setError(null);
    datasetPanel(path, id, time)
      .then((x) => live && setP(x))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [path, id, time]);
  if (!time) return <p className="muted">{t("ov.noTime")}</p>;
  if (error) return <p className="ov-say error">{error}</p>;
  if (!p) return <p className="muted ov-working">{t("ov.panelWorking")}</p>;
  const when = (k: number) => stretch(p.by, p.every, p.start, k);
  return (
    <div data-panel>
      <div className="ov-tiles">
        {id && <Tile name={t("ov.entities")} value={`${int(p.entities)}${p.entitiesMore ? "+" : ""}`} />}
        <Tile name={t("ov.periods")} value={int(p.periods)} hint={t("ov.step", p.step)} />
        <Tile name={t("ov.covers")} value={<span className="ov-small">{t("ov.range", p.first, p.last)}</span>} />
        {id && <Tile name={t("ov.perEntity")} value={num(p.perEntity[2])} hint={t("ov.range", num(p.perEntity[0]), num(p.perEntity[4]))} />}
        {id && p.withGaps !== undefined && <Tile name={t("ov.inEvery")} value={share(p.complete / Math.max(1, p.entities))} hint={int(p.complete)} />}
        {id && p.withGaps !== undefined && <Tile name={t("ov.withGaps")} value={share(p.withGaps / Math.max(1, p.entities))} hint={int(p.withGaps)} />}
        <Tile name={t("ov.repeatedKeys")} value={int(p.repeated)} />
      </div>
      {p.entitiesMore && <p className="ov-say">{t("ov.entitiesMore")}</p>}
      {p.unkeyed > 0 && <p className="ov-say">{t("ov.unkeyed", int(p.unkeyed))}</p>}
      <div className="ov-charts">
        <figure className="ov-panel">
          <figcaption>{t("ov.rowsOverTime")}</figcaption>
          <Bars counts={p.counts} height={34} wide label={t("ov.rowsOverTime")} tips={(k) => `${when(k)}\n${t("ov.values", int(p.counts[k]))}`} />
          <div className="ov-axis"><span>{when(0)}</span><span>{when(p.counts.length - 1)}</span></div>
        </figure>
        {id && (
          <>
            <figure className="ov-panel">
              <figcaption>{t("ov.entered")}</figcaption>
              <Bars counts={p.entered} height={34} wide label={t("ov.entered")} tips={(k) => `${when(k)}\n${int(p.entered[k])}`} />
              <div className="ov-axis"><span>{when(0)}</span><span>{when(p.entered.length - 1)}</span></div>
            </figure>
            <figure className="ov-panel">
              <figcaption>{t("ov.left")}</figcaption>
              <Bars counts={p.left} height={34} wide label={t("ov.left")} tips={(k) => `${when(k)}\n${int(p.left[k])}`} />
              <div className="ov-axis"><span>{when(0)}</span><span>{when(p.left.length - 1)}</span></div>
            </figure>
            <figure className="ov-panel">
              <figcaption>{t("ov.perEntityHist")}</figcaption>
              <Histogram h={p.perEntityHist} height={34} wide name={t("ov.perEntityHist")} />
            </figure>
          </>
        )}
      </div>
    </div>
  );
}

const KINDS: OvKind[] = ["number", "category", "flag", "time", "id", "text"];
type Order = "file" | "missing" | "skew" | "distinct";
/** Where the choice to read every row of a long file is kept. */
const EVERY = "frds.overview.everyRow";

export default function OverviewView({ info }: { info: DatasetInfo }) {
  const path = info.path;
  const [o, setO] = useState<Overview | null>(null);
  const [error, setError] = useState<string | null>(null);
  // The key asked for; none until the person chooses, when frds looks for one.
  const [key, setKey] = useState<{ id: string; time: string } | null>(null);
  // Whether every row of a long file is read, not some: the person's choice, kept for the next file.
  const [every, setEvery] = useState(() => localStorage.getItem(EVERY) === "1");
  const [busy, setBusy] = useState(false);
  const [most, setMost] = useState(0);
  const [find, setFind] = useState("");
  const [kind, setKind] = useState<OvKind | "">("");
  const [order, setOrder] = useState<Order>("file");
  const [all, setAll] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  const [exact, setExact] = useState<Record<string, ColumnStats>>({});
  const [tip, setTip] = useState<{ text: string; x: number; y: number } | null>(null);
  const detail = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let live = true;
    setError(null);
    setBusy(true);
    datasetOverview(path, key?.id, key?.time, every)
      .then((x) => live && setO(x))
      .catch((e) => live && setError(errorMessage(e)))
      .finally(() => live && setBusy(false));
    return () => {
      live = false;
    };
  }, [path, key, every, most]);

  // The rows read at once is a setting: the overview is worked out again when it is changed, once the typing stops.
  useEffect(() => {
    let wait: ReturnType<typeof setTimeout> | undefined;
    const stop = onSettingsChanged((s) => {
      clearTimeout(wait);
      wait = setTimeout(() => setMost(s.overviewRows), 700);
    });
    return () => {
      clearTimeout(wait);
      stop.then((f) => f());
    };
  }, []);

  // The whole file's own figures, beside those of the rows read.
  const sampled = o !== null && o.how !== "whole";
  useEffect(() => {
    if (!sampled) return;
    let live = true;
    const get = () =>
      columnStats(path)
        .then((s) => live && s && setExact(Object.fromEntries(s.map((c) => [c.name, c]))))
        .catch(() => {});
    get();
    const stop = onStatsReady((p) => p === path && get());
    return () => {
      live = false;
      stop.then((f) => f());
    };
  }, [path, sampled]);

  const flagged = useMemo(() => new Set((o?.notes ?? []).filter((n) => !n.kind.startsWith("key")).flatMap((n) => n.columns)), [o]);
  const shown = useMemo(() => {
    if (!o) return [];
    const f = find.trim().toLowerCase();
    const list = o.columns.filter((c) => (!kind || c.kind === kind) && (!f || c.name.toLowerCase().includes(f) || (c.label ?? "").toLowerCase().includes(f)));
    if (order === "missing") list.sort((a, b) => b.missing - a.missing);
    if (order === "skew") list.sort((a, b) => Math.abs(b.num?.skew ?? 0) - Math.abs(a.num?.skew ?? 0));
    if (order === "distinct") list.sort((a, b) => b.distinct - a.distinct);
    return list;
  }, [o, find, kind, order]);

  const show = (name: string) => {
    setOpen(name);
    requestAnimationFrame(() => detail.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }));
  };

  if (error) return <div className="message error">{error}</div>;
  if (!o) return <div className="message ov-working">{t(every ? "ov.workingEvery" : "ov.working")}</div>;

  const read = Math.max(1, o.read);
  const cells = read * Math.max(1, o.columns.length);
  const column = (name: string) => (
    <button type="button" className="link mono ov-name" onClick={() => show(name)}>{name}</button>
  );
  const say = (n: Overview["notes"][number]) => {
    const v =
      n.value === undefined
        ? ""
        : ["sameAs", "movesWith"].includes(n.kind)
          ? corr(n.value)
          : ["keyRepeats", "rowsRepeat", "infinite"].includes(n.kind)
            ? int(n.value)
            : ["skewedRight", "skewedLeft"].includes(n.kind)
              ? num(n.value)
              : share(n.value);
    return t("ov.note", n.kind, n.columns[0] ? column(n.columns[0]) : null, n.columns[1] ? column(n.columns[1]) : null, v, n.text ?? "");
  };
  const kinds = KINDS.map((k) => [k, o.columns.filter((c) => c.kind === k).length] as const).filter(([, n]) => n > 0);
  const lacking = o.columns.map((c, i) => ({ c, i })).filter((x) => x.c.missing > 0).sort((a, b) => b.c.missing - a.c.missing);
  const together = [...new Set(o.patterns.flatMap((p) => p.columns))].sort((a, b) => a - b).slice(0, 14);
  const opened = open ? o.columns.find((c) => c.name === open) : undefined;
  const cards = all ? shown : shown.slice(0, 48);
  const choose_read = (all: boolean) => {
    localStorage.setItem(EVERY, all ? "1" : "0");
    setEvery(all);
  };
  const choose = (part: "id" | "time", v: string) => setKey({ id: o.keys.id ?? "", time: o.keys.time ?? "", [part]: v });

  return (
    <div
      className="ov"
      onMouseMove={(e) => {
        const el = (e.target as Element).closest?.("[data-tip]");
        setTip(el ? { text: el.getAttribute("data-tip") ?? "", x: e.clientX, y: e.clientY } : null);
      }}
      onMouseLeave={() => setTip(null)}
    >
      <div className="ov-tiles lead">
        <Tile name={t("ov.rows")} value={int(o.rows)} />
        <Tile name={t("ov.columns")} value={int(o.columns.length)} />
        <Tile name={t("ov.missingCells")} value={share(o.missingCells / cells)} />
        <Tile name={t("ov.completeRows")} value={share(o.completeRows / read)} />
        <Tile name={t("ov.repeatedRows")} value={int(o.repeatedRows)} />
      </div>
      <div className="ov-read muted">
        <span>
          {o.sampled > 0
            ? t("ov.readEvery", int(o.read), int(o.sampled))
            : o.how === "whole"
              ? t("ov.readWhole", int(o.read))
              : t(o.how === "blocks" ? "ov.readBlocks" : "ov.readFirst", int(o.read), int(o.rows))}
        </span>
        {(o.how !== "whole" || o.sampled > 0) && (
          <span className="segmented-control" role="radiogroup" aria-label={t("ov.readChoice")} data-read={every ? "every" : "some"}>
            <button type="button" role="radio" aria-checked={!every} className={every ? "" : "on"} onClick={() => choose_read(false)}>{t("ov.readSome")}</button>
            <button type="button" role="radio" aria-checked={every} className={every ? "on" : ""} onClick={() => choose_read(true)}>{t("ov.readAll")}</button>
          </span>
        )}
        {busy && <span className="ov-working">{t(every ? "ov.workingEvery" : "ov.working")}</span>}
      </div>

      <section data-section="notes">
        <h3>{t("ov.notes")}</h3>
        {o.notes.length === 0 ? (
          <p className="muted">{t("ov.notesNone")}</p>
        ) : (
          <ul className="ov-notes">
            {o.notes.map((n, i) => (
              <li key={i} data-note={n.kind}>{say(n)}</li>
            ))}
          </ul>
        )}
      </section>

      <section data-section="columns">
        <div className="ov-row">
          <h3>{t("ov.columnsHead")}</h3>
          <span className="ov-spring" />
          <input className="search" placeholder={t("ov.find")} value={find} onChange={(e) => setFind(e.target.value)} spellCheck={false} />
          <select value={kind} onChange={(e) => setKind(e.target.value as OvKind | "")} aria-label={t("ov.allKinds")}>
            <option value="">{t("ov.allKinds")}</option>
            {kinds.map(([k, n]) => (
              <option key={k} value={k}>{t("ov.kind", k)} ({n})</option>
            ))}
          </select>
          <select value={order} onChange={(e) => setOrder(e.target.value as Order)} aria-label={t("ov.sort")}>
            <option value="file">{t("ov.sortFile")}</option>
            <option value="missing">{t("ov.sortMissing")}</option>
            <option value="skew">{t("ov.sortSkew")}</option>
            <option value="distinct">{t("ov.sortDistinct")}</option>
          </select>
        </div>
        <div ref={detail}>
          {opened && (
            <Detail
              key={opened.name}
              c={opened}
              read={read}
              whole={!sampled}
              exact={exact[opened.name]}
              notes={o.notes.filter((n) => !n.kind.startsWith("key") && n.columns.includes(opened.name)).map(say)}
              onClose={() => setOpen(null)}
            />
          )}
        </div>
        {shown.length === 0 && <p className="muted">{t("ov.noColumns")}</p>}
        <div className="ov-cards">
          {cards.map((c) => (
            <Card key={c.name} c={c} read={read} flagged={flagged.has(c.name)} open={open === c.name} onOpen={() => (open === c.name ? setOpen(null) : show(c.name))} />
          ))}
        </div>
        {!all && shown.length > cards.length && (
          <button type="button" className="link" onClick={() => setAll(true)}>{t("ov.showAll", shown.length)}</button>
        )}
      </section>

      <section data-section="missing">
        <h3>{t("ov.missingHead")}</h3>
        {lacking.length === 0 ? (
          <p className="muted">{t("ov.noneMissing")}</p>
        ) : (
          <div className="ov-missing">
            <div className="ov-panel">
              <h4>{t("ov.byColumn")}</h4>
              {lacking.slice(0, 16).map(({ c }) => (
                <div key={c.name} className="ov-pair" data-tip={`${c.name}\n${t("ov.values", int(c.missing))} · ${share(c.missing / read)}`}>
                  {column(c.name)}
                  <span className="ov-meter gone"><i style={{ width: `${(c.missing / read) * 100}%` }} /></span>
                  <span className="ov-top-n">{share(c.missing / read)}</span>
                </div>
              ))}
              {lacking.length > 16 && <p className="muted">{t("ov.moreColumns", lacking.length - 16)}</p>}
            </div>
            {o.patterns.length > 0 && together.length > 1 && (
              <div className="ov-panel">
                <h4>{t("ov.together")}</h4>
                <p className="muted">{t("ov.togetherHint")}</p>
                <table className="ov-patterns">
                  <thead>
                    <tr>
                      {together.map((i) => (
                        <th key={i}><span className="mono" title={o.columns[i].name}>{o.columns[i].name}</span></th>
                      ))}
                      <th />
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {o.patterns.slice(0, 8).map((p, r) => (
                      <tr key={r} data-tip={`${p.columns.map((i) => o.columns[i].name).join(", ")}\n${t("ov.values", int(p.rows))} · ${share(p.rows / read)}`}>
                        {together.map((i) => (
                          <td key={i}><i className={p.columns.includes(i) ? "ov-dot on" : "ov-dot"} /></td>
                        ))}
                        <td className="ov-patterns-bar"><span className="ov-meter gone"><i style={{ width: `${(p.rows / read) * 100}%` }} /></span></td>
                        <td className="ov-top-n">{share(p.rows / read)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {o.absent && o.keys.time && (
              <div className="ov-panel ov-missing-wide">
                <h4>{t("ov.absentOverTime", o.keys.time)}</h4>
                <p className="muted">{t("ov.absentHint")}</p>
                <Absent o={o} />
              </div>
            )}
          </div>
        )}
      </section>

      <section data-section="related">
        <Related o={o} />
      </section>

      <section data-section="time">
        <div className="ov-row">
          <h3>{t("ov.timeHead")}</h3>
          <span className="ov-spring" />
          <label>
            {t("ov.entity")}{" "}
            <select value={o.keys.id ?? ""} onChange={(e) => choose("id", e.target.value)} data-key="id">
              <option value="">{t("ov.none")}</option>
              {o.columns.map((c) => (
                <option key={c.name} value={c.name}>{c.name}</option>
              ))}
            </select>
          </label>
          <label>
            {t("ov.time")}{" "}
            <select value={o.keys.time ?? ""} onChange={(e) => choose("time", e.target.value)} data-key="time">
              <option value="">{t("ov.none")}</option>
              {o.columns.filter((c) => c.num || c.kind === "time").map((c) => (
                <option key={c.name} value={c.name}>{c.name}</option>
              ))}
            </select>
          </label>
        </div>
        {o.keys.guessed && o.keys.time && <p className="muted">{t("ov.guessed")}</p>}
        <Panel path={path} o={o} />
      </section>

      {tip && (
        <div className="ov-tip" style={{ left: Math.min(tip.x + 12, window.innerWidth - 260), top: tip.y + 14 }}>
          {tip.text.split("\n").map((line, i) => (i === 0 ? <strong key={i}>{line}</strong> : <span key={i}>{line}</span>))}
        </div>
      )}
    </div>
  );
}
