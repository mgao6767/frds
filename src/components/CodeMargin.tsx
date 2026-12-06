// Data in the margin of a script: beside a line that reads or writes a dataset, its shape;
// beside a line that sets a column, that column as the script saves it. The datasets the script
// saves are read to find which has the column; its statistics are those kept from before, worked
// out at once for a file under the large-file size, or for a larger one when asked.

import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ColumnStats, DataMeta, datasetMeta, errorMessage, FileUse, glanceStats, ScriptLinks } from "../api";
import type { Token } from "../plugins/types";
import { formatNumber, t } from "../i18n";
import { useProject } from "../shell/project";

/** Datasets whose headers a script's margin reads at most. */
const MOST_DATASETS = 40;

type Item =
  | { kind: "dataset"; use: FileUse }
  /** `candidates`: the datasets the script saves, those after the line first (nearest first), then those before. */
  | { kind: "column"; name: string; line: number; candidates: string[] };

/** Where a column was found among the datasets a script saves. */
type Found = { state: "checking" } | { state: "found"; dataset: string } | { state: "none"; checked: string[] } | { state: "unmade" };

const fileName = (p: string) => p.split(/[\\/]/).pop() ?? p;
const num = (v: string | null | undefined) => (v == null || v === "" || isNaN(Number(v)) ? null : Number(v));
/** A number as a person reads it in a glance: few digits. */
const short = (v: string | null | undefined) => {
  const n = num(v);
  if (n === null) return v ?? "";
  const a = Math.abs(n);
  return a !== 0 && (a < 0.001 || a >= 1e6) ? n.toExponential(2) : formatNumber(Number(n.toPrecision(4)));
};

/** What the margin shows, by line. */
function items(links: ScriptLinks): Map<number, Item> {
  const out = new Map<number, Item>();
  const writes = links.writes.filter((u) => u.dataset && u.exists && u.path).sort((a, b) => a.line - b.line);
  for (const u of [...links.reads, ...links.writes]) {
    if (u.dataset && u.exists && u.path) out.set(u.line, { kind: "dataset", use: u });
  }
  // Datasets the script saves that are not there: it has not been run.
  const unmade = links.writes.some((u) => u.dataset && !u.exists);
  for (const d of links.defines) {
    if ((d.kind !== "column" && d.kind !== "change") || out.has(d.line)) continue;
    if (!writes.length && !unmade) continue;
    const after = writes.filter((w) => w.line > d.line).map((w) => w.path!);
    const before = writes.filter((w) => w.line <= d.line).map((w) => w.path!).reverse();
    out.set(d.line, { kind: "column", name: d.name, line: d.line, candidates: [...new Set([...after, ...before])] });
  }
  return out;
}

const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();

/** The dataset a column is saved in: the first candidate whose columns, read from the file, have it. */
function find(item: Extract<Item, { kind: "column" }>, metas: Map<string, DataMeta | null>): Found {
  if (!item.candidates.length) return { state: "unmade" };
  for (const p of item.candidates) {
    const m = metas.get(p);
    if (m === undefined) return { state: "checking" };
    if (m?.variables.some((v) => same(v.name, item.name))) return { state: "found", dataset: p };
  }
  return { state: "none", checked: item.candidates };
}

/** A column a line uses, as the dataset it is read from spells it. */
type Use = { name: string; dataset: string };

/** Lines looked through for the columns they use, at most. */
const MOST_LINES = 20000;
/** Columns a line's chip names before "+n". */
const NAMED = 3;
const WORD = /[\p{L}_][\p{L}\p{N}_]*/gu;
const QUOTED = /^(?:[rbuf]{0,2})(["'`])([\p{L}_][\p{L}\p{N}_]*)\1$/iu;

/** The names a line could use a column by: words in its code, and a whole quoted name (`df["at"]`); not its comments. */
function namesIn(tokens: Token[]): string[] {
  const out: string[] = [];
  for (const t of tokens) {
    if (t.kind === "plain") out.push(...(t.text.match(WORD) ?? []));
    else if (t.kind === "string") {
      const m = QUOTED.exec(t.text.trim());
      if (m) out.push(m[2]);
    }
  }
  return out;
}

/** The columns each line uses, besides lines that read or write a dataset or set a column: names
 * that are columns of the datasets the script reads (the nearest read before the line first), or
 * of the dataset a column the script set earlier is saved in. */
function usesByLine(lines: Token[][], links: ScriptLinks, taken: Map<number, Item>, metas: Map<string, DataMeta | null>, found: Map<number, Found>): Map<number, Use[]> {
  const out = new Map<number, Use[]>();
  const reads = links.reads.filter((u) => u.dataset && u.exists && u.path).sort((a, b) => a.line - b.line);
  // Each dataset's columns by name, and by name in lower case for languages that ignore case.
  const columns = new Map<string, { exact: Set<string>; lower: Map<string, string> }>();
  for (const [p, m] of metas) {
    if (!m) continue;
    columns.set(p, { exact: new Set(m.variables.map((v) => v.name)), lower: new Map(m.variables.map((v) => [v.name.toLowerCase(), v.name])) });
  }
  // Columns the script sets, and where each is saved, from the line it is set on.
  const set: { line: number; lc: string; dataset: string }[] = [];
  taken.forEach((item, line) => {
    const f = found.get(line);
    if (item.kind === "column" && f?.state === "found") set.push({ line, lc: item.name.toLowerCase(), dataset: f.dataset });
  });
  if (!reads.length && !set.length) return out;
  const n = Math.min(lines.length, MOST_LINES);
  for (let i = 0; i < n; i++) {
    const line = i + 1;
    if (taken.has(line)) continue;
    const names = namesIn(lines[i]);
    if (!names.length) continue;
    const order = [...reads.filter((r) => r.line < line).reverse(), ...reads.filter((r) => r.line >= line)].map((r) => r.path!);
    const uses: Use[] = [];
    const seen = new Set<string>();
    for (const w of names) {
      const lc = w.toLowerCase();
      if (seen.has(lc)) continue;
      let use: Use | null = null;
      for (const p of order) {
        const c = columns.get(p);
        if (!c) continue;
        if (c.exact.has(w)) use = { name: w, dataset: p };
        else if (c.lower.has(lc)) use = { name: c.lower.get(lc)!, dataset: p };
        if (use) break;
      }
      if (!use) {
        const s = set.find((x) => x.lc === lc && x.line < line);
        if (s) use = { name: w, dataset: s.dataset };
      }
      if (use) {
        seen.add(lc);
        uses.push(use);
      }
    }
    if (uses.length) out.set(line, uses);
  }
  return out;
}

/** The margin of a script, by line, given its lines as drawn (for the columns each line uses). */
export function useMargin(links: ScriptLinks | null, lines: Token[][] | null): Map<number, ReactNode> {
  const { indexVersion, settings } = useProject();
  // Off in Settings: nothing read, nothing worked out.
  const on = settings.dataInMargin !== false;
  const byLine = useMemo(() => (links && on ? items(links) : new Map<number, Item>()), [links, on]);
  const [metas, setMetas] = useState<Map<string, DataMeta | null>>(new Map());
  const [stats, setStats] = useState<Map<string, ColumnStats[] | null>>(new Map());
  const [working, setWorking] = useState<Set<string>>(new Set());

  // The columns of every dataset the script reads or saves, read from the files.
  useEffect(() => {
    let live = true;
    const paths = [...new Set([...byLine.values()].flatMap((i) => (i.kind === "dataset" ? [i.use.path!] : i.candidates)))].slice(0, MOST_DATASETS);
    for (const p of paths) {
      datasetMeta(p)
        .then((m) => live && setMetas((x) => new Map(x).set(p, m)))
        .catch(() => live && setMetas((x) => new Map(x).set(p, null)));
    }
    return () => {
      live = false;
    };
  }, [byLine, indexVersion]);

  const found = useMemo(() => {
    const out = new Map<number, Found>();
    byLine.forEach((item, line) => item.kind === "column" && out.set(line, find(item, metas)));
    return out;
  }, [byLine, metas]);

  const uses = useMemo(() => (links && lines && on ? usesByLine(lines, links, byLine, metas, found) : new Map<number, Use[]>()), [links, lines, on, byLine, metas, found]);

  // The statistics of the datasets columns are found in: kept ones, or worked out now for a file
  // under the large-file size, one at a time; a larger one waits to be asked.
  // A path holds no "|": the datasets as one string, so the work starts again only when they change.
  const holding = useMemo(
    () => [...new Set([...[...found.values()].flatMap((f) => (f.state === "found" ? [f.dataset] : [])), ...[...uses.values()].flatMap((u) => u.map((x) => x.dataset))])].join("|"),
    [found, uses],
  );
  useEffect(() => {
    let live = true;
    (async () => {
      for (const p of holding ? holding.split("|") : []) {
        if (!live) return;
        setWorking((w) => new Set(w).add(p));
        try {
          const s = await glanceStats(p, "small");
          if (live && s) setStats((x) => new Map(x).set(p, s));
        } catch {
          // Only in the cloud, or unreadable: left to be asked for.
        } finally {
          if (live) {
            setWorking((w) => {
              const n = new Set(w);
              n.delete(p);
              return n;
            });
          }
        }
      }
    })();
    return () => {
      live = false;
    };
  }, [holding, indexVersion]);

  return useMemo(() => {
    const out = new Map<number, ReactNode>();
    byLine.forEach((item, line) => {
      if (item.kind === "dataset") {
        out.set(line, <DatasetChip use={item.use} meta={metas.get(item.use.path!)} />);
        return;
      }
      const f = found.get(line)!;
      const dataset = f.state === "found" ? f.dataset : null;
      out.set(
        line,
        <ColumnChip
          name={item.name}
          found={f}
          meta={dataset ? metas.get(dataset) ?? null : null}
          stats={dataset ? stats.get(dataset) ?? null : null}
          working={!!dataset && working.has(dataset)}
          onStats={(s) => dataset && setStats((x) => new Map(x).set(dataset, s))}
        />,
      );
    });
    uses.forEach((u, line) =>
      out.set(
        line,
        <UsesChip uses={u} metas={metas} stats={stats} working={working} onStats={(p, s) => setStats((x) => new Map(x).set(p, s))} />,
      ),
    );
    return out;
  }, [byLine, metas, stats, found, working, uses]);
}

/** A chip that opens a card when clicked, closed by clicking elsewhere or Escape. */
function Chip({ label, title, className, card: render }: { label: ReactNode; title: string; className: string; card: () => ReactNode }) {
  const [at, setAt] = useState<{ x: number; y: number } | null>(null);
  const me = useRef<HTMLSpanElement>(null);
  const card = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!at) return;
    const close = (e: Event) => {
      if (e instanceof KeyboardEvent && e.key !== "Escape") return;
      if (e instanceof MouseEvent && (card.current?.contains(e.target as Node) || me.current?.contains(e.target as Node))) return;
      setAt(null);
    };
    window.addEventListener("mousedown", close, true);
    window.addEventListener("keydown", close, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("mousedown", close, true);
      window.removeEventListener("keydown", close, true);
      window.removeEventListener("resize", close);
    };
  }, [at]);
  return (
    <span className="line-margin" onClick={(e) => e.stopPropagation()}>
      <span
        ref={me}
        className={`margin-chip ${className}`}
        title={title}
        role="button"
        tabIndex={0}
        onClick={() => {
          const r = me.current!.getBoundingClientRect();
          setAt(at ? null : { x: Math.min(r.right, window.innerWidth - 12), y: r.bottom + 4 });
        }}
      >
        {label}
      </span>
      {/* Over the whole window, not inside its line: later lines' chips would cover it. */}
      {at &&
        createPortal(
          <div ref={card} className="margin-card" style={{ right: window.innerWidth - at.x, top: Math.min(at.y, window.innerHeight - 290) }}>
            {render()}
          </div>,
          document.body,
        )}
    </span>
  );
}

function DatasetChip({ use, meta }: { use: FileUse; meta: DataMeta | null | undefined }) {
  const { openFile, openPage, show } = useProject();
  const path = use.path!;
  const shape =
    meta == null
      ? fileName(path)
      : meta.rows != null
        ? t("files.margin.shape", formatNumber(meta.rows), formatNumber(meta.variables.length))
        : t("files.margin.columns", formatNumber(meta.variables.length));
  return (
    <Chip
      className="dataset"
      label={<>▦ {shape}</>}
      title={t("files.margin.datasetTitle", show(path))}
      card={() => (
        <>
          <span className="margin-card-head">
            <strong>{fileName(path)}</strong>
            <span className="muted">{meta ? [meta.format, meta.rows != null ? t("files.margin.rows", formatNumber(meta.rows)) : null].filter(Boolean).join(" · ") : ""}</span>
          </span>
          {meta === null && <span className="muted">{t("files.margin.unreadable")}</span>}
          {meta && (
            <span className="margin-vars">
              {meta.variables.slice(0, 40).map((v) => (
                <span key={v.name} className="margin-var">
                  <code>{v.name}</code>
                  <span className="muted">{v.label || v.dtype}</span>
                </span>
              ))}
              {meta.variables.length > 40 && <span className="muted">{t("files.margin.more", formatNumber(meta.variables.length - 40))}</span>}
            </span>
          )}
          <span className="margin-actions">
            <button className="link" onClick={() => openFile(path)}>
              {t("files.margin.open")}
            </button>
            <button className="link" onClick={() => openPage("lineage", path)}>
              {t("files.margin.lineage")}
            </button>
          </span>
        </>
      )}
    />
  );
}

/** A column's spread as a boxplot: the middle half as a box, the median as a bar, whiskers to the
 * furthest values within 1.5 times the box's width, and a dot at an end with values beyond, so a
 * long tail does not squeeze the box to nothing. Its five numbers on hovering. */
function Spread({ s, width = 60 }: { s: ColumnStats; width?: number }) {
  const [lo, a, m, b, hi] = [s.min, s.q25, s.q50, s.q75, s.max].map(num);
  if (lo === null || hi === null || a === null || b === null || m === null || hi <= lo) return null;
  const reach = 1.5 * (b - a);
  let from = Math.max(lo, a - reach);
  let to = Math.min(hi, b + reach);
  if (to <= from) [from, to] = [lo, hi];
  const left = lo < from;
  const right = hi > to;
  const h = width > 80 ? 14 : 10;
  const mid = h / 2;
  // Room at each end for the dot of values beyond.
  const x0 = left ? 6 : 2;
  const x1 = width - (right ? 6 : 2);
  const x = (v: number) => x0 + ((Math.min(to, Math.max(from, v)) - from) / (to - from)) * (x1 - x0);
  const title = [
    `${t("files.margin.stat.min")} ${short(s.min)}`,
    `${t("files.margin.stat.q25")} ${short(s.q25)}`,
    `${t("files.margin.stat.median")} ${short(s.q50)}`,
    `${t("files.margin.stat.q75")} ${short(s.q75)}`,
    `${t("files.margin.stat.max")} ${short(s.max)}`,
  ].join(" · ");
  return (
    <svg className="margin-spread" width={width} height={h} role="img" aria-label={title}>
      <title>{title}</title>
      <line x1={x(from)} y1={mid} x2={x(to)} y2={mid} />
      <line x1={x(from)} y1={mid - 2.5} x2={x(from)} y2={mid + 2.5} />
      <line x1={x(to)} y1={mid - 2.5} x2={x(to)} y2={mid + 2.5} />
      <rect x={x(a)} y={1.5} width={Math.max(1.5, x(b) - x(a))} height={h - 3} />
      <line className="median" x1={x(m)} y1={0.5} x2={x(m)} y2={h - 0.5} />
      {left && <circle cx={2} cy={mid} r={1.5} />}
      {right && <circle cx={width - 2} cy={mid} r={1.5} />}
    </svg>
  );
}

function ColumnChip({
  name,
  found,
  meta,
  stats,
  working: auto,
  onStats,
}: {
  name: string;
  found: Found;
  meta: DataMeta | null;
  stats: ColumnStats[] | null;
  /** Statistics being worked out by themselves (a small file). */
  working: boolean;
  onStats: (s: ColumnStats[]) => void;
}) {
  const dataset = found.state === "found" ? found.dataset : null;
  const [asked, setAsked] = useState(false);
  const working = asked || auto;
  const [error, setError] = useState<string | null>(null);
  const v = meta?.variables.find((x) => x.name.toLowerCase() === name.toLowerCase());
  const s = stats?.find((x) => x.name.toLowerCase() === name.toLowerCase());
  const workOut = () => {
    if (!dataset) return;
    setAsked(true);
    setError(null);
    glanceStats(dataset, "any")
      .then((r) => r && onStats(r))
      .catch((e) => setError(errorMessage(e)))
      .finally(() => setAsked(false));
  };
  const label = s ? (
    <>
      <code>{name}</code>
      <Spread s={s} />
      <span>{num(s.q50) !== null ? t("files.margin.median", short(s.q50)) : t("files.margin.distinct", s.approxUnique ?? "?")}</span>
      {num(s.nullPercentage) ? <span className="muted">{t("files.margin.missing", short(s.nullPercentage))}</span> : null}
    </>
  ) : (
    <>
      <code>{name}</code>
      {found.state === "checking" ? (
        <span className="muted">…</span>
      ) : dataset ? (
        <span className="muted">{working ? t("files.margin.working") : `→ ${fileName(dataset)}`}</span>
      ) : (
        <span className="muted">{found.state === "unmade" ? t("files.margin.unmade") : t("files.margin.notSaved")}</span>
      )}
    </>
  );
  return (
    <Chip
      className={`column${found.state === "none" ? " not-saved" : ""}`}
      label={label}
      title={dataset ? t("files.margin.columnTitle", name, fileName(dataset)) : found.state === "none" ? t("files.margin.notSavedTitle", name) : found.state === "unmade" ? t("files.margin.unmadeLong") : name}
      card={() => (
        <>
          <span className="margin-card-head">
            <strong>
              <code>{name}</code>
            </strong>
            <span className="muted">{[v?.dtype, dataset ? t("files.margin.in", fileName(dataset)) : null].filter(Boolean).join(" · ")}</span>
          </span>
          {v?.label && <span>{v.label}</span>}
          {s && (
            <span className="margin-spread-wide">
              <Spread s={s} width={290} />
            </span>
          )}
          {s ? (
            <span className="margin-stats">
              {(
                [
                  ["min", s.min],
                  ["q25", s.q25],
                  ["median", s.q50],
                  ["q75", s.q75],
                  ["max", s.max],
                  ["mean", s.mean],
                  ["sd", s.std],
                  ["missing", s.nullPercentage != null ? `${short(s.nullPercentage)}%` : null],
                  ["distinct", s.approxUnique],
                ] as [string, string | null][]
              )
                .filter(([, x]) => x != null && x !== "")
                .map(([k, x]) => (
                  <span key={k} className="margin-stat">
                    <span className="muted">{t(`files.margin.stat.${k}` as "files.margin.stat.min")}</span>
                    <span>{k === "missing" ? x : short(x)}</span>
                  </span>
                ))}
            </span>
          ) : dataset ? (
            <span className="margin-actions">
              <span className="muted">{working ? t("files.margin.working") : t("files.margin.notWorkedOut")}</span>
              {!working && (
                <button className="link" onClick={workOut}>
                  {t("files.margin.workOut")}
                </button>
              )}
            </span>
          ) : found.state === "unmade" ? (
            <span className="muted">{t("files.margin.unmadeLong")}</span>
          ) : found.state === "none" ? (
            <span className="muted">{t("files.margin.notIn", found.checked.map(fileName).join(", "))}</span>
          ) : (
            <span className="muted">{t("files.margin.checking")}</span>
          )}
          {error && <span className="error">{error}</span>}
        </>
      )}
    />
  );
}

const statOf = (stats: ColumnStats[] | null | undefined, name: string) => stats?.find((x) => same(x.name, name));

/** The columns a line uses: one with its spread and median, several by name; a click gives each. */
function UsesChip({
  uses,
  metas,
  stats,
  working,
  onStats,
}: {
  uses: Use[];
  metas: Map<string, DataMeta | null>;
  stats: Map<string, ColumnStats[] | null>;
  working: Set<string>;
  onStats: (path: string, s: ColumnStats[]) => void;
}) {
  const [asked, setAsked] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  const one = uses.length === 1 ? statOf(stats.get(uses[0].dataset), uses[0].name) : undefined;
  const workOut = (p: string) => {
    setAsked((a) => new Set(a).add(p));
    setError(null);
    glanceStats(p, "any")
      .then((r) => r && onStats(p, r))
      .catch((e) => setError(errorMessage(e)))
      .finally(() =>
        setAsked((a) => {
          const n = new Set(a);
          n.delete(p);
          return n;
        }),
      );
  };
  const label = one ? (
    <>
      <code>{uses[0].name}</code>
      <Spread s={one} />
      <span>{num(one.q50) !== null ? t("files.margin.median", short(one.q50)) : t("files.margin.distinct", one.approxUnique ?? "?")}</span>
    </>
  ) : (
    <>
      <code>{uses.slice(0, NAMED).map((u) => u.name).join(", ")}</code>
      {uses.length > NAMED && <span className="muted">+{formatNumber(uses.length - NAMED)}</span>}
    </>
  );
  const datasets = [...new Set(uses.map((u) => u.dataset))];
  return (
    <Chip
      className="uses"
      label={label}
      title={t("files.margin.usesTitle", uses.map((u) => u.name).join(", "))}
      card={() => (
        <>
          <span className="margin-card-head">
            <strong>{t("files.margin.uses", formatNumber(uses.length))}</strong>
            <span className="muted">{t("files.margin.from", datasets.map(fileName).join(", "))}</span>
          </span>
          <span className="margin-uses">
            {uses.map((u) => {
              const s = statOf(stats.get(u.dataset), u.name);
              const v = metas.get(u.dataset)?.variables.find((x) => same(x.name, u.name));
              return (
                <span key={u.dataset + u.name} className="margin-use">
                  <code>{u.name}</code>
                  <span className="muted margin-use-label">{v?.label || v?.dtype || ""}</span>
                  {s ? (
                    <>
                      <Spread s={s} />
                      <span>{num(s.q50) !== null ? short(s.q50) : t("files.margin.distinct", s.approxUnique ?? "?")}</span>
                      <span className="muted">{num(s.nullPercentage) ? t("files.margin.missing", short(s.nullPercentage)) : ""}</span>
                    </>
                  ) : (
                    <span className="muted margin-use-wait">{working.has(u.dataset) || asked.has(u.dataset) ? t("files.margin.working") : ""}</span>
                  )}
                </span>
              );
            })}
          </span>
          {datasets
            .filter((p) => !stats.get(p) && !working.has(p) && !asked.has(p))
            .map((p) => (
              <span key={p} className="margin-actions">
                <span className="muted">{t("files.margin.notWorkedOutIn", fileName(p))}</span>
                <button className="link" onClick={() => workOut(p)}>
                  {t("files.margin.workOut")}
                </button>
              </span>
            ))}
          {error && <span className="error">{error}</span>}
        </>
      )}
    />
  );
}
