// Follow: where one value of a column (a firm, a person, a day) is through the project's datasets, inputs before
// what is made from them: how many rows each has, the first and last date among them, and where the value goes
// missing between a dataset and what is made from it. Small datasets are looked in at once, two at a time; large
// ones when asked; those only in the cloud are listed and not read. Reading goes on while another tab is in front,
// until it is stopped, another value is followed or the page is closed. What is followed is kept in the tab
// (follow.ts), so Back, Forward and a restored session bring it back.

import { FormEvent, memo, ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { baseName, errorMessage, formatBytes } from "../api";
import { FollowDataset, FollowFound, followLook, followPlan, followQuery, followStop, parseFollow, typedFollow } from "../follow";
import { formatNumber, t } from "../i18n";
import { FileIcon } from "../icons";
import { filterInTab } from "../plugins/host";
import { useProject } from "../shell/project";
import Waited from "./Waited";

/** Datasets looked in at the same time. */
const AT_ONCE = 2;
/** Above this many column names in all, a list to choose from is filled when it is reached, not when it is drawn. */
const NAMES_DRAWN = 5000;
/** How many values followed before keep what was found, for going back to them. */
const VALUES_KEPT = 10;

const key = (path: string) => path.replace(/\\/g, "/").toLowerCase();

/** One dataset looked in, or about to be. `of` is what was looked in: the column, and the file as it then was. */
interface Look {
  state: "queued" | "looking" | "done" | "failed";
  of: string;
  found?: FollowFound;
  error?: string;
}

/** The project's datasets as asked for, with how often each had changed on disk by then. */
interface Plan {
  column: string;
  datasets: FollowDataset[];
  disk: Record<string, number>;
}

type Choices = Record<string, string>;

/** What is being read, from the first dataset asked for until none is left. */
interface Run {
  since: number;
  done: number;
  all: number;
  /** Bytes, by the files' sizes. */
  doneSize: number;
  size: number;
}

/** Whether the index does not know a dataset's columns: one only in the cloud, or read only when opened. */
const unknown = (d: FollowDataset) => d.columns.length === 0;
/** The column to look in; where the columns are not known, the one followed, which the look itself then finds or not. */
const columnOf = (d: FollowDataset, column: string, choices: Choices) => d.column ?? choices[key(d.path)] ?? (unknown(d) ? column : null);
/** Whether a dataset is looked in only when asked. */
const waits = (d: FollowDataset) => d.large || unknown(d);
const lookOf = (d: FollowDataset, column: string, plan: Plan) => JSON.stringify([column, d.size, plan.disk[d.path.toLowerCase()] ?? 0]);

let lastId = Date.now();

/** Looks for the value in the plan's datasets. New reading begins by itself only while the page is `shown`, and goes
 * on when it no longer is. Another value starts over, or from what was found when it was followed before; a new plan
 * looks again only in what changed. Once stopped, a dataset is read only when asked. */
function useLooks(shown: boolean, plan: Plan | null, choices: Choices, value: string, numeric: boolean) {
  const [looks, setLooks] = useState<ReadonlyMap<string, Look>>(new Map());
  const [run, setRun] = useState<Run | null>(null);
  const [halted, setHalted] = useState(false);
  const [now] = useState(() => ({
    id: 0,
    running: 0,
    on: false,
    halted: false,
    asked: "",
    looks: new Map<string, Look>(),
    queue: [] as string[],
    datasets: new Map<string, FollowDataset>(),
    // Those asked for since nothing was being read, and when that was.
    batch: new Set<string>(),
    since: 0,
    before: new Map<string, Map<string, Look>>(),
  }));
  const given = useRef({ plan, choices, value, numeric });
  given.current = { plan, choices, value, numeric };

  const work = useMemo(() => {
    const publish = () => {
      setLooks(new Map(now.looks));
      setHalted(now.halted);
      if (!now.running && !now.queue.length) return setRun(null);
      const run: Run = { since: now.since, done: 0, all: 0, doneSize: 0, size: 0 };
      for (const k of now.batch) {
        const [look, d] = [now.looks.get(k), now.datasets.get(k)];
        if (!look || !d) continue;
        const done = look.state === "done" || look.state === "failed";
        run.all++;
        run.size += d.size;
        if (done) run.done++;
        if (done) run.doneSize += d.size;
      }
      setRun(run);
    };

    const queue = (d: FollowDataset, of: string) => {
      const k = key(d.path);
      if (!now.running && !now.queue.length) {
        now.batch.clear();
        now.since = Date.now();
      }
      now.batch.add(k);
      now.looks.set(k, { state: "queued", of });
      if (!now.queue.includes(k)) now.queue.push(k);
    };

    /** What to do about a dataset as it is now: nothing where it was looked in as it is. */
    const settle = (d: FollowDataset) => {
      const { plan, choices } = given.current;
      const k = key(d.path);
      const look = now.looks.get(k);
      if (!plan || look?.state === "looking") return;
      const column = columnOf(d, plan.column, choices);
      if (!column || d.cloud) {
        now.looks.delete(k);
        return;
      }
      const of = lookOf(d, column, plan);
      if (look?.of === of) return;
      if (look?.state === "queued" || (!waits(d) && !now.halted)) queue(d, of);
      else now.looks.delete(k);
    };

    const pump = () => {
      while (now.on && now.running < AT_ONCE && now.queue.length) {
        const k = now.queue.shift()!;
        const d = now.datasets.get(k);
        const { plan, choices, value, numeric } = given.current;
        const column = d && plan && columnOf(d, plan.column, choices);
        // Gone from the project, or its column no longer chosen, since it was queued.
        if (!d || !plan || !column || now.looks.get(k)?.state !== "queued") continue;
        const { id } = now;
        const of = lookOf(d, column, plan);
        const ended = (look: Look) => {
          // Stopped since: what it says is of another value, or is read again later.
          if (id !== now.id) return;
          now.running--;
          now.looks.set(k, look);
          const same = now.datasets.get(k);
          // Changed while it was read.
          if (same) settle(same);
          else now.looks.delete(k);
          pump();
          publish();
        };
        now.running++;
        now.looks.set(k, { state: "looking", of });
        followLook(id, d.path, column, value, numeric).then(
          (found) => ended({ state: "done", of, found }),
          (e) => ended({ state: "failed", of, error: errorMessage(e) }),
        );
      }
    };

    /** Stops what is being read, and forgets what waits its turn. What was found stays. */
    const stop = () => {
      if (now.running) followStop(now.id).catch(() => {});
      now.id = ++lastId;
      now.running = 0;
      now.on = false;
      now.queue = [];
      for (const [k, l] of now.looks) if (l.state === "looking" || l.state === "queued") now.looks.delete(k);
    };

    return { publish, queue, settle, pump, stop };
  }, [now]);

  const asked = JSON.stringify([plan?.column ?? "", value, numeric]);
  useEffect(() => {
    if (now.asked !== asked) {
      work.stop();
      if (now.looks.size) {
        now.before.delete(now.asked);
        now.before.set(now.asked, new Map([...now.looks].filter(([, l]) => l.state === "done")));
        if (now.before.size > VALUES_KEPT) now.before.delete(now.before.keys().next().value!);
      }
      now.asked = asked;
      now.halted = false;
      now.looks = new Map(now.before.get(asked));
    }
    now.datasets = new Map((plan?.datasets ?? []).map((d) => [key(d.path), d]));
    for (const [k, l] of now.looks) if (l.state !== "looking" && !now.datasets.has(k)) now.looks.delete(k);
    if (plan) {
      now.on = true;
      if (shown) plan.datasets.forEach(work.settle);
      work.pump();
    } else if (now.on) work.stop();
    work.publish();
  }, [shown, plan, choices, asked, now, work]);
  // The page closed.
  useEffect(() => () => work.stop(), [work]);

  /** Look in these, large or not, and again where it failed. `all`: they are all that is left, so reading is no longer stopped. */
  const look = useCallback(
    (datasets: FollowDataset[], all = false) => {
      const { plan, choices } = given.current;
      if (!plan) return;
      if (all) now.halted = false;
      for (const d of datasets) {
        const column = columnOf(d, plan.column, choices);
        const state = now.looks.get(key(d.path))?.state;
        if (column && !d.cloud && state !== "looking" && state !== "queued") work.queue(d, lookOf(d, column, plan));
      }
      work.pump();
      work.publish();
    },
    [now, work],
  );
  /** Stop reading: the rest waits until it is asked for. */
  const halt = useCallback(() => {
    work.stop();
    now.halted = true;
    now.on = true;
    work.publish();
  }, [now, work]);
  return { looks, look, run, halted, halt };
}

/** A date as a column gives it, without a midnight that says nothing. */
const day = (x: string) => x.replace(/[ T]00:00:00(\.0+)?$/, "");

/** The scripts that make a dataset, each a link that opens it at the line. */
function MadeBy({ madeBy }: { madeBy: FollowDataset["madeBy"] }) {
  const { openFile, show } = useProject();
  // The sentence is the language's own; the links take the place of the mark in it.
  const [before, after] = t("follow.madeBy", "\u0000").split("\u0000");
  return (
    <>
      {before}
      {madeBy.map((m, i) => (
        <span key={`${m.script}:${m.line}`}>
          {i > 0 && t("follow.scriptBetween")}
          <button className="link follow-script" title={show(m.script)} onClick={() => openFile(m.script, { line: m.line })}>
            {t("follow.script", baseName(m.script), formatNumber(m.line, { useGrouping: false }))}
          </button>
        </span>
      ))}
      {after}
    </>
  );
}

interface RowProps {
  d: FollowDataset;
  look: Look | undefined;
  /** The datasets it is made from that have the value, where it has none: the first, and how many more. */
  lostFrom: string | null;
  lostMore: number;
  onLook: (d: FollowDataset[]) => void;
  /** Whether reading was stopped, so that this one waits to be asked for. */
  halted: boolean;
  /** For a dataset without the column: the one chosen instead, and whether the names to choose from are drawn yet. */
  chosen?: string;
  drawNames?: boolean;
  onChoose?: (path: string, column: string) => void;
}

const Row = memo(function Row({ d, look, lostFrom, lostMore, onLook, halted, chosen, drawNames, onChoose }: RowProps) {
  const { openFile, show } = useProject();
  const [reached, setReached] = useState(false);
  const shown = show(d.path);
  const name = baseName(d.path);
  const cut = Math.max(shown.lastIndexOf("/"), shown.lastIndexOf("\\"));
  const folder = cut > 0 ? shown.slice(0, cut) : "";
  const found = look?.state === "done" ? look.found! : null;
  const has = !!found && found.rows > 0;
  const state = d.cloud ? "cloud" : look?.state === "looking" ? "looking" : look?.state === "failed" ? "failed" : found ? (has ? "found" : "none") : "waiting";
  // Without a column there is nothing to look in.
  const idle = !!onChoose && !chosen;
  const canLook = !idle && !d.cloud && (look ? look.state === "failed" : waits(d) || halted);

  let says: ReactNode = null;
  if (d.cloud) says = t("follow.cloud");
  else if (idle) says = null;
  else if (found) says = has ? t("follow.rows", formatNumber(found.rows)) : t("follow.none");
  else if (look?.state === "looking") says = t("follow.looking");
  else if (look?.state === "failed") says = t("follow.unread");
  else says = look || !(waits(d) || halted) ? t("follow.waiting") : t("follow.notRead", formatBytes(d.size));

  const names = chosen && !drawNames && !reached ? [chosen] : drawNames || reached ? d.columns : [];
  const lookIn = (e: React.MouseEvent<HTMLButtonElement>) => {
    // The button goes once it is looked in: the keyboard stays on the row.
    e.currentTarget.closest("[data-follow-path]")?.querySelector("button")?.focus();
    onLook([d]);
  };
  return (
    <li className="follow-row" data-follow-path={d.path} data-state={state} data-rows={found ? found.rows : undefined}>
      <FileIcon name={d.path} />
      <div className="follow-file">
        <div className="follow-name">
          <button className="link follow-open" title={has ? t("follow.openRows") : t("follow.open")} onClick={() => (has ? filterInTab(d.path, found.condition) : openFile(d.path))}>
            {name}
          </button>
          {folder && <span className="muted follow-folder">{folder}</span>}
        </div>
        {onChoose && (
          <select
            className="follow-choose"
            data-follow-choose
            aria-label={t("follow.chooseIn", name)}
            value={chosen ?? ""}
            onPointerEnter={() => setReached(true)}
            onFocus={() => setReached(true)}
            onChange={(e) => onChoose(d.path, e.target.value)}
          >
            <option value="">{t("follow.choose")}</option>
            {names.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        )}
      </div>
      <span className="muted follow-dates">{has && found.time && found.first !== null && found.last !== null && t("follow.dates", found.time, day(found.first), day(found.last))}</span>
      <span className={`follow-rows${has ? "" : " muted"}`}>{says}</span>
      <span className="follow-action">
        {canLook && (
          <button data-follow-look aria-label={look ? t("follow.againIn", name) : t("follow.lookIn", name)} onClick={lookIn}>
            {look ? t("follow.again") : t("follow.look")}
          </button>
        )}
      </span>
      {lostFrom !== null && (
        <div className="follow-note" data-follow-missing>
          {t("follow.missing", show(lostFrom), lostMore)}{d.madeBy.length > 0 && <MadeBy madeBy={d.madeBy} />}
        </div>
      )}
      {look?.state === "failed" && <div className="follow-note error">{look.error}</div>}
    </li>
  );
});

interface Props {
  /** What is followed (`followQuery`), or null for a page with nothing asked yet. */
  query: string | null;
  /** Whether it was asked for: a tab brought back from the last session reads nothing until it is. */
  run: boolean;
  /** Whether the page is in front. It reads only then. */
  shown: boolean;
  indexVersion: number;
  /** Whether the project is being indexed: datasets may be missing from the plan. */
  indexing: boolean;
  /** How often each file changed on disk since frds started, by lower-case path. */
  disk: Record<string, number>;
}

export default function FollowView({ query, run, shown, indexVersion, indexing, disk }: Props) {
  const { openPage, scope } = useProject();
  const followed = useMemo(() => parseFollow(query), [query]);
  const column = followed?.column ?? "";
  const value = followed?.value ?? "";
  const [typed, setTyped] = useState({ column, value });
  const [plan, setPlan] = useState<Plan | null>(null);
  const [error, setError] = useState<string | null>(null);
  // Columns to look in where a dataset has none of the name: kept while the same column is followed.
  const [chosen, setChosen] = useState<{ column: string; by: Choices }>({ column, by: {} });
  const choices = useMemo(() => (chosen.column === column ? chosen.by : {}), [chosen, column]);
  const [open, setOpen] = useState(false);
  const status = useRef<HTMLSpanElement>(null);

  useEffect(() => setTyped({ column, value }), [query, column, value]);

  const changes = useRef(disk);
  changes.current = disk;
  useEffect(() => {
    if (!run || !column) return;
    let live = true;
    followPlan(column)
      .then((p) => {
        if (!live) return;
        setPlan({ column, datasets: p.datasets, disk: changes.current });
        setError(null);
      })
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [run, column, indexVersion, scope]);

  // The plan of another column is not this one's.
  const current = run && plan?.column === column ? plan : null;
  const { looks, look, run: reading, halted, halt } = useLooks(shown, current, choices, value, followed?.numeric ?? false);

  const [withColumn, notKnown, without] = useMemo(() => {
    const all = current?.datasets ?? [];
    return [all.filter((d) => d.column !== null), all.filter(unknown), all.filter((d) => d.column === null && !unknown(d))];
  }, [current]);
  const drawNames = useMemo(() => without.reduce((n, d) => n + d.columns.length, 0) <= NAMES_DRAWN, [without]);

  // Where the value goes missing: none in a dataset, some in one it is made from, both read.
  const lost = useMemo(() => {
    const rows = (path: string) => looks.get(key(path))?.found?.rows;
    const out = new Map<string, { from: string; more: number }>();
    for (const d of current?.datasets ?? []) {
      if (rows(d.path) !== 0) continue;
      const having = d.from.filter((f) => (rows(f) ?? 0) > 0);
      if (having.length) out.set(key(d.path), { from: having[0], more: having.length - 1 });
    }
    return out;
  }, [current, looks]);

  const choose = useCallback(
    (path: string, name: string) =>
      setChosen((c) => {
        const by = c.column === column ? { ...c.by } : {};
        if (name) by[key(path)] = name;
        else delete by[key(path)];
        return { column, by };
      }),
    [column],
  );

  const unread = (current?.datasets ?? []).filter((d) => (d.large || (halted && !unknown(d))) && !d.cloud && columnOf(d, column, choices) && !looks.has(key(d.path)));
  const states = [...looks.values()];
  const unreadSize = formatBytes(unread.reduce((n, d) => n + d.size, 0));
  const read = states.filter((l) => l.state === "done");
  const finds = read.filter((l) => l.found!.rows > 0).length;

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (typed.column.trim() && typed.value) openPage("follow", followQuery(typedFollow(followed, typed.column, typed.value)));
  };

  const row = (d: FollowDataset, other: boolean) => {
    const k = key(d.path);
    const l = lost.get(k);
    return (
      <Row
        key={k}
        d={d}
        look={looks.get(k)}
        lostFrom={l?.from ?? null}
        lostMore={l?.more ?? 0}
        onLook={look}
        halted={halted}
        chosen={other ? choices[k] : undefined}
        drawNames={other ? drawNames : undefined}
        onChoose={other ? choose : undefined}
      />
    );
  };
  const unfolded = open || withColumn.length === 0;

  return (
    <div className="follow-view">
      <div className="data-header follow-head">
        <form className="follow-form" onSubmit={submit}>
          <label>
            {t("follow.column")}
            <input data-follow-column value={typed.column} spellCheck={false} autoComplete="off" onChange={(e) => setTyped({ ...typed, column: e.target.value })} />
          </label>
          <label>
            {t("follow.value")}
            <input data-follow-value value={typed.value} spellCheck={false} autoComplete="off" onChange={(e) => setTyped({ ...typed, value: e.target.value })} />
          </label>
          {followed?.label && typed.value === value && <span className="muted follow-label">{followed.label}</span>}
          <button type="submit" disabled={!typed.column.trim() || !typed.value}>
            {t("follow.go")}
          </button>
        </form>
        {current && current.datasets.length > 0 && (
          <span className="muted" data-follow-have>
            {t("follow.have", withColumn.length, current.datasets.length, formatNumber(withColumn.length), formatNumber(current.datasets.length), column, notKnown.length ? formatNumber(notKnown.length) : null)}
          </span>
        )}
        {current && current.datasets.length > 0 && indexing && <span className="muted">{t("follow.indexing")}</span>}
      </div>
      {current && (
        <div className="follow-bar">
          <span className="follow-status" ref={status} tabIndex={-1}>
            <span role="status">{reading ? t("follow.looking") : read.length > 0 ? t("follow.foundIn", read.length, formatNumber(finds), formatNumber(read.length)) : ""}</span>
            {reading && (
              <>
                <span data-follow-progress>{t("follow.progress", formatNumber(reading.done), formatNumber(reading.all), formatBytes(reading.size))}</span>
                {/* Not where Look in all is, which a click as reading ends would start. */}
                <button
                  data-follow-stop
                  title={t("follow.stopHint")}
                  onClick={() => {
                    // The button goes: the keyboard stays on the bar.
                    status.current?.focus();
                    halt();
                  }}
                >
                  {t("data.stop")}
                </button>
                <Waited since={reading.since} />
              </>
            )}
          </span>
          {unread.length > 0 && (
            <span className="follow-large">
              <span className="muted">{t(halted ? "follow.leftToRead" : "follow.toRead", unread.length, formatNumber(unread.length), unreadSize)}</span>
              <button data-follow-look-all title={t("follow.lookAllHint", unreadSize)} onClick={() => look(unread, true)}>
                {t("follow.lookAll")}
              </button>
            </span>
          )}
          {reading && (
            <span className="follow-done" aria-hidden="true">
              <span style={{ width: `${(100 * reading.doneSize) / Math.max(reading.size, 1)}%` }} />
            </span>
          )}
        </div>
      )}
      {error && <div className="message error">{t("follow.failed", error)}</div>}
      {!followed && <div className="message">{t("follow.emptyText")}</div>}
      {followed && !run && <div className="message">{t("follow.restored")}</div>}
      {followed && run && !current && !error && <div className="message">{t("follow.loading")}</div>}
      {current && (
        <div className="follow-body">
          {/* Nothing is said to be missing while datasets are still being read into the index, or may have the column. */}
          {current.datasets.length === 0 && <p className="muted">{indexing ? t("follow.indexing") : t("follow.noDatasets")}</p>}
          {current.datasets.length > 0 && withColumn.length === 0 && notKnown.length === 0 && !indexing && <p className="muted">{t("follow.noColumn", column)}</p>}
          {withColumn.length > 0 && <ul>{withColumn.map((d) => row(d, false))}</ul>}
          {notKnown.length > 0 && (
            <section className="follow-without" data-follow-unknown>
              <h3>{t("follow.columnsUnknown", formatNumber(notKnown.length))}</h3>
              <ul>{notKnown.map((d) => row(d, false))}</ul>
            </section>
          )}
          {without.length > 0 && (
            <section className="follow-without">
              <h3>
                <button className="follow-fold" data-follow-without aria-expanded={unfolded} disabled={withColumn.length === 0} onClick={() => setOpen(!open)}>
                  <span className="follow-twist" aria-hidden="true" />
                  {t("follow.without", formatNumber(without.length), column)}
                </button>
              </h3>
              {unfolded && (
                <>
                  <p className="muted">{t("follow.withoutHint")}</p>
                  <ul>{without.map((d) => row(d, true))}</ul>
                </>
              )}
            </section>
          )}
        </div>
      )}
    </div>
  );
}
