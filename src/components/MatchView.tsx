// Match: links the records of one dataset (firms, people, products...) to
// those of another. One screen sets it up: the two tables, what to compare,
// the key shown beside each match, other tables that help, and options
// (closed). The result: how sure each link is (the legend filters the
// list), records to check one key press each (each answer teaches the
// engine), and saving. The setup stays as it was set; answers carry over.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import type { MatchBand, MatchCardinality, MatchColumn, MatchPlan, MatchQuestion, MatchRow, MatchRule, MatchSetup, MatchSummary } from "../api";
import { formatNumber, t } from "../i18n";
import { PATH_DRAG } from "../shell/TabBar";
import PickerTree from "./PickerTree";

const PAGE = 200;
/** Records asked about in one round of checking. */
const ROUND = 10;

type Stage = { kind: "setup" } | { kind: "running"; started: number } | { kind: "results" };

/** How the match is set up, as the page holds it. */
interface Settings {
  /** The columns of names; null lets Match choose. */
  names: [string, string] | null;
  /** The key columns; null until the person chooses (Match proposes a known ID). */
  keys: [string | null, string | null] | null;
  /** Pairs to compare besides the names; null lets Match find them. */
  fields: [string, string][] | null;
  helpers: string[];
  off: string[];
  cardinality: MatchCardinality;
  rules: Partial<Record<MatchRule, boolean>>;
}

const FRESH: Settings = { names: null, keys: null, fields: null, helpers: [], off: [], cardinality: "many-to-one", rules: {} };

const pct = (p: number | null) => (p == null ? "" : `${Math.round(p * 100)}%`);
const isData = (path: string) => api.kindOf(path) === "data";

export default function MatchView({ start }: { start: string | null }) {
  const [files, setFiles] = useState<[string | null, string | null]>([start, null]);
  const [settings, setSettings] = useState<Settings>(FRESH);
  const [stage, setStage] = useState<Stage>({ kind: "setup" });
  const [summary, setSummary] = useState<MatchSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState<MatchQuestion[] | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [reload, setReload] = useState(0);
  const [band, setBand] = useState<MatchBand | "all">("all");
  const id = summary?.id ?? null;

  // A match closes with its tab.
  const idRef = useRef<number | null>(null);
  idRef.current = id;
  // The keys Match proposes for the files picked, until the person chooses.
  const proposedKeys = useRef<[string | null, string | null]>([null, null]);
  // A match that finishes after its tab closed is closed then.
  const closed = useRef(false);
  useEffect(() => {
    closed.current = false;
    return () => {
      closed.current = true;
      if (idRef.current != null) void api.matchClose(idRef.current);
    };
  }, []);

  const run = useCallback(
    async (a: string, b: string, s: Settings) => {
      setError(null);
      setNotice(null);
      setStage({ kind: "running", started: Date.now() });
      const before = idRef.current;
      // The answers given carry over when the files are the same.
      const same = summary != null && files[0] === a && files[1] === b;
      try {
        const out = await api.matchStart(a, b, { ...s, keys: s.keys ?? proposedKeys.current, answers_from: same ? before : null } satisfies MatchSetup);
        if (closed.current) {
          // The tab's own close let go of `before`, unless the match being replaced was not shown yet.
          void api.matchClose(out.id);
          return;
        }
        if (before != null) void api.matchClose(before);
        setSummary(out);
        setBand("all");
        setReload((n) => n + 1);
        setStage({ kind: "results" });
      } catch (e) {
        setError(String(e));
        setStage({ kind: "setup" });
      }
    },
    [summary, files],
  );

  const rerun = useCallback(
    async (off?: string[], before?: MatchSummary) => {
      if (id == null) return;
      setStage({ kind: "running", started: Date.now() });
      try {
        const s = await api.matchRerun(id, off);
        setSummary(s);
        if (off) setSettings((x) => ({ ...x, off }));
        // Sure counts the model's links only; a match confirmed by hand is sure too.
        if (before) setNotice(t("match.updated", s.answered - before.answered, before.sure + before.confirmed, s.sure + s.confirmed));
        setReload((n) => n + 1);
      } catch (e) {
        setError(String(e));
      }
      setStage({ kind: "results" });
    },
    [id],
  );

  const startChecking = useCallback(
    async (aRow?: number) => {
      if (id == null) return;
      try {
        const qs = aRow == null ? await api.matchAsk(id, ROUND) : [await api.matchAskAbout(id, aRow)];
        if (qs.length === 0) setNotice(t("match.nothingToCheck"));
        else setChecking(qs);
      } catch (e) {
        setError(String(e));
      }
    },
    [id],
  );

  if (stage.kind === "running") return <Running started={stage.started} files={files} />;

  if (stage.kind === "setup" || !summary) {
    return (
      <SetupPage
        files={files}
        setFiles={(f) => {
          // Other files: what was set for the old ones no longer holds, and
          // neither may be one of the tables that help.
          setSettings((s) => ({ ...FRESH, helpers: s.helpers.filter((h) => !f.includes(h)), off: s.off, cardinality: s.cardinality, rules: s.rules }));
          setFiles(f);
        }}
        settings={settings}
        setSettings={setSettings}
        error={error}
        onPlan={(p) => (proposedKeys.current = p ? [keyOf(p.plan.a), keyOf(p.plan.b)] : [null, null])}
        onGo={() => run(files[0]!, files[1]!, settings)}
        onBack={summary ? () => setStage({ kind: "results" }) : null}
      />
    );
  }

  if (checking) {
    return (
      <Checking
        id={summary.id}
        questions={checking}
        onDone={(answered) => {
          setChecking(null);
          if (answered > 0) void rerun(undefined, summary);
        }}
      />
    );
  }

  const off = summary.packs.filter((p) => !p.on).map((p) => p.id);
  const doubtful = summary.likely + summary.unsure;
  return (
    <div className="match-view">
      <div className="match-head">
        <h2>
          {summary.files[0]} <span className="muted">→</span> {summary.files[1]}{" "}
          <span className="match-preview" title={t("match.previewHint")}>
            {t("match.preview")}
          </span>
        </h2>
        <div className="match-actions">
          <button onClick={() => setStage({ kind: "setup" })}>{t("match.changeSetup")}</button>
          <button
            onClick={() => {
              setSettings(FRESH);
              setFiles([null, null]);
              setStage({ kind: "setup" });
            }}
          >
            {t("match.newMatch")}
          </button>
          <SaveButton summary={summary} />
        </div>
      </div>
      <Bands summary={summary} band={band} setBand={setBand} />
      <div className="match-used">
        <div>
          <span className="muted">{t("match.compared")}</span> {summary.compared.join(" · ")}
          {summary.learned.length > 0 && <> · {t("match.learned", summary.learned.join(", "))}</>}
        </div>
        {(summary.helpers.length > 0 || summary.packs.length > 0) && (
          <div className="match-packs">
            <span className="muted">{t("match.helpedBy")}</span>
            {summary.helpers.map((h) => (
              <span key={h} className="match-pill">
                {h}
              </span>
            ))}
            {summary.packs.map((p) => (
              <label key={p.id} className="match-pack-toggle" title={p.description}>
                <input type="checkbox" checked={p.on} onChange={() => rerun(p.on ? [...off, p.id] : off.filter((x) => x !== p.id))} />
                {p.name || t("match.helpers.yourAnswers")}
              </label>
            ))}
          </div>
        )}
      </div>
      {error && <div className="match-error">{error}</div>}
      {notice && <div className="match-notice">{notice}</div>}
      {doubtful > 0 ? (
        <div className="match-teach">
          <div>
            <strong>{summary.answered === 0 ? t("match.teach.first", doubtful) : t("match.teach.more", summary.answered, summary.confirmed)}</strong>
          </div>
          <button className="primary" onClick={() => startChecking()}>
            {t("match.teach.go", ROUND)}
          </button>
        </div>
      ) : (
        <div className="match-allsure">
          {summary.answered === 0 ? t("match.teach.allSure") : t("match.teach.checked", summary.answered, summary.confirmed)}{" "}
          <button className="link-button" onClick={() => startChecking()}>
            {t("match.teach.spot", ROUND)}
          </button>
        </div>
      )}
      <Links id={summary.id} summary={summary} band={band} reload={reload} onCheck={(row) => startChecking(row)} />
      <details className="match-details">
        <summary>{t("match.details")}</summary>
        <ul>
          {summary.report.map((l, i) => (
            <li key={i}>{l}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

// --- Setting a match up ----------------------------------------------------

function SetupPage({
  files,
  setFiles,
  settings,
  setSettings,
  error,
  onPlan,
  onGo,
  onBack,
}: {
  files: [string | null, string | null];
  setFiles: (f: [string | null, string | null]) => void;
  settings: Settings;
  setSettings: (f: (s: Settings) => Settings) => void;
  error: string | null;
  onPlan: (p: MatchPlan | null) => void;
  onGo: () => void;
  onBack: (() => void) | null;
}) {
  const [plan, setPlan] = useState<MatchPlan | null>(null);
  const [planError, setPlanError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [packsChanged, setPacksChanged] = useState(0);
  const same = !!files[0] && files[0] === files[1];
  const both = !!files[0] && !!files[1] && !same;
  const set = (patch: Partial<Settings>) => setSettings((s) => ({ ...s, ...patch }));

  useEffect(() => {
    if (!both) {
      setPlan(null);
      return;
    }
    let live = true;
    setLoading(true);
    setPlanError(null);
    api
      .matchPlan(files[0]!, files[1]!, settings.names)
      .then((p) => live && (setPlan(p), onPlan(p)))
      .catch((e) => live && (setPlan(null), onPlan(null), setPlanError(String(e))))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, [both, files, settings.names, packsChanged]);

  const waiting = !files[0] ? t("match.wait.a") : !files[1] ? t("match.wait.b") : same ? t("match.sameFile") : planError ? " " : loading || !plan ? t("match.reading") : null;
  return (
    <div className="match-view match-setup">
      <div className="match-head">
        <h2>
          {t("match.title")}{" "}
          <span className="match-preview" title={t("match.previewHint")}>
            {t("match.preview")}
          </span>
        </h2>
        {onBack && <button onClick={onBack}>{t("match.backToResults")}</button>}
      </div>
      <div className="match-pick">
        <FileSlot label={t("match.slotA")} path={files[0]} rows={plan?.rows[0]} onPick={(p) => setFiles([p, files[1]])} />
        <div className="match-arrow">→</div>
        <FileSlot label={t("match.slotB")} path={files[1]} rows={plan?.rows[1]} onPick={(p) => setFiles([files[0], p])} />
      </div>

      {both && planError && <div className="match-error">{planError}</div>}
      {both && plan && (
        <div className="match-card">
          <Compare plan={plan} settings={settings} set={set} files={[files[0]!, files[1]!]} />
          <Key plan={plan} settings={settings} set={set} />
          <Helpers plan={plan} files={[files[0]!, files[1]!]} settings={settings} set={set} onPacksChanged={() => setPacksChanged((n) => n + 1)} />
          <Options settings={settings} set={set} />
        </div>
      )}

      {error && <div className="match-error">{error}</div>}
      <div className="match-go">
        <button className="primary match-big" disabled={!!waiting} onClick={onGo}>
          {t("match.go")}
        </button>
        <span className="muted">{waiting ?? t("match.goHint", formatNumber(plan!.rows[0]), formatNumber(plan!.rows[1]))}</span>
      </div>
    </div>
  );
}

/** The key Match proposes: a column of a kind of ID it knows (GVKEY, CUSIP, LEI...). */
const keyOf = (cols: MatchColumn[]) => cols.find((c) => c.kind === "id" && c.meaning)?.name ?? null;

/** A column as a choice: its name and one value as an example, e.g. "conm (e.g. ACME INDUSTRIES INC)". */
const columnLabel = (c: MatchColumn) => {
  const e = c.examples[0];
  return e ? t("match.example", c.name, e.length > 28 ? e.slice(0, 27) + "…" : e) : c.name;
};

function ColumnSelect({ columns, value, onChange, none, name }: { columns: MatchColumn[]; value: string | null; onChange: (v: string | null) => void; none?: string; name: string }) {
  const c = columns.find((x) => x.name === value);
  return (
    <select className="match-select" aria-label={name} value={value ?? ""} title={c ? c.examples.join("\n") : ""} onChange={(e) => onChange(e.target.value || null)}>
      {none !== undefined && <option value="">{none}</option>}
      {columns.map((c) => (
        <option key={c.name} value={c.name}>
          {columnLabel(c)}
        </option>
      ))}
    </select>
  );
}

/** What to compare: the names, and the other pairs of columns, each changeable here. */
function Compare({ plan, settings, set, files }: { plan: MatchPlan; settings: Settings; set: (p: Partial<Settings>) => void; files: [string, string] }) {
  const { a, b } = plan.plan;
  const found: [string, string][] = plan.plan.fields.map((f) => [f.a, f.b]);
  // A side Match found no names for waits for a pick; a pick on one side
  // only is kept here until the other side has one too.
  const [half, setHalf] = useState<[string | null, string | null]>([null, null]);
  const known = settings.names ?? [plan.plan.names[0] != null ? a[plan.plan.names[0]].name : null, plan.plan.names[1] != null ? b[plan.plan.names[1]].name : null];
  const has = (cols: MatchColumn[], v: string | null) => (v != null && cols.some((c) => c.name === v) ? v : null);
  const names: [string | null, string | null] = [known[0] ?? has(a, half[0]), known[1] ?? has(b, half[1])];
  const pairs = settings.fields ?? found;
  const [addA, setAddA] = useState<string | null>(null);
  const [addB, setAddB] = useState<string | null>(null);
  const setName = (k: 0 | 1, v: string | null) => {
    if (!v) return;
    const n: [string | null, string | null] = [names[0], names[1]];
    n[k] = v;
    if (n[0] && n[1]) {
      setHalf([null, null]);
      set({ names: [n[0], n[1]] });
    } else setHalf(n);
  };
  // A pair is added as soon as both of its columns are chosen.
  const add = (x: string | null, y: string | null) => {
    if (x && y) {
      if (!pairs.some(([p, q]) => p === x && q === y)) set({ fields: [...pairs, [x, y]] });
      setAddA(null);
      setAddB(null);
    } else {
      setAddA(x);
      setAddB(y);
    }
  };
  return (
    <div className="match-row match-compare">
      <div className="match-row-label">{t("match.compare")}</div>
      <div className="match-row-body">
        <div className="match-grid">
          <div />
          <div className="match-grid-head">{api.baseName(files[0])}</div>
          <div />
          <div className="match-grid-head">{api.baseName(files[1])}</div>
          <div />

          <div className="match-grid-label">{t("match.names")}</div>
          <ColumnSelect name="names-a" columns={a} value={names[0]} onChange={(v) => setName(0, v)} none={names[0] == null ? t("match.pickColumn") : undefined} />
          <div className="match-grid-arrow">↔</div>
          <ColumnSelect name="names-b" columns={b} value={names[1]} onChange={(v) => setName(1, v)} none={names[1] == null ? t("match.pickColumn") : undefined} />
          <div />

          {pairs.map(([x, y], i) => (
            <Pair
              key={`${x}|${y}`}
              first={i === 0}
              x={x}
              y={y}
              a={a}
              b={b}
              onChange={(p) => set({ fields: pairs.map((q, j) => (j === i ? p : q)) })}
              onRemove={() => set({ fields: pairs.filter((_, j) => j !== i) })}
            />
          ))}

          <div />
          <ColumnSelect name="add-a" columns={a} value={addA} onChange={(v) => add(v, addB)} none={t("match.addPair")} />
          <div className="match-grid-arrow">↔</div>
          <ColumnSelect name="add-b" columns={b} value={addB} onChange={(v) => add(addA, v)} none={t("match.pickColumn")} />
          <div />
        </div>
        <div className="muted match-small match-indent">{t("match.compareHint")}</div>
        {(settings.names != null || settings.fields != null) && (
          <button className="link-button match-reset" onClick={() => set({ names: null, fields: null })}>
            {t("match.pairsReset")}
          </button>
        )}
      </div>
    </div>
  );
}

/** A pair of columns compared besides the names: two selects like the names', and × to leave it out. */
function Pair({ first, x, y, a, b, onChange, onRemove }: { first: boolean; x: string; y: string; a: MatchColumn[]; b: MatchColumn[]; onChange: (p: [string, string]) => void; onRemove: () => void }) {
  return (
    <>
      <div className="match-grid-label">{first ? t("match.also") : ""}</div>
      <ColumnSelect name={`pair-a-${x}`} columns={a} value={x} onChange={(v) => v && onChange([v, y])} />
      <div className="match-grid-arrow">↔</div>
      <ColumnSelect name={`pair-b-${y}`} columns={b} value={y} onChange={(v) => v && onChange([x, v])} />
      <button className="link-button match-x" aria-label={`pair-x-${x}`} title={t("match.pairRemove")} onClick={onRemove}>
        ×
      </button>
    </>
  );
}

/** The key: the ID shown beside each match and saved with it. */
function Key({ plan, settings, set }: { plan: MatchPlan; settings: Settings; set: (p: Partial<Settings>) => void }) {
  const { a, b } = plan.plan;
  const keys: [string | null, string | null] = settings.keys ?? [keyOf(a), keyOf(b)];
  const setKey = (k: 0 | 1, v: string | null) => {
    const next: [string | null, string | null] = [...keys];
    next[k] = v;
    set({ keys: next });
  };
  return (
    <div className="match-row match-key-row">
      <div className="match-row-label">{t("match.ids")}</div>
      <div className="match-row-body">
        <div className="match-grid">
          <div />
          <ColumnSelect name="key-a" columns={a} value={keys[0]} onChange={(v) => setKey(0, v)} none={t("match.noKey")} />
          <div />
          <ColumnSelect name="key-b" columns={b} value={keys[1]} onChange={(v) => setKey(1, v)} none={t("match.noKey")} />
          <div />
        </div>
        <div className="muted match-small match-indent">{t("match.idsHint")}</div>
      </div>
    </div>
  );
}

/** What a table that may help is, in a few words: how it joins the two tables. */
function helperSays(h: { names: string | null; joins: api.MatchHelper["joins"] }, files: [string, string]): { text: string; ok: boolean } {
  const side = (k: 0 | 1) => h.joins.find((j) => j.side === k);
  const [ja, jb] = [side(0), side(1)];
  const name = (k: 0 | 1) => api.baseName(files[k]);
  if (ja && jb) return { text: t("match.helpers.links", name(0), ja.with, name(1), jb.with), ok: true };
  const j = ja ?? jb;
  if (!j) return { text: t("match.helpers.noJoin"), ok: false };
  return { text: h.names ? t("match.helpers.otherNames", name(j.side), j.with) : t("match.helpers.joins", name(j.side), j.with), ok: true };
}

/** One table that helps, the same for one added for this match and one kept for every match. */
function HelperRow({
  name,
  title,
  says,
  on,
  onToggle,
  every,
  onEvery,
}: {
  name: string;
  title: string;
  says: { text: string; ok: boolean };
  on: boolean;
  onToggle: () => void;
  every: boolean | null;
  onEvery: () => void;
}) {
  return (
    <div className="match-helper">
      <label className="match-helper-main" title={title}>
        <input type="checkbox" checked={on} onChange={onToggle} />
        <strong>{name}</strong>
      </label>
      <span className={says.ok ? "muted" : "match-warn"}>{says.text}</span>
      {every !== null && (
        <label className="match-helper-end" title={t("match.helpers.keepHint")}>
          <input type="checkbox" checked={every} onChange={onEvery} />
          {t("match.helpers.everyMatch")}
        </label>
      )}
    </div>
  );
}

/** Other tables: those added for this match, and those kept for every match. */
function Helpers({ plan, files, settings, set, onPacksChanged }: { plan: MatchPlan; files: [string, string]; settings: Settings; set: (p: Partial<Settings>) => void; onPacksChanged: () => void }) {
  const [picking, setPicking] = useState(false);
  const [forget, setForget] = useState<string | null>(null);
  // How each table joins, by the two files it was asked about.
  const [info, setInfo] = useState<Record<string, api.MatchHelper | string>>({});
  const [said, setSaid] = useState<string | null>(null);
  const at = (h: string) => `${files[0]}\u0000${files[1]}\u0000${h}`;
  useEffect(() => {
    for (const h of settings.helpers) {
      if (info[at(h)] !== undefined) continue;
      api
        .matchHelper(files[0], files[1], h)
        .then((x) => setInfo((i) => ({ ...i, [at(h)]: x })))
        .catch((e) => setInfo((i) => ({ ...i, [at(h)]: String(e) })));
    }
  }, [settings.helpers, files]);
  const keep = async (path: string) => {
    setSaid(null);
    try {
      await api.matchPackAdd(path);
      set({ helpers: settings.helpers.filter((x) => x !== path) });
      onPacksChanged();
    } catch (e) {
      setSaid(String(e));
    }
  };
  const fits = plan.packs.filter((p) => !p.unused);
  const unused = plan.packs.filter((p) => p.unused);
  const none = settings.helpers.length === 0 && fits.length === 0;
  return (
    <div className="match-row match-helpers">
      <div className="match-row-label">{t("match.helpers.title")}</div>
      <div className="match-row-body">
        {none && !picking && <div className="muted">{t("match.helpers.hint")}</div>}
        {settings.helpers.map((h) => {
          const x = info[at(h)];
          const says = typeof x === "object" ? helperSays(x, files) : { text: x ?? t("match.reading"), ok: x === undefined };
          return (
            <HelperRow
              key={h}
              name={api.baseName(h)}
              title={h}
              says={says}
              on
              onToggle={() => set({ helpers: settings.helpers.filter((y) => y !== h) })}
              every={typeof x === "object" && x.keepable ? false : null}
              onEvery={() => keep(h)}
            />
          );
        })}
        {fits.map((p) => (
          <div key={p.id}>
            <HelperRow
              name={p.name || t("match.helpers.yourAnswers")}
              title={p.description}
              says={p.connects ? helperSays(p.connects, files) : { text: p.description, ok: true }}
              on={!settings.off.includes(p.id)}
              onToggle={() => set({ off: settings.off.includes(p.id) ? settings.off.filter((x) => x !== p.id) : [...settings.off, p.id] })}
              every
              onEvery={() => setForget(p.id)}
            />
            {forget === p.id && (
              <div className="match-confirm">
                {t("match.helpers.forgetAsk")}
                <button onClick={() => api.matchPackRemove(p.id).then(onPacksChanged).finally(() => setForget(null))}>{t("match.helpers.forget")}</button>
                <button className="link-button" onClick={() => setForget(null)}>
                  {t("match.helpers.cancel")}
                </button>
              </div>
            )}
          </div>
        ))}
        {picking ? (
          <div className="match-slot-tree">
            <PickerTree
              selected={null}
              dim={(p) => !isData(p) || files.includes(p)}
              onPick={(p) => {
                if (!isData(p) || files.includes(p)) return;
                setPicking(false);
                if (!settings.helpers.includes(p)) set({ helpers: [...settings.helpers, p] });
              }}
            />
            <button className="link-button" onClick={() => setPicking(false)}>
              {t("match.helpers.cancel")}
            </button>
          </div>
        ) : (
          <button className="link-button match-add" onClick={() => setPicking(true)}>
            + {t("match.helpers.add")}
          </button>
        )}
        {unused.length > 0 && (
          <div className="muted match-small" title={unused.map((p) => `${p.name || p.description}: ${p.unused}`).join("\n")}>
            {t("match.helpers.unused", unused.length)}
          </div>
        )}
        {said && <div className="match-error">{said}</div>}
      </div>
    </div>
  );
}

const CARDINALITIES: MatchCardinality[] = ["many-to-one", "one-to-one", "many-to-many"];

function Options({ settings, set }: { settings: Settings; set: (p: Partial<Settings>) => void }) {
  const changed = settings.cardinality !== "many-to-one" || Object.values(settings.rules).some((v) => v === false);
  return (
    <details className="match-options" open={changed}>
      <summary>{t("match.options.title")}</summary>
      <div className="match-sub">{t("match.options.links")}</div>
      {CARDINALITIES.map((c) => (
        <label key={c} className="match-option">
          <input type="radio" name="match-cardinality" checked={settings.cardinality === c} onChange={() => set({ cardinality: c })} />
          {t(`match.options.${c}`)}
        </label>
      ))}
      <div className="match-sub">{t("match.options.rules")}</div>
      {api.MATCH_RULES.map((r) => (
        <label key={r} className="match-option">
          <input type="checkbox" checked={settings.rules[r] !== false} onChange={(e) => set({ rules: { ...settings.rules, [r]: e.target.checked } })} />
          {t(`match.rule.${r}`)}
        </label>
      ))}
    </details>
  );
}

function FileSlot({ label, path, rows, onPick }: { label: string; path: string | null; rows?: number; onPick: (p: string) => void }) {
  const [picking, setPicking] = useState(!path);
  const [over, setOver] = useState(false);
  useEffect(() => setPicking(!path), [path]);
  return (
    <div
      className={`match-slot${over ? " over" : ""}`}
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes(PATH_DRAG)) {
          e.preventDefault();
          setOver(true);
        }
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        setOver(false);
        const p = e.dataTransfer.getData(PATH_DRAG);
        if (p && isData(p)) {
          e.preventDefault();
          onPick(p);
        }
      }}
    >
      <div className="match-slot-label">{label}</div>
      {path && !picking ? (
        <div className="match-slot-file">
          <strong title={path}>{api.baseName(path)}</strong>
          {rows != null && <span className="muted">{t("match.rows", formatNumber(rows))}</span>}
          <button className="link-button" onClick={() => setPicking(true)}>
            {t("match.change")}
          </button>
        </div>
      ) : (
        <>
          <div className="match-slot-tree">
            <PickerTree
              selected={path}
              dim={(p) => !isData(p)}
              onPick={(p) => {
                if (!isData(p)) return;
                onPick(p);
                setPicking(false);
              }}
            />
          </div>
        </>
      )}
    </div>
  );
}

function Running({ started, files }: { started: number; files: [string | null, string | null] }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const h = setInterval(() => tick((n) => n + 1), 500);
    return () => clearInterval(h);
  }, []);
  const s = Math.floor((Date.now() - started) / 1000);
  return (
    <div className="match-view match-running">
      <div className="match-spinner" />
      <p>{t("match.running", api.baseName(files[0] ?? ""), api.baseName(files[1] ?? ""))}</p>
      <p className="muted">{t("match.seconds", s)}</p>
    </div>
  );
}

// --- The result ------------------------------------------------------------

const BANDS = ["sure", "likely", "unsure", "unmatched"] as const;

/** How many matched, by how sure; each count filters the list below. */
function Bands({ summary, band, setBand }: { summary: MatchSummary; band: MatchBand | "all"; setBand: (b: MatchBand | "all") => void }) {
  const n = summary.rows[0];
  // Answered records are counted apart from the bands; those matched by hand count as matched.
  const matched = summary.sure + summary.likely + summary.confirmed;
  const filters: MatchBand[] = summary.answered > 0 ? [...BANDS, "checked"] : [...BANDS];
  const count = (b: MatchBand) => (b === "checked" ? summary.answered : summary[b as (typeof BANDS)[number]]);
  return (
    <div className="match-bands">
      <div className="match-big-number">{t("match.matched", formatNumber(matched), formatNumber(n))}</div>
      <div className="match-bar">
        {BANDS.map((b) => {
          const k = summary[b];
          return k > 0 ? <div key={b} className={`match-bar-part ${b}`} style={{ flexGrow: k }} title={`${t(`match.band.${b}`)}: ${formatNumber(k)}`} /> : null;
        })}
      </div>
      <div className="match-legend" role="tablist">
        {filters.map((b) => (
          <button
            key={b}
            role="tab"
            aria-selected={band === b}
            className={`match-filter${band === b ? " on" : ""}`}
            disabled={count(b) === 0 && band !== b}
            title={band === b ? t("match.showAll") : t("match.showOnly", t(`match.band.${b}`))}
            onClick={() => setBand(band === b ? "all" : b)}
          >
            {b === "checked" ? <span className="match-check-mark">✓</span> : <i className={`match-dot ${b}`} />}
            {t(`match.band.${b}`)} <strong>{formatNumber(count(b))}</strong>
            {b !== "checked" && <span className="muted"> {t(`match.bandHint.${b as (typeof BANDS)[number]}`)}</span>}
          </button>
        ))}
        {band !== "all" && (
          <button className="link-button" onClick={() => setBand("all")}>
            {t("match.showAll")}
          </button>
        )}
      </div>
    </div>
  );
}

function Links({ id, summary, band, reload, onCheck }: { id: number; summary: MatchSummary; band: MatchBand | "all"; reload: number; onCheck: (aRow: number) => void }) {
  const [find, setFind] = useState("");
  const [rows, setRows] = useState<MatchRow[]>([]);
  const [total, setTotal] = useState(0);
  const [shown, setShown] = useState(PAGE);
  useEffect(() => setShown(PAGE), [band]);
  useEffect(() => {
    let live = true;
    api.matchLinks(id, band, find, 0, shown).then((p) => {
      if (!live) return;
      setRows(p.rows);
      setTotal(p.total);
    });
    return () => {
      live = false;
    };
  }, [id, band, find, shown, reload]);
  const [ka, kb] = summary.keys;
  return (
    <div className="match-links">
      <div className="match-links-bar">
        <span className="muted match-small">{t("match.clickToCheck")}</span>
        <input className="search" placeholder={t("match.find")} value={find} onChange={(e) => (setFind(e.target.value), setShown(PAGE))} spellCheck={false} />
      </div>
      <div className="match-table">
        <div className="match-tr match-th">
          <span>
            {summary.files[0]} <span className="muted">· {summary.names[0]}</span>
          </span>
          <span>
            {summary.files[1]} <span className="muted">· {summary.names[1]}</span>
          </span>
          <span>{t("match.sureness")}</span>
        </div>
        {rows.map((r) => (
          <div key={r.a_row} className="match-tr match-link" role="button" tabIndex={0} title={t("match.check")} onClick={() => onCheck(r.a_row)} onKeyDown={(e) => e.key === "Enter" && onCheck(r.a_row)}>
            <span title={r.a_name}>
              {r.a_name}
              {ka && r.a_key && <span className="match-key"> {r.a_key}</span>}
            </span>
            <span title={r.b_name ?? ""} className={r.b_name ? "" : "muted"}>
              {r.b_name ?? t("match.noMatch")}
              {kb && r.b_key && <span className="match-key"> {r.b_key}</span>}
            </span>
            <span>
              {r.band === "checked" ? (
                <>
                  <span className="match-check-mark">✓</span> {t("match.band.checked")}
                </>
              ) : (
                <>
                  <i className={`match-dot ${r.band}`} /> {r.band === "unmatched" ? "" : pct(r.probability)}
                </>
              )}
            </span>
          </div>
        ))}
        {rows.length < total && (
          <button className="link-button match-more" onClick={() => setShown((n) => n + PAGE)}>
            {t("match.more", formatNumber(total - rows.length))}
          </button>
        )}
        {total === 0 && <div className="muted match-empty">{t("match.noneHere")}</div>}
      </div>
    </div>
  );
}

/** One record at a time: which of its best candidates is it, or none. One key each. */
function Checking({ id, questions, onDone }: { id: number; questions: MatchQuestion[]; onDone: (answered: number) => void }) {
  const [k, setK] = useState(0);
  // The answer given to each record, by its place in the round.
  const [given, setGiven] = useState<Map<number, number | null>>(new Map());
  const q = questions[k];
  const shown = useMemo(() => q?.candidates.map((c) => c.b_row) ?? [], [q]);

  const advance = useCallback(
    (g: Map<number, number | null>) => {
      if (k + 1 >= questions.length) onDone(g.size);
      else setK(k + 1);
    },
    [k, questions.length, onDone],
  );
  const pick = useCallback(
    async (b: number | null) => {
      await api.matchAnswer(id, q.a_row, shown, b, null, q.drawn);
      const g = new Map(given).set(k, b);
      setGiven(g);
      advance(g);
    },
    [id, q, shown, given, k, advance],
  );

  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      // Not keys typed into a field, keys of a shortcut, or keys pressed while another tab is in front
      // (a tab behind stays mounted, hidden).
      if (e.target instanceof Element && e.target.closest("input, textarea, select, [contenteditable]")) return;
      if (e.ctrlKey || e.metaKey || e.altKey || !root.current?.offsetParent) return;
      const n = Number(e.key);
      if (n >= 1 && n <= q.candidates.length) void pick(q.candidates[n - 1].b_row);
      else if (e.key === "0" || e.key.toLowerCase() === "n") void pick(null);
      else if (e.key.toLowerCase() === "s") advance(given);
      else if (e.key === "Backspace" && k > 0) setK(k - 1);
      else if (e.key === "Escape") onDone(given.size);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [q, pick, advance, given, k, onDone]);

  if (!q) return null;
  const name = (r: [string, string][]) => r[0]?.[1] ?? "";
  const before = given.get(k);
  return (
    <div className="match-view match-checking" ref={root}>
      <div className="match-head">
        <h2>{t("match.checking.title", k + 1, questions.length)}</h2>
        <button onClick={() => onDone(given.size)}>{t("match.checking.stop")}</button>
      </div>
      <div className="match-progress">
        <div style={{ width: `${(k / questions.length) * 100}%` }} />
      </div>
      <div className="match-question">
        <div className="muted">{t("match.checking.which")}</div>
        <div className="match-record yours">
          <div className="match-record-name">{name(q.record)}</div>
          <Fields record={q.record} />
        </div>
      </div>
      <div className="match-candidates">
        {q.candidates.map((c, i) => (
          <button key={c.b_row} className={`match-candidate${before === c.b_row ? " picked" : ""}`} onClick={() => pick(c.b_row)}>
            <div className="match-candidate-top">
              <kbd>{i + 1}</kbd>
              <span className="muted">{t("match.checking.engineSays", pct(c.probability))}</span>
            </div>
            <div className="match-record-name">{name(c.record)}</div>
            <Fields record={c.record} />
            <div className="match-why">
              {c.why.map(([label, level, bits]) => (
                <span key={label} className={`match-chip ${bits > 0 ? "for" : "against"}`} title={t("match.bits", `${bits > 0 ? "+" : ""}${bits.toFixed(1)}`)}>
                  {label}: {level}
                </span>
              ))}
            </div>
          </button>
        ))}
        {q.candidates.length === 0 && <div className="muted">{t("match.checking.noCandidates")}</div>}
      </div>
      <div className="match-answer-row">
        <button className={before === null ? "picked" : ""} onClick={() => pick(null)}>
          <kbd>0</kbd> {t("match.checking.none")}
        </button>
        <button onClick={() => advance(given)}>
          <kbd>S</kbd> {t("match.checking.skip")}
        </button>
        {k > 0 && (
          <button className="link-button" onClick={() => setK(k - 1)}>
            ← {t("match.checking.back")}
          </button>
        )}
        <span className="muted">{t("match.checking.keys")}</span>
      </div>
    </div>
  );
}

function Fields({ record }: { record: [string, string][] }) {
  return (
    <dl className="match-fields">
      {record.slice(1).map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd title={v}>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function SaveButton({ summary }: { summary: MatchSummary }) {
  const [said, setSaid] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const save = async () => {
    setBusy(true);
    try {
      const out = await api.matchSave(summary.id, stem);
      if (!out) {
        setBusy(false);
        return;
      }
      const folder = out[0].replace(/[\\/][^\\/]*$/, "");
      let kept = "";
      if (summary.confirmed > 0) {
        kept = await api.matchRemember(summary.id).then(
          (d) => ` ${t("match.save.kept", d)}`,
          (e) => ` ${String(e)}`,
        );
      }
      setSaid(t("match.save.done", out.map(api.baseName).join(", "), folder) + kept);
      setOpen(false);
    } catch (e) {
      setSaid(String(e));
    }
    setBusy(false);
  };
  const stem = summary.files[0].replace(/\.[^.]+$/, "");
  const files: [string, string][] = [
    [`${stem}_links.csv`, t("match.save.links")],
    [`${stem}_decisions.csv`, t("match.save.decisions")],
    ...(summary.keys[0] && summary.keys[1] ? [[`${stem}_pairs.csv`, t("match.save.pairs")] as [string, string]] : []),
    [`${stem}_match.json`, t("match.save.setup")],
  ];
  return (
    <>
      <button className="primary" disabled={busy} onClick={() => setOpen(!open)}>
        {t("match.save.go")}
      </button>
      {open && (
        <div className="match-save-panel">
          <div>{t("match.save.intro")}</div>
          <ul>
            {files.map(([f, what]) => (
              <li key={f}>
                <strong>{f}</strong> <span className="muted">{what}</span>
              </li>
            ))}
          </ul>
          {summary.confirmed > 0 && <div className="muted">{t("match.save.remember", summary.confirmed)}</div>}
          <div className="match-actions">
            <button className="primary" disabled={busy} onClick={save}>
              {t("match.save.choose")}
            </button>
            <button onClick={() => setOpen(false)}>{t("match.save.cancel")}</button>
          </div>
        </div>
      )}
      {said && <div className="match-notice match-saved">{said}</div>}
    </>
  );
}
