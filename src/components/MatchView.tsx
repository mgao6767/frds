// Match: links the records of one dataset (firms, people, products...) to
// those of another. One page sets it up: the two tables, what to compare
// (the names, keys and other columns, as Match proposes them, each of which
// can be changed), the tables that help, and options; it also says how
// Match works. Then the result: how sure each link is, records to check
// (each answer teaches the engine), and saving. The setup stays as it was
// set, to change and run again; answers carry over.

import { open as openDialog } from "@tauri-apps/plugin-dialog";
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
  const id = summary?.id ?? null;

  // A match closes with its tab.
  const idRef = useRef<number | null>(null);
  idRef.current = id;
  // The keys Match proposes for the files picked, until the person chooses.
  const proposedKeys = useRef<[string | null, string | null]>([null, null]);
  useEffect(() => () => void (idRef.current != null && api.matchClose(idRef.current)), []);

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
        if (before != null) void api.matchClose(before);
        setSummary(out);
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
        if (before) setNotice(t("match.updated", s.answered - before.answered, before.sure, s.sure));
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
          // Other files: what was set for the old ones no longer holds.
          setSettings((s) => ({ ...FRESH, helpers: s.helpers, off: s.off, cardinality: s.cardinality, rules: s.rules }));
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
        reasons={summary.reasons}
        onDone={(answered) => {
          setChecking(null);
          if (answered > 0) void rerun(undefined, summary);
        }}
      />
    );
  }

  const off = summary.packs.filter((p) => !p.on).map((p) => p.id);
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
      <Bands summary={summary} />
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
                {p.id}
              </label>
            ))}
          </div>
        )}
        <details className="match-details">
          <summary>{t("match.details")}</summary>
          <ul>
            {summary.report.map((l, i) => (
              <li key={i}>{l}</li>
            ))}
          </ul>
        </details>
      </div>
      {error && <div className="match-error">{error}</div>}
      {notice && <div className="match-notice">{notice}</div>}
      <div className="match-teach">
        <div>
          <strong>{summary.answered === 0 ? t("match.teach.first") : t("match.teach.more", summary.answered, summary.confirmed)}</strong>
          <div className="muted">{t("match.teach.why")}</div>
        </div>
        <button className="primary" onClick={() => startChecking()}>
          {t("match.teach.go", ROUND)}
        </button>
      </div>
      <Links id={summary.id} summary={summary} reload={reload} onCheck={(row) => startChecking(row)} />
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
  const both = !!files[0] && !!files[1] && files[0] !== files[1];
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
      <p className="match-lede">{t("match.intro")}</p>
      <HowItWorks open={!onBack} />

      <Step n={1} title={t("match.step.tables")}>
        <div className="match-pick">
          <FileSlot label={t("match.slotA")} hint={t("match.slotAHint")} path={files[0]} rows={plan?.rows[0]} onPick={(p) => setFiles([p, files[1]])} />
          <div className="match-arrow">→</div>
          <FileSlot label={t("match.slotB")} hint={t("match.slotBHint")} path={files[1]} rows={plan?.rows[1]} onPick={(p) => setFiles([files[0], p])} />
        </div>
        {files[0] && files[0] === files[1] && <div className="match-error">{t("match.sameFile")}</div>}
      </Step>

      {both && (
        <>
          <Step n={2} title={t("match.step.compare")} hint={t("match.step.compareHint")}>
            {loading && !plan && <div className="muted">{t("match.reading")}</div>}
            {planError && <div className="match-error">{planError}</div>}
            {plan && <Compare plan={plan} settings={settings} set={set} />}
          </Step>
          <Step n={3} title={t("match.step.help")} hint={t("match.step.helpHint")}>
            <Helpers plan={plan} settings={settings} set={set} onPacksChanged={() => setPacksChanged((n) => n + 1)} />
          </Step>
          <Options settings={settings} set={set} />
        </>
      )}

      {error && <div className="match-error">{error}</div>}
      <div className="match-go">
        <button className="primary match-big" disabled={!both || !plan || loading} onClick={onGo}>
          {t("match.go")}
        </button>
        {both && plan && <span className="muted">{t("match.goHint", formatNumber(plan.rows[0]), formatNumber(plan.rows[1]))}</span>}
      </div>
    </div>
  );
}

function Step({ n, title, hint, children }: { n: number; title: string; hint?: string; children: React.ReactNode }) {
  return (
    <section className="match-step">
      <div className="match-step-head">
        <span className="match-step-n">{n}</span>
        <div>
          <h3>{title}</h3>
          {hint && <div className="muted">{hint}</div>}
        </div>
      </div>
      <div className="match-step-body">{children}</div>
    </section>
  );
}

function HowItWorks({ open }: { open: boolean }) {
  return (
    <details className="match-how" open={open}>
      <summary>{t("match.how.title")}</summary>
      <ol>
        {([1, 2, 3, 4] as const).map((k) => (
          <li key={k}>
            <strong>{t(`match.how.${k}.title`)}</strong> {t(`match.how.${k}.text`)}
          </li>
        ))}
      </ol>
    </details>
  );
}

type Way = "exact" | "identifier" | "code" | "ratio" | "text" | "numbers" | "place" | "period";
/** The key Match proposes: a column of a kind of ID it knows (GVKEY, CUSIP, LEI...). */
const keyOf = (cols: MatchColumn[]) => cols.find((c) => c.kind === "id" && c.meaning)?.name ?? null;

const kindOf = (c: MatchColumn) => (c.meaning ? c.meaning.toUpperCase() : t(`match.kind.${c.kind}`));

function ColumnSelect({ columns, value, onChange, none }: { columns: MatchColumn[]; value: string | null; onChange: (v: string | null) => void; none?: string }) {
  return (
    <select value={value ?? ""} onChange={(e) => onChange(e.target.value || null)}>
      {none !== undefined && <option value="">{none}</option>}
      {columns.map((c) => (
        <option key={c.name} value={c.name}>
          {c.name} ({kindOf(c)})
        </option>
      ))}
    </select>
  );
}

function Examples({ columns, name }: { columns: MatchColumn[]; name: string | null }) {
  const c = columns.find((x) => x.name === name);
  if (!c) return <div className="match-examples" />;
  return (
    <div className="match-examples muted" title={c.examples.join("\n")}>
      {c.examples.length ? c.examples.join(" · ") : t("match.noValues")}
    </div>
  );
}

/** What to compare: the names, the keys, and the other pairs of columns. */
function Compare({ plan, settings, set }: { plan: MatchPlan; settings: Settings; set: (p: Partial<Settings>) => void }) {
  const { a, b } = plan.plan;
  const found: [string, string][] = plan.plan.fields.map((f) => [f.a, f.b]);
  const ways = new Map(plan.plan.fields.map((f) => [`${f.a}\u0000${f.b}`, f.kind]));
  const names: [string | null, string | null] = settings.names ?? [plan.plan.names[0] != null ? a[plan.plan.names[0]].name : null, plan.plan.names[1] != null ? b[plan.plan.names[1]].name : null];
  const pairs = settings.fields ?? found;
  const keys: [string | null, string | null] = settings.keys ?? [keyOf(a), keyOf(b)];
  const [addA, setAddA] = useState<string | null>(null);
  const [addB, setAddB] = useState<string | null>(null);
  const setName = (k: 0 | 1, v: string | null) => {
    if (!v) return;
    const n: [string, string] = [names[0] ?? "", names[1] ?? ""];
    n[k] = v;
    set({ names: n });
  };
  const setKey = (k: 0 | 1, v: string | null) => {
    const next: [string | null, string | null] = [...keys];
    next[k] = v;
    set({ keys: next });
  };
  return (
    <div className="match-compare">
      <div className="match-grid">
        <div />
        <div className="match-grid-head">{t("match.slotA")}</div>
        <div />
        <div className="match-grid-head">{t("match.slotB")}</div>

        <div className="match-grid-label">
          <strong>{t("match.names")}</strong>
          <div className="muted">{t("match.namesHint")}</div>
        </div>
        <div>
          <ColumnSelect columns={a} value={names[0]} onChange={(v) => setName(0, v)} />
          <Examples columns={a} name={names[0]} />
        </div>
        <div className="match-grid-arrow">↔</div>
        <div>
          <ColumnSelect columns={b} value={names[1]} onChange={(v) => setName(1, v)} />
          <Examples columns={b} name={names[1]} />
        </div>

        <div className="match-grid-label">
          <strong>{t("match.keys")}</strong>
          <div className="muted">{t("match.keysHint")}</div>
        </div>
        <div>
          <ColumnSelect columns={a} value={keys[0]} onChange={(v) => setKey(0, v)} none={t("match.noKey")} />
          <Examples columns={a} name={keys[0]} />
        </div>
        <div />
        <div>
          <ColumnSelect columns={b} value={keys[1]} onChange={(v) => setKey(1, v)} none={t("match.noKey")} />
          <Examples columns={b} name={keys[1]} />
        </div>
      </div>

      <div className="match-pairs">
        <div className="match-pairs-head">
          <strong>{t("match.alsoCompared")}</strong>
          <span className="muted">{settings.fields ? t("match.pairsYours") : found.length ? t("match.pairsFound") : t("match.pairsNone")}</span>
          {settings.fields && (
            <button className="link-button" onClick={() => set({ fields: null })}>
              {t("match.pairsReset")}
            </button>
          )}
        </div>
        {pairs.map(([x, y]) => {
          const way = ways.get(`${x}\u0000${y}`);
          return (
            <div key={`${x}|${y}`} className="match-pair">
              <span>{x}</span>
              <span className="muted">↔</span>
              <span>{y}</span>
              <span className="muted match-pair-way">{way ? t(`match.way.${way as Way}`) : t("match.way.auto")}</span>
              <button className="link-button" title={t("match.pairRemove")} onClick={() => set({ fields: pairs.filter(([p, q]) => p !== x || q !== y) })}>
                ×
              </button>
            </div>
          );
        })}
        <div className="match-pair match-pair-add">
          <ColumnSelect columns={a} value={addA} onChange={setAddA} none={t("match.pickColumn")} />
          <span className="muted">↔</span>
          <ColumnSelect columns={b} value={addB} onChange={setAddB} none={t("match.pickColumn")} />
          <button
            disabled={!addA || !addB || pairs.some(([p, q]) => p === addA && q === addB)}
            onClick={() => {
              set({ fields: [...pairs, [addA!, addB!]] });
              setAddA(null);
              setAddB(null);
            }}
          >
            {t("match.pairAdd")}
          </button>
        </div>
      </div>
    </div>
  );
}

/** Tables that help: the project's, for this match, and knowledge kept for every match. */
function Helpers({ plan, settings, set, onPacksChanged }: { plan: MatchPlan | null; settings: Settings; set: (p: Partial<Settings>) => void; onPacksChanged: () => void }) {
  const [picking, setPicking] = useState<"helper" | "keep" | null>(null);
  const [confirm, setConfirm] = useState<string | null>(null);
  const [said, setSaid] = useState<string | null>(null);
  const keep = async (path: string) => {
    setPicking(null);
    setSaid(null);
    try {
      const p = await api.matchPackAdd(path);
      setSaid(t("match.knowledge.added", p.description));
      onPacksChanged();
    } catch (e) {
      setSaid(String(e));
    }
  };
  const packs = plan?.packs ?? [];
  return (
    <div className="match-helpers">
      <div className="match-helpers-col">
        <div className="match-sub">
          <strong>{t("match.helpers.thisMatch")}</strong>
          <div className="muted">{t("match.helpers.thisMatchHint")}</div>
        </div>
        {settings.helpers.map((h) => (
          <div key={h} className="match-know">
            <span className="match-kind names">{t("match.helpers.table")}</span>
            <div className="match-know-text">
              <strong title={h}>{api.baseName(h)}</strong>
            </div>
            <button className="link-button" onClick={() => set({ helpers: settings.helpers.filter((x) => x !== h) })}>
              {t("match.helpers.leaveOut")}
            </button>
          </div>
        ))}
        {picking === "helper" ? (
          <div className="match-slot-tree">
            <PickerTree
              selected={null}
              dim={(p) => !isData(p)}
              onPick={(p) => {
                if (!isData(p)) return;
                setPicking(null);
                if (!settings.helpers.includes(p)) set({ helpers: [...settings.helpers, p] });
              }}
            />
          </div>
        ) : (
          <button onClick={() => setPicking("helper")}>{t("match.helpers.add")}</button>
        )}
      </div>

      <div className="match-helpers-col">
        <div className="match-sub">
          <strong>{t("match.knowledge.title")}</strong>
          <div className="muted">{t("match.knowledge.intro")}</div>
        </div>
        {packs.length === 0 && <div className="muted">{t("match.knowledge.none")}</div>}
        {packs.map((p) => {
          const on = !p.unused && !settings.off.includes(p.id);
          return (
            <div key={p.id} className={`match-know${p.unused ? " unused" : ""}`}>
              <input
                type="checkbox"
                checked={on}
                disabled={!!p.unused}
                title={p.unused ? t("match.knowledge.unused", p.unused) : ""}
                onChange={() => set({ off: on ? [...settings.off, p.id] : settings.off.filter((x) => x !== p.id) })}
              />
              <span className={`match-kind ${p.kind}`}>{t(`match.knowledge.kind.${p.kind}`)}</span>
              <div className="match-know-text">
                <strong>{p.id}</strong>
                <div className="muted">{p.unused ? t("match.knowledge.unused", p.unused) : p.description}</div>
              </div>
              {confirm === p.id ? (
                <>
                  <span>{t("match.knowledge.removeSure")}</span>
                  <button
                    onClick={() =>
                      api
                        .matchPackRemove(p.id)
                        .then(onPacksChanged)
                        .finally(() => setConfirm(null))
                    }
                  >
                    {t("match.knowledge.remove")}
                  </button>
                  <button className="link-button" onClick={() => setConfirm(null)}>
                    {t("match.knowledge.keep")}
                  </button>
                </>
              ) : (
                <button className="link-button" onClick={() => setConfirm(p.id)}>
                  {t("match.knowledge.remove")}
                </button>
              )}
            </div>
          );
        })}
        {picking === "keep" ? (
          <div className="match-slot-tree">
            <PickerTree selected={null} dim={(p) => !isData(p)} onPick={(p) => isData(p) && keep(p)} />
          </div>
        ) : (
          <div className="match-row-buttons">
            <button onClick={() => setPicking("keep")}>{t("match.knowledge.fromProject")}</button>
            <button
              onClick={async () => {
                const f = await openDialog({ multiple: false, title: t("match.knowledge.addTitle") });
                if (typeof f === "string") void keep(f);
              }}
            >
              {t("match.knowledge.fromDisk")}
            </button>
          </div>
        )}
        {said && <div className="match-notice">{said}</div>}
        <div className="muted match-small">{t("match.knowledge.memoryHint")}</div>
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
      <div className="match-sub">
        <strong>{t("match.options.links")}</strong>
      </div>
      {CARDINALITIES.map((c) => (
        <label key={c} className="match-option">
          <input type="radio" name="match-cardinality" checked={settings.cardinality === c} onChange={() => set({ cardinality: c })} />
          {t(`match.options.${c}`)}
        </label>
      ))}
      <div className="match-sub">
        <strong>{t("match.options.rules")}</strong>
        <div className="muted">{t("match.options.rulesHint")}</div>
      </div>
      {api.MATCH_RULES.map((r) => (
        <label key={r} className="match-option">
          <input type="checkbox" checked={settings.rules[r] !== false} onChange={(e) => set({ rules: { ...settings.rules, [r]: e.target.checked } })} />
          {t(`match.rule.${r}`)}
        </label>
      ))}
    </details>
  );
}

function FileSlot({ label, hint, path, rows, onPick }: { label: string; hint: string; path: string | null; rows?: number; onPick: (p: string) => void }) {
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
          <div className="muted match-slot-hint">{hint}</div>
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

function Bands({ summary }: { summary: MatchSummary }) {
  const n = summary.rows[0];
  const matched = summary.sure + summary.likely;
  return (
    <div className="match-bands">
      <div className="match-big-number">
        {t("match.matched", formatNumber(matched), formatNumber(n))}
        <span className="muted"> · {t("match.took", summary.seconds.toFixed(1))}</span>
      </div>
      <div className="match-bar">
        {BANDS.map((band) => {
          const k = summary[band];
          return k > 0 ? <div key={band} className={`match-bar-part ${band}`} style={{ flexGrow: k }} title={`${t(`match.band.${band}`)}: ${formatNumber(k)}`} /> : null;
        })}
      </div>
      <div className="match-legend">
        {BANDS.map((band) => (
          <span key={band}>
            <i className={`match-dot ${band}`} />
            {t(`match.band.${band}`)} <strong>{formatNumber(summary[band])}</strong>
            <span className="muted"> {t(`match.bandHint.${band}`)}</span>
          </span>
        ))}
      </div>
    </div>
  );
}

function Links({ id, summary, reload, onCheck }: { id: number; summary: MatchSummary; reload: number; onCheck: (aRow: number) => void }) {
  const [band, setBand] = useState<MatchBand | "all">("all");
  const [find, setFind] = useState("");
  const [rows, setRows] = useState<MatchRow[]>([]);
  const [total, setTotal] = useState(0);
  const [shown, setShown] = useState(PAGE);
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
  const tabs: (MatchBand | "all")[] = ["all", "sure", "likely", "unsure", "unmatched", "checked"];
  const count = (b: MatchBand | "all") => (b === "all" ? summary.rows[0] : b === "checked" ? summary.answered : summary[b]);
  const [ka, kb] = summary.keys;
  return (
    <div className="match-links">
      <div className="match-links-bar">
        <div className="segmented">
          {tabs.map((b) => (
            <button key={b} className={b === band ? "on" : ""} onClick={() => (setBand(b), setShown(PAGE))}>
              {b === "all" ? t("match.all") : t(`match.band.${b}`)} <span className="muted">{formatNumber(count(b))}</span>
            </button>
          ))}
        </div>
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
          <span />
        </div>
        {rows.map((r) => (
          <div key={r.a_row} className="match-tr">
            <span title={r.a_name}>
              {r.a_name}
              {ka && r.a_key && <span className="match-key"> {r.a_key}</span>}
            </span>
            <span title={r.b_name ?? ""} className={r.b_name ? "" : "muted"}>
              {r.b_name ?? t("match.noMatch")}
              {kb && r.b_key && <span className="match-key"> {r.b_key}</span>}
            </span>
            <span>
              <i className={`match-dot ${r.band}`} /> {r.band === "checked" ? t("match.band.checked") : pct(r.probability)}
            </span>
            <span>
              <button className="link-button" onClick={() => onCheck(r.a_row)}>
                {t("match.check")}
              </button>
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

/** One record at a time: which of its best candidates is it, or none. */
function Checking({ id, questions, reasons, onDone }: { id: number; questions: MatchQuestion[]; reasons: string[]; onDone: (answered: number) => void }) {
  const [k, setK] = useState(0);
  const [answered, setAnswered] = useState(0);
  const [picked, setPicked] = useState<number | null | undefined>(undefined);
  const q = questions[k];
  const shown = useMemo(() => q?.candidates.map((c) => c.b_row) ?? [], [q]);

  const next = useCallback(
    async (reason: string | null, pick: number | null | undefined = picked) => {
      if (pick !== undefined) {
        await api.matchAnswer(id, q.a_row, shown, pick, reason, q.drawn);
      }
      const done = answered + (pick !== undefined ? 1 : 0);
      setAnswered(done);
      setPicked(undefined);
      if (k + 1 >= questions.length) onDone(done);
      else setK(k + 1);
    },
    [id, q, shown, picked, answered, k, questions.length, onDone],
  );

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement) return;
      if (picked === undefined) {
        const n = Number(e.key);
        if (n >= 1 && n <= q.candidates.length) setPicked(q.candidates[n - 1].b_row);
        else if (e.key === "0" || e.key.toLowerCase() === "n") setPicked(null);
        else if (e.key.toLowerCase() === "s") void next(null, undefined);
        else if (e.key === "Escape") onDone(answered);
      } else if (e.key === "Enter") void next(null);
      else if (e.key === "Escape") setPicked(undefined);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [q, picked, next, answered, onDone]);

  if (!q) return null;
  const name = (r: [string, string][]) => r[0]?.[1] ?? "";
  return (
    <div className="match-view match-checking">
      <div className="match-head">
        <h2>{t("match.checking.title", k + 1, questions.length)}</h2>
        <button onClick={() => onDone(answered)}>{t("match.checking.stop")}</button>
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
          <button
            key={c.b_row}
            className={`match-candidate${picked === c.b_row ? " picked" : ""}${picked !== undefined && picked !== c.b_row ? " faded" : ""}`}
            onClick={() => setPicked(c.b_row)}
          >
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
      {picked === undefined ? (
        <div className="match-answer-row">
          <button onClick={() => setPicked(null)}>
            <kbd>0</kbd> {t("match.checking.none")}
          </button>
          <button onClick={() => next(null, undefined)}>
            <kbd>S</kbd> {t("match.checking.skip")}
          </button>
          <span className="muted">{t("match.checking.keys")}</span>
        </div>
      ) : (
        <div className="match-reason">
          <span>{picked === null ? t("match.checking.noneWhy") : t("match.checking.why")}</span>
          {picked !== null &&
            reasons.map((r) => (
              <button key={r} className="match-chip" onClick={() => next(r)}>
                {r}
              </button>
            ))}
          <button className="primary" onClick={() => next(null)}>
            {t("match.checking.next")} <kbd>{t("match.enterKey")}</kbd>
          </button>
          <button className="link-button" onClick={() => setPicked(undefined)}>
            {t("match.checking.undo")}
          </button>
        </div>
      )}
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
  const save = async () => {
    setBusy(true);
    try {
      const stem = summary.files[0].replace(/\.[^.]+$/, "");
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
    } catch (e) {
      setSaid(String(e));
    }
    setBusy(false);
  };
  return (
    <>
      <button className="primary" disabled={busy} onClick={save}>
        {t("match.save.go")}
      </button>
      {said && <div className="match-notice match-saved">{said}</div>}
    </>
  );
}
