// Match: links the firms of one dataset to those of another. Pick the two
// files, press Match, look at what it found, check a few firms (each answer
// teaches the engine), and save. Knowledge (names keyed by an identifier,
// and matches confirmed before) is kept on this computer and joins later
// matches that have the same kind of identifier.

import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "../api";
import type { MatchBand, MatchPack, MatchQuestion, MatchRow, MatchSummary } from "../api";
import { formatNumber, t } from "../i18n";
import { PATH_DRAG } from "../shell/TabBar";
import PickerTree from "./PickerTree";

const PAGE = 200;
/** Firms asked about in one round of checking. */
const ROUND = 10;

type Stage = { kind: "pick" } | { kind: "running"; started: number } | { kind: "results" };

const pct = (p: number | null) => (p == null ? "" : `${Math.round(p * 100)}%`);
const isData = (path: string) => api.kindOf(path) === "data";

export default function MatchView({ start }: { start: string | null }) {
  const [files, setFiles] = useState<[string | null, string | null]>([start, null]);
  const [stage, setStage] = useState<Stage>({ kind: "pick" });
  const [summary, setSummary] = useState<MatchSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [checking, setChecking] = useState<MatchQuestion[] | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [knowledge, setKnowledge] = useState(false);
  const [reload, setReload] = useState(0);
  const id = summary?.id ?? null;

  // A match closes with its tab.
  const idRef = useRef<number | null>(null);
  idRef.current = id;
  useEffect(() => () => void (idRef.current != null && api.matchClose(idRef.current)), []);

  const run = useCallback(async (a: string, b: string, off: string[] = []) => {
    setError(null);
    setNotice(null);
    setStage({ kind: "running", started: Date.now() });
    try {
      if (idRef.current != null) void api.matchClose(idRef.current);
      const s = await api.matchStart(a, b, off);
      setSummary(s);
      setStage({ kind: "results" });
    } catch (e) {
      setError(String(e));
      setStage({ kind: "pick" });
    }
  }, []);

  const rerun = useCallback(
    async (off?: string[], before?: MatchSummary) => {
      if (id == null) return;
      setStage({ kind: "running", started: Date.now() });
      try {
        const s = await api.matchRerun(id, off);
        setSummary(s);
        if (before) setNotice(t("match.updated", s.answered - before.answered, before.sure, s.sure));
        setReload((n) => n + 1);
      } catch (e) {
        setError(String(e));
      }
      setStage({ kind: "results" });
    },
    [id],
  );

  const startChecking = useCallback(async (aRow?: number) => {
    if (id == null) return;
    try {
      const qs = aRow == null ? await api.matchAsk(id, ROUND) : [await api.matchAskAbout(id, aRow)];
      if (qs.length === 0) setNotice(t("match.nothingToCheck"));
      else setChecking(qs);
    } catch (e) {
      setError(String(e));
    }
  }, [id]);

  if (knowledge) return <Knowledge onClose={() => setKnowledge(false)} />;

  if (stage.kind === "running") return <Running started={stage.started} files={files} />;

  if (stage.kind === "pick" || !summary) {
    return (
      <div className="match-view">
        <h2>
          {t("match.title")} <span className="match-preview" title={t("match.previewHint")}>{t("match.preview")}</span>
        </h2>
        <p className="muted">{t("match.intro")}</p>
        <p className="muted match-preview-note">{t("match.previewHint")}</p>
        <div className="match-pick">
          <FileSlot label={t("match.slotA")} hint={t("match.slotAHint")} path={files[0]} onPick={(p) => setFiles([p, files[1]])} />
          <div className="match-arrow">→</div>
          <FileSlot label={t("match.slotB")} hint={t("match.slotBHint")} path={files[1]} onPick={(p) => setFiles([files[0], p])} />
        </div>
        {error && <div className="match-error">{error}</div>}
        <div className="match-go">
          <button className="primary match-big" disabled={!files[0] || !files[1] || files[0] === files[1]} onClick={() => run(files[0]!, files[1]!)}>
            {t("match.go")}
          </button>
          <button className="link-button" onClick={() => setKnowledge(true)}>
            {t("match.knowledge.open")}
          </button>
        </div>
      </div>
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
          <span className="match-preview" title={t("match.previewHint")}>{t("match.preview")}</span>
        </h2>
        <div className="match-actions">
          <button onClick={() => setStage({ kind: "pick" })}>{t("match.newMatch")}</button>
          <button onClick={() => setKnowledge(true)}>{t("match.knowledge.open")}</button>
          <SaveButton summary={summary} />
        </div>
      </div>
      <Bands summary={summary} />
      <p className="muted match-compared">
        {t("match.compared")} {summary.compared.join(" · ")}
        {summary.learned.length > 0 && <> · {t("match.learned", summary.learned.join(", "))}</>}
      </p>
      {summary.packs.length > 0 && (
        <div className="match-packs">
          <span className="muted">{t("match.packsUsed")}</span>
          {summary.packs.map((p) => (
            <label key={p.id} className="match-pack-toggle" title={p.description}>
              <input
                type="checkbox"
                checked={p.on}
                onChange={() => rerun(p.on ? [...off, p.id] : off.filter((x) => x !== p.id))}
              />
              {p.id}
            </label>
          ))}
        </div>
      )}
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

function FileSlot({ label, hint, path, onPick }: { label: string; hint: string; path: string | null; onPick: (p: string) => void }) {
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

const BANDS: { band: "sure" | "likely" | "unsure" | "unmatched"; key: "sure" | "likely" | "unsure" | "unmatched" }[] = [
  { band: "sure", key: "sure" },
  { band: "likely", key: "likely" },
  { band: "unsure", key: "unsure" },
  { band: "unmatched", key: "unmatched" },
];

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
        {BANDS.map(({ band, key }) => {
          const k = summary[key];
          return k > 0 ? <div key={band} className={`match-bar-part ${band}`} style={{ flexGrow: k }} title={`${t(`match.band.${band}`)}: ${formatNumber(k)}`} /> : null;
        })}
      </div>
      <div className="match-legend">
        {BANDS.map(({ band, key }) => (
          <span key={band}>
            <i className={`match-dot ${band}`} />
            {t(`match.band.${band}`)} <strong>{formatNumber(summary[key])}</strong>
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
  const count = (b: MatchBand | "all") =>
    b === "all" ? summary.rows[0] : b === "checked" ? summary.answered : b === "unmatched" ? summary.unmatched : summary[b];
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
          <span>{summary.files[0]}</span>
          <span>{summary.files[1]}</span>
          <span>{t("match.sureness")}</span>
          <span />
        </div>
        {rows.map((r) => (
          <div key={r.a_row} className="match-tr">
            <span title={r.a_name}>{r.a_name}</span>
            <span title={r.b_name ?? ""} className={r.b_name ? "" : "muted"}>
              {r.b_name ?? t("match.noMatch")}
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

/** One firm at a time: which of its best candidates is it, or none. */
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
          <button className={picked === null ? "picked" : ""} onClick={() => setPicked(null)}>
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

/** What Match knows beyond what it ships with: the person's own packs. */
function Knowledge({ onClose }: { onClose: () => void }) {
  const [packs, setPacks] = useState<MatchPack[] | null>(null);
  const [problems, setProblems] = useState<string[]>([]);
  const [said, setSaid] = useState<string | null>(null);
  const [picking, setPicking] = useState(false);
  const [confirm, setConfirm] = useState<string | null>(null);
  const load = useCallback(() => {
    api.matchPacks().then((k) => {
      setPacks(k.packs);
      setProblems(k.problems);
    });
  }, []);
  useEffect(load, [load]);
  const add = async (path: string) => {
    setPicking(false);
    setSaid(null);
    try {
      const p = await api.matchPackAdd(path);
      setSaid(t("match.knowledge.added", p.description));
      load();
    } catch (e) {
      setSaid(String(e));
    }
  };
  return (
    <div className="match-view">
      <div className="match-head">
        <h2>{t("match.knowledge.title")}</h2>
        <button onClick={onClose}>{t("match.knowledge.back")}</button>
      </div>
      <p className="muted">{t("match.knowledge.intro")}</p>
      <div className="match-know-list">
        {packs?.length === 0 && <div className="muted">{t("match.knowledge.none")}</div>}
        {packs?.map((p) => (
          <div key={p.id} className="match-know">
            <span className={`match-kind ${p.kind}`}>{t(`match.knowledge.kind.${p.kind}`)}</span>
            <div className="match-know-text">
              <strong>{p.id}</strong>
              <div className="muted">{p.description}</div>
            </div>
            {confirm === p.id ? (
              <>
                <span>{t("match.knowledge.removeSure")}</span>
                <button onClick={() => api.matchPackRemove(p.id).then(load).finally(() => setConfirm(null))}>{t("match.knowledge.remove")}</button>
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
        ))}
        {problems.map((p) => (
          <div key={p} className="match-error">
            {p}
          </div>
        ))}
      </div>
      <div className="match-know-add">
        <strong>{t("match.knowledge.addTitle")}</strong>
        <div className="muted">{t("match.knowledge.addHint")}</div>
        {picking ? (
          <div className="match-slot-tree">
            <PickerTree selected={null} dim={(p) => !isData(p)} onPick={(p) => isData(p) && add(p)} />
          </div>
        ) : (
          <div className="match-go">
            <button onClick={() => setPicking(true)}>{t("match.knowledge.fromProject")}</button>
            <button
              onClick={async () => {
                const f = await openDialog({ multiple: false, title: t("match.knowledge.addTitle") });
                if (typeof f === "string") void add(f);
              }}
            >
              {t("match.knowledge.fromDisk")}
            </button>
          </div>
        )}
        {said && <div className="match-notice">{said}</div>}
      </div>
      <p className="muted">{t("match.knowledge.memoryHint")}</p>
    </div>
  );
}
