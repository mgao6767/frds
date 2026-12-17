import { useEffect, useRef, useState } from "react";
import { closeDataset, DatasetInfo, errorMessage, querySql, runQuery } from "../api";
import { formatNumber, t } from "../i18n";
import Grid from "./Grid";
import QueryEditor from "./QueryEditor";

const EXAMPLE = "SELECT *\nFROM 'raw/*.csv'\nLIMIT 1000"; // i18n-ignore: SQL is code
const LAST_QUERY = "frds.lastQuery"; // i18n-ignore: a localStorage key

function loadLastQuery(): string | null {
  try {
    return localStorage.getItem(LAST_QUERY);
  } catch {
    return null;
  }
}

interface Props {
  /** SQL to show and run, e.g. from "Query this file". */
  sql?: string | null;
  /** Changes when the same SQL is asked for again. */
  nonce?: number;
  /** False for a tab brought back from the last session: its SQL is shown, not run. */
  run?: boolean;
  /** The dataset looked at last, to suggest a query over it. */
  suggest?: string | null;
}

/** SQL over the files of a project, including joins across files. */
const KEYS = "Ctrl+Enter"; // i18n-ignore: the keys that run a query

export default function QueryView({ sql: asked = null, nonce = 0, run: runAsked = true, suggest = null }: Props) {
  const suggested = suggest ? querySql(suggest) : EXAMPLE;
  const [sql, setSql] = useState(() => asked ?? (suggest ? suggested : (loadLastQuery() ?? EXAMPLE)));
  // A suggestion not yet changed follows the dataset looked at.
  const offered = useRef(asked ? null : sql);
  useEffect(() => {
    if (!suggest || offered.current === null || sql !== offered.current) return;
    offered.current = suggested;
    setSql(suggested);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [suggest]);
  const [result, setResult] = useState<DatasetInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [elapsed, setElapsed] = useState<number | null>(null);
  const resultKey = useRef<string | null>(null);
  /** The latest run asked for; an earlier run's result, or one that comes after the tab closed, is let go. */
  const latest = useRef(0);

  useEffect(
    () => () => {
      latest.current++;
      if (resultKey.current) closeDataset(resultKey.current).catch(() => {});
    },
    [],
  );

  // A query handed in from elsewhere replaces the text and runs.
  useEffect(() => {
    if (!asked) return;
    setSql(asked);
    offered.current = null;
    if (runAsked) run(asked);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asked, nonce]);

  const run = async (text: string = sql) => {
    const mine = ++latest.current;
    setRunning(true);
    setError(null);
    try {
      localStorage.setItem(LAST_QUERY, text);
    } catch {
      // Remembering the query is a convenience only.
    }
    const started = performance.now();
    try {
      const r = await runQuery(text);
      if (mine !== latest.current) {
        closeDataset(r.path).catch(() => {});
        return;
      }
      if (resultKey.current) closeDataset(resultKey.current).catch(() => {});
      resultKey.current = r.path;
      setResult(r);
      setElapsed(performance.now() - started);
    } catch (e) {
      if (mine === latest.current) setError(errorMessage(e));
    } finally {
      if (mine === latest.current) setRunning(false);
    }
  };

  return (
    <div className="query-view">
      <div className="query-editor">
        <QueryEditor value={sql} onChange={setSql} onRun={() => run()} placeholder={suggested} />
        <div className="query-actions">
          <button className="primary" onClick={() => run()} disabled={running} title={KEYS}>
            {running ? t("data.running") : t("data.run")}
          </button>
          <kbd className="muted">{KEYS}</kbd>
        </div>
      </div>
      {error && <div className="banner error">{error}</div>}
      {result && (
        <>
          <div className="data-header">
            <div className="data-title">
              <strong>{t("data.result")}</strong>
              <span className="muted">
                {t("data.rows", formatNumber(result.rowCount))} · {t("data.columns", result.columns.length)}
                {elapsed !== null && ` · ${t("data.milliseconds", Math.round(elapsed))}`}
              </span>
            </div>
          </div>
          <div className="data-body">
            <Grid key={result.path} info={result} />
          </div>
        </>
      )}
    </div>
  );
}
