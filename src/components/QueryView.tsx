import { useEffect, useRef, useState } from "react";
import { closeDataset, DatasetInfo, errorMessage, runQuery } from "../api";
import Grid from "./Grid";

const EXAMPLE = "SELECT *\nFROM 'raw/*.csv'\nLIMIT 1000";
const LAST_QUERY = "frds.lastQuery";

function loadLastQuery(): string {
  try {
    return localStorage.getItem(LAST_QUERY) ?? EXAMPLE;
  } catch {
    return EXAMPLE;
  }
}

interface Props {
  /** SQL to show and run, e.g. from "Query this file". */
  sql?: string | null;
  /** Changes when the same SQL is asked for again. */
  nonce?: number;
}

/** SQL over the files of a project, including joins across files. */
export default function QueryView({ sql: asked = null, nonce = 0 }: Props) {
  const [sql, setSql] = useState(() => asked ?? loadLastQuery());
  const [result, setResult] = useState<DatasetInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [elapsed, setElapsed] = useState<number | null>(null);
  const resultKey = useRef<string | null>(null);

  useEffect(
    () => () => {
      if (resultKey.current) closeDataset(resultKey.current).catch(() => {});
    },
    [],
  );

  // A query handed in from elsewhere replaces the text and runs.
  useEffect(() => {
    if (!asked) return;
    setSql(asked);
    run(asked);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asked, nonce]);

  const run = async (text: string = sql) => {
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
      if (resultKey.current) closeDataset(resultKey.current).catch(() => {});
      resultKey.current = r.path;
      setResult(r);
      setElapsed(performance.now() - started);
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="query-view">
      <div className="query-editor">
        <textarea
          className="mono"
          value={sql}
          onChange={(e) => setSql(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
              e.preventDefault();
              run();
            }
          }}
          spellCheck={false}
        />
        <div className="query-actions">
          <button className="primary" onClick={() => run()} disabled={running}>
            {running ? "Running…" : "Run"}
          </button>
          <span className="muted">
            Ctrl+Enter to run. File names are relative to the project folder; use <code>*</code> to read many files
            at once and <code>JOIN</code> to combine them. Queries only read files.
          </span>
        </div>
      </div>
      {error && <div className="banner error">{error}</div>}
      {result && (
        <>
          <div className="data-header">
            <div className="data-title">
              <strong>Result</strong>
              <span className="muted">
                {result.rowCount.toLocaleString()} rows · {result.columns.length} columns
                {elapsed !== null && ` · ${Math.round(elapsed)} ms`}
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
