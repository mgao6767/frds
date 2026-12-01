import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import {
  closeDataset,
  datasetEntry,
  Entry,
  errorMessage,
  formatBytes,
  indexFolder,
  IndexProgress,
  IndexSummary,
  launchTarget,
  onIndexProgress,
} from "./api";
import FileTree from "./components/FileTree";
import DataView from "./components/DataView";
import MetaView from "./components/MetaView";
import TextView from "./components/TextView";
import VariableSearch from "./components/VariableSearch";

const LAST_FOLDER = "frds.lastFolder";

function loadLastFolder(): string | null {
  try {
    return localStorage.getItem(LAST_FOLDER);
  } catch {
    return null;
  }
}

type IndexStatus =
  | { state: "running"; progress: IndexProgress | null }
  | { state: "done"; summary: IndexSummary }
  | { state: "failed"; error: string };

function IndexLine({ status }: { status: IndexStatus | null }) {
  if (!status) return null;
  if (status.state === "failed") return <div className="index-line error">Indexing failed: {status.error}</div>;
  if (status.state === "running") {
    const p = status.progress;
    return (
      <div className="index-line muted">
        Indexing{p && p.total > 0 ? ` ${p.done.toLocaleString()} of ${p.total.toLocaleString()} changed files` : "…"}
      </div>
    );
  }
  const s = status.summary;
  return (
    <div className="index-line muted" title={s.failed ? `${s.failed} files could not be read` : undefined}>
      {s.datasets.toLocaleString()} datasets · {s.variables.toLocaleString()} variables
      {s.failed > 0 && ` · ${s.failed} unreadable`}
    </div>
  );
}

export default function App() {
  const [root, setRoot] = useState<string | null>(loadLastFolder);
  const [selected, setSelected] = useState<Entry | null>(null);
  const [query, setQuery] = useState("");
  const [index, setIndex] = useState<IndexStatus | null>(null);
  const [indexVersion, setIndexVersion] = useState(0);

  useEffect(() => {
    launchTarget()
      .then((t) => {
        if (!t) return;
        setRoot(t.root);
        setSelected(t.file);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    try {
      if (root) localStorage.setItem(LAST_FOLDER, root);
    } catch {
      // Remembering the folder is a convenience only.
    }
  }, [root]);

  // Index the folder in the background whenever it is opened.
  useEffect(() => {
    if (!root) return;
    let live = true;
    setIndex({ state: "running", progress: null });
    const unlisten = onIndexProgress((p) => {
      if (live && p.root === root) setIndex({ state: "running", progress: p });
    });
    indexFolder(root)
      .then((summary) => {
        if (!live) return;
        setIndex({ state: "done", summary });
        setIndexVersion((v) => v + 1);
      })
      .catch((e) => live && setIndex({ state: "failed", error: errorMessage(e) }));
    return () => {
      live = false;
      unlisten.then((f) => f());
    };
  }, [root]);

  const select = (entry: Entry | null) => {
    // Free the memory held by the dataset we are leaving.
    if (selected?.previewable && selected.path !== entry?.path) closeDataset(selected.path).catch(() => {});
    setSelected(entry);
  };

  const chooseFolder = async () => {
    const dir = await open({ directory: true, multiple: false, defaultPath: root ?? undefined });
    if (typeof dir === "string") {
      setRoot(dir);
      setQuery("");
      select(null);
    }
  };

  const folderName = root?.split(/[\\/]/).filter(Boolean).pop();

  return (
    <div className="app">
      <header className="toolbar">
        <span className="brand">frds</span>
        <button onClick={chooseFolder}>{root ? "Change folder…" : "Open folder…"}</button>
        {root && (
          <span className="muted path" title={root}>
            {root}
          </span>
        )}
      </header>
      {root ? (
        <main className="main">
          <nav className="sidebar">
            <div className="sidebar-search">
              <input
                className="search"
                placeholder="Find datasets by variable, e.g. permno ret"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Escape" && setQuery("")}
                spellCheck={false}
              />
              <IndexLine status={index} />
            </div>
            {query.trim() ? (
              <VariableSearch
                root={root}
                query={query}
                indexVersion={indexVersion}
                selected={selected?.path ?? null}
                onOpen={(path) => select(datasetEntry(path))}
              />
            ) : (
              <>
                <div className="sidebar-title" title={root}>
                  {folderName}
                </div>
                <FileTree root={root} selected={selected?.path ?? null} onSelect={select} />
              </>
            )}
          </nav>
          <section className="content">
            {!selected && <div className="message">Select a file to preview it.</div>}
            {selected?.kind === "data" &&
              (selected.previewable ? (
                <DataView key={selected.path} entry={selected} />
              ) : (
                <MetaView entry={selected} />
              ))}
            {(selected?.kind === "code" || selected?.kind === "text") && <TextView entry={selected} />}
            {selected?.kind === "other" && (
              <div className="message">
                <strong>{selected.name}</strong>
                <br />
                {formatBytes(selected.size)} · No preview for this file type yet.
              </div>
            )}
          </section>
        </main>
      ) : (
        <div className="welcome">
          <h1>frds</h1>
          <p>Open a project folder to browse its datasets and code.</p>
          <p className="muted">
            Previews CSV, TSV, Parquet and JSON files, and indexes the variables of Stata, SPSS and Excel files too.
            Files are only read, never changed.
          </p>
          <button className="primary" onClick={chooseFolder}>
            Open folder…
          </button>
        </div>
      )}
    </div>
  );
}
