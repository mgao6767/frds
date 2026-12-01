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
  listDir,
  onIndexProgress,
  scriptEntry,
} from "./api";
import CodeView from "./components/CodeView";
import DatasetLinksBar from "./components/DatasetLinksBar";
import FileTree from "./components/FileTree";
import LineageView from "./components/LineageView";
import QueryView from "./components/QueryView";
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

function isInside(dir: string, path: string): boolean {
  const d = dir.replace(/[\\/]+$/, "");
  return path.length > d.length && path.slice(0, d.length).toLowerCase() === d.toLowerCase() && /[\\/]/.test(path[d.length]);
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
      {s.datasets.toLocaleString()} datasets · {s.variables.toLocaleString()} variables · {s.scripts.toLocaleString()}{" "}
      scripts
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
  const [focusLine, setFocusLine] = useState<number | null>(null);
  const [rootError, setRootError] = useState<string | null>(null);
  const [view, setView] = useState<"files" | "lineage" | "query">("files");

  useEffect(() => {
    launchTarget()
      .then((t) => {
        if (!t) return;
        // Use the remembered project instead if it contains the file and is wider.
        const last = loadLastFolder();
        const useLast = t.file && last && isInside(last, t.file.path) && isInside(last, t.root);
        setRoot(useLast ? last : t.root);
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

  // A remembered folder may have been moved or deleted since.
  useEffect(() => {
    if (!root) return;
    let live = true;
    listDir(root).catch((e) => {
      if (!live) return;
      setRootError(`Could not open ${root}: ${errorMessage(e)}`);
      setRoot(null);
      setSelected(null);
      try {
        localStorage.removeItem(LAST_FOLDER);
      } catch {
        // Nothing to forget.
      }
    });
    return () => {
      live = false;
    };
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

  const select = (entry: Entry | null, line: number | null = null) => {
    // Free the memory held by the dataset we are leaving.
    if (selected?.previewable && selected.path !== entry?.path) closeDataset(selected.path).catch(() => {});
    setSelected(entry);
    setFocusLine(line);
  };

  const chooseFolder = async () => {
    const dir = await open({ directory: true, multiple: false, defaultPath: root ?? undefined });
    if (typeof dir === "string") {
      setRootError(null);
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
          <div className="tabs">
            <button className={view === "files" ? "active" : ""} onClick={() => setView("files")}>
              Files
            </button>
            <button className={view === "lineage" ? "active" : ""} onClick={() => setView("lineage")}>
              Lineage
            </button>
            <button className={view === "query" ? "active" : ""} onClick={() => setView("query")}>
              Query
            </button>
          </div>
        )}
        {root && (
          <span className="muted path" title={root}>
            {root}
          </span>
        )}
      </header>
      {root && view === "query" ? (
        <main className="main">
          <QueryView root={root} />
        </main>
      ) : root && view === "lineage" ? (
        <main className="main">
          <LineageView
            root={root}
            indexVersion={indexVersion}
            onOpen={(node, line) => {
              setView("files");
              setQuery("");
              if (node.kind === "script") select(scriptEntry(node.path), line ?? null);
              else if (node.kind === "dataset") select(datasetEntry(node.path));
              else select({ ...scriptEntry(node.path), kind: "other" });
            }}
          />
        </main>
      ) : root ? (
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
              (() => {
                const links = (
                  <DatasetLinksBar
                    root={root}
                    path={selected.path}
                    indexVersion={indexVersion}
                    onOpenScript={(path, line) => select(scriptEntry(path), line)}
                  />
                );
                return selected.previewable ? (
                  <DataView key={selected.path} entry={selected} extra={links} />
                ) : (
                  <MetaView entry={selected} extra={links} />
                );
              })()}
            {selected?.kind === "code" && (
              <CodeView
                root={root}
                entry={selected}
                indexVersion={indexVersion}
                focusLine={focusLine}
                onOpenDataset={(path) => select(datasetEntry(path))}
              />
            )}
            {selected?.kind === "text" && <TextView entry={selected} />}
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
          {rootError && <p className="error">{rootError}</p>}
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
