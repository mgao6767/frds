import { useEffect, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { closeDataset, Entry, formatBytes, launchTarget } from "./api";
import FileTree from "./components/FileTree";
import DataView from "./components/DataView";
import TextView from "./components/TextView";

const LAST_FOLDER = "frds.lastFolder";

function loadLastFolder(): string | null {
  try {
    return localStorage.getItem(LAST_FOLDER);
  } catch {
    return null;
  }
}

export default function App() {
  const [root, setRoot] = useState<string | null>(loadLastFolder);
  const [selected, setSelected] = useState<Entry | null>(null);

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

  const select = (entry: Entry | null) => {
    // Free the memory held by the dataset we are leaving.
    if (selected?.kind === "data" && selected.path !== entry?.path) closeDataset(selected.path).catch(() => {});
    setSelected(entry);
  };

  const chooseFolder = async () => {
    const dir = await open({ directory: true, multiple: false, defaultPath: root ?? undefined });
    if (typeof dir === "string") {
      setRoot(dir);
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
            <div className="sidebar-title" title={root}>
              {folderName}
            </div>
            <FileTree root={root} selected={selected?.path ?? null} onSelect={select} />
          </nav>
          <section className="content">
            {!selected && <div className="message">Select a file to preview it.</div>}
            {selected?.kind === "data" && <DataView key={selected.path} entry={selected} />}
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
          <p className="muted">Previews CSV, TSV, Parquet and JSON files. Files are only read, never changed.</p>
          <button className="primary" onClick={chooseFolder}>
            Open folder…
          </button>
        </div>
      )}
    </div>
  );
}
