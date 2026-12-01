import { ReactNode, useEffect, useRef, useState } from "react";
import { save as saveDialog } from "@tauri-apps/plugin-dialog";
import {
  applyEdit,
  beginEdit,
  closeDataset,
  DatasetInfo,
  discardEdit,
  EditRequest,
  EditState,
  Entry,
  errorMessage,
  formatBytes,
  openDataset,
  redoEdit,
  saveEdit,
  undoEdit,
  viewDataset,
} from "../api";
import Grid, { Sort } from "./Grid";
import SchemaPanel from "./SchemaPanel";

interface Props {
  entry: Entry;
  extra?: ReactNode;
  /** Changes when the file changes on disk. */
  diskVersion?: number;
  root?: string;
  onOpenScript?: (path: string, line: number) => void;
}

export default function DataView({ entry, extra, diskVersion = 0, root, onOpenScript }: Props) {
  const [info, setInfo] = useState<DatasetInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showSchema, setShowSchema] = useState(true);
  // The filtered or sorted rows, when a filter or sort is applied.
  const [view, setView] = useState<DatasetInfo | null>(null);
  const [filter, setFilter] = useState("");
  const [applied, setApplied] = useState("");
  const [sort, setSort] = useState<Sort | null>(null);
  const [viewError, setViewError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const viewKey = useRef<string | null>(null);
  // Editing happens in a working copy; the file changes only on Save.
  const [editing, setEditing] = useState<EditState | null>(null);
  const [editVersion, setEditVersion] = useState(0);
  const [selectedRows, setSelectedRows] = useState<number[]>([]);
  const [column, setColumn] = useState<string | null>(null);
  const [renameTo, setRenameTo] = useState("");
  const [confirm, setConfirm] = useState<"save" | "discard" | null>(null);
  const [editMessage, setEditMessage] = useState<{ text: string; error: boolean } | null>(null);
  const editKey = useRef<string | null>(null);
  const lastSave = useRef(0);
  const [reloadTick, setReloadTick] = useState(0);
  const path = entry.path;

  useEffect(() => {
    let live = true;
    setInfo(null);
    setError(null);
    openDataset(path)
      .then((i) => live && setInfo(i))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [path, reloadTick]);

  // When the file changes on disk, show the new contents, unless the user has
  // a working copy, which must not be thrown away.
  const firstDisk = useRef(true);
  useEffect(() => {
    if (firstDisk.current) {
      firstDisk.current = false;
      return;
    }
    if (editKey.current) {
      if (Date.now() - lastSave.current > 5000)
        setEditMessage({
          text: `${entry.name} changed on disk. Your edits are kept; saving now would replace those changes.`,
          error: true,
        });
      return;
    }
    if (viewKey.current) closeDataset(viewKey.current).catch(() => {});
    viewKey.current = null;
    setView(null);
    setApplied("");
    setSort(null);
    setReloadTick((t) => t + 1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [diskVersion]);

  // Free the last filtered view and any working copy when leaving.
  useEffect(
    () => () => {
      if (viewKey.current) closeDataset(viewKey.current).catch(() => {});
      if (editKey.current) discardEdit(editKey.current).catch(() => {});
    },
    [],
  );

  const apply = async (nextFilter: string, nextSort: Sort | null) => {
    setViewError(null);
    const old = viewKey.current;
    if (!nextFilter.trim() && !nextSort) {
      setView(null);
      setApplied("");
      setSort(null);
      viewKey.current = null;
      if (old) closeDataset(old).catch(() => {});
      return;
    }
    setBusy(true);
    try {
      const v = await viewDataset(path, nextFilter.trim() || null, nextSort?.column ?? null, nextSort?.descending ?? false);
      viewKey.current = v.path;
      setView(v);
      setApplied(nextFilter.trim());
      setSort(nextSort);
      if (old) closeDataset(old).catch(() => {});
    } catch (e) {
      setViewError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const onHeaderClick = (column: string) => {
    // Ascending, then descending, then unsorted.
    const next: Sort | null =
      sort?.column !== column ? { column, descending: false } : !sort.descending ? { column, descending: true } : null;
    apply(applied, next);
  };

  const startEditing = async () => {
    try {
      if (viewKey.current) {
        setFilter("");
        await apply("", null);
      }
      const st = await beginEdit(path);
      editKey.current = st.info.path;
      setEditing(st);
      setEditMessage(null);
    } catch (e) {
      setEditMessage({ text: errorMessage(e), error: true });
    }
  };

  const edit = async (run: (key: string) => Promise<EditState>) => {
    if (!editKey.current) return;
    try {
      const st = await run(editKey.current);
      setEditing(st);
      setEditVersion((v) => v + 1);
      setEditMessage(null);
    } catch (e) {
      setEditMessage({ text: errorMessage(e), error: true });
    }
  };
  const request = (r: EditRequest) => edit((k) => applyEdit(k, r));

  const stopEditing = async () => {
    if (editKey.current) await discardEdit(editKey.current).catch(() => {});
    editKey.current = null;
    setEditing(null);
    setConfirm(null);
    setColumn(null);
    setSelectedRows([]);
    // The file may have been saved or changed meanwhile; show it as it is now.
    setReloadTick((t) => t + 1);
  };

  const saveToFile = async () => {
    if (!editKey.current) return;
    setConfirm(null);
    try {
      lastSave.current = Date.now();
      await saveEdit(editKey.current, null);
      setEditing((st) => st && { ...st, edits: 0, canUndo: false, canRedo: false });
      setEditMessage({ text: `Saved to ${entry.name}.`, error: false });
    } catch (e) {
      setEditMessage({ text: errorMessage(e), error: true });
    }
  };

  const exportTo = async () => {
    if (!editKey.current) return;
    const dot = path.lastIndexOf(".");
    const target = await saveDialog({
      defaultPath: `${path.slice(0, dot)}-edited${path.slice(dot)}`,
      filters: [
        { name: "CSV", extensions: ["csv"] },
        { name: "Parquet", extensions: ["parquet"] },
        { name: "TSV", extensions: ["tsv"] },
        { name: "JSON", extensions: ["json"] },
      ],
    });
    if (!target) return;
    try {
      const written = await saveEdit(editKey.current, target);
      setEditMessage({ text: `Exported to ${written}.`, error: false });
    } catch (e) {
      setEditMessage({ text: errorMessage(e), error: true });
    }
  };

  if (error) return <div className="message error">{error}</div>;
  if (!info) return <div className="message">Opening {entry.name}…</div>;

  const shown = editing ? editing.info : (view ?? info);
  return (
    <div className="data-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          <span className="muted">
            {info.format.toUpperCase()} ·{" "}
            {view && applied
              ? `${view.rowCount.toLocaleString()} of ${info.rowCount.toLocaleString()} rows`
              : `${shown.rowCount.toLocaleString()} rows`}{" "}
            · {shown.columns.length} columns · {formatBytes(info.fileSize)}
          </span>
        </div>
        <div className="header-actions">
          {!editing && (
            <button className="link" onClick={startEditing}>
              Edit
            </button>
          )}
          <button className="link" onClick={() => setShowSchema((s) => !s)}>
            {showSchema ? "Hide schema" : "Show schema"}
          </button>
        </div>
      </div>
      {extra}
      {info.note && <div className="banner">{info.note}</div>}
      {editing && (
        <div className="edit-bar">
          <button onClick={() => edit(undoEdit)} disabled={!editing.canUndo}>
            Undo
          </button>
          <button onClick={() => edit(redoEdit)} disabled={!editing.canRedo}>
            Redo
          </button>
          <button onClick={() => request({ kind: "insertRow" })}>Add row</button>
          <button
            onClick={() => {
              request({ kind: "deleteRows", rows: selectedRows });
              setSelectedRows([]);
            }}
            disabled={selectedRows.length === 0}
            title="Select rows by clicking their numbers"
          >
            Delete {selectedRows.length || ""} row{selectedRows.length === 1 ? "" : "s"}
          </button>
          {column ? (
            <form
              className="rename"
              onSubmit={(e) => {
                e.preventDefault();
                if (renameTo.trim() && renameTo !== column) request({ kind: "renameColumn", from: column, to: renameTo });
                setColumn(null);
                setRenameTo("");
              }}
            >
              <input
                className="tag-input"
                autoFocus
                placeholder={`Rename ${column}`}
                value={renameTo}
                onChange={(e) => setRenameTo(e.target.value)}
              />
              <button type="submit">Rename</button>
            </form>
          ) : (
            <span className="muted">Double-click a cell to edit it, or click a column header to rename it.</span>
          )}
          <span className="edit-spacer" />
          <span className="muted">
            {editing.edits} unsaved edit{editing.edits === 1 ? "" : "s"}
          </span>
          {confirm === "save" ? (
            <>
              <span title={editing.saveNote ?? undefined}>
                Overwrite {entry.name}?{editing.saveNote ? ` ${editing.saveNote}` : ""}
              </span>
              <button className="primary small" onClick={saveToFile}>
                Overwrite
              </button>
              <button onClick={() => setConfirm(null)}>Cancel</button>
            </>
          ) : confirm === "discard" ? (
            <>
              <span>Discard {editing.edits} edits?</span>
              <button onClick={stopEditing}>Discard</button>
              <button onClick={() => setConfirm(null)}>Keep editing</button>
            </>
          ) : (
            <>
              {editing.saveBlocked ? (
                <span className="muted" title={editing.saveBlocked}>
                  Export only
                </span>
              ) : (
                <button onClick={() => setConfirm("save")} disabled={editing.edits === 0}>
                  Save
                </button>
              )}
              <button onClick={exportTo}>Export…</button>
              <button onClick={() => (editing.edits ? setConfirm("discard") : stopEditing())}>Done</button>
            </>
          )}
        </div>
      )}
      {editMessage && <div className={`banner${editMessage.error ? " error" : ""}`}>{editMessage.text}</div>}
      {!editing && (
        <form
          className="filter-bar"
          onSubmit={(e) => {
            e.preventDefault();
            apply(filter, sort);
          }}
        >
          <input
            className="search mono"
            placeholder="Filter rows, e.g. ret > 0.05 AND ticker = 'IBM'. Click a column header to sort."
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            spellCheck={false}
          />
          <button type="submit" disabled={busy}>
            {busy ? "Filtering…" : "Filter"}
          </button>
          {(applied || sort) && (
            <button
              type="button"
              className="link"
              onClick={() => {
                setFilter("");
                apply("", null);
              }}
            >
              Clear
            </button>
          )}
        </form>
      )}
      {viewError && <div className="banner error">{viewError}</div>}
      <div className="data-body">
        {editing ? (
          <Grid
            key={editing.info.path}
            info={editing.info}
            version={editVersion}
            onHeaderClick={(c) => {
              setColumn(c);
              setRenameTo(c);
            }}
            onCellEdit={(row, column, value) => request({ kind: "setCell", row, column, value })}
            onRowsSelected={setSelectedRows}
          />
        ) : (
          <Grid key={shown.path} info={shown} sort={sort} onHeaderClick={onHeaderClick} />
        )}
        {showSchema && <SchemaPanel info={info} root={root} onOpenScript={onOpenScript} />}
      </div>
    </div>
  );
}
