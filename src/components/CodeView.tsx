import { ReactNode, useEffect, useMemo, useState } from "react";
import { Entry, FileUse, ScriptLinks, scriptLinks } from "../api";
import { useProject } from "../shell/project";
import PluginView from "./PluginView";
import TextView from "./TextView";

interface Props {
  entry: Entry;
  indexVersion: number;
  focusLine: number | null;
  /** Changes when the same line is asked for again. */
  focusNonce?: number;
  /** Words to highlight, e.g. from a search. */
  find?: string[];
  onOpenDataset: (path: string) => void;
  extra?: ReactNode;
}

function FileList({
  title,
  uses,
  onPick,
}: {
  title: string;
  uses: FileUse[];
  onPick: (u: FileUse) => void;
}) {
  const { show } = useProject();
  return (
    <div className="io-section">
      <div className="io-title">
        {title} <span className="muted">{uses.length}</span>
      </div>
      {uses.length === 0 && <div className="muted io-empty">None found</div>}
      {uses.map((u, i) => {
        const shown = u.path && u.exists ? show(u.path) : u.target;
        const state = u.exists ? "" : u.partial ? " unresolved" : " missing";
        return (
          <div
            key={i}
            className={`io-item${state}${u.dataset && u.exists ? " openable" : ""}`}
            onClick={() => onPick(u)}
            title={
              u.exists
                ? u.path ?? u.target
                : u.partial
                  ? `Could not work out the full path of ${u.target}`
                  : `Not found: ${u.path ?? u.target}`
            }
          >
            <span className="io-path">{shown}</span>
            <span className="muted io-line">line {u.line}</span>
            {!u.exists && <span className="io-flag">{u.partial ? "unresolved" : "not found"}</span>}
          </div>
        );
      })}
    </div>
  );
}

/** A script with the files it reads and writes. */
export default function CodeView({ entry, indexVersion, focusLine, focusNonce, find, onOpenDataset, extra }: Props) {
  const { scope, openFile } = useProject();
  const [links, setLinks] = useState<ScriptLinks | null>(null);
  const [line, setLine] = useState<number | null>(focusLine);

  useEffect(() => setLine(focusLine), [focusLine, focusNonce, entry.path]);

  useEffect(() => {
    let live = true;
    setLinks(null);
    scriptLinks(entry.path)
      .then((l) => live && setLinks(l))
      .catch(() => live && setLinks({ reads: [], writes: [] }));
    return () => {
      live = false;
    };
  }, [scope, entry.path, indexVersion]);

  const marks = useMemo(() => {
    const m = new Map<number, "read" | "write">();
    links?.reads.forEach((u) => m.set(u.line, "read"));
    links?.writes.forEach((u) => m.set(u.line, "write"));
    return m;
  }, [links]);

  const pick = (u: FileUse) => {
    if (u.dataset && u.exists && u.path) onOpenDataset(u.path);
    else setLine(u.line);
  };

  return (
    <div className="code-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          {links && (
            <span className="muted">
              reads {links.reads.length} · writes {links.writes.length}
            </span>
          )}
        </div>
      </div>
      {extra}
      <div className="data-body">
        <div className="viewer-body">
          {links ? (
            <PluginView
              path={entry.path}
              focusLine={line}
              marks={marks}
              find={find}
              onOpenFile={(p, l) => openFile(p, { line: l })}
              fallback={<TextView entry={entry} marks={marks} focusLine={line} find={find} />}
            />
          ) : (
            <div className="message">Loading…</div>
          )}
        </div>
        {links && (links.reads.length > 0 || links.writes.length > 0) && (
          <aside className="schema io">
            <FileList title="Reads" uses={links.reads} onPick={pick} />
            <FileList title="Writes" uses={links.writes} onPick={pick} />
          </aside>
        )}
      </div>
    </div>
  );
}
