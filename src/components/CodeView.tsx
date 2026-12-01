import { ReactNode, useEffect, useMemo, useState } from "react";
import { Entry, FileUse, relativePath, ScriptLinks, scriptLinks } from "../api";
import TextView from "./TextView";

interface Props {
  root: string;
  entry: Entry;
  indexVersion: number;
  focusLine: number | null;
  onOpenDataset: (path: string) => void;
  extra?: ReactNode;
}

function FileList({
  root,
  title,
  uses,
  onPick,
}: {
  root: string;
  title: string;
  uses: FileUse[];
  onPick: (u: FileUse) => void;
}) {
  return (
    <div className="io-section">
      <div className="io-title">
        {title} <span className="muted">{uses.length}</span>
      </div>
      {uses.length === 0 && <div className="muted io-empty">None found</div>}
      {uses.map((u, i) => {
        const shown = u.path && u.exists ? relativePath(root, u.path) : u.target;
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
export default function CodeView({ root, entry, indexVersion, focusLine, onOpenDataset, extra }: Props) {
  const [links, setLinks] = useState<ScriptLinks | null>(null);
  const [line, setLine] = useState<number | null>(focusLine);

  useEffect(() => setLine(focusLine), [focusLine, entry.path]);

  useEffect(() => {
    let live = true;
    setLinks(null);
    scriptLinks(root, entry.path)
      .then((l) => live && setLinks(l))
      .catch(() => live && setLinks({ reads: [], writes: [] }));
    return () => {
      live = false;
    };
  }, [root, entry.path, indexVersion]);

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
        <TextView entry={entry} marks={marks} focusLine={line} />
        {links && (links.reads.length > 0 || links.writes.length > 0) && (
          <aside className="schema io">
            <FileList root={root} title="Reads" uses={links.reads} onPick={pick} />
            <FileList root={root} title="Writes" uses={links.writes} onPick={pick} />
          </aside>
        )}
      </div>
    </div>
  );
}
