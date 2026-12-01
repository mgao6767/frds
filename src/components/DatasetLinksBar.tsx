import { useEffect, useState } from "react";
import { DatasetLinks, datasetLinks, relativePath, ScriptUse } from "../api";

interface Props {
  root: string;
  path: string;
  indexVersion: number;
  onOpenScript: (path: string, line: number) => void;
}

function Uses({ root, uses, onOpenScript }: { root: string; uses: ScriptUse[]; onOpenScript: Props["onOpenScript"] }) {
  return (
    <>
      {uses.map((u) => (
        <button
          key={`${u.script}:${u.line}`}
          className={`link-chip${u.certain ? "" : " uncertain"}`}
          onClick={() => onOpenScript(u.script, u.line)}
          title={u.certain ? `${u.script}, line ${u.line}` : `Probably: ${u.target} in ${u.script}, line ${u.line}`}
        >
          {relativePath(root, u.script)}
          <span className="muted">:{u.line}</span>
          {!u.certain && <span className="muted"> ?</span>}
        </button>
      ))}
    </>
  );
}

/** Which scripts create and use a dataset. */
export default function DatasetLinksBar({ root, path, indexVersion, onOpenScript }: Props) {
  const [links, setLinks] = useState<DatasetLinks | null>(null);

  useEffect(() => {
    let live = true;
    datasetLinks(root, path)
      .then((l) => live && setLinks(l))
      .catch(() => live && setLinks(null));
    return () => {
      live = false;
    };
  }, [root, path, indexVersion]);

  if (!links) return null;
  return (
    <div className="links-bar">
      <div className="links-row">
        <span className="links-label">Created by</span>
        {links.writtenBy.length ? (
          <Uses root={root} uses={links.writtenBy} onOpenScript={onOpenScript} />
        ) : (
          <span className="muted">no script found</span>
        )}
      </div>
      <div className="links-row">
        <span className="links-label">Used by</span>
        {links.readBy.length ? (
          <Uses root={root} uses={links.readBy} onOpenScript={onOpenScript} />
        ) : (
          <span className="muted">no script found</span>
        )}
      </div>
    </div>
  );
}
