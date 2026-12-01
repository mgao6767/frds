import { useEffect, useState } from "react";
import { DatasetLinks, datasetLinks, ScriptUse } from "../api";
import { useProject } from "../shell/project";

interface Props {
  path: string;
  indexVersion: number;
  onOpenScript: (path: string, line: number) => void;
}

function Uses({ uses, onOpenScript }: { uses: ScriptUse[]; onOpenScript: Props["onOpenScript"] }) {
  const { show } = useProject();
  return (
    <>
      {uses.map((u) => (
        <button
          key={`${u.script}:${u.line}`}
          className={`link-chip${u.certain ? "" : " uncertain"}`}
          onClick={() => onOpenScript(u.script, u.line)}
          title={u.certain ? `${u.script}, line ${u.line}` : `Probably: ${u.target} in ${u.script}, line ${u.line}`}
        >
          {show(u.script)}
          <span className="muted">:{u.line}</span>
          {!u.certain && <span className="muted"> ?</span>}
        </button>
      ))}
    </>
  );
}

/** Which scripts create and use a dataset. */
export default function DatasetLinksBar({ path, indexVersion, onOpenScript }: Props) {
  const { scope } = useProject();
  const [links, setLinks] = useState<DatasetLinks | null>(null);

  useEffect(() => {
    let live = true;
    datasetLinks(path)
      .then((l) => live && setLinks(l))
      .catch(() => live && setLinks(null));
    return () => {
      live = false;
    };
  }, [scope, path, indexVersion]);

  if (!links) return null;
  return (
    <div className="links-bar">
      <div className="links-row">
        <span className="links-label">Created by</span>
        {links.writtenBy.length ? (
          <Uses uses={links.writtenBy} onOpenScript={onOpenScript} />
        ) : (
          <span className="muted">no script found</span>
        )}
      </div>
      <div className="links-row">
        <span className="links-label">Used by</span>
        {links.readBy.length ? (
          <Uses uses={links.readBy} onOpenScript={onOpenScript} />
        ) : (
          <span className="muted">no script found</span>
        )}
      </div>
    </div>
  );
}
