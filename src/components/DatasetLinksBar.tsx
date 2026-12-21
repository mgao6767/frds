import { useEffect, useState } from "react";
import { DatasetLinks, datasetLinks, ScriptUse } from "../api";
import { formatNumber, t } from "../i18n";
import { placeIn, useCellStarts } from "./notebookPlaces";
import { useProject } from "../shell/project";

interface Props {
  path: string;
  indexVersion: number;
  onOpenScript: (path: string, line: number) => void;
}

/** A script that reads or writes the dataset, at its line: a notebook's said as its cell. */
function Use({ u, indexVersion, onOpenScript }: { u: ScriptUse; indexVersion: number; onOpenScript: Props["onOpenScript"] }) {
  const { show } = useProject();
  const starts = useCellStarts(u.script, indexVersion);
  const at = starts && placeIn(starts, u.line);
  const where = at ? t("files.io.cellLine", formatNumber(at.cell), formatNumber(at.line)) : t("files.io.line", formatNumber(u.line));
  return (
    <button
      className={`link-chip${u.certain ? "" : " uncertain"}`}
      onClick={() => onOpenScript(u.script, u.line)}
      title={u.certain ? t("data.scriptLine", u.script, where) : t("data.probably", u.target, u.script, where)}
    >
      {show(u.script)}
      <span className="muted">{at ? ` · ${t("data.cell", formatNumber(at.cell))}` : `:${u.line}`}</span>
      {!u.certain && <span className="muted"> ?</span>}
    </button>
  );
}

function Uses({ uses, indexVersion, onOpenScript }: { uses: ScriptUse[]; indexVersion: number; onOpenScript: Props["onOpenScript"] }) {
  return (
    <>
      {uses.map((u) => (
        <Use key={`${u.script}:${u.line}`} u={u} indexVersion={indexVersion} onOpenScript={onOpenScript} />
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
        <span className="links-label">{t("data.createdBy")}</span>
        {links.writtenBy.length ? (
          <Uses uses={links.writtenBy} indexVersion={indexVersion} onOpenScript={onOpenScript} />
        ) : (
          <span className="muted">{t("data.noScriptFound")}</span>
        )}
      </div>
      <div className="links-row">
        <span className="links-label">{t("data.usedBy")}</span>
        {links.readBy.length ? (
          <Uses uses={links.readBy} indexVersion={indexVersion} onOpenScript={onOpenScript} />
        ) : (
          <span className="muted">{t("data.noScriptFound")}</span>
        )}
      </div>
    </div>
  );
}
