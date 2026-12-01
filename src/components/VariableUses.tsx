import { useEffect, useState } from "react";
import { relativePath, VariableUse, variableUses } from "../api";

interface Props {
  root: string;
  name: string;
  dataset: string;
  onOpenScript: (path: string, line: number) => void;
}

/** The script lines that mention a variable. */
export default function VariableUses({ root, name, dataset, onOpenScript }: Props) {
  const [uses, setUses] = useState<VariableUse[] | null>(null);

  useEffect(() => {
    let live = true;
    setUses(null);
    variableUses(root, name, dataset)
      .then((u) => live && setUses(u))
      .catch(() => live && setUses([]));
    return () => {
      live = false;
    };
  }, [root, name, dataset]);

  if (!uses) return <div className="muted uses">Looking in scripts…</div>;
  if (uses.length === 0) return <div className="muted uses">No script mentions {name}.</div>;
  const scripts = new Set(uses.map((u) => u.script)).size;
  return (
    <div className="uses">
      <div className="muted">
        Mentioned in {scripts} script{scripts === 1 ? "" : "s"}
      </div>
      {uses.slice(0, 30).map((u, i) => (
        <div
          key={i}
          className={`use${u.linked ? "" : " unlinked"}`}
          onClick={(e) => {
            e.stopPropagation();
            onOpenScript(u.script, u.line);
          }}
          title={u.linked ? "This script also reads or writes this dataset" : "This script does not read this dataset; the name may refer to something else"}
        >
          <span className="use-where">
            {relativePath(root, u.script)}:{u.line}
          </span>
          <span className="mono use-text">{u.text}</span>
        </div>
      ))}
    </div>
  );
}
