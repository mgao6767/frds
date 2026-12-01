import { useCallback, useEffect, useRef, useState } from "react";
import { Entry, errorMessage, listDir } from "../api";

interface Props {
  root: string;
  /** Changes when files may have been added or removed. */
  version?: number;
  selected: string | null;
  onSelect: (entry: Entry) => void;
}

const BADGE: Record<Entry["kind"], string> = {
  dir: "",
  data: "data",
  code: "code",
  paper: "paper",
  text: "text",
  other: "",
};

export default function FileTree({ root, selected, onSelect, version = 0 }: Props) {
  const [children, setChildren] = useState<Record<string, Entry[]>>({});
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [errors, setErrors] = useState<Record<string, string>>({});

  const load = useCallback(async (dir: string) => {
    try {
      const entries = await listDir(dir);
      setChildren((c) => ({ ...c, [dir]: entries }));
    } catch (e) {
      setErrors((x) => ({ ...x, [dir]: errorMessage(e) }));
    }
  }, []);

  useEffect(() => {
    setChildren({});
    setExpanded(new Set());
    setErrors({});
    load(root);
  }, [root, load]);

  // Re-list the folders already shown, keeping which ones are open.
  const firstVersion = useRef(true);
  useEffect(() => {
    if (firstVersion.current) {
      firstVersion.current = false;
      return;
    }
    for (const dir of Object.keys(children)) load(dir);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version]);

  const toggle = (entry: Entry) => {
    const next = new Set(expanded);
    if (next.has(entry.path)) {
      next.delete(entry.path);
    } else {
      next.add(entry.path);
      if (!children[entry.path]) load(entry.path);
    }
    setExpanded(next);
  };

  const renderDir = (dir: string, depth: number): JSX.Element => {
    if (errors[dir]) return <div className="tree-note" style={{ paddingLeft: 12 + depth * 14 }}>{errors[dir]}</div>;
    const entries = children[dir];
    if (!entries) return <div className="tree-note" style={{ paddingLeft: 12 + depth * 14 }}>Loading…</div>;
    if (entries.length === 0)
      return <div className="tree-note" style={{ paddingLeft: 12 + depth * 14 }}>Empty folder</div>;
    return (
      <>
        {entries.map((e) => {
          const isDir = e.kind === "dir";
          const open = expanded.has(e.path);
          return (
            <div key={e.path}>
              <div
                className={`tree-row kind-${e.kind}${selected === e.path ? " selected" : ""}`}
                style={{ paddingLeft: 8 + depth * 14 }}
                onClick={() => (isDir ? toggle(e) : onSelect(e))}
                title={e.path}
              >
                <span className="tree-caret">{isDir ? (open ? "▾" : "▸") : ""}</span>
                <span className="tree-name">{e.name}</span>
                {BADGE[e.kind] && <span className={`badge badge-${e.kind}`}>{BADGE[e.kind]}</span>}
              </div>
              {isDir && open && renderDir(e.path, depth + 1)}
            </div>
          );
        })}
      </>
    );
  };

  return <div className="tree">{renderDir(root, 0)}</div>;
}
