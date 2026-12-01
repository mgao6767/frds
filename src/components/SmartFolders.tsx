import { useEffect, useState } from "react";
import { listSmartFolders, listTags, removeSmartFolder, SmartFolder } from "../api";
import { useProject } from "../shell/project";

interface Props {
  query: string;
  onQuery: (q: string) => void;
  /** Changes when tags may have changed. */
  version: number;
}

/** Saved searches and tags for the open project. */
export default function SmartFolders({ query, onQuery, version }: Props) {
  const { scope } = useProject();
  const [folders, setFolders] = useState<SmartFolder[]>([]);
  const [tags, setTags] = useState<[string, number][]>([]);

  useEffect(() => {
    listSmartFolders().then(setFolders).catch(() => setFolders([]));
  }, [scope, version]);

  useEffect(() => {
    listTags().then(setTags).catch(() => setTags([]));
  }, [scope, version]);

  const q = query.trim();
  return (
    <div className="smart">
      {folders.length > 0 && <div className="sidebar-title">Smart folders</div>}
      {folders.map((f) => (
        <div
          key={f.id}
          className={`tree-row smart-row${q === f.query ? " selected" : ""}`}
          onClick={() => onQuery(f.query)}
          title={f.query}
        >
          <span className="tree-caret">⌕</span>
          <span className="tree-name">{f.name}</span>
          <button
            className="tag-remove"
            title="Remove smart folder"
            onClick={(e) => {
              e.stopPropagation();
              removeSmartFolder(f.id).then(() => setFolders((x) => x.filter((y) => y.id !== f.id)));
            }}
          >
            ×
          </button>
        </div>
      ))}
      {tags.length > 0 && (
        <>
          <div className="sidebar-title">Tags</div>
          <div className="tag-cloud">
            {tags.map(([t, n]) => (
              <button key={t} className={`tag${q === `tag:${t}` ? " active" : ""}`} onClick={() => onQuery(`tag:${t}`)}>
                #{t} <span className="muted">{n}</span>
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
