import { useEffect, useState } from "react";
import { addSmartFolder, listSmartFolders, listTags, removeSmartFolder, SmartFolder } from "../api";

interface Props {
  root: string;
  query: string;
  onQuery: (q: string) => void;
  /** Changes when tags may have changed. */
  version: number;
}

/** Saved searches and tags for the open project. */
export default function SmartFolders({ root, query, onQuery, version }: Props) {
  const [folders, setFolders] = useState<SmartFolder[]>([]);
  const [tags, setTags] = useState<[string, number][]>([]);
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("");

  useEffect(() => {
    listSmartFolders(root).then(setFolders).catch(() => setFolders([]));
  }, [root]);

  useEffect(() => {
    listTags(root).then(setTags).catch(() => setTags([]));
  }, [root, version]);

  const save = async () => {
    if (!name.trim() || !query.trim()) return;
    const f = await addSmartFolder(root, name, query);
    setFolders((x) => [...x, f].sort((a, b) => a.name.localeCompare(b.name)));
    setNaming(false);
    setName("");
  };

  const q = query.trim();
  return (
    <div className="smart">
      {q && !folders.some((f) => f.query === q) && (
        <div className="smart-save">
          {naming ? (
            <input
              className="search"
              autoFocus
              placeholder="Name this smart folder, then press Enter"
              value={name}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") save();
                if (e.key === "Escape") setNaming(false);
              }}
              onBlur={() => !name && setNaming(false)}
            />
          ) : (
            <button className="link" onClick={() => setNaming(true)}>
              Save as smart folder
            </button>
          )}
        </div>
      )}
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
