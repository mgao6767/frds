import { useEffect, useState } from "react";
import { listSmartFolders, listTags, removeSmartFolder, SmartFolder } from "../api";
import { t } from "../i18n";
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
    let live = true;
    listSmartFolders()
      .then((f) => live && setFolders(f))
      .catch(() => live && setFolders([]));
    listTags()
      .then((g) => live && setTags(g))
      .catch(() => live && setTags([]));
    return () => {
      live = false;
    };
  }, [scope, version]);

  const q = query.trim();
  return (
    <div className="smart">
      {folders.length > 0 && <div className="sidebar-title">{t("search.smartFolders")}</div>}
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
            title={t("search.removeSmartFolder")}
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
          <div className="sidebar-title">{t("search.tags")}</div>
          <div className="tag-cloud">
            {tags.map(([tag, n]) => ( // i18n-ignore-next: a tag filter, typed as it is
              <button key={tag} className={`tag${q === `tag:${tag}` ? " active" : ""}`} onClick={() => onQuery(`tag:${tag}`)}>
                #{tag} <span className="muted">{n}</span>
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
