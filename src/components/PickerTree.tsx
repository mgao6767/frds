import { useState } from "react";
import { baseName } from "../api";
import { FileIcon } from "../icons";
import { useProject } from "../shell/project";
import FileTree from "./FileTree";

interface Props {
  /** The file picked, marked in the tree and opened down to at first. */
  selected: string | null;
  /** Files greyed out, which cannot be picked. */
  dim?: (path: string) => boolean;
  /** A file picked: one click, or a double click (`open`) to go on with it. */
  onPick: (path: string, open: boolean) => void;
}

/** The project's folders as the side bar shows them, to pick a file from: for plugins' pages. */
export default function PickerTree({ selected, dim, onPick }: Props) {
  const { folders, settings, indexVersion } = useProject();
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  return (
    <div className="picker-tree">
      {folders.map((f) => {
        const closed = collapsed.has(f);
        return (
          <div key={f} className="root-folder">
            <div
              className="sidebar-title root-title"
              title={f}
              onClick={() =>
                setCollapsed((c) => {
                  const n = new Set(c);
                  if (n.has(f)) n.delete(f);
                  else n.add(f);
                  return n;
                })
              }
            >
              <span className="tree-caret">{closed ? "▸" : "▾"}</span>
              {settings.fileIcons && <FileIcon name={baseName(f)} dir open={!closed} />}
              <span className="tree-name">{baseName(f)}</span>
            </div>
            {!closed && (
              <FileTree
                root={f}
                selected={selected}
                reveal={selected}
                onOpen={(e, { preview }) => onPick(e.path, !preview)}
                onOpenFolder={() => {}}
                version={indexVersion}
                icons={settings.fileIcons}
                showHidden={settings.showHiddenFiles}
                dim={dim ? (e) => dim(e.path) : undefined}
              />
            )}
          </div>
        );
      })}
    </div>
  );
}
