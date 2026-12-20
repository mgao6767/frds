import { ReactNode, useEffect, useRef, useState } from "react";
import type { DatasetInfo as Info } from "../api";
import { makeDatasetContext } from "../plugins/host";
import type { DatasetPanel, ViewerHandle } from "../plugins/types";
import { t } from "../i18n";
import SidePanel from "./SidePanel";

interface Props {
  plugin: string;
  panel: DatasetPanel;
  info: Info;
  name: string;
  showCell: (row: number, column?: string) => void;
  /** The tabs above the panel. */
  tabs: ReactNode;
}

/** A plugin's tab beside the schema, mounted once per dataset. */
export default function DatasetPanelHost({ plugin, panel, info, name, showCell, tabs }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  // The latest callback, so the panel keeps working after the view changes.
  const show = useRef(showCell);
  show.current = showCell;

  useEffect(() => {
    let live = true;
    let handle: ViewerHandle | null = null;
    setError(null);
    const dataset = {
      path: info.path,
      name,
      format: info.format,
      rowCount: info.rowCount,
      counting: info.counting,
      large: info.large,
      sheet: info.sheet,
      columns: info.columns.map((c) => ({ name: c.name, dtype: c.dtype, label: c.label })),
    };
    (async () => {
      if (!host.current) return;
      try {
        const h = await panel.mount(host.current, makeDatasetContext(plugin, dataset, (row, column) => show.current(row, column)));
        if (!live) h.dispose();
        else handle = h;
      } catch (e) {
        console.error(`dataset panel ${panel.id} failed`, e);
        if (live) setError(t("files.plugin.failed", panel.title, e instanceof Error ? e.message : String(e)));
      }
    })();
    return () => {
      live = false;
      handle?.dispose();
      host.current?.replaceChildren();
    };
    // Mounted anew for another file, sheet or panel, not when the row count settles.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [info.path, info.sheet, plugin, panel]);

  return (
    <SidePanel className="schema dataset-panel" name="dataset" width={300}>
      {tabs}
      {error && <div className="banner error">{error}</div>}
      <div className="dataset-panel-host" ref={host} />
    </SidePanel>
  );
}
