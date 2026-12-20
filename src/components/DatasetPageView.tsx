import { useEffect, useRef, useState } from "react";
import { baseName, errorMessage, openDataset } from "../api";
import { t } from "../i18n";
import { datasetPage, loadPlugins, localTitle, makeDatasetContext, onPluginsChanged, showCellInTab } from "../plugins/host";
import type { DatasetPage, ViewerHandle } from "../plugins/types";

interface Props {
  path: string;
  /** "plugin/page". */
  query: string;
}

/** A plugin's page about a dataset, in a tab of its own. */
export default function DatasetPageView({ path, query }: Props) {
  const [plugin, id] = query.split("/");
  const host = useRef<HTMLDivElement>(null);
  const [page, setPage] = useState<DatasetPage | null>(() => datasetPage(plugin, id));
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Another sheet of a workbook chosen in a view of it: the page is made again for that sheet.
  const [sheetTick, setSheetTick] = useState(0);
  useEffect(() => {
    const chosen = (e: Event) => {
      if ((e as CustomEvent<{ path: string }>).detail.path.toLowerCase() === path.toLowerCase()) setSheetTick((n) => n + 1);
    };
    window.addEventListener("frds:sheet-chosen", chosen);
    return () => window.removeEventListener("frds:sheet-chosen", chosen);
  }, [path]);

  useEffect(() => {
    const find = () => setPage(datasetPage(plugin, id));
    loadPlugins().then(() => {
      find();
      setReady(true);
    });
    return onPluginsChanged(find);
  }, [plugin, id]);

  useEffect(() => {
    if (!page) return;
    let live = true;
    let handle: ViewerHandle | null = null;
    setError(null);
    (async () => {
      try {
        const info = await openDataset(path);
        if (!live || !host.current) return;
        const dataset = {
          path: info.path,
          name: baseName(path),
          format: info.format,
          rowCount: info.rowCount,
          counting: info.counting,
          large: info.large,
          sheet: info.sheet,
          columns: info.columns.map((c) => ({ name: c.name, dtype: c.dtype, label: c.label })),
        };
        const ctx = makeDatasetContext(plugin, dataset, (row, column) => showCellInTab(path, row, column));
        const h = await page.mount(host.current, ctx);
        if (!live) h.dispose();
        else handle = h;
      } catch (e) {
        console.error(`dataset page ${query} failed`, e);
        if (live) setError(t("files.plugin.failed", localTitle(page), errorMessage(e)));
      }
    })();
    return () => {
      live = false;
      handle?.dispose();
      host.current?.replaceChildren();
    };
  }, [page, path, plugin, query, sheetTick]);

  if (ready && !page) {
    return (
      <div className="dataset-page empty-state">
        <p>{t("data.pageMissing", baseName(path))}</p>
      </div>
    );
  }
  return (
    <div className="dataset-page">
      {error && <div className="banner error">{error}</div>}
      <div className="dataset-page-host" ref={host} />
    </div>
  );
}
