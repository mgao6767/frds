import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { baseName, errorMessage } from "../api";
import { t } from "../i18n";
import { filePage, loadPlugins, localTitle, makeFilePageContext, makePageContext, onPluginsChanged, pluginPage, setFilePageTitle } from "../plugins/host";
import type { FilePage, FileTreeOptions, PluginPage, ViewerHandle } from "../plugins/types";
import PickerTree from "./PickerTree";
import { useProject } from "../shell/project";
import { openTabSettings, setTabSettings } from "../shell/viewTools";

interface Props {
  /** The file a file page is about; null for a plugin's page of its own. */
  path: string | null;
  /** "plugin/page", then "|" and the page's own state. */
  query: string;
  /** Bumped when the tab is opened again: the page starts afresh. */
  nonce: number;
  onQuery: (query: string) => void;
  openFile: (path: string, line?: number, find?: string) => void;
  /** The tab it is in, for its settings beside it. */
  tab?: string;
}

/** A plugin's page, about a file or of its own, in a tab of its own. */
export default function FilePageView({ path, query, nonce, onQuery, openFile, tab }: Props) {
  const bar = query.indexOf("|");
  const head = bar < 0 ? query : query.slice(0, bar);
  const arg = bar < 0 ? null : query.slice(bar + 1);
  const [plugin, id] = head.split("/");
  const project = useProject();
  const find = (): FilePage | PluginPage | null => (path === null ? pluginPage(plugin, id) : filePage(plugin, id));
  const host = useRef<HTMLDivElement>(null);
  const [page, setPage] = useState<FilePage | PluginPage | null>(find);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The side bar's trees the page asked for, drawn into its elements with the app's own context.
  const [trees, setTrees] = useState<{ id: number; element: HTMLElement; options: FileTreeOptions }[]>([]);
  const nextTree = useRef(0);
  const latest = useRef({ onQuery, openFile, folders: project.folders });
  latest.current = { onQuery, openFile, folders: project.folders };

  useEffect(() => {
    const look = () => setPage(find());
    loadPlugins().then(() => {
      look();
      setReady(true);
    });
    return onPluginsChanged(look);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [plugin, id, path]);

  // Mounted anew for another file, or when the tab is opened again; not when the page keeps new state.
  const mountKey = `${path}\n${head}\n${nonce}`;

  useEffect(() => {
    if (!page || !host.current) return;
    let live = true;
    let handle: ViewerHandle | null = null;
    setError(null);
    const opts = {
      setArg: (a: string | null) => latest.current.onQuery(a === null ? head : `${head}|${a}`),
      setTitle: (title: string) => setFilePageTitle(head, path ?? "", title),
      openFile: (p: string, line?: number, find?: string) => latest.current.openFile(p, line, find),
      folders: latest.current.folders,
      openSettings: tab ? () => openTabSettings(tab) : undefined,
      fileTree: (element: HTMLElement, options: FileTreeOptions) => {
        const id = ++nextTree.current;
        setTrees((t) => [...t, { id, element, options }]);
        return {
          update: (o: Partial<FileTreeOptions>) => setTrees((t) => t.map((x) => (x.id === id ? { ...x, options: { ...x.options, ...o } } : x))),
          dispose: () => setTrees((t) => t.filter((x) => x.id !== id)),
        };
      },
    };
    Promise.resolve()
      .then(() =>
        path === null ? (page as PluginPage).mount(host.current!, makePageContext(plugin, arg, opts)) : (page as FilePage).mount(host.current!, makeFilePageContext(plugin, path, arg, opts)),
      )
      .then((h) => {
        if (!live) h.dispose();
        else {
          handle = h;
          if (tab && h.settings) setTabSettings(tab, h.settings.bind(h));
        }
      })
      .catch((e) => {
        console.error(`page ${head} failed`, e);
        if (live) setError(t("files.plugin.failed", localTitle(page), errorMessage(e)));
      });
    return () => {
      live = false;
      if (tab) setTabSettings(tab, null);
      handle?.dispose();
      setTrees([]);
      host.current?.replaceChildren();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, mountKey]);

  if (ready && !page) {
    return (
      <div className="dataset-page empty-state">
        <p>{t("data.pageMissing", path === null ? head : baseName(path))}</p>
      </div>
    );
  }
  return (
    <div className="dataset-page">
      {error && <div className="banner error">{error}</div>}
      <div className="dataset-page-host" ref={host} />
      {trees.map((t) => createPortal(<PickerTree selected={t.options.selected} dim={t.options.dim} onPick={t.options.onPick} />, t.element, String(t.id)))}
    </div>
  );
}
