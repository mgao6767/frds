import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { baseName, errorMessage } from "../api";
import { t } from "../i18n";
import { filePage, loadPlugins, localTitle, makeFilePageContext, makePageContext, onPluginsChanged, pluginPage, setFilePageTitle } from "../plugins/host";
import type { DataViewOptions, FilePage, FileTreeOptions, PluginPage, SqlEditorOptions, ViewerHandle } from "../plugins/types";
import PageDataView, { type PageDataViewLife } from "./PageDataView";
import PickerTree from "./PickerTree";
import QueryEditor, { type QueryEditorControl } from "./QueryEditor";
import { useProject } from "../shell/project";
import { openTabSettings, setTabSettings } from "../shell/viewTools";

/** A SQL editor a page asked for: its query is kept here, so it can be set before it is drawn. */
interface SqlEditorEntry {
  id: number;
  element: HTMLElement;
  options: SqlEditorOptions;
  value: string;
  control: { current: QueryEditorControl | null };
}

/** A data viewer a page asked for, drawn into its element. */
interface DataViewEntry {
  id: number;
  element: HTMLElement;
  path: string;
  name?: string;
  life: PageDataViewLife;
}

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
  // The SQL editors the page asked for, frds's own, drawn into its elements likewise.
  const [editors, setEditors] = useState<SqlEditorEntry[]>([]);
  const editorList = useRef<SqlEditorEntry[]>([]);
  editorList.current = editors;
  // The data viewers the page asked for (a query's rows), frds's own, drawn into its elements likewise.
  const [dataViews, setDataViews] = useState<DataViewEntry[]>([]);
  const setEditorValue = (id: number, value: string) => setEditors((list) => list.map((x) => (x.id === id ? { ...x, value } : x)));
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
      sqlEditor: (element: HTMLElement, options: SqlEditorOptions) => {
        const id = ++nextTree.current;
        const control: SqlEditorEntry["control"] = { current: null };
        setEditors((list) => [...list, { id, element, options, value: options.value, control }]);
        return {
          setValue: (sql: string) => setEditorValue(id, sql),
          insert: (text: string) => {
            if (control.current) return control.current.insert(text);
            // Not drawn yet: the text goes at the end.
            const entry = editorList.current.find((x) => x.id === id);
            const next = (entry?.value ?? options.value) + text;
            setEditorValue(id, next);
            options.onChange(next);
          },
          focus: () => control.current?.focus(),
          dispose: () => setEditors((list) => list.filter((x) => x.id !== id)),
        };
      },
      dataView: (element: HTMLElement, file: string, options?: DataViewOptions) => {
        const id = ++nextTree.current;
        let closed = () => {};
        const gone = new Promise<void>((resolve) => (closed = resolve));
        const life: PageDataViewLife = { mounted: false, live: false, keep: false, closed: () => closed() };
        setDataViews((list) => [...list, { id, element, path: file, name: options?.name, life }]);
        let disposed = false;
        return {
          keepOpen: () => {
            life.keep = true;
          },
          dispose: () => {
            if (!disposed) {
              disposed = true;
              setDataViews((list) => list.filter((x) => x.id !== id));
              // Never drawn: nothing here opened the file.
              if (!life.mounted) closed();
            }
            return gone;
          },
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
      setEditors([]);
      setDataViews([]);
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
      {editors.map((e) =>
        createPortal(
          <div className="query-editor">
            <QueryEditor
              value={e.value}
              onChange={(sql) => {
                setEditorValue(e.id, sql);
                e.options.onChange(sql);
              }}
              onRun={() => e.options.onRun()}
              placeholder={e.options.placeholder}
              names={e.options.names}
              files={e.options.files ?? true}
              control={e.control}
            />
          </div>,
          e.element,
          String(e.id),
        ),
      )}
      {dataViews.map((d) => createPortal(<PageDataView path={d.path} name={d.name} life={d.life} />, d.element, String(d.id)))}
    </div>
  );
}
