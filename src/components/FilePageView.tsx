import { useEffect, useRef, useState } from "react";
import { baseName, errorMessage } from "../api";
import { t } from "../i18n";
import { filePage, loadPlugins, localTitle, makeFilePageContext, onPluginsChanged, setFilePageTitle } from "../plugins/host";
import type { FilePage, ViewerHandle } from "../plugins/types";

interface Props {
  path: string;
  /** "plugin/page", then "|" and the page's own state. */
  query: string;
  /** Bumped when the tab is opened again: the page starts afresh. */
  nonce: number;
  onQuery: (query: string) => void;
  openFile: (path: string, line?: number) => void;
}

/** A plugin's page about a file, in a tab of its own. */
export default function FilePageView({ path, query, nonce, onQuery, openFile }: Props) {
  const bar = query.indexOf("|");
  const head = bar < 0 ? query : query.slice(0, bar);
  const arg = bar < 0 ? null : query.slice(bar + 1);
  const [plugin, id] = head.split("/");
  const host = useRef<HTMLDivElement>(null);
  const [page, setPage] = useState<FilePage | null>(() => filePage(plugin, id));
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The page keeps its own state; a new arg from the page itself does not mount it again.
  const own = useRef<string | null>(arg);
  const latest = useRef({ onQuery, openFile });
  latest.current = { onQuery, openFile };

  useEffect(() => {
    const find = () => setPage(filePage(plugin, id));
    loadPlugins().then(() => {
      find();
      setReady(true);
    });
    return onPluginsChanged(find);
  }, [plugin, id]);

  // Mounted anew for another file, or when the tab is opened again; not when the page keeps new state.
  const mountKey = `${path}
${head}
${nonce}`;

  useEffect(() => {
    if (!page || !host.current) return;
    let live = true;
    let handle: ViewerHandle | null = null;
    setError(null);
    own.current = arg;
    const ctx = makeFilePageContext(plugin, path, arg, {
      setArg: (a) => {
        own.current = a;
        latest.current.onQuery(a === null ? head : `${head}|${a}`);
      },
      setTitle: (title) => setFilePageTitle(head, path, title),
      openFile: (p, line) => latest.current.openFile(p, line),
    });
    Promise.resolve()
      .then(() => page.mount(host.current!, ctx))
      .then((h) => {
        if (!live) h.dispose();
        else handle = h;
      })
      .catch((e) => {
        console.error(`file page ${head} failed`, e);
        if (live) setError(t("files.plugin.failed", localTitle(page), errorMessage(e)));
      });
    return () => {
      live = false;
      handle?.dispose();
      host.current?.replaceChildren();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, mountKey]);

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
