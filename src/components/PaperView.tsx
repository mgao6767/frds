import { ReactNode, useEffect, useRef, useState } from "react";
import { Entry, errorMessage, Paper, paperInfo } from "../api";
import { formatNumber, t } from "../i18n";
import PluginView from "./PluginView";
import { loadPlugins, makePaperInfoContext, paperInfoList } from "../plugins/host";
import type { ViewerHandle } from "../plugins/types";

/** A paper's title, authors, journal and DOI, with the start of its text. */
interface Props {
  entry: Entry;
  extra?: ReactNode;
  onOpenFile?: (path: string, line?: number) => void;
  /** Words to highlight, e.g. from a search. */
  find?: string[];
  /** A page to show. */
  page?: number | null;
  /** Changes when the same page is asked for again. */
  pageNonce?: number;
  /** Show a page of this paper with a phrase marked (from a plugin's line about it). */
  onShow?: (page: number, phrase?: string) => void;
  /** The tab it is in. */
  tab?: string;
}

/** The lines plugins add under a paper's title, such as the data it uses (frds Pro's Literature). */
function PaperInfoLines({ path, onShow }: { path: string; onShow?: (page: number, phrase?: string) => void }) {
  const host = useRef<HTMLDivElement>(null);
  const show = useRef(onShow);
  show.current = onShow;
  useEffect(() => {
    let live = true;
    const handles: ViewerHandle[] = [];
    void (async () => {
      await loadPlugins();
      for (const { plugin, info } of paperInfoList()) {
        if (!live || !host.current) return;
        const el = document.createElement("div");
        host.current.appendChild(el);
        try {
          const handle = await info.mount(el, makePaperInfoContext(plugin, path, (page, phrase) => show.current?.(page, phrase)));
          // Mounted after the paper changed or the view closed: let go at once.
          if (!live) {
            handle.dispose();
            el.remove();
            return;
          }
          handles.push(handle);
        } catch (e) {
          console.error(`paper info ${plugin} failed`, e);
          el.remove();
        }
      }
    })();
    return () => {
      live = false;
      handles.forEach((h) => h.dispose());
      if (host.current) host.current.textContent = "";
    };
  }, [path]);
  return <div ref={host} className="paper-info" />;
}

export default function PaperView({ entry, extra, onOpenFile, find, page, pageNonce, onShow, tab }: Props) {
  const [paper, setPaper] = useState<Paper | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setPaper(null);
    setError(null);
    paperInfo(entry.path)
      .then((p) => live && setPaper(p))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [entry.path]);

  if (!paper && !error) return <div className="message">{t("files.paper.reading", entry.name)}</div>;
  return (
    <div className="data-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          {paper && <span className="muted">{t("files.paper.pages", paper.pages, formatNumber(paper.pages))}</span>}
        </div>
      </div>
      {extra}
      {/* Its details could not be read (too large, or damaged): its pages may still be. */}
      {error && <div className="banner error">{error}</div>}
      {paper && (
        <div className="paper-meta">
          <div className="paper-title">{paper.title ?? entry.name}</div>
          {paper.authors.length > 0 && <div className="paper-authors">{paper.authors.join(", ")}</div>}
          <div className="muted">
            {[paper.journal, paper.year].filter(Boolean).join(", ")}
            {paper.doi && (
              <>
                {paper.journal || paper.year ? " · " : ""}
                {t("files.paper.doi")} <span className="mono selectable">{paper.doi}</span>
              </>
            )}
          </div>
          <PaperInfoLines path={entry.path} onShow={onShow} />
        </div>
      )}
      <div className="viewer-body">
        <PluginView
          tab={tab}
          path={entry.path}
          focusLine={page}
          focusNonce={pageNonce}
          find={find}
          onOpenFile={onOpenFile ?? (() => {})}
          fallback={paper?.excerpt && <p className="paper paper-excerpt">{paper.excerpt.slice(0, 1500)}…</p>}
        />
      </div>
    </div>
  );
}
