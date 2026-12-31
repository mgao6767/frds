import { ReactNode, useEffect, useRef, useState } from "react";
import { fileRef, loadPlugins, makeContext, viewerFor } from "../plugins/host";
import { setTabSettings } from "../shell/viewTools";
import type { ViewerContext, ViewerHandle } from "../plugins/types";
import { t } from "../i18n";
import { stepZoom, useZoomInput, ZoomBadge } from "./zoom";

interface Props {
  path: string;
  focusLine?: number | null;
  /** Changes when the same line is asked for again. */
  focusNonce?: number;
  marks?: Map<number, "read" | "write">;
  /** Words to highlight. */
  find?: string[];
  onOpenFile: (path: string, line?: number) => void;
  /** Shown when no plugin handles the file, or the plugin fails. */
  fallback: ReactNode;
  /** The tab it is in, whose ⚙ shows the viewer's settings. */
  tab?: string;
}

const NONE: string[] = [];

/** The plugin viewer for a file, or the fallback. */
export default function PluginView({ path, focusLine = null, focusNonce, marks, find = NONE, onOpenFile, fallback, tab }: Props) {
  const host = useRef<HTMLDivElement | null>(null);
  const handle = useRef<ViewerHandle | null>(null);
  const [state, setState] = useState<"loading" | "plugin" | "fallback">("loading");
  const [error, setError] = useState<string | null>(null);
  // A viewer with its own zoom is asked to zoom; any other is scaled here.
  const [zoom, setZoom] = useState(1);
  const zoomRef = useZoomInput<HTMLDivElement>((d) => {
    const h = handle.current;
    if (h?.zoom) h.zoom(d as 1 | -1 | 0);
    else if (h) setZoom((z) => stepZoom(z, d));
  });

  // The line and words wanted now: they can change while the viewer is still loading.
  const wanted = useRef({ focusLine, find });
  wanted.current = { focusLine, find };
  const context = useRef<ViewerContext | null>(null);

  useEffect(() => {
    let live = true;
    setState("loading");
    setError(null);
    setZoom(1);
    (async () => {
      // Without its plugins, the file is shown the plain way.
      await loadPlugins().catch((e) => console.error("plugins failed to load", e));
      const found = viewerFor(path);
      if (!live) return;
      if (!found || !host.current) {
        setState("fallback");
        return;
      }
      setState("plugin");
      try {
        const asked = wanted.current;
        const ctx = makeContext(found.plugin, path, { focusLine: asked.focusLine, marks, find: asked.find, openFile: onOpenFile });
        context.current = ctx;
        const h = await found.viewer.mount(host.current, fileRef(path), ctx);
        if (!live) h.dispose();
        else {
          handle.current = h;
          // Asked for another line or other words while it loaded.
          const now = wanted.current;
          if (now.focusLine !== asked.focusLine) h.setFocusLine?.(now.focusLine);
          if (now.find.join(" ") !== asked.find.join(" ")) h.setFind?.(now.find);
          if (tab && h.settings) setTabSettings(tab, h.settings.bind(h), `plugin:${found.plugin}/${found.viewer.id}`); // i18n-ignore: an id
        }
      } catch (e) {
        console.error(`viewer ${found.viewer.id} failed`, e);
        if (!live) return;
        host.current?.replaceChildren();
        setError(t("files.plugin.failed", found.viewer.title, e instanceof Error ? e.message : String(e)));
        setState("fallback");
      }
    })();
    return () => {
      live = false;
      if (tab) setTabSettings(tab, null);
      handle.current?.dispose();
      handle.current = null;
      context.current = null;
    };
    // The viewer is remounted for a new file; focus changes go through setFocusLine.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path]);

  const focused = useRef(focusLine);
  useEffect(() => {
    // Opened again at no line, as before: the viewer stays where it is.
    if (focusLine === null && focused.current === null) return;
    focused.current = focusLine;
    // A viewer still loading reads its context once it is ready.
    if (context.current) context.current.focusLine = focusLine;
    handle.current?.setFocusLine?.(focusLine);
  }, [focusLine, focusNonce]);

  const findKey = find.join(" ");
  useEffect(() => {
    if (context.current) context.current.find = find;
    handle.current?.setFind?.(find);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [findKey]);

  return (
    <>
      {error && <div className="banner error">{error}</div>}
      <div className="plugin-frame" style={{ display: state === "plugin" ? undefined : "none" }}>
        <div
          className={zoom === 1 ? "plugin-host" : "plugin-host zoomed"}
          ref={(e) => {
            host.current = e;
            zoomRef(e);
          }}
          style={{ ["--viewer-zoom" as string]: zoom }}
        />
        <ZoomBadge zoom={zoom} onReset={() => setZoom(1)} />
      </div>
      {state === "fallback" && fallback}
      {state === "loading" && <div className="message">{t("files.loading")}</div>}
    </>
  );
}
