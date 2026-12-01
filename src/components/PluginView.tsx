import { ReactNode, useEffect, useRef, useState } from "react";
import { fileRef, loadPlugins, makeContext, viewerFor } from "../plugins/host";
import type { ViewerHandle } from "../plugins/types";
import { t } from "../i18n";

interface Props {
  path: string;
  focusLine?: number | null;
  marks?: Map<number, "read" | "write">;
  /** Words to highlight. */
  find?: string[];
  onOpenFile: (path: string, line?: number) => void;
  /** Shown when no plugin handles the file, or the plugin fails. */
  fallback: ReactNode;
}

const NONE: string[] = [];

/** The plugin viewer for a file, or the fallback. */
export default function PluginView({ path, focusLine = null, marks, find = NONE, onOpenFile, fallback }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const handle = useRef<ViewerHandle | null>(null);
  const [state, setState] = useState<"loading" | "plugin" | "fallback">("loading");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setState("loading");
    setError(null);
    (async () => {
      await loadPlugins();
      const found = viewerFor(path);
      if (!live) return;
      if (!found || !host.current) {
        setState("fallback");
        return;
      }
      setState("plugin");
      try {
        const ctx = makeContext(found.plugin, path, { focusLine, marks, find, openFile: onOpenFile });
        const h = await found.viewer.mount(host.current, fileRef(path), ctx);
        if (!live) h.dispose();
        else handle.current = h;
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
      handle.current?.dispose();
      handle.current = null;
    };
    // The viewer is remounted for a new file; focus changes go through setFocusLine.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path]);

  useEffect(() => {
    handle.current?.setFocusLine?.(focusLine);
  }, [focusLine]);

  const findKey = find.join(" ");
  useEffect(() => {
    handle.current?.setFind?.(find);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [findKey]);

  return (
    <>
      {error && <div className="banner error">{error}</div>}
      <div className="plugin-host" ref={host} style={{ display: state === "plugin" ? undefined : "none" }} />
      {state === "fallback" && fallback}
      {state === "loading" && <div className="message">{t("files.loading")}</div>}
    </>
  );
}
