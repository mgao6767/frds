import { ReactNode, useEffect, useMemo, useState } from "react";
import { Definition, Entry, FileUse, ScriptLinks, scriptLinks } from "../api";
import { formatNumber, t } from "../i18n";
import { useProject } from "../shell/project";
import PluginView from "./PluginView";
import TextView from "./TextView";
import { useMargin } from "./CodeMargin";
import type { Token } from "../plugins/types";
import SidePanel from "./SidePanel";
import { FileRow, PanelSection } from "./PanelSection";
import { placeIn, useCellStarts } from "./notebookPlaces";

interface Props {
  entry: Entry;
  indexVersion: number;
  focusLine: number | null;
  /** Changes when the same line is asked for again. */
  focusNonce?: number;
  /** Words to highlight, e.g. from a search. */
  find?: string[];
  onOpenDataset: (path: string) => void;
  extra?: ReactNode;
}

function FileList({
  id,
  title,
  uses,
  onPick,
  where,
}: {
  id: string;
  title: string;
  uses: FileUse[];
  onPick: (u: FileUse) => void;
  where: (line: number) => string;
}) {
  const { show } = useProject();
  return (
    <PanelSection id={id} title={title} count={uses.length}>
      {uses.length === 0 && <div className="muted io-empty">{t("files.io.none")}</div>}
      {uses.map((u, i) => {
        const shown = u.path && u.exists ? show(u.path) : u.target;
        const state = u.exists ? "" : u.partial ? " unresolved" : " missing";
        return (
          <FileRow
            key={i}
            path={u.path ?? u.target}
            shown={shown}
            className={`${state}${u.dataset && u.exists ? " openable" : ""}`}
            onClick={() => onPick(u)}
            title={
              (u.exists
                ? u.path ?? u.target
                : u.partial
                  ? t("files.io.unresolvedTitle", u.target)
                  : t("files.io.notFoundTitle", u.path ?? u.target)) + (u.note ? `\n${t("files.io.why", u.note)}` : "")
            }
            end={
              <>
                {u.note && u.exists && <span className="io-flag worked-out">{t("files.io.workedOut")}</span>}
                {!u.exists && <span className="io-flag">{u.partial ? t("files.io.unresolved") : t("files.io.notFound")}</span>}
                <span className="muted io-line">{where(u.line)}</span>
              </>
            }
          />
        );
      })}
    </PanelSection>
  );
}

/** Functions, programs and tables a script defines, or the columns it sets. */
function DefList({ id, title, defs, onPick, where }: { id: string; title: string; defs: Definition[]; onPick: (line: number) => void; where: (line: number) => string }) {
  if (defs.length === 0) return null;
  return (
    <PanelSection id={id} title={title} count={defs.length}>
      {defs.slice(0, 300).map((d, i) => (
        <div key={i} className="io-item openable def-item" onClick={() => onPick(d.line)} title={t("files.io.defTitle", d.kind, d.name, where(d.line))}>
          <span className="io-path mono">{d.name}</span>
          <span className="muted io-line">{t("files.io.defLine", d.kind, where(d.line))}</span>
        </div>
      ))}
    </PanelSection>
  );
}

/** A script with the files it reads and writes. */
export default function CodeView({ entry, indexVersion, focusLine, focusNonce, find, onOpenDataset, extra }: Props) {
  const { scope, openFile } = useProject();
  const [links, setLinks] = useState<ScriptLinks | null>(null);
  // The line to show, and how many times one was asked for: the same line asked for again is scrolled to again.
  const [{ line, asked }, setAt] = useState({ line: focusLine, asked: 0 });
  const setLine = (n: number | null) => setAt((at) => ({ line: n, asked: at.asked + 1 }));

  useEffect(() => setLine(focusLine), [focusLine, focusNonce, entry.path]);

  // Another script starts from nothing; the same one read again (the index changed) keeps what it shows
  // until the new links come, so the text is not taken down and drawn again from its top.
  useEffect(() => setLinks(null), [entry.path]);
  useEffect(() => {
    let live = true;
    scriptLinks(entry.path)
      .then((l) => live && setLinks(l))
      .catch(() => live && setLinks({ reads: [], writes: [], defines: [] }));
    return () => {
      live = false;
    };
  }, [scope, entry.path, indexVersion]);

  const marks = useMemo(() => {
    const m = new Map<number, "read" | "write">();
    links?.reads.forEach((u) => m.set(u.line, "read"));
    links?.writes.forEach((u) => m.set(u.line, "write"));
    return m;
  }, [links]);

  // The data each line reads, writes or sets, in the margin.
  const [drawn, setDrawn] = useState<Token[][] | null>(null);
  useEffect(() => setDrawn(null), [entry.path]);
  const margin = useMargin(links, drawn);

  // A notebook's lines are said as its cells: cell 12, line 3.
  const starts = useCellStarts(entry.path, indexVersion);
  const where = (n: number) => {
    const at = starts && placeIn(starts, n);
    return at ? t("files.io.cellLine", formatNumber(at.cell), formatNumber(at.line)) : t("files.io.line", formatNumber(n));
  };

  const pick = (u: FileUse) => {
    if (u.dataset && u.exists && u.path) onOpenDataset(u.path);
    else setLine(u.line);
  };

  return (
    <div className="code-view">
      <div className="data-header">
        <div className="data-title">
          <strong>{entry.name}</strong>
          {links && (
            <span className="muted">
              {t("files.io.counts", formatNumber(links.reads.length), formatNumber(links.writes.length))}
            </span>
          )}
        </div>
      </div>
      {extra}
      <div className="data-body">
        <div className="viewer-body">
          {links ? (
            <PluginView
              path={entry.path}
              focusLine={line}
              focusNonce={asked}
              marks={marks}
              find={find}
              onOpenFile={(p, l) => openFile(p, { line: l })}
              fallback={<TextView entry={entry} marks={marks} focusLine={line} focusNonce={asked} find={find} margin={margin} onLines={setDrawn} />}
            />
          ) : (
            <div className="message">{t("files.loading")}</div>
          )}
        </div>
        {links && (links.reads.length > 0 || links.writes.length > 0 || links.defines.length > 0) && (
          <SidePanel className="schema io" name="script">
            <FileList id="reads" title={t("files.io.reads")} uses={links.reads} onPick={pick} where={where} />
            <FileList id="writes" title={t("files.io.writes")} uses={links.writes} onPick={pick} where={where} />
            <DefList
              id="defines"
              title={t("files.io.defines")}
              defs={links.defines.filter((d) => d.kind !== "column" && d.kind !== "change")}
              onPick={setLine}
              where={where}
            />
            <DefList
              id="sets"
              title={t("files.io.setsColumns")}
              defs={links.defines.filter((d) => d.kind === "column" || d.kind === "change")}
              onPick={setLine}
              where={where}
            />
          </SidePanel>
        )}
      </div>
    </div>
  );
}
