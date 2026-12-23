import { KeyboardEvent as ReactKeyboardEvent, MouseEvent as ReactMouseEvent, ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { definitions, Entry, errorMessage, gitShowText, readText, TextPreview } from "../api";
import { useLineChanges } from "../shell/git";
import { filePage, openFilePage } from "../plugins/host";
import { formatNumber, t } from "../i18n";
import { useContextMenu } from "../shell/ContextMenu";
import { useProject } from "../shell/project";
import { highlight, languageOf, loadPlugins } from "../plugins/host";
import { compactJson, isJsonFile, useJsonAsSaved } from "./jsonLayout";
import type { Token } from "../plugins/types";
import { useZoom, ZoomBadge } from "./zoom";

interface Props {
  entry: Entry;
  /** Lines to mark, e.g. where a script reads or writes a file. */
  marks?: Map<number, "read" | "write">;
  /** A line to scroll to and highlight. */
  focusLine?: number | null;
  /** Changes when the same line is asked for again. */
  focusNonce?: number;
  /** Words to highlight, e.g. from the search that opened the file. */
  find?: string[];
  /** The file as it was at a commit (by its path then, after a rename), read only; marks of changes are not drawn. */
  version?: { rev: string; revPath?: string | null };
  /** What to show at the right of a line: the data a script's line reads, writes or sets (`CodeMargin`). */
  margin?: Map<number, ReactNode>;
  /** Told the lines as drawn, once read and coloured. */
  onLines?: (lines: Token[][]) => void;
}

const NONE: string[] = [];

const IDENT = /^[\p{L}_][\p{L}\p{N}_]*$/u;
const IDENT_CHAR = /[\p{L}\p{N}_]/u;

/** The name around `offset` in `line`, if there is one. */
function nameAround(line: string, offset: number): string | null {
  let s = offset;
  let e = offset;
  while (s > 0 && IDENT_CHAR.test(line[s - 1])) s--;
  while (e < line.length && IDENT_CHAR.test(line[e])) e++;
  const w = line.slice(s, e);
  return IDENT.test(w) ? w : null;
}

/** A name in a text view and the line it is on. */
interface Spot {
  name: string;
  line: number | null;
}

/** The name at a place in the text, and its line. */
function nameAtNode(container: HTMLElement, node: Node, offset: number): Spot | null {
  const el = node.nodeType === Node.TEXT_NODE ? node.parentElement : (node as Element);
  const text = el?.closest(".line-text");
  if (!text || !container.contains(text)) return null;
  const before = document.createRange();
  before.setStart(text, 0);
  before.setEnd(node, offset);
  const name = nameAround(text.textContent ?? "", before.toString().length);
  const line = Number((text.closest(".line") as HTMLElement | null)?.dataset.line) || null;
  return name ? { name, line } : null;
}

/** The name under the pointer in a text view. */
function nameAt(container: HTMLElement, x: number, y: number): Spot | null {
  const pos = document.caretRangeFromPoint?.(x, y);
  return pos ? nameAtNode(container, pos.startContainer, pos.startOffset) : null;
}

/** The selected name, or the name where the text was last clicked. */
function selectedName(container: HTMLElement): Spot | null {
  const sel = window.getSelection();
  if (!sel || !sel.rangeCount) return null;
  const s = sel.toString().trim();
  if (s && !IDENT.test(s)) return null;
  const r = sel.getRangeAt(0);
  const spot = nameAtNode(container, r.startContainer, r.startOffset);
  return s ? { name: s, line: spot?.line ?? null } : spot;
}

/** Where the words occur in a line, as [start, end) pairs. */
function matches(text: string, re: RegExp | null): [number, number][] {
  if (!re) return [];
  const out: [number, number][] = [];
  re.lastIndex = 0;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    out.push([m.index, m.index + m[0].length]);
    if (m[0].length === 0) re.lastIndex++;
  }
  return out;
}

/** A line's tokens with the matching stretches wrapped in <mark>. */
function renderLine(tokens: Token[], hits: [number, number][], firstHit: number): ReactNode[] {
  const out: ReactNode[] = [];
  let pos = 0;
  let h = 0;
  tokens.forEach((t, j) => {
    const start = pos;
    const end = pos + t.text.length;
    pos = end;
    const pieces: ReactNode[] = [];
    let at = start;
    while (h < hits.length && hits[h][0] < end) {
      const [a, b] = hits[h];
      if (b <= at) {
        h++;
        continue;
      }
      const s = Math.max(a, at);
      const e = Math.min(b, end);
      if (s > at) pieces.push(t.text.slice(at - start, s - start));
      pieces.push(
        <mark key={`${j}-${s}`} className="find-hit" data-hit={firstHit + h}>
          {t.text.slice(s - start, e - start)}
        </mark>,
      );
      at = e;
      if (b <= end) h++;
      else break;
    }
    if (at < end) pieces.push(t.text.slice(at - start));
    out.push(
      t.kind === "plain" ? (
        <span key={j}>{pieces}</span>
      ) : (
        <span key={j} className={`tok-${t.kind}`}>
          {pieces}
        </span>
      ),
    );
  });
  return out;
}

export default function TextView({ entry, marks, focusLine, focusNonce, find = NONE, version, margin, onLines }: Props) {
  const [preview, setPreview] = useState<TextPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [words, setWords] = useState(find);
  const [current, setCurrent] = useState(0);
  const container = useRef<HTMLDivElement | null>(null);
  const { zoom, setZoom, ref: zoomRef } = useZoom<HTMLDivElement>();
  const { openFile, openPage, openSearch, notify, show } = useProject();
  const menu = useContextMenu();
  const isCode = entry.kind === "code";

  /** Open where `name` is defined: the only place, or a choice of several. */
  const goToDefinition = async ({ name, line }: Spot, x: number, y: number) => {
    let sites;
    try {
      sites = await definitions(name, entry.path, line);
    } catch (e) {
      notify(errorMessage(e));
      return;
    }
    if (sites.length === 0) notify(t("files.text.noDefinition", name));
    else if (sites.length === 1) openFile(sites[0].path, { line: sites[0].line });
    else
      menu.show(
        new MouseEvent("contextmenu", { clientX: x, clientY: y }),
        sites.map((d) => ({
          label: t("files.text.defSite", d.kind, d.name, `${show(d.path)}:${d.line}`),
          icon: "file" as const,
          onClick: () => openFile(d.path, { line: d.line }),
        })),
      );
  };

  const onClick = (e: ReactMouseEvent) => {
    if (!isCode || !(e.ctrlKey || e.metaKey) || !container.current) return;
    const spot = nameAt(container.current, e.clientX, e.clientY);
    if (!spot) return;
    e.preventDefault();
    goToDefinition(spot, e.clientX, e.clientY);
  };

  const onContextMenu = (e: ReactMouseEvent) => {
    if (!isCode || !container.current) return;
    const spot = (window.getSelection()?.toString().trim() ? selectedName(container.current) : null) ?? nameAt(container.current, e.clientX, e.clientY);
    if (!spot) return;
    const { name } = spot;
    const { clientX: x, clientY: y } = e;
    menu.show(e, [
      // Copying what is selected comes first, as in any text; then where the name leads.
      ...(window.getSelection()?.toString()
        ? [{ label: t("files.text.copy"), icon: "copy" as const, shortcut: "Ctrl+C", onClick: () => navigator.clipboard.writeText(window.getSelection()?.toString() ?? "") }, "separator" as const]
        : []),
      { label: t("files.text.goToDefinition", name), icon: "goto", code: name, shortcut: "F12", onClick: () => goToDefinition(spot, x, y) },
      { label: t("files.text.showInLineage", name), icon: "lineage", code: name, onClick: () => openPage("lineage", `column:${name}`) },
      { label: t("files.text.searchProject", name), icon: "search", code: name, onClick: () => openSearch(name) },
    ]);
  };

  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (!isCode || e.key !== "F12" || !container.current) return;
    const spot = selectedName(container.current);
    if (!spot) return;
    e.preventDefault();
    const r = window.getSelection()?.getRangeAt(0).getBoundingClientRect();
    goToDefinition(spot, r?.left ?? 0, r?.bottom ?? 0);
  };

  const findKey = find.join(" ");
  useEffect(() => {
    setWords(find);
    setCurrent(0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [findKey]);

  useEffect(() => {
    let live = true;
    setPreview(null);
    setError(null);
    // Highlighters come from plugins, so wait for them before showing the text.
    Promise.all([version ? gitShowText(entry.path, version.rev, version.revPath) : readText(entry.path), loadPlugins().catch(() => {})])
      .then(([p]) => live && setPreview(p))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [entry.path, version?.rev, version?.revPath]);

  // Lines changed since the last commit, beside the line numbers.
  const changes = useLineChanges(version ? null : entry.path);
  const changed = useMemo(() => {
    const at = new Map<number, "added" | "changed">();
    const deletedBefore = new Set<number>();
    for (const c of changes) {
      if (c.kind === "deleted") deletedBefore.add(c.from);
      else for (let n = c.from; n < c.to; n++) at.set(n, c.kind);
    }
    return { at, deletedBefore };
  }, [changes]);
  // With Compare (frds Pro), a mark opens the file against its last commit.
  const compareWithHead = () => {
    if (filePage("frds.pro.compare", "compare")) openFilePage(entry.path, "frds.pro.compare", "compare", JSON.stringify({ with: entry.path, withRev: "HEAD", withShort: "HEAD" }));
  };

  // JSON is laid out compactly unless it is wanted as saved, or opened at a line of the file as saved (a search's
  // hit): its values stay as written, only the space between them changes.
  const [jsonAsSaved] = useJsonAsSaved();
  const laidOut = useMemo(
    () => (preview && !preview.truncated && !focusLine && !jsonAsSaved && isJsonFile(entry.path) ? compactJson(preview.text) : null),
    [preview, focusLine, jsonAsSaved, entry.path],
  );
  const lines = useMemo((): Token[][] => {
    if (!preview) return [];
    const text = laidOut ?? preview.text;
    return highlight(text, languageOf(entry.path)) ?? text.split("\n").map((l) => [{ text: l, kind: "plain" as const }]);
  }, [preview, laidOut, entry.path]);
  useEffect(() => {
    if (preview) onLines?.(lines);
  }, [lines, preview, onLines]);

  // Where each line with something in the margin is, measured, so wrapped lines are followed too.
  const pre = useRef<HTMLPreElement>(null);
  const [tops, setTops] = useState<Map<number, number>>(new Map());
  const marginKey = margin ? [...margin.keys()].join(",") : "";
  useLayoutEffect(() => {
    const el = pre.current;
    if (!el || !marginKey) return;
    const measure = () => {
      const next = new Map<number, number>();
      for (const n of marginKey.split(",")) {
        const line = el.querySelector<HTMLElement>(`[data-line="${n}"]`);
        if (line) next.set(Number(n), line.offsetTop);
      }
      setTops((old) => (old.size === next.size && [...next].every(([k, v]) => old.get(k) === v) ? old : next));
    };
    measure();
    const seen = new ResizeObserver(measure);
    seen.observe(el);
    return () => seen.disconnect();
  }, [marginKey, lines]);

  const re = useMemo(
    () =>
      words.length ? new RegExp(words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gi") : null,
    [words],
  );
  const hits = useMemo(() => lines.map((l) => matches(l.map((t) => t.text).join(""), re)), [lines, re]);
  const total = hits.reduce((n, h) => n + h.length, 0);

  useEffect(() => {
    if (!preview || !focusLine) return;
    container.current?.querySelector(`[data-line="${focusLine}"]`)?.scrollIntoView({ block: "center" });
  }, [preview, focusLine, focusNonce]);

  // Without a line to go to, show the current match.
  useEffect(() => {
    if (!preview || !total || (focusLine && current === 0)) return;
    const el = container.current?.querySelector(`[data-hit="${current}"]`);
    container.current?.querySelectorAll(".find-hit.current").forEach((m) => m.classList.remove("current"));
    el?.classList.add("current");
    el?.scrollIntoView({ block: "center" });
  }, [preview, total, current, focusLine]);

  if (error) return <div className="message error">{error}</div>;
  if (!preview) return <div className="message">{t("files.loading")}</div>;
  let seen = 0;
  return (
    <div className="text-view-wrap">
      {words.length > 0 && (
        <div className="find-bar">
          <span>
            {t("files.text.findStatus", total ? formatNumber(current + 1) : null, formatNumber(total), <strong>{words.join(", ")}</strong>)}
          </span>
          <button className="icon-button" disabled={!total} onClick={() => setCurrent((c) => (c - 1 + total) % total)} title={t("files.text.prevMatch")}>
            ↑
          </button>
          <button className="icon-button" disabled={!total} onClick={() => setCurrent((c) => (c + 1) % total)} title={t("files.text.nextMatch")}>
            ↓
          </button>
          <button className="icon-button" onClick={() => setWords(NONE)} title={t("files.text.stopHighlighting")}>
            ×
          </button>
        </div>
      )}
      <div
        className={`text-view${isCode ? " code-names" : ""}${margin?.size ? " has-margin" : ""}`}
        ref={(e) => {
          container.current = e;
          zoomRef(e);
        }}
        tabIndex={-1}
        onClick={onClick}
        onContextMenu={onContextMenu}
        onKeyDown={onKeyDown}
        title={isCode ? t("files.text.ctrlClickHint") : undefined}
      >
        <div className="text-view-body" style={zoom === 1 ? undefined : { zoom }}>
        <div className="text-view-code">
        <pre ref={pre}>
          {lines.map((line, i) => {
            const n = i + 1;
            const mark = marks?.get(n);
            const cls = ["line", mark ? `mark-${mark}` : "", focusLine === n ? "focus" : "", hits[i].length ? "has-hit" : ""].join(" ");
            const first = seen;
            seen += hits[i].length;
            return (
              <div key={i} className={cls} data-line={n}>
                {/* Before the line number: beside it are the marks of what a script reads and writes. */}
                {changes.length > 0 && !laidOut && <GitMark kind={changed.at.get(n)} deleted={changed.deletedBefore.has(n)} onClick={compareWithHead} />}
                <span className="lineno">{n}</span>
                <span className="line-text">{hits[i].length ? renderLine(line, hits[i], first) : line.map((t, j) => (t.kind === "plain" ? t.text : <span key={j} className={`tok-${t.kind}`}>{t.text}</span>))}</span>
              </div>
            );
          })}
        </pre>
        </div>
        {/* Beside the code, not over it: only the code scrolls sideways, and each entry is level with its line. */}
        {margin && margin.size > 0 && (
          <div className="text-view-margin">
            {[...margin].map(([n, node]) =>
              tops.has(n) ? (
                <div key={n} className="margin-slot" style={{ top: tops.get(n) }}>
                  {node}
                </div>
              ) : null,
            )}
          </div>
        )}
        </div>
      {preview.truncated && <div className="message">{t("files.text.truncated")}</div>}
      </div>
      <ZoomBadge zoom={zoom} onReset={() => setZoom(1)} />
    </div>
  );
}

/** A line's mark of what changed since the last commit: a bar for added or changed, a wedge where lines were deleted. */
function GitMark({ kind, deleted, onClick }: { kind?: "added" | "changed"; deleted: boolean; onClick: () => void }) {
  if (!kind && !deleted) return <span className="git-gutter" />;
  const title = [kind === "added" ? t("files.git.lineAdded") : kind === "changed" ? t("files.git.lineChanged") : "", deleted ? t("files.git.lineDeleted") : "", filePage("frds.pro.compare", "compare") ? t("files.git.compareHint") : ""].filter(Boolean).join(". ");
  return <span className={`git-gutter${kind ? ` git-line-${kind}` : ""}${deleted ? " git-line-deleted" : ""}`} title={title} onClick={onClick} />;
}
