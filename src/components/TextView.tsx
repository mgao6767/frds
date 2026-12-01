import { KeyboardEvent as ReactKeyboardEvent, MouseEvent as ReactMouseEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { definitions, Entry, errorMessage, readText, TextPreview } from "../api";
import { useContextMenu } from "../shell/ContextMenu";
import { useProject } from "../shell/project";
import { highlight, languageOf, loadPlugins } from "../plugins/host";
import type { Token } from "../plugins/types";

interface Props {
  entry: Entry;
  /** Lines to mark, e.g. where a script reads or writes a file. */
  marks?: Map<number, "read" | "write">;
  /** A line to scroll to and highlight. */
  focusLine?: number | null;
  /** Words to highlight, e.g. from the search that opened the file. */
  find?: string[];
}

const NONE: string[] = [];

const KIND_WORDS: Record<string, string> = {
  function: "function",
  class: "class",
  program: "program",
  table: "table",
  column: "sets",
  change: "changes",
};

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

/** The name under the pointer in a text view. */
function nameAt(container: HTMLElement, x: number, y: number): string | null {
  const pos = document.caretRangeFromPoint?.(x, y);
  if (!pos) return null;
  const node = pos.startContainer;
  const el = node.nodeType === Node.TEXT_NODE ? node.parentElement : (node as Element);
  const text = el?.closest(".line-text");
  if (!text || !container.contains(text)) return null;
  const before = document.createRange();
  before.setStart(text, 0);
  before.setEnd(node, pos.startOffset);
  return nameAround(text.textContent ?? "", before.toString().length);
}

/** The selected text, if it is one name. */
function selectedName(): string | null {
  const s = window.getSelection()?.toString().trim() ?? "";
  return IDENT.test(s) ? s : null;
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

export default function TextView({ entry, marks, focusLine, find = NONE }: Props) {
  const [preview, setPreview] = useState<TextPreview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [words, setWords] = useState(find);
  const [current, setCurrent] = useState(0);
  const container = useRef<HTMLDivElement>(null);
  const { openFile, openPage, openSearch, notify, show } = useProject();
  const menu = useContextMenu();
  const isCode = entry.kind === "code";

  /** Open where `name` is defined: the only place, or a choice of several. */
  const goToDefinition = async (name: string, x: number, y: number) => {
    const sites = await definitions(name, entry.path).catch(() => []);
    if (sites.length === 0) notify(`No definition of ${name} found in the project`);
    else if (sites.length === 1) openFile(sites[0].path, { line: sites[0].line });
    else
      menu.show(
        new MouseEvent("contextmenu", { clientX: x, clientY: y }),
        sites.map((d) => ({
          label: `${KIND_WORDS[d.kind] ?? d.kind} ${d.name}  ${show(d.path)}:${d.line}`,
          onClick: () => openFile(d.path, { line: d.line }),
        })),
      );
  };

  const onClick = (e: ReactMouseEvent) => {
    if (!isCode || !(e.ctrlKey || e.metaKey) || !container.current) return;
    const name = nameAt(container.current, e.clientX, e.clientY);
    if (!name) return;
    e.preventDefault();
    goToDefinition(name, e.clientX, e.clientY);
  };

  const onContextMenu = (e: ReactMouseEvent) => {
    if (!isCode || !container.current) return;
    const name = selectedName() ?? nameAt(container.current, e.clientX, e.clientY);
    if (!name) return;
    const { clientX: x, clientY: y } = e;
    menu.show(e, [
      { label: `Go to definition of ${name}`, shortcut: "F12", onClick: () => goToDefinition(name, x, y) },
      { label: `Show ${name} in lineage`, onClick: () => openPage("lineage", `column:${name}`) },
      { label: `Search the project for ${name}`, onClick: () => openSearch(name) },
      ...(window.getSelection()?.toString()
        ? ["separator" as const, { label: "Copy", onClick: () => navigator.clipboard.writeText(window.getSelection()?.toString() ?? "") }]
        : []),
    ]);
  };

  const onKeyDown = (e: ReactKeyboardEvent) => {
    if (!isCode || e.key !== "F12") return;
    const name = selectedName();
    if (!name) return;
    e.preventDefault();
    const r = window.getSelection()?.getRangeAt(0).getBoundingClientRect();
    goToDefinition(name, r?.left ?? 0, r?.bottom ?? 0);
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
    Promise.all([readText(entry.path), loadPlugins().catch(() => {})])
      .then(([p]) => live && setPreview(p))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [entry.path]);

  const lines = useMemo((): Token[][] => {
    if (!preview) return [];
    return (
      highlight(preview.text, languageOf(entry.path)) ??
      preview.text.split("\n").map((l) => [{ text: l, kind: "plain" as const }])
    );
  }, [preview, entry.path]);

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
  }, [preview, focusLine]);

  // Without a line to go to, show the current match.
  useEffect(() => {
    if (!preview || !total || (focusLine && current === 0)) return;
    const el = container.current?.querySelector(`[data-hit="${current}"]`);
    container.current?.querySelectorAll(".find-hit.current").forEach((m) => m.classList.remove("current"));
    el?.classList.add("current");
    el?.scrollIntoView({ block: "center" });
  }, [preview, total, current, focusLine]);

  if (error) return <div className="message error">{error}</div>;
  if (!preview) return <div className="message">Loading…</div>;
  let seen = 0;
  return (
    <div className="text-view-wrap">
      {words.length > 0 && (
        <div className="find-bar">
          <span>
            {total ? `${current + 1} of ${total}` : "No matches"} for <strong>{words.join(", ")}</strong>
          </span>
          <button className="icon-button" disabled={!total} onClick={() => setCurrent((c) => (c - 1 + total) % total)} title="Previous match">
            ↑
          </button>
          <button className="icon-button" disabled={!total} onClick={() => setCurrent((c) => (c + 1) % total)} title="Next match">
            ↓
          </button>
          <button className="icon-button" onClick={() => setWords(NONE)} title="Stop highlighting">
            ×
          </button>
        </div>
      )}
      <div
        className={`text-view${isCode ? " code-names" : ""}`}
        ref={container}
        tabIndex={-1}
        onClick={onClick}
        onContextMenu={onContextMenu}
        onKeyDown={onKeyDown}
        title={isCode ? "Ctrl+click a name, or select it and press F12, to go to its definition" : undefined}
      >
        <pre>
          {lines.map((line, i) => {
            const n = i + 1;
            const mark = marks?.get(n);
            const cls = ["line", mark ? `mark-${mark}` : "", focusLine === n ? "focus" : "", hits[i].length ? "has-hit" : ""].join(" ");
            const first = seen;
            seen += hits[i].length;
            return (
              <div key={i} className={cls} data-line={n}>
                <span className="lineno">{n}</span>
                <span className="line-text">{hits[i].length ? renderLine(line, hits[i], first) : line.map((t, j) => (t.kind === "plain" ? t.text : <span key={j} className={`tok-${t.kind}`}>{t.text}</span>))}</span>
              </div>
            );
          })}
        </pre>
        {preview.truncated && <div className="message">Showing the first 512 KB of this file.</div>}
      </div>
    </div>
  );
}
