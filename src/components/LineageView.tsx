import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { GitBadge } from "./FileTree";
import { gitKey, useGitStatus } from "../shell/git";
import { Background, Controls, Edge, FitViewOptions, MarkerType, Node, ReactFlow, useNodesInitialized, useReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  ColumnLineage,
  ColumnRole,
  columnLineage,
  columnNames,
  Duplicates,
  errorMessage,
  GraphNode,
  NodeKind,
  ProjectGraph,
  Stale,
  projectDuplicates,
  projectGraph,
} from "../api";
import { t } from "../i18n";
import { useTheme } from "../plugins/host";
import PathVariables from "../shell/PathVariables";
import { useProject } from "../shell/project";
import SidePanel from "./SidePanel";
import { FileRow, PanelSection } from "./PanelSection";
import { FileIcon } from "../icons";

interface Props {
  /** What to focus on: a file's path, or `column:<name>`. */
  focus?: string | null;
  focusNonce?: number;
  indexVersion: number;
  onOpen: (node: GraphNode, line?: number) => void;
}

/** The thing the diagram is drawn around. */
type Focus = { kind: "file"; id: string } | { kind: "column"; name: string } | null;

/** How many steps away from a focused file to draw. */
type Depth = 1 | 2 | 0;

const COLUMN = 260;
const ROW = 64;
/** Files with no link drawn at most; the rest are counted. */
const MAX_UNLINKED = 300;
/** The id of the heading over the files with no link. */
const UNLINKED_LABEL = "label:unlinked";

/** Place nodes in columns so that data flows left to right. */
function layout(g: ProjectGraph): Map<string, { x: number; y: number }> {
  const incoming = new Map<string, string[]>();
  for (const e of g.edges) incoming.set(e.to, [...(incoming.get(e.to) ?? []), e.from]);
  const depth = new Map<string, number>();
  const visiting = new Set<string>();
  const depthOf = (id: string): number => {
    const known = depth.get(id);
    if (known !== undefined) return known;
    if (visiting.has(id)) return 0; // a cycle: stop here
    visiting.add(id);
    const d = Math.max(-1, ...(incoming.get(id) ?? []).map(depthOf)) + 1;
    visiting.delete(id);
    depth.set(id, d);
    return d;
  };
  const columns = new Map<number, GraphNode[]>();
  for (const n of g.nodes) {
    const d = depthOf(n.id);
    columns.set(d, [...(columns.get(d) ?? []), n]);
  }
  // Fill columns left to right, ordering each by the average row of the nodes
  // that feed it so that edges cross less, and centre each column.
  const pos = new Map<string, { x: number; y: number }>();
  const order = [...columns.keys()].sort((a, b) => a - b);
  for (const d of order) {
    const nodes = columns.get(d)!;
    const weight = (n: GraphNode) => {
      const ys = (incoming.get(n.id) ?? []).map((p) => pos.get(p)?.y).filter((y): y is number => y !== undefined);
      return ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : Infinity;
    };
    nodes.sort((a, b) => weight(a) - weight(b) || a.path.localeCompare(b.path));
    const top = -((nodes.length - 1) * ROW) / 2;
    nodes.forEach((n, i) => pos.set(n.id, { x: d * COLUMN, y: top + i * ROW }));
  }
  return pos;
}

/** Place files with no link in a grid under the linked ones (or alone). */
function layoutUnlinked(
  linked: Map<string, { x: number; y: number }>,
  ids: string[],
): { label: { x: number; y: number }; pos: Map<string, { x: number; y: number }> } {
  const ys = [...linked.values()].map((p) => p.y);
  const xs = [...linked.values()].map((p) => p.x);
  const top = ys.length ? Math.max(...ys) + ROW * 2 : 0;
  const left = xs.length ? Math.min(...xs) : 0;
  const across = Math.max(4, Math.ceil(Math.sqrt(ids.length)));
  const pos = new Map<string, { x: number; y: number }>();
  ids.forEach((id, i) => pos.set(id, { x: left + (i % across) * COLUMN, y: top + ROW * 0.75 + Math.floor(i / across) * ROW }));
  return { label: { x: left, y: top }, pos };
}

/** Fit the view to some of its nodes once they are measured, after React
 * Flow's own first fit (which fits them all). */
function FitOnce({ options }: { options: FitViewOptions }) {
  const flow = useReactFlow();
  const ready = useNodesInitialized();
  const done = useRef(false);
  useEffect(() => {
    if (!ready || done.current) return;
    done.current = true;
    const timer = setTimeout(() => flow.fitView(options), 0);
    return () => clearTimeout(timer);
  }, [ready, flow, options]);
  return null;
}

/** Nodes reachable from `start` in one direction, at most `steps` away (0: any). */
function reach(g: ProjectGraph, start: string, forward: boolean, steps = 0): Set<string> {
  const next = new Map<string, string[]>();
  for (const e of g.edges) {
    const [a, b] = forward ? [e.from, e.to] : [e.to, e.from];
    next.set(a, [...(next.get(a) ?? []), b]);
  }
  const seen = new Set<string>();
  let frontier = [start];
  for (let step = 1; frontier.length && (steps === 0 || step <= steps); step++) {
    const after: string[] = [];
    for (const id of frontier) {
      for (const n of next.get(id) ?? []) {
        if (!seen.has(n) && n !== start) {
          seen.add(n);
          after.push(n);
        }
      }
    }
    frontier = after;
  }
  return seen;
}

/** What a file does with the column in focus: "sets at 3 · uses on 2 lines". */
function describeRole(r: ColumnRole, name: string): ReactNode {
  if (r.has) return t("lineage.role.has", name);
  if (r.passes) return t("lineage.role.passes", name);
  const parts: string[] = [];
  if (r.sets.length) parts.push(t("lineage.role.sets", r.sets.join(", ")));
  if (r.changes.length) parts.push(t("lineage.role.changes", r.changes.join(", ")));
  if (r.uses) parts.push(t("lineage.role.uses", r.uses));
  return parts.join(" · ");
}

const fileName = (p: string) => p.split(/[\\/]/).pop() ?? p;

function parseFocus(focus: string | null): { file?: string; column?: string } {
  if (!focus) return {};
  return focus.startsWith("column:") ? { column: focus.slice("column:".length) } : { file: focus };
}

/** A box to pick a file or a column to focus on. */
function FocusPicker({ graph, onPick }: { graph: ProjectGraph; onPick: (f: Focus) => void }) {
  const { show } = useProject();
  const [text, setText] = useState("");
  const [columns, setColumns] = useState<string[]>([]);
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const q = text.trim();
    if (!q) {
      setColumns([]);
      return;
    }
    let live = true;
    const timer = setTimeout(() => {
      columnNames(q)
        .then((c) => live && setColumns(c))
        .catch(() => live && setColumns([]));
    }, 120);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [text]);

  const q = text.trim().toLowerCase();
  const files = q
    ? graph.nodes.filter((n) => n.kind !== "missing" && show(n.path).toLowerCase().includes(q)).slice(0, 8)
    : [];
  const choices: { focus: Focus; label: string; kind: NodeKind | "column" }[] = [
    ...columns.slice(0, 8).map((c) => ({ focus: { kind: "column" as const, name: c }, label: c, kind: "column" as const })),
    ...files.map((n) => ({ focus: { kind: "file" as const, id: n.id }, label: show(n.path), kind: n.kind })),
  ];
  const pick = (f: Focus) => {
    onPick(f);
    setText("");
    setOpen(false);
    box.current?.blur();
  };

  return (
    <div className="focus-picker">
      <input
        ref={box}
        className="search"
        placeholder={t("lineage.focusPlaceholder")}
        value={text}
        spellCheck={false}
        onChange={(e) => {
          setText(e.target.value);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && choices[0]) pick(choices[0].focus);
          if (e.key === "Escape") setOpen(false);
        }}
      />
      {open && choices.length > 0 && (
        <div className="focus-choices">
          {choices.map((c, i) => (
            <div key={i} className="focus-choice" onMouseDown={(e) => e.preventDefault()} onClick={() => pick(c.focus)}>
              <span className={`badge badge-${c.kind === "column" ? "data" : c.kind === "script" ? "code" : c.kind === "dataset" ? "data" : "text"}`}>
                {t("lineage.kind", c.kind)}
              </span>
              <span className="focus-choice-label">{c.label}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function LineageView({ focus = null, focusNonce = 0, indexVersion, onOpen }: Props) {
  const { show, scope, openPage } = useProject();
  const git = useGitStatus();
  const theme = useTheme();
  const [graph, setGraph] = useState<ProjectGraph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [current, setCurrent] = useState<Focus>(null);
  const [depth, setDepth] = useState<Depth>(0);
  const [column, setColumn] = useState<ColumnLineage | null>(null);
  const [dups, setDups] = useState<Duplicates | null>(null);
  /** A file asked for that is not in the graph (not a script or dataset), drawn on its own. */
  const [extra, setExtra] = useState<GraphNode | null>(null);

  useEffect(() => {
    projectDuplicates().then(setDups).catch(() => setDups(null));
  }, [scope, indexVersion]);

  useEffect(() => {
    let live = true;
    projectGraph()
      .then((g) => live && setGraph(g))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [scope, indexVersion]);

  // The graph with the file asked for added, if it is not in it.
  const full = useMemo(
    (): ProjectGraph | null =>
      graph && extra && !graph.nodes.some((n) => n.id === extra.id) ? { ...graph, nodes: [...graph.nodes, extra] } : graph,
    [graph, extra],
  );
  const byId = useMemo(() => new Map((full?.nodes ?? []).map((n) => [n.id, n])), [full]);
  // Files that may be out of date, by path, and why, in words.
  const staleOf = useMemo(() => new Map((graph?.stale ?? []).map((s) => [s.path, s])), [graph]);
  const staleWhy = (s: Stale) => (s.upstream ? t("lineage.staleUpstream", fileName(s.because)) : t("lineage.staleBecause", fileName(s.because), s.newerBy));

  // Focus on what was asked for, once the graph has loaded.
  useEffect(() => {
    const { file, column } = parseFocus(focus);
    if (column) {
      setCurrent({ kind: "column", name: column });
    } else if (file && graph) {
      const n = graph.nodes.find((n) => n.path.toLowerCase() === file.toLowerCase());
      if (n) {
        setCurrent({ kind: "file", id: n.id });
      } else {
        const id = `file:${file.toLowerCase()}`; // i18n-ignore: an id
        setExtra({ id, kind: "file", path: file });
        setCurrent({ kind: "file", id });
      }
    }
  }, [graph, focus, focusNonce]);

  const pick = (f: Focus) => setCurrent(f);

  const columnName = current?.kind === "column" ? current.name : null;
  useEffect(() => {
    if (!columnName) {
      setColumn(null);
      return;
    }
    let live = true;
    setColumn(null);
    columnLineage(columnName)
      .then((c) => live && setColumn(c))
      .catch((e) => live && setError(errorMessage(e)));
    return () => {
      live = false;
    };
  }, [columnName, scope, indexVersion]);

  const selected = current?.kind === "file" ? current.id : null;
  const downstream = useMemo(() => (full && selected ? reach(full, selected, true, depth) : new Set<string>()), [full, selected, depth]);
  const upstream = useMemo(() => (full && selected ? reach(full, selected, false, depth) : new Set<string>()), [full, selected, depth]);

  // The part of the project to draw: all of it, around a file, or a column's path.
  const shown = useMemo((): ProjectGraph | null => {
    if (!graph) return null;
    if (current?.kind === "column") return column?.graph ?? null;
    if (selected && full) {
      const keep = new Set([selected, ...upstream, ...downstream]);
      return {
        ...full,
        nodes: full.nodes.filter((n) => keep.has(n.id)),
        edges: full.edges.filter((e) => keep.has(e.from) && keep.has(e.to)),
      };
    }
    return graph;
  }, [graph, full, current, column, selected, upstream, downstream]);

  // In the whole project, the scripts and datasets no link was found for.
  const unlinked = useMemo(() => {
    if (!shown || current) return [] as GraphNode[];
    const linked = new Set(shown.edges.flatMap((e) => [e.from, e.to]));
    return shown.nodes.filter((n) => !linked.has(n.id)).sort((a, b) => a.path.localeCompare(b.path));
  }, [shown, current]);

  const { nodes, edges } = useMemo(() => {
    if (!shown) return { nodes: [] as Node[], edges: [] as Edge[] };
    // Linked files flow left to right; the others sit in a grid below.
    const alone = new Set(unlinked.map((n) => n.id));
    const pos = layout({ ...shown, nodes: shown.nodes.filter((n) => !alone.has(n.id)) });
    const drawn = unlinked.slice(0, MAX_UNLINKED);
    const grid = layoutUnlinked(pos, drawn.map((n) => n.id));
    grid.pos.forEach((p, id) => pos.set(id, p));
    const nodes: Node[] = shown.nodes.filter((n) => pos.has(n.id)).map((n) => {
      const role = n.id === selected ? " is-selected" : downstream.has(n.id) ? " is-downstream" : upstream.has(n.id) ? " is-upstream" : "";
      return {
        id: n.id,
        position: pos.get(n.id)!,
        data: {
          label: (
            <>
              {/* A file that may be out of date is marked by its style, so its name stays its name. */}
              <div className={staleOf.has(n.path) ? "node-name stale" : "node-name"} title={staleOf.has(n.path) ? staleWhy(staleOf.get(n.path)!) : undefined}>
                {show(n.path)}
                {/* Changed since the last commit: what it feeds may be out of date. */}
                <GitBadge status={git.files.get(gitKey(n.path))} />
              </div>
              {n.column && <div className="node-note">{describeRole(n.column, current?.kind === "column" ? current.name : "")}</div>}
            </>
          ),
        },
        className: `lineage-node kind-${n.kind}${role}${n.column ? " has-note" : ""}`,  // i18n-ignore: CSS classes
        sourcePosition: "right" as Node["sourcePosition"],
        targetPosition: "left" as Node["targetPosition"],
      };
    });
    const edges: Edge[] = shown.edges.map((e) => ({
      id: `${e.from}->${e.to}`,
      source: e.from,
      target: e.to,
      animated: !!selected && (e.from === selected || downstream.has(e.from)) && downstream.has(e.to),
      className: e.certain ? "" : "uncertain",
      markerEnd: { type: MarkerType.ArrowClosed },
    }));
    if (unlinked.length) {
      nodes.push({
        id: UNLINKED_LABEL,
        position: grid.label,
        data: { label: t("lineage.unlinked", unlinked.length, drawn.length) },
        className: "lineage-label",
        selectable: false,
        draggable: false,
        connectable: false,
      });
    }
    return { nodes, edges };
  }, [shown, unlinked, selected, downstream, upstream, show, git]);

  // Open on the linked files and the heading of the rest, when there are
  // both: fitting hundreds of unlinked files too would make the flow unreadable.
  const fitOptions = useMemo((): FitViewOptions => {
    if (!unlinked.length || nodes.length <= unlinked.length + 1) return { maxZoom: 1 };
    const alone = new Set(unlinked.map((n) => n.id));
    return { maxZoom: 1, nodes: nodes.filter((n) => !alone.has(n.id)).map((n) => ({ id: n.id })) };
  }, [nodes, unlinked]);

  if (error) return <div className="message error">{error}</div>;
  if (!graph) return <div className="message">{t("lineage.building")}</div>;

  const open = (n: GraphNode) => n.kind !== "missing" && onOpen(n, n.line);
  const sel = selected ? byId.get(selected) : null;
  const impacted = [...downstream].map((id) => byId.get(id)!).filter(Boolean);
  const impactedScripts = impacted.filter((n) => n.kind === "script");
  const impactedOutputs = impacted.filter((n) => n.kind !== "script");
  const title = current?.kind === "column" ? t("lineage.columnTitle", current.name) : sel ? fileName(sel.path) : t("lineage.wholeProject");
  // The file in focus, when nothing leads to it or follows from it.
  const lonely = sel && edges.length === 0 ? sel.path : null;

  return (
    <div className="lineage">
      <div className="lineage-main">
        <div className="lineage-bar">
          <FocusPicker graph={graph} onPick={pick} />
          <strong className="lineage-title">{title}</strong>
          {current?.kind === "file" && (
            <label className="muted">
              {t("lineage.steps")}{" "}
              <select value={depth} onChange={(e) => setDepth(Number(e.target.value) as Depth)}>
                <option value={1}>1</option>
                <option value={2}>2</option>
                <option value={0}>{t("lineage.stepsAll")}</option>
              </select>
            </label>
          )}
          <span className="spacer" />
          <button
            className={`whole-project${current ? "" : " active"}`}
            disabled={!current}
            onClick={() => pick(null)}
            title={t("lineage.wholeProjectHint")}
          >
            {t("lineage.wholeProject")}
          </button>
        </div>
        <div className="lineage-graph">
          {current?.kind === "column" && !column ? (
            <div className="message">{t("lineage.following", current.name)}</div>
          ) : nodes.length === 0 ? (
            <div className="message">
              {current?.kind === "column"
                ? t("lineage.columnNowhere", current.name)
                : t("lineage.noLinks")}
            </div>
          ) : (
            <ReactFlow
              key={current?.kind === "column" ? `c:${current.name}` : (selected ?? "all") + depth}
              colorMode={theme}
              nodes={nodes}
              edges={edges}
              fitView
              fitViewOptions={{ maxZoom: 1 }}
              minZoom={0.1}
              nodesConnectable={false}
              nodesDraggable
              onNodeClick={(_, n) => n.id !== UNLINKED_LABEL && pick({ kind: "file", id: n.id })}
              onNodeDoubleClick={(_, n) => {
                const node = shown?.nodes.find((x) => x.id === n.id);
                if (node) open(node);
              }}
              proOptions={{ hideAttribution: true }}
            >
              <Background gap={24} size={1} />
              <Controls showInteractive={false} fitViewOptions={{ maxZoom: 1 }} />
              {/* maxZoom: one file on its own would otherwise fill the pane. */}
              <FitOnce options={fitOptions} />
            </ReactFlow>
          )}
          {lonely && <div className="lineage-note">{t("lineage.fileAlone", fileName(lonely))}</div>}
        </div>
      </div>
      <SidePanel className="schema lineage-side" name="lineage">
        <PathVariables compact />
        {current?.kind === "column" ? (
          <PanelSection id="lineage-column" title={current.name} count={column?.touches.length}>
            <p className="muted panel-note">{t("lineage.columnNote")}</p>
            {column && column.touches.length === 0 && <div className="muted io-empty">{t("lineage.noScriptNames")}</div>}
            {column?.touches.map((touch, i) => (
              <div
                key={i}
                className="io-item openable touch"
                onClick={() => onOpen({ id: touch.script, kind: "script", path: touch.script }, touch.line)}
                title={touch.text}
              >
                <span className="touch-head">
                  <FileIcon name={fileName(touch.script)} />
                  <span className="file-row-name">{fileName(touch.script)}</span>
                  <span className="muted io-line">:{touch.line}</span>
                  <span className={`use-sets how-${touch.how}`}>{t("lineage.how", touch.how)}</span>
                </span>
                <span className="mono muted touch-text">{touch.text}</span>
              </div>
            ))}
          </PanelSection>
        ) : sel ? (
          <>
            <PanelSection id="lineage-selected" title={t("lineage.selected")}>
              <FileRow
                path={sel.path}
                shown={show(sel.path)}
                className={sel.kind === "missing" ? "missing" : "openable"}
                onClick={() => open(sel)}
                end={sel.kind !== "missing" && <span className="row-action">{t("lineage.open")}</span>}
              />
              <p className="muted panel-note">
                {downstream.size === 0
                  ? t("lineage.nothingDepends")
                  : t("lineage.impact", impactedScripts.length, impactedOutputs.length, depth)}
              </p>
            </PanelSection>
            {downstream.size > 0 && (
              <PanelSection id="lineage-affected" title={t("lineage.affected")} count={impacted.length}>
                {[...impactedScripts, ...impactedOutputs].map((n) => (
                  <FileRow
                    key={n.id}
                    path={n.path}
                    shown={show(n.path)}
                    className={n.kind === "missing" ? "missing" : "openable"}
                    onClick={() => pick({ kind: "file", id: n.id })}
                    end={
                      <span className={`badge badge-${n.kind === "script" ? "code" : n.kind === "dataset" ? "data" : "text"}`}>
                        {t("lineage.kind", n.kind)}
                      </span>
                    }
                  />
                ))}
              </PanelSection>
            )}
            {upstream.size > 0 && (
              <PanelSection id="lineage-upstream" title={t("lineage.dependsOnTitle")} count={upstream.size}>
                {[...upstream]
                  .map((id) => byId.get(id)!)
                  .filter(Boolean)
                  .map((n) => (
                    <FileRow key={n.id} path={n.path} shown={show(n.path)} className="openable" onClick={() => pick({ kind: "file", id: n.id })} />
                  ))}
              </PanelSection>
            )}
          </>
        ) : (
          <>
            <PanelSection id="lineage-project" title={t("lineage.project")}>
              <p className="muted panel-note">
                {t(
                  "lineage.projectSummary",
                  graph.nodes.filter((n) => n.kind === "script").length,
                  graph.nodes.filter((n) => n.kind === "dataset").length,
                  graph.edges.length,
                )}
              </p>
              <button className="link manifest-open" title={t("lineage.manifestHint")} onClick={() => openPage("manifest")}>
                {t("lineage.manifest")}
              </button>
            </PanelSection>
            <PanelSection id="lineage-broken" title={t("lineage.brokenLinks")} count={graph.broken.length}>
              {graph.broken.length === 0 && <div className="muted io-empty">{t("lineage.noneFound")}</div>}
              {graph.broken.map((b, i) => (
                <FileRow
                  key={i}
                  path={b.target}
                  shown={b.target}
                  className="missing"
                  onClick={() => onOpen({ id: b.script, kind: "script", path: b.script }, b.line)}
                  title={t("lineage.scriptLine", b.script, b.line)}
                  end={
                    <span className="muted io-line">
                      {fileName(b.script)}:{b.line}
                    </span>
                  }
                />
              ))}
            </PanelSection>
            <PanelSection id="lineage-stale" title={t("lineage.stale")} count={graph.stale.length}>
              <p className="muted panel-note">{t("lineage.staleHint")}</p>
              {graph.stale.map((s) => {
                const node = graph.nodes.find((n) => n.path === s.path);
                return (
                  <FileRow
                    key={s.path}
                    path={s.path}
                    shown={show(s.path)}
                    className="openable stale"
                    title={staleWhy(s)}
                    onClick={() => node && onOpen(node)}
                    end={<span className="muted io-line">{staleWhy(s)}</span>}
                  />
                );
              })}
            </PanelSection>
            <PanelSection id="lineage-orphans" title={t("lineage.orphans")} count={graph.orphans.length}>
              <p className="muted panel-note">{t("lineage.orphansHint")}</p>
              {graph.orphans.map((p) => (
                <FileRow key={p} path={p} shown={show(p)} className="openable" onClick={() => onOpen({ id: p, kind: "dataset", path: p })} />
              ))}
            </PanelSection>
            {dups && (
              <>
                <PanelSection id="lineage-duplicates" title={t("lineage.duplicates")} count={dups.datasets.length}>
                  {dups.datasets.length === 0 && <div className="muted io-empty">{t("lineage.noneFound")}</div>}
                  {dups.datasets.map((d, i) => (
                    <div key={i} className="dup">
                      <div className="muted panel-note">{d.reason === "same-file" ? t("lineage.dup.sameFile") : t("lineage.dup.sameShape")}</div>
                      {d.paths.map((p) => (
                        <FileRow key={p} path={p} shown={show(p)} className="openable" onClick={() => onOpen({ id: p, kind: "dataset", path: p })} />
                      ))}
                    </div>
                  ))}
                </PanelSection>
                <PanelSection id="lineage-same-variable" title={t("lineage.sameVariable")} count={dups.variables.length}>
                  {dups.variables.length === 0 && <div className="muted io-empty">{t("lineage.noneFound")}</div>}
                  {dups.variables.slice(0, 50).map((a, i) => (
                    <div key={i} className="dup">
                      <div className="muted panel-note">
                        {a.reason === "same-label" ? t("lineage.dup.sameLabel", a.label ?? "") : t("lineage.dup.sameName")}
                      </div>
                      {a.names.map(([name, p]) => (
                        <FileRow
                          key={name + p}
                          path={p}
                          shown={show(p)}
                          className="openable"
                          onClick={() => onOpen({ id: p, kind: "dataset", path: p })}
                          end={<span className="mono io-line">{name}</span>}
                        />
                      ))}
                    </div>
                  ))}
                </PanelSection>
              </>
            )}
          </>
        )}
      </SidePanel>
    </div>
  );
}
