import { useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import { GitBadge } from "./FileTree";
import { gitKey, useGitStatus } from "../shell/git";
import { Background, ControlButton, Controls, Edge, FitViewOptions, MarkerType, Node, ReactFlow, useNodesInitialized, useReactFlow } from "@xyflow/react";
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
import { useContextMenu, type MenuItem } from "../shell/ContextMenu";
import { fileMenu } from "../shell/menus";
import { useZoomInput } from "./zoom";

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

/** Room for the widest node (`max-width` in styles.css) and the edges between columns. */
const COLUMN = 350;
const ROW = 62;
/** Readable at the least: a project too big for the pane opens at this, to be scrolled. */
const READABLE = 0.85;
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
 * Flow's own first fit (which fits them all); with a file in focus, centre on it. */
function FitOnce({ options, centre }: { options: FitViewOptions; centre: string[] | null }) {
  const flow = useReactFlow();
  const ready = useNodesInitialized();
  const done = useRef(false);
  useEffect(() => {
    if (!ready || done.current) return;
    done.current = true;
    // A file in focus is centred by React Flow's own first fit.
    if (centre) return;
    const timer = setTimeout(() => flow.fitView(options), 0);
    return () => clearTimeout(timer);
  }, [ready, flow, options, centre]);
  return null;
}

/** Put a node in the middle of the view, at full size. */
function centreOn(flow: ReturnType<typeof useReactFlow>, id: string) {
  const n = flow.getNode(id);
  if (!n) return;
  const w = n.measured?.width ?? 200;
  const h = n.measured?.height ?? 40;
  void flow.setCenter(n.position.x + w / 2, n.position.y + h / 2, { zoom: Math.max(flow.getZoom(), READABLE), duration: 200 });
}

/** Zoom In, Zoom Out and Actual Size for the drawing; the wheel zooms it already. Back is the whole drawing. */
function ZoomKeys() {
  const flow = useReactFlow();
  const ref = useZoomInput<HTMLSpanElement>(
    (d) => void (d > 0 ? flow.zoomIn({ duration: 150 }) : d < 0 ? flow.zoomOut({ duration: 150 }) : flow.fitView({ duration: 200 })),
    { wheel: false },
  );
  return <span ref={ref} hidden />;
}

/** The control that centres the view on the file in focus. */
function CentreButton({ ids }: { ids: string[] | null }) {
  const flow = useReactFlow();
  if (!ids) return null;
  return (
    <ControlButton title={t("lineage.centre")} onClick={() => centreOn(flow, ids[0])}>
      ◎
    </ControlButton>
  );
}

const LEGEND_SELECTED = "kind-script is-selected"; // i18n-ignore: CSS classes
const LEGEND_UPSTREAM = "kind-script is-upstream"; // i18n-ignore: CSS classes
const LEGEND_DOWNSTREAM = "kind-script is-downstream"; // i18n-ignore: CSS classes
/** Ctrl or Cmd with the wheel zooms. */
const ZOOM_KEYS = ["Control", "Meta"]; // i18n-ignore: key names

/** What the drawing's colours, lines and marks mean. */
function Legend({ onClose }: { onClose: () => void }) {
  const item = (swatch: ReactNode, text: string) => (
    <li>
      <span className="legend-swatch">{swatch}</span>
      <span>{text}</span>
    </li>
  );
  const node = (cls: string) => <span className={`legend-node lineage-node ${cls}`} />;
  return (
    <div className="lineage-legend" role="dialog" aria-label={t("lineage.legend")}>
      <div className="lineage-legend-head">
        <strong>{t("lineage.legend")}</strong>
        <button className="link" onClick={onClose}>
          {t("lineage.legendClose")}
        </button>
      </div>
      <ul>
        {item(node("kind-dataset"), t("lineage.legend.dataset"))}
        {item(node("kind-script"), t("lineage.legend.script"))}
        {item(node("kind-file"), t("lineage.legend.file"))}
        {item(node("kind-missing"), t("lineage.legend.missing"))}
        {item(node("kind-source"), t("lineage.legend.source"))}
        {item(node(LEGEND_SELECTED), t("lineage.legend.selected"))}
        {item(node(LEGEND_UPSTREAM), t("lineage.legend.upstream"))}
        {item(node(LEGEND_DOWNSTREAM), t("lineage.legend.downstream"))}
        {item(<svg width="34" height="10"><line x1="0" y1="5" x2="34" y2="5" className="legend-edge" /></svg>, t("lineage.legend.edge"))}
        {item(<svg width="34" height="10"><line x1="0" y1="5" x2="34" y2="5" className="legend-edge uncertain" /></svg>, t("lineage.legend.uncertain"))}
        {item(<span className="legend-mark">⏱</span>, t("lineage.legend.stale"))}
        {item(<span className="legend-mark git">M</span>, t("lineage.legend.git"))}
      </ul>
    </div>
  );
}

/** A path's folder, as people read it. */
const folderOf = (shown: string) => {
  const cut = Math.max(shown.lastIndexOf("/"), shown.lastIndexOf("\\"));
  return cut > 0 ? shown.slice(0, cut) : "";
};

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
  const project = useProject();
  const { show, scope, openPage } = project;
  const menu = useContextMenu();
  const [legend, setLegend] = useState(false);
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
    let live = true;
    projectDuplicates()
      .then((d) => live && setDups(d))
      .catch(() => live && setDups(null));
    return () => {
      live = false;
    };
  }, [scope, indexVersion]);

  useEffect(() => {
    let live = true;
    setError(null);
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
  // Once for each asking: the graph read again (the index changed) leaves the file since picked in focus.
  const focused = useRef<string | null>(null);
  useEffect(() => {
    const { file, column } = parseFocus(focus);
    const asked = `${focus ?? ""}#${focusNonce ?? ""}`;
    if (column) {
      if (focused.current === asked) return;
      focused.current = asked;
      setCurrent({ kind: "column", name: column });
    } else if (file && graph) {
      if (focused.current === asked) return;
      const n = graph.nodes.find((n) => n.path.toLowerCase() === file.toLowerCase());
      if (n) {
        focused.current = asked;
        setCurrent({ kind: "file", id: n.id });
      } else {
        focused.current = asked;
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
    setError(null);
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
              <div className="node-head" title={staleOf.has(n.path) ? `${show(n.path)}
${staleWhy(staleOf.get(n.path)!)}` : show(n.path)}>
                <FileIcon name={fileName(n.path)} />
                {/* A file that may be out of date is marked by its style, so its name stays its name. */}
                <span className={staleOf.has(n.path) ? "node-name stale" : "node-name"}>{fileName(n.path)}</span>
                {/* Changed since the last commit: what it feeds may be out of date. */}
                <GitBadge status={git.files.get(gitKey(n.path))} />
              </div>
              {folderOf(show(n.path)) && <div className="node-dir">{folderOf(show(n.path))}</div>}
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

  // A file not found, or a database outside the project, has nothing to open.
  const openable = (n: GraphNode) => n.kind !== "missing" && n.kind !== "source";
  const open = (n: GraphNode) => openable(n) && onOpen(n, n.line);
  // The file in focus and the files next to it: what the view centres on.
  const centre = selected && shown ? [selected, ...shown.edges.flatMap((e) => (e.from === selected ? [e.to] : e.to === selected ? [e.from] : []))] : null;
  // A node's menu: focus or centre on it, then what the file's own menu offers.
  const nodeMenu = (ev: ReactMouseEvent, id: string) => {
    ev.preventDefault();
    const n = shown?.nodes.find((x) => x.id === id);
    if (!n) return;
    const here: MenuItem[] = [{ label: t("lineage.focusHere"), icon: "focus", onClick: () => pick({ kind: "file", id: n.id }) }];
    if (!openable(n)) {
      menu.show(ev, [...here, "separator", { label: t("files.menu.copyPath"), icon: "copy", onClick: () => void navigator.clipboard.writeText(n.path) }]);
    } else {
      menu.show(ev, [...here, "separator", ...fileMenu(project, n.path)]);
    }
  };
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
            <span className="lineage-steps">
              <span className="muted">{t("lineage.steps")}</span>
              <span className="segmented-control" role="radiogroup" aria-label={t("lineage.steps")}>
                {([1, 2, 0] as Depth[]).map((d) => (
                  <button key={d} type="button" role="radio" aria-checked={depth === d} className={depth === d ? "on" : ""} onClick={() => setDepth(d)}>
                    {d === 0 ? t("lineage.stepsAll") : d}
                  </button>
                ))}
              </span>
            </span>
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
          <button className="legend-toggle" aria-expanded={legend} onClick={() => setLegend((v) => !v)}>
            {t("lineage.legend")}
          </button>
          {legend && <Legend onClose={() => setLegend(false)} />}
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
              // The whole drawing at a readable size, or the file in focus in the middle, its neighbours either side.
              fitView
              fitViewOptions={centre ? { nodes: [{ id: centre[0] }], minZoom: READABLE, maxZoom: READABLE } : { minZoom: READABLE, maxZoom: 1 }}
              minZoom={0.1}
              // The wheel scrolls, as in any long page; with Ctrl or Cmd it zooms.
              panOnScroll
              zoomOnScroll={false}
              zoomActivationKeyCode={ZOOM_KEYS}
              nodesConnectable={false}
              nodesDraggable
              onNodeContextMenu={(ev, n) => n.id !== UNLINKED_LABEL && nodeMenu(ev, n.id)}
              onNodeClick={(_, n) => n.id !== UNLINKED_LABEL && pick({ kind: "file", id: n.id })}
              onNodeDoubleClick={(_, n) => {
                const node = shown?.nodes.find((x) => x.id === n.id);
                if (node) open(node);
              }}
              proOptions={{ hideAttribution: true }}
            >
              <Background gap={24} size={1} />
              <ZoomKeys />
              <Controls showInteractive={false} fitViewOptions={{ maxZoom: 1 }}>
                <CentreButton ids={centre} />
              </Controls>
              {/* maxZoom: one file on its own would otherwise fill the pane. */}
              <FitOnce options={fitOptions} centre={centre} />
            </ReactFlow>
          )}
          {lonely && <div className="lineage-note">{t("lineage.fileAlone", fileName(lonely))}</div>}
        </div>
      </div>
      <SidePanel className="schema lineage-side" name="lineage">
        <PathVariables compact />
        {current?.kind === "column" ? (
          <PanelSection id="lineage-column" title={current.name} count={column?.touches.length}>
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
                className={openable(sel) ? "openable" : "missing"}
                onClick={() => open(sel)}
                end={openable(sel) && <span className="row-action">{t("lineage.open")}</span>}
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
                      <span className={`badge badge-${n.kind === "script" ? "code" : n.kind === "dataset" || n.kind === "source" ? "data" : "text"}`}>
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
