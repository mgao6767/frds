import { useEffect, useMemo, useState } from "react";
import { Background, Controls, Edge, MarkerType, Node, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Duplicates, errorMessage, GraphNode, ProjectGraph, projectDuplicates, projectGraph } from "../api";
import { useTheme } from "../plugins/host";
import PathVariables from "../shell/PathVariables";
import { useProject } from "../shell/project";

interface Props {
  /** A file to select, e.g. from "Show in lineage". */
  focus?: string | null;
  focusNonce?: number;
  indexVersion: number;
  onOpen: (node: GraphNode, line?: number) => void;
}

const COLUMN = 260;
const ROW = 64;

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

/** Every node reachable from `start` following edges in one direction. */
function reach(g: ProjectGraph, start: string, forward: boolean): Set<string> {
  const next = new Map<string, string[]>();
  for (const e of g.edges) {
    const [a, b] = forward ? [e.from, e.to] : [e.to, e.from];
    next.set(a, [...(next.get(a) ?? []), b]);
  }
  const seen = new Set<string>();
  const stack = [start];
  while (stack.length) {
    for (const n of next.get(stack.pop()!) ?? []) {
      if (!seen.has(n)) {
        seen.add(n);
        stack.push(n);
      }
    }
  }
  seen.delete(start);
  return seen;
}

const fileName = (p: string) => p.split(/[\\/]/).pop() ?? p;

export default function LineageView({ focus = null, focusNonce = 0, indexVersion, onOpen }: Props) {
  const { show, scope } = useProject();
  const theme = useTheme();
  const [graph, setGraph] = useState<ProjectGraph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [dups, setDups] = useState<Duplicates | null>(null);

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

  const byId = useMemo(() => new Map((graph?.nodes ?? []).map((n) => [n.id, n])), [graph]);
  // Select the file asked for once the graph has loaded.
  useEffect(() => {
    if (!graph || !focus) return;
    const n = graph.nodes.find((n) => n.path.toLowerCase() === focus.toLowerCase());
    if (n) setSelected(n.id);
  }, [graph, focus, focusNonce]);

  const downstream = useMemo(() => (graph && selected ? reach(graph, selected, true) : new Set<string>()), [graph, selected]);
  const upstream = useMemo(() => (graph && selected ? reach(graph, selected, false) : new Set<string>()), [graph, selected]);

  const { nodes, edges } = useMemo(() => {
    if (!graph) return { nodes: [] as Node[], edges: [] as Edge[] };
    const linked = new Set(graph.edges.flatMap((e) => [e.from, e.to]));
    const shown: ProjectGraph = { ...graph, nodes: graph.nodes.filter((n) => linked.has(n.id)) };
    const pos = layout(shown);
    const nodes: Node[] = shown.nodes.map((n) => {
      const role = !selected
        ? ""
        : n.id === selected
          ? " is-selected"
          : downstream.has(n.id)
            ? " is-downstream"
            : upstream.has(n.id)
              ? " is-upstream"
              : " is-dimmed";
      return {
        id: n.id,
        position: pos.get(n.id)!,
        data: { label: show(n.path) },
        className: `lineage-node kind-${n.kind}${role}`,
        sourcePosition: "right" as Node["sourcePosition"],
        targetPosition: "left" as Node["targetPosition"],
      };
    });
    const edges: Edge[] = graph.edges.map((e) => {
      const active = selected && (e.from === selected || downstream.has(e.from)) && downstream.has(e.to);
      return {
        id: `${e.from}->${e.to}`,
        source: e.from,
        target: e.to,
        animated: !!active,
        className: `${e.certain ? "" : "uncertain "}${active ? "active" : selected ? "dimmed" : ""}`,
        markerEnd: { type: MarkerType.ArrowClosed },
      };
    });
    return { nodes, edges };
  }, [graph, selected, downstream, upstream]);

  if (error) return <div className="message error">{error}</div>;
  if (!graph) return <div className="message">Building the project graph…</div>;

  const sel = selected ? byId.get(selected) : null;
  const impacted = [...downstream].map((id) => byId.get(id)!).filter(Boolean);
  const impactedScripts = impacted.filter((n) => n.kind === "script");
  const impactedOutputs = impacted.filter((n) => n.kind !== "script");

  return (
    <div className="lineage">
      <div className="lineage-graph">
        {edges.length === 0 ? (
          <div className="message">
            No links between scripts and files were found in this folder yet. frds finds them in Stata, Python, R
            and notebook files.
          </div>
        ) : (
          <ReactFlow
            colorMode={theme}
            nodes={nodes}
            edges={edges}
            fitView
            minZoom={0.1}
            nodesConnectable={false}
            nodesDraggable
            onNodeClick={(_, n) => setSelected(n.id === selected ? null : n.id)}
            onNodeDoubleClick={(_, n) => {
              const node = byId.get(n.id);
              if (node && node.kind !== "missing") onOpen(node);
            }}
            onPaneClick={() => setSelected(null)}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={24} size={1} />
            <Controls showInteractive={false} />
          </ReactFlow>
        )}
      </div>
      <aside className="schema lineage-side">
        <div className="io-section">
          <PathVariables compact />
        </div>
        {sel ? (
          <div className="io-section">
            <div className="io-title">{fileName(sel.path)}</div>
            <div className="lineage-path muted">{show(sel.path)}</div>
            {sel.kind !== "missing" && (
              <button className="link" onClick={() => onOpen(sel)}>
                Open
              </button>
            )}
            <p className="impact">
              {downstream.size === 0
                ? "Nothing in the project depends on this."
                : `If this changes, ${impactedScripts.length} script${impactedScripts.length === 1 ? "" : "s"} and ${
                    impactedOutputs.length
                  } output${impactedOutputs.length === 1 ? "" : "s"} are affected.`}
            </p>
            {[...impactedScripts, ...impactedOutputs].map((n) => (
              <div key={n.id} className={`io-item${n.kind === "missing" ? " missing" : " openable"}`} onClick={() => setSelected(n.id)}>
                <span className="io-path">{show(n.path)}</span>
                <span className={`badge badge-${n.kind === "script" ? "code" : n.kind === "dataset" ? "data" : "text"}`}>
                  {n.kind === "missing" ? "not found" : n.kind}
                </span>
              </div>
            ))}
            {upstream.size > 0 && (
              <>
                <div className="io-title upstream-title">Depends on {upstream.size}</div>
                {[...upstream].map((id) => byId.get(id)!).filter(Boolean).map((n) => (
                  <div key={n.id} className="io-item openable" onClick={() => setSelected(n.id)}>
                    <span className="io-path">{show(n.path)}</span>
                  </div>
                ))}
              </>
            )}
          </div>
        ) : (
          <>
            <div className="io-section">
              <div className="io-title">Project</div>
              <div className="muted io-empty">
                {graph.nodes.filter((n) => n.kind === "script").length} scripts ·{" "}
                {graph.nodes.filter((n) => n.kind === "dataset").length} datasets · {graph.edges.length} links. Click a
                file to see what depends on it.
              </div>
            </div>
            <div className="io-section">
              <div className="io-title">
                Broken links <span className="muted">{graph.broken.length}</span>
              </div>
              {graph.broken.length === 0 && <div className="muted io-empty">None found</div>}
              {graph.broken.map((b, i) => (
                <div
                  key={i}
                  className="io-item missing"
                  onClick={() => onOpen({ id: b.script, kind: "script", path: b.script }, b.line)}
                  title={`${b.script}, line ${b.line}`}
                >
                  <span className="io-path">{b.target}</span>
                  <span className="muted io-line">
                    {show(b.script)}:{b.line}
                  </span>
                </div>
              ))}
            </div>
            <div className="io-section">
              <div className="io-title">
                Orphans <span className="muted">{graph.orphans.length}</span>
              </div>
              <div className="muted io-empty">Datasets that no script reads or writes.</div>
              {graph.orphans.map((p) => (
                <div key={p} className="io-item openable" onClick={() => onOpen({ id: p, kind: "dataset", path: p })}>
                  <span className="io-path">{show(p)}</span>
                </div>
              ))}
            </div>
            {dups && (
              <>
                <div className="io-section">
                  <div className="io-title">
                    Possible duplicates <span className="muted">{dups.datasets.length}</span>
                  </div>
                  {dups.datasets.length === 0 && <div className="muted io-empty">None found</div>}
                  {dups.datasets.map((d, i) => (
                    <div key={i} className="dup">
                      <div className="muted">{d.reason}</div>
                      {d.paths.map((p) => (
                        <div key={p} className="io-item openable" onClick={() => onOpen({ id: p, kind: "dataset", path: p })}>
                          <span className="io-path">{show(p)}</span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
                <div className="io-section">
                  <div className="io-title">
                    Same variable, different names <span className="muted">{dups.variables.length}</span>
                  </div>
                  {dups.variables.length === 0 && <div className="muted io-empty">None found</div>}
                  {dups.variables.slice(0, 50).map((a, i) => (
                    <div key={i} className="dup">
                      <div className="muted">{a.reason}</div>
                      {a.names.map(([name, p]) => (
                        <div
                          key={name + p}
                          className="io-item openable"
                          onClick={() => onOpen({ id: p, kind: "dataset", path: p })}
                        >
                          <span className="io-path">
                            <strong>{name}</strong> in {show(p)}
                          </span>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </aside>
    </div>
  );
}
