import { useEffect, useMemo, useRef, useState } from "react";
import { Background, Controls, Edge, MarkerType, Node, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import {
  ColumnLineage,
  ColumnRole,
  columnLineage,
  columnNames,
  Duplicates,
  errorMessage,
  GraphNode,
  ProjectGraph,
  projectDuplicates,
  projectGraph,
} from "../api";
import { t } from "../i18n";
import { useTheme } from "../plugins/host";
import PathVariables from "../shell/PathVariables";
import { useProject } from "../shell/project";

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
function describeRole(r: ColumnRole, name: string): string {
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
    const t = setTimeout(() => {
      columnNames(q)
        .then((c) => live && setColumns(c))
        .catch(() => live && setColumns([]));
    }, 120);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [text]);

  const q = text.trim().toLowerCase();
  const files = q
    ? graph.nodes.filter((n) => n.kind !== "missing" && show(n.path).toLowerCase().includes(q)).slice(0, 8)
    : [];
  const choices: { focus: Focus; label: string; kind: string }[] = [
    ...columns.slice(0, 8).map((c) => ({ focus: { kind: "column" as const, name: c }, label: c, kind: "column" })),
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
        placeholder="Focus on a file or a column…"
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
                {c.kind}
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
  const { show, scope } = useProject();
  const theme = useTheme();
  const [graph, setGraph] = useState<ProjectGraph | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [current, setCurrent] = useState<Focus>(null);
  const [depth, setDepth] = useState<Depth>(0);
  const [column, setColumn] = useState<ColumnLineage | null>(null);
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

  // Focus on what was asked for, once the graph has loaded.
  useEffect(() => {
    const { file, column } = parseFocus(focus);
    if (column) setCurrent({ kind: "column", name: column });
    else if (file && graph) {
      const n = graph.nodes.find((n) => n.path.toLowerCase() === file.toLowerCase());
      if (n) setCurrent({ kind: "file", id: n.id });
    }
  }, [graph, focus, focusNonce]);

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
  const downstream = useMemo(() => (graph && selected ? reach(graph, selected, true, depth) : new Set<string>()), [graph, selected, depth]);
  const upstream = useMemo(() => (graph && selected ? reach(graph, selected, false, depth) : new Set<string>()), [graph, selected, depth]);

  // The part of the project to draw: all of it, around a file, or a column's path.
  const shown = useMemo((): ProjectGraph | null => {
    if (!graph) return null;
    if (current?.kind === "column") return column?.graph ?? null;
    if (selected) {
      const keep = new Set([selected, ...upstream, ...downstream]);
      return {
        ...graph,
        nodes: graph.nodes.filter((n) => keep.has(n.id)),
        edges: graph.edges.filter((e) => keep.has(e.from) && keep.has(e.to)),
      };
    }
    const linked = new Set(graph.edges.flatMap((e) => [e.from, e.to]));
    return { ...graph, nodes: graph.nodes.filter((n) => linked.has(n.id)) };
  }, [graph, current, column, selected, upstream, downstream]);

  const { nodes, edges } = useMemo(() => {
    if (!shown) return { nodes: [] as Node[], edges: [] as Edge[] };
    const pos = layout(shown);
    const nodes: Node[] = shown.nodes.map((n) => {
      const role = n.id === selected ? " is-selected" : downstream.has(n.id) ? " is-downstream" : upstream.has(n.id) ? " is-upstream" : "";
      return {
        id: n.id,
        position: pos.get(n.id)!,
        data: {
          label: (
            <>
              <div className="node-name">{show(n.path)}</div>
              {n.column && <div className="node-note">{describeRole(n.column, current?.kind === "column" ? current.name : "")}</div>}
            </>
          ),
        },
        className: `lineage-node kind-${n.kind}${role}${n.column ? " has-note" : ""}`,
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
    return { nodes, edges };
  }, [shown, selected, downstream, upstream, show]);

  if (error) return <div className="message error">{error}</div>;
  if (!graph) return <div className="message">Building the project graph…</div>;

  const open = (n: GraphNode) => n.kind !== "missing" && onOpen(n, n.line);
  const sel = selected ? byId.get(selected) : null;
  const impacted = [...downstream].map((id) => byId.get(id)!).filter(Boolean);
  const impactedScripts = impacted.filter((n) => n.kind === "script");
  const impactedOutputs = impacted.filter((n) => n.kind !== "script");
  const title = current?.kind === "column" ? `Column ${current.name}` : sel ? fileName(sel.path) : "Whole project";

  return (
    <div className="lineage">
      <div className="lineage-main">
        <div className="lineage-bar">
          <FocusPicker graph={graph} onPick={setCurrent} />
          <strong className="lineage-title">{title}</strong>
          {current?.kind === "file" && (
            <label className="muted">
              Steps{" "}
              <select value={depth} onChange={(e) => setDepth(Number(e.target.value) as Depth)}>
                <option value={1}>1</option>
                <option value={2}>2</option>
                <option value={0}>All</option>
              </select>
            </label>
          )}
          <span className="spacer" />
          {current && (
            <button onClick={() => setCurrent(null)} title="Show every link in the project">
              Whole project
            </button>
          )}
        </div>
        <div className="lineage-graph">
          {current?.kind === "column" && !column ? (
            <div className="message">Following {current.name}…</div>
          ) : edges.length === 0 && nodes.length === 0 ? (
            <div className="message">
              {current?.kind === "column"
                ? `No dataset or script in the project has ${current.name}.`
                : "No links between scripts and files were found in this folder yet. frds finds them in Stata, Python, R, SQL and notebook files."}
            </div>
          ) : (
            <ReactFlow
              key={current?.kind === "column" ? `c:${current.name}` : (selected ?? "all") + depth}
              colorMode={theme}
              nodes={nodes}
              edges={edges}
              fitView
              minZoom={0.1}
              nodesConnectable={false}
              nodesDraggable
              onNodeClick={(_, n) => setCurrent({ kind: "file", id: n.id })}
              onNodeDoubleClick={(_, n) => {
                const node = shown?.nodes.find((x) => x.id === n.id);
                if (node) open(node);
              }}
              proOptions={{ hideAttribution: true }}
            >
              <Background gap={24} size={1} />
              <Controls showInteractive={false} />
            </ReactFlow>
          )}
        </div>
      </div>
      <aside className="schema lineage-side">
        <div className="io-section">
          <PathVariables compact />
        </div>
        {current?.kind === "column" ? (
          <div className="io-section column-side">
            <div className="io-title">{current.name}</div>
            <p className="muted impact">
              Matched by name, ignoring case; a rename starts a new name. Dashed links go through a script that never
              names the column, which may drop it.
            </p>
            {column && column.touches.length === 0 && <div className="muted io-empty">No script names it.</div>}
            {column?.touches.map((t, i) => (
              <div
                key={i}
                className="io-item openable touch"
                onClick={() => onOpen({ id: t.script, kind: "script", path: t.script }, t.line)}
                title={t.text}
              >
                <span className="io-path">
                  {fileName(t.script)}:{t.line} <span className={`use-sets how-${t.how}`}>{t.how}</span>
                </span>
                <span className="mono muted touch-text">{t.text}</span>
              </div>
            ))}
          </div>
        ) : sel ? (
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
                  } output${impactedOutputs.length === 1 ? "" : "s"} are affected${depth ? ` within ${depth} step${depth === 1 ? "" : "s"}` : ""}.`}
            </p>
            {[...impactedScripts, ...impactedOutputs].map((n) => (
              <div
                key={n.id}
                className={`io-item${n.kind === "missing" ? " missing" : " openable"}`}
                onClick={() => setCurrent({ kind: "file", id: n.id })}
              >
                <span className="io-path">{show(n.path)}</span>
                <span className={`badge badge-${n.kind === "script" ? "code" : n.kind === "dataset" ? "data" : "text"}`}>
                  {n.kind === "missing" ? "not found" : n.kind}
                </span>
              </div>
            ))}
            {upstream.size > 0 && (
              <>
                <div className="io-title upstream-title">Depends on {upstream.size}</div>
                {[...upstream]
                  .map((id) => byId.get(id)!)
                  .filter(Boolean)
                  .map((n) => (
                    <div key={n.id} className="io-item openable" onClick={() => setCurrent({ kind: "file", id: n.id })}>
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
                file, or pick a file or column above, to draw only what leads to it and what follows from it.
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
                      <div className="muted">{d.reason === "same-file" ? t("lineage.dup.sameFile") : t("lineage.dup.sameShape")}</div>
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
                      <div className="muted">
                        {a.reason === "same-label" ? t("lineage.dup.sameLabel", a.label ?? "") : t("lineage.dup.sameName")}
                      </div>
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
