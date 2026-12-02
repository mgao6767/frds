// The lineage graph beside the home page's title: a made-up project drawn
// with React Flow, as in frds. It steps through a few files on its own,
// tracing what leads to each and what depends on it; visitors can drag the
// files around or click one to trace it. scripts/build-site.mjs bundles this
// file into js/hero-flow.js.
import { StrictMode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Background,
  BackgroundVariant,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  useNodesState,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import flowCss from "@xyflow/react/dist/base.css?inline";

type Kind = "dataset" | "script" | "output";
type FileData = { name: string; note: string; kind: Kind; role?: string };
type FileNode = Node<FileData, "file">;

// A made-up project. All names and numbers are invented.
const FILES: [string, string, string, Kind, number, number][] = [
  ["financials", "financials.dta", "Stata · 24,000 rows", "dataset", 0, 0],
  ["returns", "returns_monthly.csv", "CSV · 1.2M rows", "dataset", 190, 0],
  ["forecasts", "forecasts.parquet", "Parquet · 310,000 rows", "dataset", 380, 0],
  ["build", "01_build_panel.py", "Python script", "script", 95, 105],
  ["panel", "panel.parquet", "Parquet · 38 columns", "dataset", 95, 210],
  ["regress", "02_regressions.R", "R script", "script", 0, 315],
  ["figures", "03_figures.do", "Stata script", "script", 285, 315],
  ["table3", "table3.tex", "LaTeX table", "output", 0, 420],
  ["table4", "table4.tex", "LaTeX table", "output", 190, 420],
  ["figure2", "figure2.pdf", "Figure", "output", 380, 420],
  ["paper", "paper.tex", "The paper", "output", 190, 525],
];
const LINKS: [string, string][] = [
  ["financials", "build"], ["returns", "build"], ["build", "panel"],
  ["panel", "regress"], ["panel", "figures"], ["forecasts", "figures"],
  ["regress", "table3"], ["regress", "table4"], ["figures", "figure2"],
  ["table3", "paper"], ["table4", "paper"], ["figure2", "paper"],
];
// The files the graph traces on its own, in turn.
const TOUR = ["table3", "financials", "panel", "figure2", "forecasts"];

const START: FileNode[] = FILES.map(([id, name, note, kind, x, y]) => ({
  id, type: "file", position: { x, y }, data: { name, note, kind },
}));
const NAME = new Map(FILES.map((f) => [f[0], f[1]]));
const KIND = new Map(FILES.map((f) => [f[0], f[3]]));

function reach(from: string, forward: boolean): Set<string> {
  const seen = new Set<string>();
  const todo = [from];
  while (todo.length) {
    const at = todo.pop()!;
    for (const [a, b] of LINKS) {
      const next = forward ? (a === at ? b : null) : (b === at ? a : null);
      if (next && !seen.has(next)) { seen.add(next); todo.push(next); }
    }
  }
  return seen;
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** One line about the selected file, in the words frds uses. */
function describe(id: string, up: Set<string>, down: Set<string>): string {
  const count = (ids: Set<string>, kind: Kind) => [...ids].filter((i) => KIND.get(i) === kind).length;
  const parts: string[] = [];
  if (up.size) {
    const data = count(up, "dataset");
    const scripts = count(up, "script");
    parts.push(`made from ${plural(data, "dataset")} by ${plural(scripts, "script")}`);
  }
  if (down.size) {
    const scripts = count(down, "script");
    const files = down.size - scripts;
    const what = [scripts && plural(scripts, "script"), files && plural(files, "file")].filter(Boolean).join(" and ");
    parts.push(`if it changes, ${what} ${down.size === 1 ? "is" : "are"} affected`);
  }
  const text = parts.join("; ");
  return `${NAME.get(id)}: ${text.charAt(0).toUpperCase()}${text.slice(1)}.`;
}

function FileBox({ data }: NodeProps<FileNode>) {
  return (
    <div className={`hf-node kind-${data.kind}${data.role ?? ""}`}>
      <Handle type="target" position={Position.Top} isConnectable={false} />
      <span className="hf-name">{data.name}</span>
      <span className="hf-note">{data.note}</span>
      <Handle type="source" position={Position.Bottom} isConnectable={false} />
    </div>
  );
}
const nodeTypes = { file: FileBox };

function HeroFlow() {
  const still = useMemo(() => matchMedia("(prefers-reduced-motion: reduce)").matches, []);
  const [nodes, , onNodesChange] = useNodesState<FileNode>(START);
  const [selected, setSelected] = useState(TOUR[0]);
  const [paused, setPaused] = useState(still);
  const step = useRef(0);
  const resume = useRef<number>();

  // Trace the next file every few seconds while nobody is using the graph.
  useEffect(() => {
    if (paused) return;
    const timer = setInterval(() => {
      step.current = (step.current + 1) % TOUR.length;
      setSelected(TOUR[step.current]);
    }, 3400);
    return () => clearInterval(timer);
  }, [paused]);

  const hold = useCallback(() => { clearTimeout(resume.current); setPaused(true); }, []);
  const release = useCallback(() => {
    if (still) return;
    clearTimeout(resume.current);
    resume.current = window.setTimeout(() => setPaused(false), 5000);
  }, [still]);

  const up = useMemo(() => reach(selected, false), [selected]);
  const down = useMemo(() => reach(selected, true), [selected]);

  const shown = useMemo(() => nodes.map((n) => ({
    ...n,
    data: {
      ...n.data,
      role: n.id === selected ? " is-selected" : up.has(n.id) ? " is-upstream" : down.has(n.id) ? " is-downstream" : " is-dimmed",
    },
  })), [nodes, selected, up, down]);

  const edges: Edge[] = useMemo(() => LINKS.map(([a, b]) => {
    const lit = ((a === selected || up.has(a)) && (b === selected || up.has(b)))
      || ((a === selected || down.has(a)) && (b === selected || down.has(b)));
    return {
      id: `${a}-${b}`, source: a, target: b,
      animated: lit && !still,
      className: lit ? "is-lit" : "is-dimmed",
      markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16, color: lit ? "var(--accent)" : "var(--rule-strong)" },
    };
  }), [selected, up, down, still]);

  return (
    <div className="hf" onPointerEnter={hold} onPointerLeave={release} onFocus={hold} onBlur={release}>
      <div className="hf-bar">
        <span className="hf-title">Lineage <span>· momentum-leverage</span></span>
        <span className="hf-hint">Drag a file, or click one to trace it</span>
      </div>
      <div className="hf-canvas">
      <ReactFlow<FileNode>
        nodes={shown}
        edges={edges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onNodeClick={(_, n) => { hold(); setSelected(n.id); }}
        fitView
        fitViewOptions={{ padding: 0.06 }}
        nodesConnectable={false}
        elementsSelectable={false}
        panOnDrag={false}
        panOnScroll={false}
        zoomOnScroll={false}
        zoomOnPinch={false}
        zoomOnDoubleClick={false}
        preventScrolling={false}
        minZoom={0.3}
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={1.2} />
      </ReactFlow>
      </div>
      <p className="hf-caption" aria-live="polite">{describe(selected, up, down)}</p>
    </div>
  );
}

const host = document.getElementById("hero-flow");
if (host) {
  // React Flow's own rules go in the earliest layer, so the site's styles win.
  const style = document.createElement("style");
  style.textContent = `@layer flow {\n${flowCss}\n}`;
  document.head.append(style);
  createRoot(host).render(<StrictMode><HeroFlow /></StrictMode>);
  host.classList.add("is-ready");
}
