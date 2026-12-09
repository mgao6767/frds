// The docstring of a step in a compiled script, the same in Stata and Python,
// for people and for programs alike (the grammar is at `header` below):
//
//   *===============================================================================
//   * Step 4  filter  decade                                          [85a8760e]
//   *-------------------------------------------------------------------------------
//   * Purpose:    The sample period, and firms with assets.
//   * Operation:  Keep the rows where the year of datadate is between 2010 and
//   *             2019 and at > 0.
//   * Input:      funda   309,786 rows
//   * Output:     decade  151,020 rows
//   * Unit:       gvkey × fyear
//   * Asserts:    rows
//   *===============================================================================
//
// Purpose and Reference are the plan's; Operation is written by frds from
// the step; Input and Output carry the rows the check found; Unit is printed
// only where the check found one row per those columns. The plan file is the
// specification: the docstring does not repeat its parameters.

import { parseExpr } from "./expr.mjs";

const fmt = (n) => Number(n).toLocaleString("en-US");
const WIDTH = 80;

/** Words wrapped to lines of `width` characters at most (a long word stands alone). */
function wrap(text, width) {
  const lines = [];
  let line = "";
  for (const word of String(text).split(/\s+/).filter(Boolean)) {
    if (line && line.length + 1 + word.length > width) {
      lines.push(line);
      line = word;
    } else line = line ? `${line} ${word}` : word;
  }
  if (line) lines.push(line);
  return lines.length ? lines : [""];
}

/** An expression read aloud, a little: functions in words where that is plainer. */
function say(text) {
  try {
    const n = parseExpr(String(text));
    // How tightly each kind of node binds: a child that binds less tightly than its place needs brackets.
    const PREC = { or: 1, and: 2, not: 3, cmp: 4, "+": 5, "-": 5, "*": 6, "/": 6, neg: 7 };
    const prec = (x) => (x.k === "bin" ? PREC[x.op] : PREC[x.k] ?? 9);
    const at = (x, need) => (prec(x) < need ? `(${s(x)})` : s(x));
    const s = (x) => {
      switch (x.k) {
        case "num":
          return x.v;
        case "str":
          return `"${x.v}"`;
        case "missing":
          return "missing";
        case "col":
          return x.name;
        case "neg":
          return `-${at(x.a, 7)}`;
        case "bin": {
          const p = PREC[x.op];
          // The right side of - and / binds as if one tighter: a - (b - c), a / (b * c).
          return `${at(x.a, p)} ${x.op} ${at(x.b, x.op === "-" || x.op === "/" ? p + 1 : p)}`;
        }
        case "cmp":
          if (x.b.k === "missing") return x.op === "==" ? `${at(x.a, 5)} is missing` : `${at(x.a, 5)} has a value`;
          return `${at(x.a, 5)} ${x.op} ${at(x.b, 5)}`;
        case "and":
        case "or":
          return x.parts.map((p) => at(p, PREC[x.k] + 1)).join(` ${x.k} `);
        case "not":
          return `not ${at(x.a, 4)}`;
        case "call": {
          const a = x.args;
          if (x.fn === "inrange") return `${s(a[0])} is between ${s(a[1])} and ${s(a[2])}`;
          if (x.fn === "year") return `the year of ${s(a[0])}`;
          if (x.fn === "month") return `the month of ${s(a[0])}`;
          if (x.fn === "ym") return `${["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][Number(a[1].v) - 1]} ${a[0].v}`;
          if (x.fn === "contains") return `${s(a[0])} contains ${a.slice(1).map((w) => `"${w.v}"`).join(" or ")}`;
          if (x.fn === "missing") return `${s(a[0])} is missing`;
          if (x.fn === "if") return `${s(a[1])} where ${s(a[0])}, else ${s(a[2])}`;
          if (x.fn === "coalesce") return `${s(a[0])}, or ${s(a[1])} where it is missing`;
          return `${x.fn}(${a.map(s).join(", ")})`;
        }
      }
      return "?";
    };
    return s(n);
  } catch {
    return String(text);
  }
}

const list = (xs) => (xs.length <= 1 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);
const STAT_WORDS = { "count()": "the rows", count: "the rows with", sum: "the sum of", mean: "the mean of", median: "the median of", min: "the smallest", max: "the largest", mode: "the most frequent", count_distinct: "the distinct values of", same: "the value, the same in every row, of" };
const stat = (text) => {
  const m = /^\s*(\w+)\s*\(\s*(.*?)\s*\)\s*$/.exec(String(text));
  if (!m) return String(text);
  if (m[1] === "count" && !m[2]) return STAT_WORDS["count()"];
  return `${STAT_WORDS[m[1]] ?? m[1]} ${say(m[2])}`;
};

/** The plan's own wording of a step's formulas and condition, where it uses definitions by name. */
function pick(original, expanded) {
  const out = {};
  if (original.where !== undefined && expanded.where !== undefined) out.where = original.where;
  if (original.define && expanded.define && Object.keys(original.define).join() === Object.keys(expanded.define).join()) out.define = original.define;
  return out;
}

/** An order as a reader says it: "-x" is the largest x first. */
const order = (o) => (String(o).startsWith("-") ? `the largest ${String(o).slice(1)}` : `the smallest ${o}`);

/** What a step does, in a sentence or a few lines. */
export function what(expanded, models, provenance) {
  const step = provenance?.written && provenance.written.op === expanded.op ? { ...expanded, ...pick(provenance.written, expanded) } : expanded;
  switch (step.op) {
    case "load":
      return [`Read ${step.file}.${step.roles?.entity ? ` One row per ${[step.roles.entity, step.roles.time].filter(Boolean).join(" × ")}.` : ""}`];
    case "select": {
      const parts = [];
      if (step.columns) parts.push(`Keep the columns ${list(step.columns)}.`);
      if (step.drop) parts.push(`Drop the columns ${list(step.drop)}.`);
      const ren = Object.entries(step.rename ?? {});
      if (ren.length) parts.push(`Rename ${list(ren.map(([a, b]) => `${a} to ${b}`))}.`);
      return [parts.join(" ")];
    }
    case "filter": {
      const parts = [];
      if (step.where !== undefined) parts.push(`Keep the rows where ${say(step.where)}.`);
      if (step.distinct) parts.push(`${parts.length ? "Then drop" : "Drop"} rows that repeat another in every column.`);
      if (step.first) parts.push(`${parts.length ? "Then keep" : "Keep"} one row per ${step.by.join(" × ")}: the one with ${order(step.first)}.`);
      return [parts.join(" ")];
    }
    case "derive": {
      // The formulas as written: they are the specification, and a paraphrase could mislead.
      const by = `${step.by?.length ? `, group functions over the rows of each ${step.by.join(" × ")}` : ""}${step.order !== undefined ? `, in the order of ${(Array.isArray(step.order) ? step.order : [step.order]).map((o) => (String(o).startsWith("-") ? `${String(o).slice(1)} (descending)` : o)).join(", ")}` : ""}`;
      return [`Make${by}:`, ...Object.entries(step.define).map(([n, f]) => `  ${n} = ${f}`)];
    }
    case "aggregate": {
      const stats = Object.entries(step.compute);
      const by = step.by?.length ? step.by.join(" × ") : null;
      if (by && stats.every(([, st]) => /^\s*same\s*\(/.test(st)))
        return [`One row per ${by}, keeping ${list(stats.map(([n, st]) => { const a = /\((.*)\)/.exec(st)[1].trim(); return a === n ? n : `${a} (as ${n})`; }))}: ${stats.length === 1 ? "a column that is" : "columns that are"} the same in every row of a ${by}.`];
      return [`${by ? `One row per ${by}` : "One row for all the data"}, with:`, ...stats.map(([n, st]) => `  ${n} = ${stat(st)}`)];
    }
    case "join": {
      const rel = { "1:1": "one row to one", "m:1": `many rows of ${step.left} to one of ${step.right}`, "1:m": `one row of ${step.left} to many of ${step.right}`, "m:m": `every row of ${step.left} with every row of ${step.right} that has its keys` }[step.relation];
      const keep = { left: `every row of ${step.left}, matched or not`, matched: "the rows found on both sides", all: "every row of both", unmatched: `the rows of ${step.left} that found no match, with its own columns` }[step.keep];
      return [`Join ${step.left} with ${step.right} on ${list(step.on)}: ${rel}. Keep ${keep}${step.where !== undefined ? `, where ${say(step.where)}` : ""}.`];
    }
    case "append":
      return [`Stack the rows of ${list(step.from)}.${step.tag ? ` ${step.tag} says which each row came from.` : ""}`];
    case "reshape":
      return step.to === "long"
        ? [`Make long: the columns ${list(step.stubs.map((st) => `${st}#`))} become one row per ${step.i.join(" × ")} and ${step.j} (the number #).`]
        : [`Make wide: the rows of each ${step.i.join(" × ")} become columns ${list(step.stubs.map((st) => `${st}#`))}, one per value # of ${step.j}.`];
    case "estimate":
      return [`Estimate ${models.length} model${models.length > 1 ? "s, the columns of one table" : ""}:`, ...models.map((m, k) => `  (${k + 1}) ${m.y} on ${list(m.x)}${m.fe.length ? `; fixed effects ${list(m.fe)}` : ""}; ${m.cluster.length ? `clustered by ${list(m.cluster)}` : "not clustered"}${m.where !== undefined ? `; rows where ${say(m.where)}` : ""}`), ...(step.table ? [`Write the table to ${step.table}.`] : [])];
    case "table": {
      const names = { count: "N", mean: "mean", sd: "SD", p25: "25th percentile", p50: "median", p75: "75th percentile" };
      return [`Write a table of ${step.stats ? list(step.stats.map((x) => names[x])) : "summary statistics (N, mean, SD, quartiles)"} of ${list(step.columns)}, written to ${step.table}.`];
    }
  }
  return [];
}

/** What the assertions under the header hold the run to, as short phrases separated by "; ". */
function asserts(step, info) {
  switch (step.op) {
    case "load":
    case "select":
    case "append":
      return "rows";
    case "filter":
      return step.first ? "rows; one row per key (no tie)" : "rows";
    case "derive": {
      const parts = [];
      if (info?.panel) parts.push(`one row per ${info.panel.entity} × ${info.panel.time} before a ${info.made.some((m) => m.calls.some((c) => c.fn === "lead")) ? "lead" : "lag"}`);
      if (info?.made?.some((m) => m.calls.some((c) => c.fn === "winsor"))) parts.push("values set to each percentile");
      return parts.length ? parts.join("; ") : null;
    }
    case "aggregate": {
      const same = Object.values(step.compute).map((st) => /^\s*same\s*\(\s*(\w+)\s*\)/.exec(st)?.[1]).filter(Boolean);
      return same.length ? `rows; ${list(same)} the same within each ${step.by?.length ? step.by.join(" × ") : "group"}` : "rows";
    }
    case "join":
      return step.keep === "unmatched" ? "rows" : `rows; rows matched; relation ${step.relation}`;
    case "reshape":
      return "rows";
    case "estimate":
      return "rows used by each model; every regressor estimated; clusters where one variable clusters";
    case "table":
      return "rows with each column";
  }
  return null;
}

/**
 * A step's docstring in a script, for people and programs alike: labelled
 * fields in fixed columns, from a fixed vocabulary, so one pattern parses it.
 *
 *   <c> Step <n>  <op>  <id> ... [<mark>]        the step
 *   <c> <Label>: <value>                           a field, value from column 14
 *   <c>             <text>                         the value continued
 *
 * Labels, in order: Purpose (the plan's why), Reference (optional),
 * Operation (written by frds from the step), Input and Output (one data set
 * a line: its id, then its rows, or a table's path), Unit (the columns one
 * row is identified by, joined by " × ", only where the check found it so),
 * Asserts (what the assertions under it hold the run to). A field with
 * nothing to say is left out.
 */
export function header(c, n, step, mark, inputs, info, infoOf, models, provenance) {
  const rule = (ch) => `${c}${ch.repeat(WIDTH - c.length)}`;
  const title = `${c} Step ${n}  ${step.op}  ${step.id}`;
  const out = [rule("="), `${title}${" ".repeat(Math.max(2, WIDTH - title.length - mark.length - 2))}[${mark}]`, rule("-")];
  const first = (label) => `${c} ${`${label}:`.padEnd(11)} `;
  const next = c + " ".repeat(first("x").length - c.length);
  const field = (label, lines) => {
    lines.forEach((line, k) => {
      const item = line.startsWith("  ");
      const head = k === 0 ? first(label) : next;
      // A line that fits keeps its spacing (columns line up); a longer one is wrapped at its words.
      const room = WIDTH - next.length - (item ? 2 : 0);
      const parts = line.trim().length <= room ? [line.trim()] : wrap(line.trim(), WIDTH - next.length - (item ? 6 : 0));
      parts.forEach((w, j) => out.push(`${j === 0 ? head : next}${item ? (j === 0 ? "  " : "      ") : ""}${w}`));
    });
  };
  // Data sets in two columns: the id, and its rows to the right.
  const data = (items) => {
    const counted = items.filter(([, rows]) => rows !== undefined);
    const w = Math.max(0, ...counted.map(([id]) => id.length));
    const r = Math.max(0, ...counted.map(([, rows]) => fmt(rows).length));
    return items.map(([id, rows]) => (rows === undefined ? id : `${id.padEnd(w)}  ${fmt(rows).padStart(r)} ${rows === 1 ? "row" : "rows"}`));
  };
  field("Purpose", [step.why ?? "(not given)"]);
  if (step.reference) field("Reference", [step.reference]);
  // A step from a template says which, and with what.
  if (provenance?.template) field("From", [`template ${provenance.template} (${Object.entries(provenance.with ?? {}).map(([k, v]) => `${k} = ${v}`).join(", ")})`]);
  // The definitions it uses: the script shows them expanded; here they are by name, as the plan writes them.
  field("Operation", what(step, models, provenance));
  if (provenance?.uses?.length) field("Uses", provenance.uses.map((d) => `${d.name} = ${d.text}${d.kind === "constant" && /^ym\(/.test(d.text) ? ` (${say(d.text)})` : ""}`));
  const isTable = step.op === "estimate" || step.op === "table";
  const ins = inputs.map((id) => [id, infoOf(id)?.rows]);
  const outs = [isTable ? [step.table] : [step.id, info?.rows]];
  const both = data([...ins, ...outs]);
  if (ins.length) field("Input", both.slice(0, ins.length));
  field("Output", [...both.slice(ins.length), ...(step.save && !isTable ? [`saved to ${step.save}`] : [])]);
  if (info?.unit) field("Unit", [info.unit.length ? info.unit.join(" × ") : "(one row)"]);
  // What the review found that a reader should know (what a statistic discarded), and what it warned of and the plan left as it is.
  if (info?.notes?.length) field("Found", info.notes);
  if (info?.warnings?.length) field("Warning", info.warnings);
  const a = asserts(step, info);
  if (a) field("Asserts", [a]);
  out.push(rule("="));
  return out;
}

/** Step numbers as a reader says them: "step 21", "steps 32, 33 and 37". */
const steps = (ns) => (ns.length === 1 ? `step ${ns[0]}` : `steps ${ns.slice(0, -1).join(", ")} and ${ns[ns.length - 1]}`);

/**
 * The plan's definitions, once, after the contents: each constant and
 * expression with its value and why, and each template with its
 * parameters, steps and why. Steps' Uses and From lines point here.
 */
export function definitions(c, defs, templates) {
  if (!defs?.length && !templates?.length) return [];
  const out = [`${c}`, `${c} Definitions`, `${c}`];
  const w = Math.max(...(defs ?? []).map((d) => d.name.length), 0);
  const push = (head, text) => {
    const pad = `${c}   ${" ".repeat(head.length)}`;
    wrap(text, WIDTH - pad.length).forEach((t, k) => out.push(k === 0 ? `${c}   ${head}${t}` : `${pad}${t}`));
  };
  for (const kind of ["constant", "expression"]) {
    const ds = (defs ?? []).filter((d) => d.kind === kind);
    if (!ds.length) continue;
    if (out.length > 3) out.push(`${c}`);
    out.push(`${c}   ${kind === "constant" ? "Constants" : "Expressions"}:`);
    for (const d of ds) {
      const value = `${d.text}${kind === "constant" && /^ym\(/.test(d.text) ? ` (${say(d.text)})` : ""}`;
      push(`  ${d.name.padEnd(w)}  `, `${value}. ${d.why}${d.usedIn?.length ? ` Used in ${steps(d.usedIn)}.` : ""}`);
    }
  }
  for (const t of templates ?? []) {
    out.push(`${c}`);
    out.push(`${c}   Template ${t.id}(${Object.entries(t.params ?? {}).map(([p, type]) => `${p}: ${type}`).join(", ")}):`);
    push("  ", `${t.why}${t.usedIn?.length ? ` Used in ${steps(t.usedIn)}.` : ""}`);
    for (const s of t.steps) push("    ", `${s.op} ${Object.entries(s.define ?? s.compute ?? {}).map(([k, v]) => `${k} = ${v}`).join("; ")}`);
  }
  return out;
}

/** The contents of a script: every step, numbered, with its inputs, output rows and unit; read down, the sample's flow. */
export function contents(c, plan, info) {
  const rows = plan.steps.map((s, k) => {
    const i = info?.get(s.id);
    const isTable = s.op === "estimate" || s.op === "table";
    return [
      String(k + 1),
      s.op,
      s.id,
      isTable ? "-" : i?.rows !== undefined ? fmt(i.rows) : "",
      isTable ? s.table : i?.unit ? (i.unit.length ? i.unit.join(" × ") : "(one row)") : "",
      s.op === "join" ? `${s.left} ${s.right}` : Array.isArray(s.from) ? s.from.join(" ") : s.from ?? s.file ?? "",
    ];
  });
  const head = ["step", "op", "id", "rows", "unit", "inputs"];
  // Columns as wide as their widest entry; numbers to the right.
  const width = head.map((h, j) => Math.max(h.length, ...rows.map((r) => r[j].length)));
  const line = (r) => `${c}   ${r.map((v, j) => (j === 0 || j === 3 ? v.padStart(width[j]) : j === r.length - 1 ? v : v.padEnd(width[j]))).join("  ")}`.trimEnd();
  return [`${c} Contents`, `${c}`, line(head), ...rows.map(line)];
}
