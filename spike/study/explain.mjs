// The standard header of a step in a compiled script, the same in Stata and
// Python, so the script reads with little effort:
//
//   *------------------------------------------------------------------------------
//   * 4. RESTRICT  decade                                                [85a8760e]
//   *
//   *   What    Keeps the rows where the year of datadate is between 2010 and 2019
//   *           and at > 0.
//   *   Why     The sample period, and firms with assets.
//   *   In      funda (309,786 rows)
//   *   Out     decade (151,020 rows)
//   *   Params  keep = "inrange(year(datadate), 2010, 2019) and at > 0"
//   *   Checks  the rows kept
//   *------------------------------------------------------------------------------
//
// `What` is written by frds from the step itself; `Why` is the plan's own
// (the agent must give one); `In` and `Out` are the data, with the rows the
// check found; `Checks` names what the assertions under it hold the run to.
// The mark in brackets ties the section to the step's specification.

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

/** What a step does, in a sentence or a few lines. */
export function what(step, models) {
  switch (step.kind) {
    case "load":
      return [`Reads ${step.file}.${step.roles?.entity ? ` One row per ${[step.roles.entity, step.roles.time].filter(Boolean).join(" × ")}.` : ""}`];
    case "select": {
      const parts = [];
      if (step.columns) parts.push(`Keeps the columns ${list(step.columns)}.`);
      const ren = Object.entries(step.rename ?? {});
      if (ren.length) parts.push(`Renames ${list(ren.map(([a, b]) => `${a} to ${b}`))}.`);
      if (step.distinct) parts.push("Drops rows that repeat another in every column.");
      return [parts.join(" ")];
    }
    case "restrict": {
      const parts = [];
      if (step.keep !== undefined) parts.push(`Keeps the rows where ${say(step.keep)}.`);
      const then = parts.length ? "Then keeps" : "Keeps";
      if (step.one_per) parts.push(`${then} one row per ${step.one_per.keys.join(" × ")}: the one with the largest ${step.one_per.largest}.`);
      if (step.latest) parts.push(`${then} one row per entity and time: the one with the latest ${step.latest.by}.`);
      return [parts.join(" ")];
    }
    case "construct":
      // The formulas as written: they are the specification, and a paraphrase could mislead.
      return ["Makes:", ...Object.entries(step.define).map(([n, f]) => `  ${n} = ${f}`)];
    case "aggregate": {
      const stats = Object.entries(step.compute);
      const by = step.by?.length ? step.by.join(" × ") : null;
      if (by && stats.every(([, st]) => /^\s*same\s*\(/.test(st)))
        return [`One row per ${by}, keeping ${list(stats.map(([n, st]) => { const a = /\((.*)\)/.exec(st)[1].trim(); return a === n ? n : `${a} (as ${n})`; }))}: columns that are the same in every row of a ${by}.`];
      return [`${by ? `One row per ${by}` : "One row for all the data"}, with:`, ...stats.map(([n, st]) => `  ${n} = ${stat(st)}`)];
    }
    case "annotate":
      return [`Adds to each row, over the rows of its ${step.by.join(" × ")}:`, ...Object.entries(step.add).map(([n, st]) => `  ${n} = ${stat(st)}`)];
    case "merge": {
      const rel = { "1:1": "one row to one", "m:1": `many rows of ${step.left} to one of ${step.right}`, "1:m": `one row of ${step.left} to many of ${step.right}` }[step.expect];
      const keep = { left: `every row of ${step.left}, matched or not`, matched: "the rows found on both sides", all: "every row of both" }[step.keep];
      return [`Joins ${step.left} with ${step.right} on ${list(step.on)}: ${rel}. Keeps ${keep}.`];
    }
    case "winsorise": {
      const [lo, hi] = step.at ?? [0.01, 0.99];
      return [`Sets values of ${list(step.columns)} below their ${lo * 100}th percentile and above their ${hi * 100}th${step.by ? `, within each ${step.by},` : ""} to those percentiles. No row is dropped.`];
    }
    case "regress":
      return [`Estimates ${models.length} model${models.length > 1 ? "s, the columns of one table" : ""}:`, ...models.map((m, k) => `  (${k + 1}) ${m.y} on ${list(m.x)}${m.fe.length ? `; fixed effects ${list(m.fe)}` : ""}; ${m.cluster.length ? `clustered by ${list(m.cluster)}` : "not clustered"}`), ...(step.table ? [`Writes the table to ${step.table}.`] : [])];
    case "summarize":
      return [`A table of summary statistics (N, mean, SD, quartiles) of ${list(step.columns)}, written to ${step.table}.`];
  }
  return [];
}

/** The parameters as the plan declares them, one a line. */
function params(step) {
  const skip = new Set(["id", "kind", "why", "note", "from", "left", "right", "file", "table", "save", "define", "compute", "add", "models", "columns", "rename"]);
  const value = (v) => (Array.isArray(v) ? `[${v.map(value).join(", ")}]` : v && typeof v === "object" ? `{ ${Object.entries(v).map(([k, x]) => `${k} = ${value(x)}`).join(", ")} }` : typeof v === "string" ? (/^[\w./]+$/.test(v) ? v : JSON.stringify(v)) : String(v));
  return Object.entries(step)
    .filter(([k]) => !skip.has(k))
    .map(([k, v]) => (v && typeof v === "object" && !Array.isArray(v) ? `${k}: ${Object.entries(v).map(([a, x]) => `${a} = ${value(x)}`).join("; ")}` : `${k} = ${value(v)}`));
}

/** What the assertions under the header hold the run to. */
function checks(step, info) {
  switch (step.kind) {
    case "load":
      return "the rows read";
    case "select":
    case "restrict":
      return step.one_per || step.latest ? "the rows kept; one row per key (no tie, as checked)" : "the rows kept";
    case "construct":
      return info?.lags ? "one row per entity and time before a lag" : "(none: new columns only)";
    case "aggregate":
      return Object.values(step.compute).some((st) => /^\s*same\s*\(/.test(st)) ? "the groups; each same() column the same in every row of its group (as checked)" : "the groups";
    case "annotate":
      return "(none: new columns only)";
    case "merge":
      return `the rows after; the rows found on both sides; the relation ${step.expect}`;
    case "winsorise":
      return "how many values were set to each percentile; the rows";
    case "regress":
      return "the rows each model uses; every regressor estimated; the clusters, where one variable clusters";
    case "summarize":
      return "how many rows have each column";
  }
  return "";
}

/**
 * A step's header in a script, as comment lines starting with `c` ("*" in
 * Stata, "#" in Python). `n` is its number in the plan; `inputs` its inputs'
 * ids; `info` what its check found, and `infoOf` the same for its inputs.
 */
export function header(c, n, step, mark, inputs, info, infoOf, models) {
  const rule = `${c}${"-".repeat(WIDTH - c.length)}`;
  const title = `${n}. ${step.kind.toUpperCase()}  ${step.id}`;
  const out = [rule, `${c} ${title}${" ".repeat(Math.max(2, WIDTH - c.length - 1 - title.length - mark.length - 2))}[${mark}]`, `${c}`];
  // A field: its name, then its lines wrapped under one another. A line that
  // starts with two spaces is an item, indented, and its own continuation more.
  const field = (name, lines) => {
    const blank = `${c}   ${" ".repeat(8)}`;
    lines.forEach((line, k) => {
      const item = line.startsWith("  ");
      const first = `${k === 0 ? `${c}   ${name.padEnd(8)}` : blank}${item ? "  " : ""}`;
      const next = `${blank}${item ? "      " : ""}`;
      wrap(line.trim(), WIDTH - next.length).forEach((w, j) => out.push(`${j === 0 ? first : next}${w}`));
    });
  };
  field("What", what(step, models));
  const why = step.why ?? step.note;
  field("Why", [why ?? "(not given)"]);
  if (inputs.length) field("In", inputs.map((id) => `${id}${infoOf(id)?.rows !== undefined ? ` (${fmt(infoOf(id).rows)} rows)` : ""}`));
  const isTable = step.kind === "regress" || step.kind === "summarize";
  field("Out", [isTable ? step.table : `${step.id}${info?.rows !== undefined ? ` (${fmt(info.rows)} rows)` : ""}${step.save ? `, saved to ${step.save}` : ""}`]);
  const ps = params(step);
  if (ps.length) field("Params", ps);
  field("Checks", [checks(step, info)]);
  out.push(rule);
  return out;
}

/** The contents of a script: every step, numbered, with what it makes. */
export function contents(c, plan) {
  const out = [`${c} Steps:`];
  plan.steps.forEach((s, k) => {
    const made = s.kind === "regress" || s.kind === "summarize" ? s.table : s.save ? `${s.id} -> ${s.save}` : s.id;
    const from = s.kind === "merge" ? `${s.left} + ${s.right}` : s.from ?? s.file ?? "";
    out.push(`${c}   ${String(k + 1).padStart(2)}. ${s.kind.toUpperCase().padEnd(10)} ${String(s.id).padEnd(20)} ${from ? `from ${from}` : ""}${made !== s.id ? ` => ${made}` : ""}`.trimEnd());
  });
  return out;
}
