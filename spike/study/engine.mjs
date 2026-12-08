// Study plans: the steps, their checks against the data, and their code.
//
// A plan is { study: { name, language, script }, steps: [ { id, kind, ... } ] }.
// Checking a plan works its data steps out in DuckDB, one view a step
// (s_<id>), reading the project's files and changing nothing; a step whose
// input failed waits. Compiling a plan checks it first, and writes what the
// checks found into the code as assertions.

import { existsSync } from "node:fs";
import { resolve, relative, extname } from "node:path";
import { parse as parseToml } from "smol-toml";
import { columns, parse as parseFormula } from "../../pro/plugins/measures/src/formula.ts";
import { write as writeMeasure } from "../../pro/plugins/measures/src/emit.ts";
import { condColumns, condProblems, condPython, condSql, condStata, parseCond } from "./cond.mjs";
import { EXTRA } from "./steps2.mjs";
import { contents, definitions, header, what } from "./explain.mjs";
import { expandPlan } from "./defs.mjs";
import { nameClashes, purposeWarning, reviewStep } from "./review.mjs";

export const KINDS = ["load", "select", "restrict", "construct", "aggregate", "annotate", "winsorise", "merge", "regress", "summarize"];
/** Steps that make a table, not data: no step reads them. */
const OUTPUTS = new Set(["regress", "summarize"]);
const ID = /^[a-z][a-z0-9_]*$/;
const COLUMN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const fmt = (n) => Number(n).toLocaleString("en-US");
const isText = (t) => /VARCHAR/i.test(t ?? "");
/** 1st, 2nd, 3rd, 99th; a fraction as it is (0.5th). */
const ordinal = (n) => {
  const r = +n.toFixed(2);
  if (!Number.isInteger(r)) return `${r}th`;
  const t = r % 100;
  return `${r}${t >= 11 && t <= 13 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" }[r % 10] ?? "th")}`;
};

// --- Step types: what each takes -------------------------------------------

export const STEP_TYPES = {
  load: {
    doc: "Read a file of the project (Stata .dta, CSV or Parquet). `roles` names the column of the firm (entity) and of the period (time); a file with one row per firm names only the entity.",
    params: { file: "path in the project", roles: "{ entity = column, time = column }, time optional" },
    example: { id: "funda", kind: "load", file: "data/raw/funda.dta", roles: { entity: "gvkey", time: "fyear" } },
  },
  restrict: {
    doc: "Keep the rows where `keep` holds (comparisons joined by `and`, `or`, with brackets; a comparison with a missing value is false; `x != missing` keeps the rows where x has a value, `x == missing` those where it has none), and, with `latest`, one row per entity and time: the one with the largest `latest.by` (which fails if two rows share it). Either or both.",
    params: { from: "step id", keep: "condition, e.g. at > 0 and indfmt == 'INDL'", latest: "{ by = column }, optional" },
    example: { id: "screened", kind: "restrict", from: "funda", keep: "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C'", latest: { by: "datadate" } },
  },
  construct: {
    doc: "New columns from formulas, in order. Operators: + - * / ( ) and comparisons (> >= < <= == !=, 1 where true, 0 where false). Functions: lag(x) or lag(x, n) for the value n periods earlier (by period, not by row; missing when that period has no row); log(x); abs(x); floor(x), e.g. floor(sic / 100) for a two-digit industry; min(a, b); max(a, b); if(c, a, b); coalesce(a, b), a or b where a is missing; only(x, c), x where c holds and missing elsewhere. Missing values: any missing input gives a missing result, and so do division by zero and the log of zero or less: no need to guard against them. A lag needs one row per entity and time.",
    params: { from: "step id", define: "{ name = formula, ... } in order; a later formula may use an earlier name" },
    example: { id: "vars", kind: "construct", from: "screened", define: { lev: "(dltt + dlc) / at", roa: "ib / lag(at)" } },
  },
  merge: {
    doc: "Join two steps on key columns. `expect` is the relation the data must have: 1:1 (keys unique on both sides), m:1 (unique on the right), 1:m (unique on the left). `keep`: left (all left rows), matched (rows found on both sides), all. Columns other than the keys must not be on both sides.",
    params: { left: "step id", right: "step id", on: "[key columns]", expect: "1:1 | m:1 | 1:m", keep: "left | matched | all" },
    example: { id: "panel", kind: "merge", left: "vars", right: "company", on: ["gvkey"], expect: "m:1", keep: "left" },
  },
  winsorise: {
    doc: "Set each column's values below its `at[0]` quantile to that quantile and above its `at[1]` quantile to that one (by default the 1st and 99th percentiles), over all rows or, with `by`, within each value of `by` (each year, say). Rows are not dropped; missing values stay missing. A quantile is Stata's default definition (the average of two values where n × p falls on a whole number, else the next value up), worked out exactly in every language, so the scripts agree to the last digit. `at` is given to a hundredth of a percent.",
    params: { from: "step id", columns: "[columns]", at: "[low, high] as fractions, [0.01, 0.99] by default", by: "column, optional" },
    example: { id: "trimmed", kind: "winsorise", from: "panel", columns: ["roa", "lev"], at: [0.01, 0.99], by: "fyear" },
  },
  regress: {
    doc: "Linear regressions with fixed effects absorbed and standard errors clustered (reghdfe in Stata, pyfixest in Python), each model a column of one table. Give one model (y, x, fe, cluster) or several (`models`, a list of { y, x, fe, cluster, title }). A fixed effect may be an interaction, `sic2#fyear` for industry-by-year. With `same_sample` (the default for several models) every model uses the rows that have every variable of every model. Rows with a missing value are left out, and so are singletons, as reghdfe and pyfixest do. `labels` names variables and fixed effects in the table.",
    params: { from: "step id", y: "column (one model)", x: "[columns] (one model)", fe: "[columns or a#b], optional", cluster: "[columns], optional", models: "[{ y, x, fe, cluster, title }] (several models)", same_sample: "true or false", labels: "{ column = label }", table: "path of the table to write (.tex)", caption: "the table's caption, optional", label: "its LaTeX label, e.g. tab:main, optional", notes: "the notes under it (sample, definitions), optional; the standard errors and stars are said by themselves" },
    example: { id: "main", kind: "regress", from: "panel", models: [{ y: "roa", x: ["lev", "size"], fe: ["fyear"], cluster: ["gvkey"] }, { y: "roa", x: ["lev", "size"], fe: ["gvkey", "fyear"], cluster: ["gvkey"] }], labels: { lev: "Book leverage", size: "Log total assets", gvkey: "Firm", fyear: "Year" }, table: "out/table2.tex" },
  },
  summarize: {
    doc: "A table of summary statistics of numeric columns: observations, mean, standard deviation, 25th percentile, median and 75th percentile, each over the rows where the column is not missing. `labels` names the columns in the table.",
    params: { from: "step id", columns: "[columns]", labels: "{ column = label }", table: "path of the table to write (.tex)", caption: "the table's caption, optional", label: "its LaTeX label, optional", notes: "the notes under it, optional" },
    example: { id: "stats", kind: "summarize", from: "trimmed", columns: ["roa", "lev", "size"], labels: { roa: "Return on assets" }, table: "out/table1.tex" },
  },
};

/** A regress step's models, one or several, each { y, x, fe, cluster, title }. */
for (const [kind, t] of Object.entries(EXTRA)) if (t.doc) STEP_TYPES[kind] = { doc: t.doc, params: t.params, example: t.example };
/** The step type of steps2.mjs that takes this step, if one does. */
const extra = (step) => (EXTRA[step.kind]?.handles(step) ? EXTRA[step.kind] : null);

export const modelsOf = (s) => (Array.isArray(s.models) ? s.models : [{ y: s.y, x: s.x, fe: s.fe, cluster: s.cluster, title: s.title }]).map((m) => ({ y: m.y, x: m.x ?? [], fe: m.fe ?? [], cluster: m.cluster ?? [], title: m.title }));
/** A fixed effect's columns: `a#b` is a and b together. */
const feCols = (f) => f.split("#");

/** The steps a step reads. */
const inputsOf = (s) => (s.kind === "merge" ? [s.left, s.right] : s.kind === "load" ? [] : [s.from]);

/** What is wrong with a step's shape, whatever the data: unknown kinds, missing or misnamed parameters, unknown inputs. */
export function shapeProblems(step, earlier) {
  const p = [];
  if (!step || typeof step !== "object") return ["a step is a table of parameters"];
  if (!ID.test(step.id ?? "")) p.push("`id` is lower-case letters, digits and _, starting with a letter");
  if (!KINDS.includes(step.kind)) return [...p, `\`kind\` is one of ${KINDS.join(", ")}`];
  const allowed = new Set(["id", "kind", "save", "note", "why", "reference", "guard", ...Object.keys(STEP_TYPES[step.kind].params)]);
  for (const k of Object.keys(step)) if (!allowed.has(k)) p.push(`${step.kind} takes no \`${k}\` (it takes ${[...allowed].filter((x) => x !== "id" && x !== "kind").join(", ")})`);
  const ids = new Set(earlier.map((s) => s.id));
  if (ids.has(step.id)) p.push(`a step ${step.id} is already in the plan`);
  for (const i of inputsOf(step)) if (!ids.has(i)) p.push(i ? `no step ${i} comes before this one` : "an input step is missing");
  const kindOf = (id) => earlier.find((s) => s.id === id)?.kind;
  for (const i of inputsOf(step)) if (OUTPUTS.has(kindOf(i))) p.push(`${i} makes a table, not data`);
  const cols = (v, name) => {
    if (!Array.isArray(v) || !v.every((c) => COLUMN.test(c))) p.push(`\`${name}\` is a list of column names`);
  };
  if (extra(step)) p.push(...extra(step).shape(step));
  else switch (step.kind) {
    case "load":
      if (typeof step.file !== "string") p.push("`file` is the path of a file in the project");
      if (step.roles && (typeof step.roles !== "object" || !COLUMN.test(step.roles.entity ?? "") || (step.roles.time !== undefined && !COLUMN.test(step.roles.time)))) p.push("`roles` is { entity = column, time = column }");
      break;
    case "restrict":
      if (step.keep === undefined && step.latest === undefined) p.push("restrict needs `keep`, `latest` or both");
      if (step.keep !== undefined) {
        try {
          parseCond(String(step.keep));
        } catch (e) {
          p.push(`keep: ${e.message}`);
        }
      }
      if (step.latest !== undefined && !COLUMN.test(step.latest?.by ?? "")) p.push("`latest` is { by = column }");
      break;
    case "construct":
      if (!step.define || typeof step.define !== "object" || !Object.keys(step.define).length) p.push("`define` is { name = formula, ... }");
      else
        for (const [name, f] of Object.entries(step.define)) {
          if (!COLUMN.test(name)) p.push(`${name} is not a column name`);
          try {
            parseFormula(String(f));
          } catch (e) {
            p.push(`${name}: ${e.message}`);
          }
        }
      break;
    case "merge":
      cols(step.on, "on");
      if (!["1:1", "m:1", "1:m"].includes(step.expect)) p.push("`expect` is 1:1, m:1 or 1:m");
      if (!["left", "matched", "all"].includes(step.keep)) p.push("`keep` is left, matched or all");
      break;
    case "winsorise":
      cols(step.columns, "columns");
      if (step.at !== undefined && !(Array.isArray(step.at) && step.at.length === 2 && step.at.every((a) => typeof a === "number" && a > 0 && a < 1 && Math.abs(a * 10000 - Math.round(a * 10000)) < 1e-9) && step.at[0] < step.at[1])) p.push("`at` is [low, high], two fractions between 0 and 1 to a hundredth of a percent (0.01 for the 1st percentile), low first");
      if (step.by !== undefined && !COLUMN.test(step.by)) p.push("`by` is a column");
      break;
    case "regress": {
      if (step.models !== undefined && (step.y !== undefined || step.x !== undefined)) p.push("give either one model (y, x, fe, cluster) or `models`, not both");
      if (step.models !== undefined && (!Array.isArray(step.models) || !step.models.length)) p.push("`models` is a list of { y, x, fe, cluster, title }");
      else
        modelsOf(step).forEach((m, k) => {
          const at = step.models ? `model ${k + 1}: ` : "";
          if (!COLUMN.test(m.y ?? "")) p.push(`${at}\`y\` is a column`);
          if (!Array.isArray(m.x) || !m.x.length || !m.x.every((c) => COLUMN.test(c))) p.push(`${at}\`x\` is a list of column names`);
          if (!Array.isArray(m.fe) || !m.fe.every((f) => feCols(f).every((c) => COLUMN.test(c)))) p.push(`${at}\`fe\` is a list of columns, or of a#b for an interaction`);
          if (!Array.isArray(m.cluster) || !m.cluster.every((c) => COLUMN.test(c))) p.push(`${at}\`cluster\` is a list of column names`);
        });
      if (step.same_sample !== undefined && typeof step.same_sample !== "boolean") p.push("`same_sample` is true or false");
      if (step.labels !== undefined && (typeof step.labels !== "object" || !Object.values(step.labels).every((l) => typeof l === "string"))) p.push("`labels` is { column = label }");
      if (typeof step.table !== "string" || !step.table.endsWith(".tex")) p.push("`table` is the path of a .tex file to write");
      break;
    }
    case "summarize":
      cols(step.columns, "columns");
      if (step.labels !== undefined && (typeof step.labels !== "object" || !Object.values(step.labels).every((l) => typeof l === "string"))) p.push("`labels` is { column = label }");
      if (typeof step.table !== "string" || !step.table.endsWith(".tex")) p.push("`table` is the path of a .tex file to write");
      break;
  }
  if (step.save !== undefined && OUTPUTS.has(step.kind)) p.push(`${step.kind} writes its table, not a dataset`);
  if (step.note !== undefined && typeof step.note !== "string") p.push("`note` is a sentence on why the step is there");
  if (step.guard !== undefined && step.guard !== true) p.push("`guard` is true: the step is kept to guard against a later extract, and changes nothing in this one");
  if (step.why !== undefined && typeof step.why !== "string") p.push("`why` is a sentence on why the step is there");
  if (step.reference !== undefined && typeof step.reference !== "string") p.push("`reference` is a citation, e.g. Fama and French (1993)");
  if (step.why !== undefined && step.note !== undefined) p.push("give `why` or `note`, not both");
  for (const k of ["caption", "label", "notes"]) if (step[k] !== undefined && typeof step[k] !== "string") p.push(`\`${k}\` is text`);
  if (step.save !== undefined && !OUTPUTS.has(step.kind) && !(typeof step.save === "string" && /\.(dta|parquet|csv)$/.test(step.save))) p.push("`save` is the path of a .dta, .parquet or .csv file");
  return p;
}

// --- The plan as text ------------------------------------------------------

const tomlValue = (v) => {
  if (Array.isArray(v)) return `[${v.map(tomlValue).join(", ")}]`;
  if (v && typeof v === "object") return `{ ${Object.entries(v).map(([k, x]) => `${COLUMN.test(k) ? k : JSON.stringify(k)} = ${tomlValue(x)}`).join(", ")} }`;
  if (typeof v === "string") return JSON.stringify(v);
  return String(v);
};

export function planText(plan) {
  const out = ["[study]"];
  for (const [k, v] of Object.entries(plan.study)) out.push(`${k} = ${tomlValue(v)}`);
  for (const [section, defs] of [["constants", plan.constants], ["expressions", plan.expressions]]) {
    if (!defs || !Object.keys(defs).length) continue;
    out.push("", `[${section}]`);
    for (const [k, v] of Object.entries(defs)) out.push(`${k} = ${tomlValue(v)}`);
  }
  for (const t of plan.templates ?? []) {
    out.push("", "[[template]]");
    for (const [k, v] of Object.entries(t)) out.push(`${k} = ${tomlValue(v)}`);
  }
  for (const s of plan.steps) {
    out.push("", "[[step]]");
    for (const [k, v] of Object.entries(s)) out.push(`${k} = ${tomlValue(v)}`);
  }
  return out.join("\n") + "\n";
}

export function readPlan(text) {
  const t = parseToml(text);
  const plan = { study: t.study ?? {}, steps: t.step ?? [], constants: t.constants, expressions: t.expressions, templates: t.template };
  const problems = [];
  if (!plan.study.name) problems.push("[study] needs a name");
  if (!["stata", "python"].includes(plan.study.language)) problems.push("[study] language is stata or python");
  if (typeof plan.study.script !== "string") problems.push("[study] script is the path the compiled script is to be written to, without its extension");
  const ex = expandPlan(plan);
  problems.push(...ex.problems);
  ex.steps.forEach((s, i) => problems.push(...shapeProblems(s, ex.steps.slice(0, i)).map((m) => `step ${s.id ?? i + 1}: ${m}`)));
  return { plan, problems };
}

// --- Checks ----------------------------------------------------------------

const q = (c) => `"${c.replace(/"/g, '""')}"`;
const view = (id) => `s_${id}`;

/**
 * Check every step in order against the data. Each result: { id, kind, state
 * (ok | failed | waiting), facts, problems, warnings }, and, for compiling, what
 * was found (`info`).
 */
export async function checkPlan(plan, db, project) {
  await db.reset();
  const results = [];
  const info = new Map();
  const ex = expandPlan(plan);
  if (ex.problems.length || ex.warnings.length) results.push({ id: "(definitions)", kind: "definitions", state: ex.problems.length ? "failed" : "ok", facts: [], problems: ex.problems, warnings: ex.warnings });
  if (ex.problems.length) return { results, info, expanded: ex };
  for (const [i, step] of ex.steps.entries()) {
    const r = { id: step.id, kind: step.kind, state: "ok", facts: [], problems: [], warnings: [] };
    results.push(r);
    const shape = shapeProblems(step, ex.steps.slice(0, i));
    if (shape.length) {
      r.state = "failed";
      r.problems.push(...shape);
      continue;
    }
    const bad = inputsOf(step).filter((x) => !info.has(x));
    if (bad.length) {
      r.state = "waiting";
      r.problems.push(`waits for ${bad.join(" and ")}, which did not pass`);
      continue;
    }
    try {
      const found = await (extra(step)?.check ?? CHECKS[step.kind])(step, { db, project, info, r });
      if (r.problems.length) r.state = "failed";
      else {
        if (found && !OUTPUTS.has(step.kind)) found.unit = await unitOf(step, found, info, db);
        // The review: does the step change what it seems to, and is its why a why?
        const rv = found ? await reviewStep(step, found, info, db) : { warnings: [], notes: [] };
        const pv = ex.provenance.get(step.id);
        const pw = purposeWarning(step, what(step, step.kind === "regress" ? modelsOf(step) : [], pv).join(" "));
        r.warnings.push(...rv.warnings, ...(pw ? [pw] : []));
        if (found) Object.assign(found, { notes: rv.notes, warnings: [...r.warnings] });
        info.set(step.id, found);
      }
    } catch (e) {
      r.state = "failed";
      r.problems.push(e.message);
    }
  }
  // A definition named as a column: a formula's meaning would depend on which the reader thinks of.
  const clash = nameClashes(ex.definitions, info);
  if (clash.length) {
    const d = results.find((x) => x.id === "(definitions)") ?? (results.unshift({ id: "(definitions)", kind: "definitions", state: "ok", facts: [], problems: [], warnings: [] }), results[0]);
    d.warnings.push(...clash);
  }
  return { results, info, expanded: ex };
}

/**
 * What one row of a step's data is: the columns it is identified by, from
 * what the step does (a load's roles, one row per key, an aggregation's
 * groups, a merge onto its left side's rows), and only where the data are
 * found to have one row per those columns. [] for a single row; null when
 * nothing can be said.
 */
async function unitOf(step, found, info, db) {
  const input = (id) => info.get(id)?.unit ?? null;
  let keys = null;
  switch (step.kind) {
    case "load":
      keys = step.roles?.entity ? [step.roles.entity, ...(step.roles.time ? [step.roles.time] : [])] : null;
      break;
    case "select": {
      const u = input(step.from);
      const kept = step.columns ?? null;
      keys = u && (!kept || u.every((c) => kept.includes(c))) ? u.map((c) => step.rename?.[c] ?? c) : null;
      break;
    }
    case "restrict":
      keys = step.one_per ? step.one_per.keys : found.one ? found.one.keys : input(step.from);
      break;
    case "aggregate":
      keys = step.by ?? [];
      break;
    case "merge":
      keys = step.expect === "m:1" || step.expect === "1:1" ? (step.keep === "all" ? null : input(step.left)) : null;
      break;
    default:
      keys = input(step.from);
  }
  if (!keys) return null;
  if (!keys.length) return found.rows === 1 ? [] : null;
  if (!keys.every((c) => found.types?.has(c))) return null;
  const repeats = Number(await db.one(`select count(*) from (select 1 from ${view(step.id)} group by ${keys.map(q).join(", ")} having count(*) > 1)`));
  return repeats ? null : keys;
}

/** Rows that repeat a key, and how many keys repeat. */
async function repeats(db, from, keys) {
  return Number(await db.one(`select count(*) from (select 1 from ${from} group by ${keys.map(q).join(", ")} having count(*) > 1)`));
}

async function described(db, id) {
  const types = await db.describe(view(id));
  const rows = Number(await db.one(`select count(*) from ${view(id)}`));
  return { types, rows };
}

const CHECKS = {
  async load(step, { db, project, r }) {
    const path = resolve(project, step.file);
    if (relative(project, path).startsWith("..")) throw new Error(`${step.file} is outside the project`);
    if (!existsSync(path)) throw new Error(`no file ${step.file} in the project`);
    await db.load(view(step.id), path);
    const { types, rows } = await described(db, step.id);
    const roles = step.roles ?? {};
    for (const [role, c] of Object.entries(roles)) if (!types.has(c)) r.problems.push(`the ${role} column ${c} is not in ${step.file} (its columns: ${[...types.keys()].join(", ")})`);
    r.facts.push(`${fmt(rows)} rows, ${types.size} columns`);
    if (!r.problems.length && roles.entity) {
      const keys = [roles.entity, ...(roles.time ? [roles.time] : [])];
      const n = await repeats(db, view(step.id), keys);
      r.facts.push(n ? `not one row per ${keys.join(" × ")}: ${fmt(n)} keys repeat` : `one row per ${keys.join(" × ")}`);
    }
    return { types, rows, roles, path };
  },

  async restrict(step, { db, info, r }) {
    const input = info.get(step.from);
    let where = "";
    if (step.keep !== undefined) {
      const cond = parseCond(String(step.keep));
      r.problems.push(...condProblems(cond, input.types));
      where = `where ${condSql(cond)}`;
    }
    let qualify = "";
    if (step.latest) {
      if (!input.roles.entity || !input.roles.time) r.problems.push("`latest` keeps one row per entity and time: the input's roles name no entity and time");
      if (!input.types.has(step.latest.by)) r.problems.push(`no column ${step.latest.by} in the input`);
      else qualify = `qualify row_number() over (partition by ${q(input.roles.entity)}, ${q(input.roles.time)} order by ${q(step.latest.by)} desc nulls first) = 1`;
    }
    if (step.latest && !r.problems.length) {
      // The latest record must be one: a tie would be broken differently by each language.
      const [e, t, by] = [q(input.roles.entity), q(input.roles.time), q(step.latest.by)];
      const ties = Number(await db.one(`select count(*) from (select ${e}, ${t} from (select *, max(${by}) over (partition by ${e}, ${t}) as _top, count(*) over (partition by ${e}, ${t}) as _n from ${view(step.from)} ${where}) where _n > 1 and (${by} = _top or (_top is null and ${by} is null)) group by ${e}, ${t} having count(*) > 1)`));
      if (ties) r.problems.push(`latest cannot choose in ${fmt(ties)} ${input.roles.entity} × ${input.roles.time} keys: two or more of their rows share the latest ${step.latest.by}. Use a column that tells them apart, or restrict first`);
    }
    if (r.problems.length) return null;
    await db.exec(`create or replace view ${view(step.id)} as select * from ${view(step.from)} ${where} ${qualify}`);
    const { types, rows } = await described(db, step.id);
    r.facts.push(`${fmt(input.rows)} rows in, ${fmt(rows)} kept`);
    if (input.roles.entity && input.roles.time) {
      const n = await repeats(db, view(step.id), [input.roles.entity, input.roles.time]);
      r.facts.push(n ? `not one row per ${input.roles.entity} × ${input.roles.time}: ${fmt(n)} keys repeat` : `one row per ${input.roles.entity} × ${input.roles.time}`);
    }
    if (!rows) r.problems.push("no row is kept");
    return { types, rows, roles: input.roles };
  },

  async construct(step, { db, info, r }) {
    const input = info.get(step.from);
    const known = new Set(input.types.keys());
    const steps = [];
    let lags = false;
    for (const [name, text] of Object.entries(step.define)) {
      if (input.types.has(name)) r.problems.push(`${name} is already a column of ${step.from}: give the new one another name`);
      const tree = parseFormula(String(text));
      for (const c of columns(tree)) {
        if (!known.has(c.name)) r.problems.push(`${name}: no column ${c.name} in ${step.from}${steps.length ? " or defined before it" : ""}`);
        else if (input.types.has(c.name) && isText(input.types.get(c.name))) r.problems.push(`${name}: ${c.name} is text, not a number`);
        if (c.lag) lags = true;
      }
      steps.push({ name, label: null, expr: String(text), tree, within: null });
      known.add(name);
    }
    if (r.problems.length) return null;
    const { entity, time } = input.roles;
    if (lags) {
      if (!entity || !time) {
        r.problems.push("a lag needs the input's entity and time: name them in the roles of the file it comes from");
        return null;
      }
      if (isText(input.types.get(time))) r.problems.push(`a lag counts periods back, and ${time} is text`);
      const n = await repeats(db, view(step.from), [entity, time]);
      if (n) r.problems.push(`a lag needs one row per ${entity} × ${time}, and ${fmt(n)} ${entity} × ${time} keys repeat in ${step.from}. Restrict first (for Compustat, the standard screens and the latest record per firm and year)`);
      if (r.problems.length) return null;
    }
    const measure = measureOf(step, steps, input, lags);
    const sql = writeMeasure(measure.entry, measure.entry.variants[0], measure.table, "sql", { names: {}, path: null, filter: false, latest: false })
      .split("\n")
      .filter((l) => !l.startsWith("--"))
      .join("\n");
    await db.exec(`create or replace view ${view(step.id)} as ${sql}`);
    const { types, rows } = await described(db, step.id);
    for (const s of steps) {
      const missing = Number(await db.one(`select count(*) filter (where ${q(s.name)} is null or isnan(${q(s.name)})) from ${view(step.id)}`));
      r.facts.push(`${s.name}: ${missing ? `missing in ${fmt(missing)} of ${fmt(rows)} rows` : "never missing"}`);
    }
    return { types, rows, roles: input.roles, measure, lags };
  },

  async merge(step, { db, info, r }) {
    const [L, R] = [info.get(step.left), info.get(step.right)];
    for (const k of step.on) {
      if (!L.types.has(k)) r.problems.push(`no key ${k} in ${step.left}`);
      if (!R.types.has(k)) r.problems.push(`no key ${k} in ${step.right}`);
      if (L.types.has(k) && R.types.has(k) && isText(L.types.get(k)) !== isText(R.types.get(k))) r.problems.push(`${k} is text on one side and a number on the other`);
    }
    const both = [...R.types.keys()].filter((c) => !step.on.includes(c) && L.types.has(c));
    if (both.length) r.problems.push(`${both.join(", ")} ${both.length > 1 ? "are" : "is"} in both ${step.left} and ${step.right}: leave ${both.length > 1 ? "them" : "it"} out of one side (construct or restrict first) so the merge is not ambiguous`);
    if (r.problems.length) return null;
    const [lRep, rRep] = [await repeats(db, view(step.left), step.on), await repeats(db, view(step.right), step.on)];
    const holds = lRep && rRep ? "m:m" : lRep ? "m:1" : rRep ? "1:m" : "1:1";
    const keys = step.on.join(" × ");
    if ((step.expect === "1:1" || step.expect === "1:m") && lRep) r.problems.push(`expect = "${step.expect}" needs ${step.left} to have one row per ${keys}, but ${fmt(lRep)} keys repeat there. The data are ${holds}${holds === "m:m" ? ", which no merge should be: restrict one side first" : `: is expect = "${holds}" what you mean?`}`);
    if ((step.expect === "1:1" || step.expect === "m:1") && rRep) r.problems.push(`expect = "${step.expect}" needs ${step.right} to have one row per ${keys}, but ${fmt(rRep)} keys repeat there. The data are ${holds}${holds === "m:m" ? ", which no merge should be: restrict one side first" : `: is expect = "${holds}" what you mean?`}`);
    if (r.problems.length) return null;
    const how = { left: "left join", matched: "join", all: "full join" }[step.keep];
    await db.exec(`create or replace view ${view(step.id)} as select * from ${view(step.left)} ${how} ${view(step.right)} using (${step.on.map(q).join(", ")})`);
    const matched = Number(await db.one(`select count(*) from ${view(step.left)} l where exists (select 1 from ${view(step.right)} r where ${step.on.map((k) => `l.${q(k)} = r.${q(k)}`).join(" and ")})`));
    // The rows of the result found on both sides, as Stata's _merge == 3 and pandas' indicator count them: asserted in the code.
    const pairs = Number(await db.one(`select count(*) from ${view(step.left)} join ${view(step.right)} using (${step.on.map(q).join(", ")})`));
    const { types, rows } = await described(db, step.id);
    r.facts.push(`${fmt(L.rows)} rows of ${step.left}, ${fmt(matched)} of them matched in ${step.right}; ${fmt(rows)} rows after`);
    if (!matched) r.problems.push(`no row of ${step.left} matched ${step.right} on ${keys}`);
    else if (matched < L.rows * 0.5) r.warnings.push(`only ${Math.round((100 * matched) / L.rows)}% of ${step.left}'s rows matched`);
    return { types, rows, roles: L.roles, pairs };
  },

  async winsorise(step, { db, info, r }) {
    const input = info.get(step.from);
    const [lo, hi] = step.at ?? [0.01, 0.99];
    for (const c of step.columns) {
      if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      else if (isText(input.types.get(c))) r.problems.push(`${c} is text, not a number`);
    }
    if (step.by !== undefined && !input.types.has(step.by)) r.problems.push(`no column ${step.by} in ${step.from}`);
    else if (step.by !== undefined && isText(input.types.get(step.by))) r.problems.push(`winsorising within ${step.by} needs it to be a number (a year, say)`);
    if (r.problems.length) return null;
    // Each column's cutoffs, by Stata's default definition of a quantile (Hyndman and Fan's type 2).
    const g = step.by ? q(step.by) : "1";
    const cuts = step.columns.map((c, k) => {
      const valid = `${q(c)} is not null and not isnan(${q(c)})`;
      // n × p as a whole number of ten-thousandths, so whether it falls on a whole number is exact.
      const at = (p) => {
        const bp = Math.round(p * 10000);
        return `case when (n * ${bp}) % 10000 = 0 and n * ${bp} >= 10000 then (max(x) filter (where k = (n * ${bp}) // 10000) + max(x) filter (where k = (n * ${bp}) // 10000 + 1)) / 2 else max(x) filter (where k = (n * ${bp}) // 10000 + 1) end`;
      };
      return `c${k} as (select g, ${at(lo)} as lo, ${at(hi)} as hi from (select ${g} as g, ${q(c)} as x, row_number() over (partition by ${g} order by ${q(c)}) as k, count(*) over (partition by ${g}) as n from ${view(step.from)} where ${valid}) group by g, n)`;
    });
    const joins = step.columns.map((_, k) => `left join c${k} on c${k}.g is not distinct from ${step.by ? `b.${q(step.by)}` : "1"}`).join(" ");
    const replace = step.columns.map((c, k) => `case when b.${q(c)} is null or isnan(b.${q(c)}) then b.${q(c)} when b.${q(c)} < c${k}.lo then c${k}.lo when b.${q(c)} > c${k}.hi then c${k}.hi else b.${q(c)} end as ${q(c)}`).join(", ");
    await db.exec(`create or replace view ${view(step.id)} as with ${cuts.join(", ")} select b.* replace (${replace}) from ${view(step.from)} b ${joins}`);
    const counts = [];
    for (const [k, c] of step.columns.entries()) {
      const [low, high] = (await db.rows(`with ${cuts[k]} select count(*) filter (where b.${q(c)} < c${k}.lo), count(*) filter (where b.${q(c)} > c${k}.hi) from ${view(step.from)} b left join c${k} on c${k}.g is not distinct from ${step.by ? `b.${q(step.by)}` : "1"} where b.${q(c)} is not null and not isnan(b.${q(c)})`))[0].map(Number);
      counts.push({ column: c, low, high });
      r.facts.push(`${c}: ${fmt(low)} values raised to the ${ordinal(lo * 100)} percentile, ${fmt(high)} lowered to the ${ordinal(hi * 100)}${step.by ? ` (within each ${step.by})` : ""}`);
    }
    const { types, rows } = await described(db, step.id);
    return { types, rows, roles: input.roles, counts, at: [lo, hi] };
  },

  async regress(step, { db, info, r }) {
    const input = info.get(step.from);
    const models = modelsOf(step);
    const vars = (m) => [m.y, ...m.x, ...m.fe.flatMap(feCols), ...m.cluster];
    for (const [k, m] of models.entries()) {
      const at = models.length > 1 ? `model ${k + 1}: ` : "";
      for (const c of new Set(vars(m))) if (!input.types.has(c)) r.problems.push(`${at}no column ${c} in ${step.from}${m.x.includes(c) || c === m.y ? " (construct it first, or check its name)" : ""}`);
      for (const c of [m.y, ...m.x]) if (input.types.has(c) && isText(input.types.get(c))) r.problems.push(`${at}${c} is text, not a number`);
    }
    if (r.problems.length) return null;
    const same = step.same_sample ?? models.length > 1;
    const allVars = [...new Set(models.flatMap(vars))];
    const valid = (c) => (isText(input.types.get(c)) ? `${q(c)} is not null` : `${q(c)} is not null and not isnan(${q(c)})`);
    if (same) {
      const n = Number(await db.one(`select count(*) from ${view(step.from)} where ${allVars.map(valid).join(" and ")}`));
      r.facts.push(`the same rows for every model: ${fmt(n)} with every variable of every model`);
    }
    const out = [];
    for (const [k, m] of models.entries()) {
      const at = models.length > 1 ? `model ${k + 1}: ` : "";
      const used = same ? allVars : [...new Set(vars(m))];
      const t = `r_${step.id}_${k}`;
      const feExpr = m.fe.map((f, j) => `${feCols(f).length > 1 ? `concat_ws('#', ${feCols(f).map((c) => `${q(c)}::varchar`).join(", ")})` : q(f)} as _fe${j}`);
      await db.exec(`create or replace table ${t} as select ${[...new Set([m.y, ...m.x, ...m.cluster])].map(q).join(", ")}${feExpr.length ? `, ${feExpr.join(", ")}` : ""} from ${view(step.from)} where ${used.map(valid).join(" and ")}`);
      const sample = Number(await db.one(`select count(*) from ${t}`));
      let singletons = 0;
      for (let round = 0; round < 100 && m.fe.length; round++) {
        let dropped = 0;
        for (const j of m.fe.keys()) {
          const before = Number(await db.one(`select count(*) from ${t}`));
          await db.exec(`delete from ${t} where _fe${j} in (select _fe${j} from ${t} group by _fe${j} having count(*) = 1)`);
          dropped += before - Number(await db.one(`select count(*) from ${t}`));
        }
        singletons += dropped;
        if (!dropped) break;
      }
      const n = sample - singletons;
      r.facts.push(`${at}${fmt(n)} rows used${singletons ? ` (${fmt(singletons)} singletons left out)` : ""}`);
      if (n <= m.x.length + 1) r.problems.push(`${at}${fmt(n)} rows are too few for ${m.x.length} regressors`);
      for (const x of m.x)
        for (const [j, f] of m.fe.entries()) {
          const constant = await db.one(`select coalesce(bool_and(c <= 1), true) from (select count(distinct ${q(x)}) c from ${t} group by _fe${j})`);
          if (constant) r.problems.push(`${at}${x} does not vary within ${f}: the ${f} fixed effects absorb it, so it cannot be estimated. Leave it out of x, or ${f} out of fe`);
        }
      if (Number(await db.one(`select count(distinct ${q(m.y)}) from ${t}`)) <= 1) r.problems.push(`${at}${m.y} has one value in the sample`);
      let clusters = null;
      if (m.cluster.length) {
        clusters = Number(await db.one(`select count(*) from (select distinct ${m.cluster.map(q).join(", ")} from ${t})`));
        if (clusters < 50) r.warnings.push(`${at}${clusters} clusters are few for clustered standard errors`);
      }
      out.push({ n, clusters });
    }
    return { types: input.types, models: out, same, allVars };
  },

  async summarize(step, { db, info, r }) {
    const input = info.get(step.from);
    for (const c of step.columns) {
      if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      else if (isText(input.types.get(c))) r.problems.push(`${c} is text, not a number`);
    }
    if (r.problems.length) return null;
    const counts = [];
    for (const c of step.columns) counts.push(Number(await db.one(`select count(*) from ${view(step.from)} where ${q(c)} is not null and not isnan(${q(c)})`)));
    r.facts.push(`${step.columns.length} columns, each over its rows with a value`);
    return { types: input.types, counts };
  },
};

/** A construct step as a Measures entry, so its code is written by the Measures engine. */
function measureOf(step, steps, input, lags) {
  const fields = {};
  for (const s of steps) for (const c of columns(s.tree)) if (input.types.has(c.name)) fields[c.name] = c.name;
  const { entity, time } = input.roles;
  if (lags) for (const k of [entity, time]) fields[k] = k;
  const table = {
    id: step.id, database: "", tableId: "", name: step.from,
    entity: entity ?? "", entityText: isText(input.types.get(entity)), time: time ?? "", period: "year",
    frame: view(step.from), filter: null, latest: null, fields, dates: [], texts: [],
  };
  const entry = {
    id: step.id, name: step.id, area: "", summary: "", aliases: [], table: step.id, kind: "formula",
    variants: [{ id: "standard", name: "", note: null, steps, fields: Object.keys(fields), lags, groups: false }],
    notes: [], sources: [], code: {},
  };
  return { table, entry };
}

// --- Compiling -------------------------------------------------------------

/** A short mark of a step's specification, so a section of the script can be told from an edited one. */
export function mark(step) {
  const s = JSON.stringify(step);
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(16).padStart(8, "0");
}

/** The script for a plan in a language: { path, text }, or { problems } when a step did not pass its check. */
export async function compilePlan(plan, db, project, language = plan.study.language) {
  const { results, info, expanded } = await checkPlan(plan, db, project);
  const failing = results.filter((r) => r.state !== "ok");
  if (failing.length) return { problems: failing.map((r) => `${r.id}: ${r.problems.join("; ")}`), results };
  const usedIn = new Map();
  expanded.steps.forEach((s, k) => {
    const pv = expanded.provenance.get(s.id);
    for (const d of pv?.uses ?? []) usedIn.set(d.name, [...(usedIn.get(d.name) ?? []), k + 1]);
    if (pv?.template) usedIn.set(`template ${pv.template}`, [...(usedIn.get(`template ${pv.template}`) ?? []), k + 1]);
  });
  const flat = { ...plan, steps: expanded.steps, provenance: expanded.provenance, definitions: expanded.definitions.map((d) => ({ ...d, usedIn: usedIn.get(d.name) ?? [] })), templateList: expanded.templates.map((t) => ({ ...t, usedIn: usedIn.get(`template ${t.id}`) ?? [] })) };
  const text = language === "stata" ? stata(flat, info) : python(flat, info);
  return { path: `${plan.study.script}.${language === "stata" ? "do" : "py"}`, text, results };
}

const mlines = (step, info, lang) => {
  const { entry, table } = info.get(step.id).measure;
  return writeMeasure(entry, entry.variants[0], table, lang, { names: {}, path: null, filter: false, latest: false })
    .split("\n")
    .slice(2); // its two lines naming the measure
};

/** Text as a Stata string: compound quotes, and $ and ` escaped so no macro is expanded. */
const stataText = (t) => "`\"" + String(t).replace(/[$`]/g, (c) => "\\" + c) + "\"'";

/** Stata makes one folder at a time: each folder on the way to a file, if it is not there. */
const mkdirsStata = (file) => {
  const parts = file.split("/").slice(0, -1);
  return parts.map((_, i) => `capture mkdir "${parts.slice(0, i + 1).join("/")}"`);
};

function stata(plan, info) {
  const out = [
    `* ${plan.study.name}`,
    `* Compiled by frds from the study's plan; change the plan and compile again rather than this file.`,
    `* Run from the project's folder. Needs reghdfe, ftools and estout (ssc install ftools, ssc install reghdfe, ssc install estout).`,
    `*`,
    ...contents("*", plan, info),
    ...definitions("*", plan.definitions, plan.templateList),
    "",
    `version 16`,
    `clear all`,
    `set more off`,
  ];
  // A step's data stays in memory for the step after it; a tempfile keeps it for any other step that reads it.
  const order = plan.steps.map((s) => s.id);
  const keep = new Set();
  plan.steps.forEach((s, j) => {
    if (s.kind === "merge") keep.add(s.right);
    const primary = s.kind === "merge" ? s.left : s.from;
    if (primary && order.indexOf(primary) !== j - 1) keep.add(primary);
  });
  let current = null;
  const use = (id) => (current === id ? [] : [`use \`${id}', clear`]);
  for (const s of plan.steps) {
    const i = info.get(s.id);
    const pv = plan.provenance?.get(s.id);
    out.push("", ...header("*", plan.steps.indexOf(s) + 1, s, mark(pv?.original ?? s), inputsOf(s), i, (id) => info.get(id), s.kind === "regress" ? modelsOf(s) : [], pv));
    if (extra(s)) out.push(...extra(s).stata(s, i, use, info));
    else switch (s.kind) {
      case "load":
        if (extname(s.file).toLowerCase() === ".dta") out.push(`use "${s.file}", clear`);
        else if (extname(s.file).toLowerCase() === ".csv") out.push(`import delimited using "${s.file}", clear varnames(1) case(preserve)`);
        else out.push(`* Stata cannot read ${extname(s.file)} files: convert ${s.file} to .dta first.`, `error 601`);
        out.push(`assert _N == ${i.rows}`);
        break;
      case "restrict": {
        out.push(...use(s.from));
        if (s.keep !== undefined) out.push(`keep if ${condStata(parseCond(String(s.keep)), info.get(s.from).types)}`);
        const { entity, time } = info.get(s.from).roles;
        if (s.latest) out.push(`bysort ${entity} ${time} (${s.latest.by}): keep if _n == _N`);
        out.push(`assert _N == ${i.rows}`);
        break;
      }
      case "construct": {
        out.push(...use(s.from));
        const { entity, time } = info.get(s.from).roles;
        if (i.lags) out.push(`isid ${entity} ${time}`);
        out.push(...mlines(s, info, "stata"));
        break;
      }
      case "merge": {
        out.push(...use(s.left));
        const keepOpt = { left: "master match", matched: "match", all: "master using match" }[s.keep];
        out.push(`merge ${s.expect} ${s.on.join(" ")} using \`${s.right}', keep(${keepOpt})`, `assert _N == ${i.rows}`, `quietly count if _merge == 3`, `assert r(N) == ${i.pairs}`, `drop _merge`);
        break;
      }
      case "winsorise": {
        out.push(...use(s.from));
        const bp = i.at.map((a) => Math.round(a * 10000));
        const by = s.by ? `by ${s.by}: ` : "";
        for (const [k, c] of s.columns.entries()) {
          const n = i.counts[k];
          // Stata's default quantile, worked out exactly from the sorted values (not with _pctile, which rounds it to float).
          const q = (b, name) =>
            `${by}generate double ${name} = cond(mod(_w_n * ${b}, 10000) == 0 & _w_n * ${b} >= 10000, (${c}[floor(_w_n * ${b} / 10000)] + ${c}[floor(_w_n * ${b} / 10000) + 1]) / 2, ${c}[floor(_w_n * ${b} / 10000) + 1])`;
          out.push(
            `* ${c}: values below its ${ordinal(i.at[0] * 100)} percentile and above its ${ordinal(i.at[1] * 100)}${s.by ? ` within each ${s.by}` : ""} set to them`,
            s.by ? `bysort ${s.by}: egen long _w_n = count(${c})` : `egen long _w_n = count(${c})`,
            s.by ? `sort ${s.by} ${c}` : `sort ${c}`,
            q(bp[0], "_w_lo"),
            q(bp[1], "_w_hi"),
            `quietly count if ${c} < _w_lo & !missing(${c}, _w_lo)`,
            `local low = r(N)`,
            `quietly count if ${c} > _w_hi & !missing(${c}, _w_hi)`,
            `local high = r(N)`,
            `quietly replace ${c} = _w_lo if ${c} < _w_lo & !missing(${c}, _w_lo)`,
            `quietly replace ${c} = _w_hi if ${c} > _w_hi & !missing(${c}, _w_hi)`,
            `drop _w_n _w_lo _w_hi`,
            `assert \`low' == ${n.low} & \`high' == ${n.high}`,
          );
        }
        out.push(`assert _N == ${i.rows}`);
        break;
      }
      case "regress": {
        out.push(...use(s.from));
        const t = i.types;
        const models = modelsOf(s);
        const label = (c) => s.labels?.[c] ?? c;
        const num = (c) => (isText(t.get(c)) ? `_g_${c}` : c);
        const groups = [...new Set(models.flatMap((m) => [...m.fe.flatMap(feCols), ...m.cluster]))].filter((c) => isText(t.get(c)));
        for (const c of groups) out.push(`egen long _g_${c} = group(${c})`);
        for (const [c, l] of Object.entries(s.labels ?? {})) if (t.has(c)) out.push(`label variable ${c} "${l.replace(/"/g, "'")}"`);
        if (i.same) out.push(`* Every model on the rows that have every variable of every model.`, `generate byte _sample = !missing(${i.allVars.join(", ")})`);
        const allFe = [...new Set(models.flatMap((m) => m.fe))];
        const names = [];
        models.forEach((m, k) => {
          const name = models.length > 1 ? `${s.id}_${k + 1}` : s.id;
          names.push(name);
          const absorb = m.fe.length ? `absorb(${m.fe.map((f) => feCols(f).map(num).join("#")).join(" ")})` : "noabsorb";
          const vce = m.cluster.length ? ` vce(cluster ${m.cluster.map(num).join(" ")})` : "";
          out.push(`reghdfe ${m.y} ${m.x.join(" ")}${i.same ? " if _sample" : ""}, ${absorb}${vce}`, `assert e(N) == ${i.models[k].n}`, ...m.x.map((v) => `assert _se[${v}] > 0 & _se[${v}] < .`));
          if (i.models[k].clusters !== null && m.cluster.length === 1) out.push(`assert e(N_clust) == ${i.models[k].clusters}`);
          allFe.forEach((f, j) => out.push(`estadd local fe${j} "${m.fe.includes(f) ? "Yes" : "No"}"`));
          out.push(`eststo ${name}`);
        });
        const feLabels = allFe.map((f) => `"${feCols(f).map(label).join(" $\\times$ ")} fixed effects"`);
        const stats = `stats(${[...allFe.map((_, j) => `fe${j}`), "N", "r2"].join(" ")}, labels(${[...feLabels, `"Observations"`, `"R-squared"`].join(" ")}) fmt(${[...allFe.map(() => "%s"), "%9.0fc", "%9.3f"].join(" ")}))`;
        const sameY = models.every((m) => m.y === models[0].y);
        const header = sameY ? ` mgroups("${label(models[0].y)}", pattern(1${" 0".repeat(models.length - 1)}) prefix(\\multicolumn{@span}{c}{) suffix(}) span erepeat(\\cmidrule(lr){@span}))` : "";
        const titles = (models.some((m) => m.title) ? ` mtitles(${models.map((m) => `"${m.title ?? ""}"`).join(" ")})` : " nomtitles") + header;
        const clusterNote = models.every((m) => m.cluster.join() === models[0].cluster.join()) && models[0].cluster.length ? `Standard errors clustered by ${models[0].cluster.map((c) => label(c).replace(/^[A-Z](?![A-Z])/, (x) => x.toLowerCase())).join(" and ")} in parentheses.` : "Standard errors in parentheses.";
        const caption = s.caption ? ` title(${stataText(`${s.caption}${s.label ? `\\label{${s.label}}` : ""}`)})` : "";
        const notes = ` nonotes addnotes(${stataText(`${clusterNote} *, ** and *** denote significance at the 10\\%, 5\\% and 1\\% levels.${s.notes ? ` ${s.notes}` : ""}`)})`;
        out.push(...mkdirsStata(s.table), `esttab ${names.join(" ")} using "${s.table}", replace booktabs label b(%9.3f) se(%9.3f) star(* 0.10 ** 0.05 *** 0.01) keep(${[...new Set(models.flatMap((m) => m.x))].join(" ")}) ${stats}${titles}${caption}${notes}`);
        const drop = [...groups.map((c) => `_g_${c}`), ...(i.same ? ["_sample"] : [])];
        if (drop.length) out.push(`drop ${drop.join(" ")}`);
        out.push(`estimates clear`);
        break;
      }
      case "summarize": {
        out.push(...use(s.from));
        s.columns.forEach((c, k) => out.push(`quietly count if !missing(${c})`, `assert r(N) == ${i.counts[k]}`));
        for (const [c, l] of Object.entries(s.labels ?? {})) out.push(`label variable ${c} "${l.replace(/"/g, "'")}"`);
        out.push(
          `estpost tabstat ${s.columns.join(" ")}, statistics(count mean sd p25 p50 p75) columns(statistics)`,
          ...mkdirsStata(s.table),
          `esttab using "${s.table}", replace booktabs label nonumber nomtitle noobs cells("count(fmt(%9.0fc)) mean(fmt(%9.3f)) sd(fmt(%9.3f)) p25(fmt(%9.3f)) p50(fmt(%9.3f)) p75(fmt(%9.3f))") collabels("N" "Mean" "SD" "P25" "Median" "P75")${s.caption ? ` title(${stataText(`${s.caption}${s.label ? `\\label{${s.label}}` : ""}`)})` : ""}${s.notes ? ` addnotes(${stataText(s.notes)})` : ""}`,
          `estimates clear`,
        );
        break;
      }
    }
    if (s.save) out.push(...mkdirsStata(s.save), s.save.endsWith(".csv") ? `export delimited using "${s.save}", replace` : `save "${s.save}", replace`);
    if (keep.has(s.id)) out.push(`tempfile ${s.id}`, `save \`${s.id}'`);
    // A table's step leaves its input in memory, having loaded it if it was not there.
    current = OUTPUTS.has(s.kind) ? s.from : s.id;
  }
  return out.join("\n") + "\n";
}

function python(plan, info) {
  const out = [
    `# ${plan.study.name}`,
    `# Compiled by frds from the study's plan; change the plan and compile again rather than this file.`,
    `# Run from the project's folder. Needs pandas and pyfixest.`,
    `#`,
    ...contents("#", plan, info),
    ...definitions("#", plan.definitions, plan.templateList),
    `import os`,
    `import numpy as np`,
    `import pandas as pd`,
    `import pyfixest as pf`,
    ``,
    `d = {}  # each step's data, by its id`,
  ];
  if (plan.steps.some((s) => s.kind === "winsorise"))
    out.push(
      ``,
      ``,
      `def winsorise(s, low, high):`,
      `    """s with values beyond its low and high quantiles (in ten-thousandths) set to them; how many of each.`,
      `    A quantile is Stata's default definition, worked out exactly: the average of two values where n × p`,
      `    falls on a whole number, else the next value up."""`,
      `    v = np.sort(s.dropna().to_numpy())`,
      `    if not len(v):`,
      `        return s, 0, 0`,
      ``,
      `    def at(bp):`,
      `        i, rest = divmod(len(v) * bp, 10000)`,
      `        return (v[i - 1] + v[i]) / 2 if rest == 0 and i >= 1 else v[i]`,
      ``,
      `    a, b = at(low), at(high)`,
      `    return s.clip(lower=a, upper=b), int((s < a).sum()), int((s > b).sum())`,
    );
  if (plan.steps.some((s) => OUTPUTS.has(s.kind)))
    out.push(
      ``,
      ``,
      `def write_table(tex, path, caption=None, label=None):`,
      `    """A table's LaTeX, in a captioned table float when it has a caption."""`,
      String.raw`    if caption:`,
      String.raw`        tex = "\n".join(["\\begin{table}[!htbp]", "\\centering", "\\caption{" + caption + (f"\\label{{{label}}}" if label else "") + "}", tex, "\\end{table}"])`,
      `    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)`,
      `    with open(path, "w", encoding="utf-8") as f:`,
      String.raw`        f.write(tex + "\n")`,
    );
  if (plan.steps.some((s) => s.kind === "regress"))
    out.push(
      ``,
      ``,
      `def regression_table(fits, xs, labels, depvar, fe_rows, notes):`,
      `    """Coefficients with stars and standard errors in parentheses, a row for each kind of fixed effect,`,
      `    observations and R-squared: a table as journals set them (booktabs, threeparttable)."""`,
      String.raw`    num = lambda v: ("$-$" + f"{abs(v):.3f}") if v < 0 and f"{abs(v):.3f}" != "0.000" else f"{abs(v):.3f}"`,
      String.raw`    star = lambda p: "$^{" + "*" * sum(p < c for c in (0.10, 0.05, 0.01)) + "}$" if p < 0.10 else ""`,
      `    k = len(fits)`,
      String.raw`    out = ["\\begin{threeparttable}", "\\begin{tabular}{l*{%d}{c}}" % k, "\\toprule"]`,
      `    if depvar:`,
      String.raw`        out += [" & \\multicolumn{%d}{c}{%s} \\\\" % (k, depvar), "\\cmidrule(lr){2-%d}" % (k + 1)]`,
      String.raw`    out += [" & " + " & ".join(f"({i + 1})" for i in range(k)) + " \\\\", "\\midrule"]`,
      `    for j, x in enumerate(xs):`,
      `        cells, ses = [], []`,
      `        for f in fits:`,
      `            if x in f.coef().index:`,
      `                cells.append(num(f.coef()[x]) + star(f.pvalue()[x]))`,
      `                ses.append(f"({f.se()[x]:.3f})")`,
      `            else:`,
      `                cells.append("")`,
      `                ses.append("")`,
      String.raw`        out += [labels.get(x, x) + " & " + " & ".join(cells) + " \\\\", " & " + " & ".join(ses) + " \\\\"]`,
      `        if j < len(xs) - 1:`,
      String.raw`            out.append("\\addlinespace")`,
      String.raw`    out.append("\\midrule")`,
      `    for name, marks in fe_rows:`,
      String.raw`        out.append(name + " & " + " & ".join("Yes" if m else "No" for m in marks) + " \\\\")`,
      String.raw`    out.append("Observations & " + " & ".join(f"{f._N:,}" for f in fits) + " \\\\")`,
      String.raw`    out.append("R-squared & " + " & ".join(f"{f._r2:.3f}" for f in fits) + " \\\\")`,
      String.raw`    out += ["\\bottomrule", "\\end{tabular}"]`,
      `    if notes:`,
      String.raw`        out += ["\\begin{tablenotes}[flushleft]\\footnotesize", "\\item " + notes, "\\end{tablenotes}"]`,
      String.raw`    out.append("\\end{threeparttable}")`,
      String.raw`    return "\n".join(out)`,
    );
  if (plan.steps.some((s) => s.kind === "summarize"))
    out.push(
      ``,
      ``,
      `def summary_table(df, columns, labels, path, caption=None, label=None, notes=None):`,
      `    """Observations, mean, SD and quartiles of each column over its rows with a value, as a LaTeX table."""`,
      `    rows = []`,
      `    for c in columns:`,
      `        v = df[c].dropna().to_numpy()`,
      `        q = np.quantile(v, [0.25, 0.5, 0.75], method="averaged_inverted_cdf")`,
      String.raw`        rows.append(f"{labels.get(c, c)} & {len(v):,} & {v.mean():.3f} & {v.std(ddof=1):.3f} & {q[0]:.3f} & {q[1]:.3f} & {q[2]:.3f} \\\\")`,
      String.raw`    head = "\\begin{tabular}{l*{6}{r}}\n\\toprule\n & N & Mean & SD & P25 & Median & P75 \\\\\n\\midrule"`,
      String.raw`    body = "\n".join([head, *rows, "\\bottomrule", "\\end{tabular}"])`,
      String.raw`    if notes:`,
      String.raw`        body += "\n\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize " + notes + "\\end{minipage}"`,
      `    write_table(body, path, caption, label)`,
    );
  for (const s of plan.steps) {
    const i = info.get(s.id);
    const pv = plan.provenance?.get(s.id);
    out.push("", ...header("#", plan.steps.indexOf(s) + 1, s, mark(pv?.original ?? s), inputsOf(s), i, (id) => info.get(id), s.kind === "regress" ? modelsOf(s) : [], pv));
    if (extra(s)) out.push(...extra(s).python(s, i, info));
    else switch (s.kind) {
      case "load": {
        const e = extname(s.file).toLowerCase();
        const read = e === ".dta" ? `pd.read_stata("${s.file}", convert_categoricals=False)` : e === ".parquet" ? `pd.read_parquet("${s.file}")` : `pd.read_csv("${s.file}")`;
        out.push(`df = ${read}`, `assert len(df) == ${i.rows}`);
        break;
      }
      case "restrict": {
        out.push(`df = d["${s.from}"]`);
        if (s.keep !== undefined) out.push(`df = df[${condPython(parseCond(String(s.keep)))}].copy()`);
        const { entity, time } = info.get(s.from).roles;
        if (s.latest) out.push(`df = df.sort_values(["${entity}", "${time}", "${s.latest.by}"], na_position="last").drop_duplicates(["${entity}", "${time}"], keep="last")`);
        out.push(`assert len(df) == ${i.rows}`);
        break;
      }
      case "construct": {
        out.push(`df = d["${s.from}"].copy()`);
        const { entity, time } = info.get(s.from).roles;
        if (i.lags) out.push(`assert not df.duplicated(["${entity}", "${time}"]).any()`);
        out.push(...mlines(s, info, "python").filter((l) => !/^import (pandas|numpy)/.test(l)));
        break;
      }
      case "merge": {
        const how = { left: "left", matched: "inner", all: "outer" }[s.keep];
        out.push(`df = d["${s.left}"].merge(d["${s.right}"], on=[${s.on.map((k) => `"${k}"`).join(", ")}], how="${how}", validate="${s.expect}", indicator=True)`, `assert len(df) == ${i.rows}`, `assert (df["_merge"] == "both").sum() == ${i.pairs}`, `df = df.drop(columns="_merge")`);
        break;
      }
      case "winsorise": {
        const [lo, hi] = i.at.map((a) => Math.round(a * 10000));
        out.push(`df = d["${s.from}"].copy()`);
        for (const [k, c] of s.columns.entries()) {
          const n = i.counts[k];
          if (s.by)
            out.push(
              `parts = [winsorise(g, ${lo}, ${hi}) for _, g in df.groupby("${s.by}", dropna=False)["${c}"]]`,
              `df["${c}"] = pd.concat([p[0] for p in parts])`,
              `assert sum(p[1] for p in parts) == ${n.low} and sum(p[2] for p in parts) == ${n.high}`,
            );
          else out.push(`df["${c}"], low, high = winsorise(df["${c}"], ${lo}, ${hi})`, `assert low == ${n.low} and high == ${n.high}`);
        }
        out.push(`assert len(df) == ${i.rows}`);
        break;
      }
      case "regress": {
        const models = modelsOf(s);
        const data = i.same ? "sample" : `d["${s.from}"]`;
        if (i.same) out.push(`# Every model on the rows that have every variable of every model.`, `sample = d["${s.from}"].dropna(subset=[${i.allVars.map((c) => `"${c}"`).join(", ")}])`);
        const names = [];
        models.forEach((m, k) => {
          const name = models.length > 1 ? `fit_${s.id}_${k + 1}` : `fit_${s.id}`;
          names.push(name);
          const fe = m.fe.length ? ` | ${m.fe.map((f) => feCols(f).join("^")).join(" + ")}` : "";
          const vcov = m.cluster.length ? `{"CRV1": "${m.cluster.join("+")}"}` : `"iid"`;
          out.push(
            `${name} = pf.feols("${m.y} ~ ${m.x.join(" + ")}${fe}", data=${data}, vcov=${vcov})`,
            `assert ${name}._N == ${i.models[k].n}`,
            `# pyfixest leaves out a regressor the fixed effects absorb: each must have been estimated.`,
            `assert set([${m.x.map((v) => `"${v}"`).join(", ")}]) <= set(${name}.coef().index)`,
            ...(i.models[k].clusters !== null && m.cluster.length === 1 ? [`assert ${name}._G[0] == ${i.models[k].clusters}`] : []),
            ...(m.cluster.length > 1 ? [`if np.linalg.eigvalsh(${name}._vcov).min() < 0:`, `    print("${name}: the two-way clustered variance is not positive semi-definite; reghdfe adjusts it and pyfixest does not, so these standard errors differ from Stata's")`] : []),
          );
        });
        const labels = s.labels ? `, labels={${Object.entries(s.labels).map(([c, l]) => `"${c}": "${l.replace(/"/g, "'")}"`).join(", ")}}` : "";
        const felabels = s.labels ? `, felabels={${[...new Set(models.flatMap((m) => m.fe))].map((f) => [...new Set([feCols(f).join("^"), feCols(f).join(":")])].map((key) => `"${key}": "${feCols(f).map((c) => s.labels?.[c] ?? c).join(" $\\\\times$ ")} fixed effects"`).join(", ")).join(", ")}}` : "";
        const heads = models.some((m) => m.title) ? `, model_heads=[${models.map((m) => `"${m.title ?? ""}"`).join(", ")}]` : "";
        const clusterNote = models.every((m) => m.cluster.join() === models[0].cluster.join()) && models[0].cluster.length ? `Standard errors clustered by ${models[0].cluster.map((c) => (s.labels?.[c] ?? c).replace(/^[A-Z](?![A-Z])/, (x) => x.toLowerCase())).join(" and ")} in parentheses.` : "Standard errors in parentheses.";
        const notes = `${clusterNote} *, ** and *** denote significance at the 10\\%, 5\\% and 1\\% levels.${s.notes ? ` ${s.notes}` : ""}`;
        void labels; void felabels; void heads;
        const allFe = [...new Set(models.flatMap((m) => m.fe))];
        const feName = (f) => `${feCols(f).map((c) => s.labels?.[c] ?? c).join(" $\\times$ ")} fixed effects`;
        const feRows = `[${allFe.map((f) => `(${JSON.stringify(feName(f))}, [${models.map((m) => (m.fe.includes(f) ? "True" : "False")).join(", ")}])`).join(", ")}]`;
        const xs = [...new Set(models.flatMap((m) => m.x))];
        const sameY = models.every((m) => m.y === models[0].y);
        out.push(
          `table = regression_table([${names.join(", ")}], [${xs.map((x) => `"${x}"`).join(", ")}], {${Object.entries(s.labels ?? {}).map(([c, l]) => `${JSON.stringify(c)}: ${JSON.stringify(l)}`).join(", ")}}, ${sameY ? JSON.stringify(s.labels?.[models[0].y] ?? models[0].y) : "None"}, ${feRows}, ${JSON.stringify(notes)})`,
          `write_table(table, "${s.table}", ${JSON.stringify(s.caption ?? null).replace("null", "None")}, ${JSON.stringify(s.label ?? null).replace("null", "None")})`,
        );
        break;
      }
      case "summarize": {
        out.push(`df = d["${s.from}"]`);
        s.columns.forEach((c, k) => out.push(`assert df["${c}"].notna().sum() == ${i.counts[k]}`));
        out.push(`summary_table(df, [${s.columns.map((c) => `"${c}"`).join(", ")}], {${Object.entries(s.labels ?? {}).map(([c, l]) => `"${c}": "${l.replace(/"/g, "'")}"`).join(", ")}}, "${s.table}", ${JSON.stringify(s.caption ?? null).replace("null", "None")}, ${JSON.stringify(s.label ?? null).replace("null", "None")}, ${JSON.stringify(s.notes ?? null).replace("null", "None")})`);
        break;
      }
    }
    if (!OUTPUTS.has(s.kind)) out.push(`d["${s.id}"] = df`);
    if (s.save) {
      const e = extname(s.save).toLowerCase();
      out.push(`os.makedirs(os.path.dirname("${s.save}") or ".", exist_ok=True)`);
      out.push(e === ".dta" ? `df.to_stata("${s.save}", write_index=False)` : e === ".parquet" ? `df.to_parquet("${s.save}", index=False)` : `df.to_csv("${s.save}", index=False)`);
    }
  }
  return out.join("\n") + "\n";
}
