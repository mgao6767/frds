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

export const KINDS = ["load", "restrict", "construct", "merge", "regress"];
const ID = /^[a-z][a-z0-9_]*$/;
const COLUMN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const fmt = (n) => Number(n).toLocaleString("en-US");
const isText = (t) => /VARCHAR/i.test(t ?? "");

// --- Step types: what each takes -------------------------------------------

export const STEP_TYPES = {
  load: {
    doc: "Read a file of the project (Stata .dta, CSV or Parquet). `roles` names the column of the firm (entity) and of the period (time); a file with one row per firm names only the entity.",
    params: { file: "path in the project", roles: "{ entity = column, time = column }, time optional" },
    example: { id: "funda", kind: "load", file: "data/raw/funda.dta", roles: { entity: "gvkey", time: "fyear" } },
  },
  restrict: {
    doc: "Keep the rows where `keep` holds (comparisons joined by `and`, `or`; a comparison with a missing value is false), and, with `latest`, one row per entity and time: the one with the largest `latest.by`. Either or both.",
    params: { from: "step id", keep: "condition, e.g. at > 0 and indfmt == 'INDL'", latest: "{ by = column }, optional" },
    example: { id: "screened", kind: "restrict", from: "funda", keep: "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C'", latest: { by: "datadate" } },
  },
  construct: {
    doc: "New columns from formulas, in order: + - * / ( ), lag(x) or lag(x, n) for the value n periods earlier (by period, not by row; missing when that period has no row), log, abs, min, max, if(c, a, b), coalesce, comparisons. Division by zero and log of zero or less are missing. A lag needs one row per entity and time.",
    params: { from: "step id", define: "{ name = formula, ... } in order; a later formula may use an earlier name" },
    example: { id: "vars", kind: "construct", from: "screened", define: { lev: "(dltt + dlc) / at", roa: "ib / lag(at)" } },
  },
  merge: {
    doc: "Join two steps on key columns. `expect` is the relation the data must have: 1:1 (keys unique on both sides), m:1 (unique on the right), 1:m (unique on the left). `keep`: left (all left rows), matched (rows found on both sides), all. Columns other than the keys must not be on both sides.",
    params: { left: "step id", right: "step id", on: "[key columns]", expect: "1:1 | m:1 | 1:m", keep: "left | matched | all" },
    example: { id: "panel", kind: "merge", left: "vars", right: "company", on: ["gvkey"], expect: "m:1", keep: "left" },
  },
  regress: {
    doc: "Linear regression of y on x with fixed effects absorbed and standard errors clustered (reghdfe in Stata, pyfixest in Python), with its table. Rows with a missing y, x, fixed effect or cluster are left out, and so are singletons (groups of one row), as reghdfe and pyfixest do.",
    params: { from: "step id", y: "column", x: "[columns]", fe: "[columns], optional", cluster: "[columns], optional", table: "path of the table to write (.tex)" },
    example: { id: "main", kind: "regress", from: "panel", y: "roa", x: ["lev", "size"], fe: ["gvkey", "fyear"], cluster: ["gvkey"], table: "out/table1.tex" },
  },
};

/** The steps a step reads. */
const inputsOf = (s) => (s.kind === "merge" ? [s.left, s.right] : s.kind === "load" ? [] : [s.from]);

/** What is wrong with a step's shape, whatever the data: unknown kinds, missing or misnamed parameters, unknown inputs. */
export function shapeProblems(step, earlier) {
  const p = [];
  if (!step || typeof step !== "object") return ["a step is a table of parameters"];
  if (!ID.test(step.id ?? "")) p.push("`id` is lower-case letters, digits and _, starting with a letter");
  if (!KINDS.includes(step.kind)) return [...p, `\`kind\` is one of ${KINDS.join(", ")}`];
  const allowed = new Set(["id", "kind", "save", ...Object.keys(STEP_TYPES[step.kind].params)]);
  for (const k of Object.keys(step)) if (!allowed.has(k)) p.push(`${step.kind} takes no \`${k}\` (it takes ${[...allowed].filter((x) => x !== "id" && x !== "kind").join(", ")})`);
  const ids = new Set(earlier.map((s) => s.id));
  if (ids.has(step.id)) p.push(`a step ${step.id} is already in the plan`);
  for (const i of inputsOf(step)) if (!ids.has(i)) p.push(i ? `no step ${i} comes before this one` : "an input step is missing");
  const kindOf = (id) => earlier.find((s) => s.id === id)?.kind;
  for (const i of inputsOf(step)) if (kindOf(i) === "regress") p.push(`${i} is a regression, not data`);
  const cols = (v, name) => {
    if (!Array.isArray(v) || !v.every((c) => COLUMN.test(c))) p.push(`\`${name}\` is a list of column names`);
  };
  switch (step.kind) {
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
    case "regress":
      if (!COLUMN.test(step.y ?? "")) p.push("`y` is a column");
      cols(step.x, "x");
      if (step.fe !== undefined) cols(step.fe, "fe");
      if (step.cluster !== undefined) cols(step.cluster, "cluster");
      if (typeof step.table !== "string" || !step.table.endsWith(".tex")) p.push("`table` is the path of a .tex file to write");
      if (step.save !== undefined) p.push("a regression saves its table, not a dataset");
      break;
  }
  if (step.save !== undefined && step.kind !== "regress" && !(typeof step.save === "string" && /\.(dta|parquet|csv)$/.test(step.save))) p.push("`save` is the path of a .dta, .parquet or .csv file");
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
  for (const s of plan.steps) {
    out.push("", "[[step]]");
    for (const [k, v] of Object.entries(s)) out.push(`${k} = ${tomlValue(v)}`);
  }
  return out.join("\n") + "\n";
}

export function readPlan(text) {
  const t = parseToml(text);
  const plan = { study: t.study ?? {}, steps: t.step ?? [] };
  const problems = [];
  if (!plan.study.name) problems.push("[study] needs a name");
  if (!["stata", "python"].includes(plan.study.language)) problems.push("[study] language is stata or python");
  if (typeof plan.study.script !== "string") problems.push("[study] script is the path the compiled script is to be written to, without its extension");
  plan.steps.forEach((s, i) => problems.push(...shapeProblems(s, plan.steps.slice(0, i)).map((m) => `step ${s.id ?? i + 1}: ${m}`)));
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
  for (const [i, step] of plan.steps.entries()) {
    const r = { id: step.id, kind: step.kind, state: "ok", facts: [], problems: [], warnings: [] };
    results.push(r);
    const shape = shapeProblems(step, plan.steps.slice(0, i));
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
      const found = await CHECKS[step.kind](step, { db, project, info, r });
      if (r.problems.length) r.state = "failed";
      else info.set(step.id, found);
    } catch (e) {
      r.state = "failed";
      r.problems.push(e.message);
    }
  }
  return { results, info };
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

  async regress(step, { db, info, r }) {
    const input = info.get(step.from);
    const fe = step.fe ?? [];
    const cluster = step.cluster ?? [];
    const all = [step.y, ...step.x, ...fe, ...cluster];
    for (const c of new Set(all)) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}${step.x.includes(c) || c === step.y ? " (construct it first, or check its name)" : ""}`);
    for (const c of [step.y, ...step.x]) if (input.types.has(c) && isText(input.types.get(c))) r.problems.push(`${c} is text, not a number`);
    if (r.problems.length) return null;
    const used = [...new Set(all)];
    const notMissing = used.map((c) => (isText(input.types.get(c)) ? `${q(c)} is not null` : `${q(c)} is not null and not isnan(${q(c)})`)).join(" and ");
    await db.exec(`create or replace table r_${step.id} as select ${used.map(q).join(", ")} from ${view(step.from)} where ${notMissing}`);
    const sample = Number(await db.one(`select count(*) from r_${step.id}`));
    // Singletons, left out until none is left, as reghdfe and pyfixest do.
    let singletons = 0;
    for (let round = 0; round < 100 && fe.length; round++) {
      let dropped = 0;
      for (const f of fe) {
        const before = Number(await db.one(`select count(*) from r_${step.id}`));
        await db.exec(`delete from r_${step.id} where ${q(f)} in (select ${q(f)} from r_${step.id} group by ${q(f)} having count(*) = 1)`);
        dropped += before - Number(await db.one(`select count(*) from r_${step.id}`));
      }
      singletons += dropped;
      if (!dropped) break;
    }
    const n = sample - singletons;
    r.facts.push(`${fmt(sample)} rows with no missing value; ${singletons ? `${fmt(singletons)} singletons left out, ` : ""}${fmt(n)} used`);
    if (n <= step.x.length + 1) r.problems.push(`${fmt(n)} rows are too few for ${step.x.length} regressors`);
    for (const x of step.x)
      for (const f of fe) {
        const constant = await db.one(`select coalesce(bool_and(c <= 1), true) from (select count(distinct ${q(x)}) c from r_${step.id} group by ${q(f)})`);
        if (constant) r.problems.push(`${x} does not vary within ${f}: the ${f} fixed effects absorb it, so it cannot be estimated. Leave it out of x, or ${f} out of fe`);
      }
    if (Number(await db.one(`select count(distinct ${q(step.y)}) from r_${step.id}`)) <= 1) r.problems.push(`${step.y} has one value in the sample`);
    let clusters = null;
    if (cluster.length) {
      clusters = Number(await db.one(`select count(*) from (select distinct ${cluster.map(q).join(", ")} from r_${step.id})`));
      r.facts.push(`${fmt(clusters)} clusters of ${cluster.join(" × ")}`);
      if (clusters < 50) r.warnings.push(`${clusters} clusters are few for clustered standard errors`);
    }
    for (const f of fe) r.facts.push(`${fmt(await db.one(`select count(distinct ${q(f)}) from r_${step.id}`))} values of ${f}`);
    return { types: input.types, n, clusters };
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
  const { results, info } = await checkPlan(plan, db, project);
  const failing = results.filter((r) => r.state !== "ok");
  if (failing.length) return { problems: failing.map((r) => `${r.id}: ${r.problems.join("; ")}`), results };
  const text = language === "stata" ? stata(plan, info) : python(plan, info);
  return { path: `${plan.study.script}.${language === "stata" ? "do" : "py"}`, text, results };
}

const mlines = (step, info, lang) => {
  const { entry, table } = info.get(step.id).measure;
  return writeMeasure(entry, entry.variants[0], table, lang, { names: {}, path: null, filter: false, latest: false })
    .split("\n")
    .slice(2); // its two lines naming the measure
};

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
    out.push("", `* --- ${s.id} (${s.kind}) [${mark(s)}] ---`);
    switch (s.kind) {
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
      case "regress": {
        out.push(...use(s.from));
        const t = i.types;
        const num = (c) => (isText(t.get(c)) ? `_g_${c}` : c);
        const groups = [...new Set([...(s.fe ?? []), ...(s.cluster ?? [])])].filter((c) => isText(t.get(c)));
        for (const c of groups) out.push(`egen long _g_${c} = group(${c})`);
        const absorb = s.fe?.length ? `absorb(${s.fe.map(num).join(" ")})` : "noabsorb";
        const vce = s.cluster?.length ? ` vce(cluster ${s.cluster.map(num).join(" ")})` : "";
        out.push(`reghdfe ${s.y} ${s.x.join(" ")}, ${absorb}${vce}`, `assert e(N) == ${i.n}`, ...s.x.map((v) => `assert _se[${v}] > 0 & _se[${v}] < .`));
        if (i.clusters !== null) out.push(`assert e(N_clust) == ${i.clusters}`);
        out.push(...mkdirsStata(s.table), `eststo ${s.id}`, `esttab ${s.id} using "${s.table}", replace booktabs b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01)`);
        if (groups.length) out.push(`drop ${groups.map((c) => `_g_${c}`).join(" ")}`);
        out.push(`estimates clear`);
        break;
      }
    }
    if (s.save) out.push(...mkdirsStata(s.save), `save "${s.save}", replace`);
    if (keep.has(s.id)) out.push(`tempfile ${s.id}`, `save \`${s.id}'`);
    if (s.kind !== "regress") current = s.id;
  }
  return out.join("\n") + "\n";
}

function python(plan, info) {
  const out = [
    `# ${plan.study.name}`,
    `# Compiled by frds from the study's plan; change the plan and compile again rather than this file.`,
    `# Run from the project's folder. Needs pandas and pyfixest.`,
    `import os`,
    `import numpy as np`,
    `import pandas as pd`,
    `import pyfixest as pf`,
    ``,
    `d = {}  # each step's data, by its id`,
  ];
  for (const s of plan.steps) {
    const i = info.get(s.id);
    out.push("", `# --- ${s.id} (${s.kind}) [${mark(s)}] ---`);
    switch (s.kind) {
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
      case "regress": {
        const fe = s.fe?.length ? ` | ${s.fe.join(" + ")}` : "";
        const vcov = s.cluster?.length ? `{"CRV1": "${s.cluster.join("+")}"}` : `"iid"`;
        out.push(
          `fit_${s.id} = pf.feols("${s.y} ~ ${s.x.join(" + ")}${fe}", data=d["${s.from}"], vcov=${vcov})`,
          `assert fit_${s.id}._N == ${i.n}`,
          `# pyfixest leaves out a regressor the fixed effects absorb: each must have been estimated.`,
          `assert set([${s.x.map((v) => `"${v}"`).join(", ")}]) <= set(fit_${s.id}.coef().index)`,
          ...(i.clusters !== null && s.cluster.length === 1 ? [`assert fit_${s.id}._G[0] == ${i.clusters}`] : []),
        );
        out.push(`os.makedirs(os.path.dirname("${s.table}") or ".", exist_ok=True)`, `pf.etable([fit_${s.id}], type="tex", file_name="${s.table}")`);
        break;
      }
    }
    if (s.kind !== "regress") out.push(`d["${s.id}"] = df`);
    if (s.save) {
      const e = extname(s.save).toLowerCase();
      out.push(`os.makedirs(os.path.dirname("${s.save}") or ".", exist_ok=True)`);
      out.push(e === ".dta" ? `df.to_stata("${s.save}", write_index=False)` : e === ".parquet" ? `df.to_parquet("${s.save}", index=False)` : `df.to_csv("${s.save}", index=False)`);
    }
  }
  return out.join("\n") + "\n";
}
