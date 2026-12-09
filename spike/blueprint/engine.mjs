// Blueprints: reading them (in any version of the blueprint language), checking
// their steps against the data, and compiling them into a script.
//
// A plan is { study: { name, language, script, version }, steps: [ { id, op,
// ... } ], constants, expressions, templates }. The operations are in
// ops.mjs, the expression language in expr.mjs, the versions in upgrade.mjs.
// Checking a plan works its data steps out in DuckDB, one view a step
// (s_<id>), reading the project's files and changing nothing; a step whose
// input failed waits. Compiling a plan checks it first, and writes what the
// checks found into the code as assertions.

import { statSync } from "node:fs";
import { resolve } from "node:path";
import { parse as parseToml } from "smol-toml";
import { OPS, TABLES, modelsOf } from "./ops.mjs";
import { contents, definitions, header, what } from "./explain.mjs";
import { expandPlan } from "./defs.mjs";
import { nameClashes, purposeWarning, reviewStep } from "./review.mjs";
import { PLAN_VERSION, upgradePlan } from "./upgrade.mjs";

export { OPS, modelsOf, PLAN_VERSION };
const ID = /^[a-z][a-z0-9_]*$/;
const COMMON = ["id", "op", "why", "reference", "guard", "save"];

/** The steps a step reads. */
export const inputsOf = (s) => (OPS[s.op] ? OPS[s.op].inputs(s) : []);

/** What is wrong with a step's shape, whatever the data: unknown operations, missing or misnamed parameters, unknown inputs. */
export function shapeProblems(step, earlier) {
  const p = [];
  if (!step || typeof step !== "object") return ["a step is a table of parameters"];
  if (!ID.test(step.id ?? "")) p.push("`id` is lower-case letters, digits and _, starting with a letter");
  if (step.kind !== undefined && step.op === undefined) return [...p, `\`kind\` is how version 0 named a step's operation: this blueprint is version ${PLAN_VERSION}, so give \`op\``];
  if (!OPS[step.op]) return [...p, `\`op\` is one of ${Object.keys(OPS).join(", ")}`];
  const op = OPS[step.op];
  const allowed = new Set([...COMMON, ...Object.keys(op.params)]);
  for (const k of Object.keys(step)) if (!allowed.has(k)) p.push(`${step.op} takes no \`${k}\` (it takes ${[...allowed].filter((x) => x !== "id" && x !== "op").join(", ")})`);
  const ids = new Set(earlier.map((s) => s.id));
  if (ids.has(step.id)) p.push(`a step ${step.id} is already in the blueprint`);
  const ins = op.inputs(step);
  for (const i of ins) if (!ids.has(i)) p.push(i ? `no step ${i} comes before this one` : "an input step is missing");
  for (const i of ins) if (TABLES.has(earlier.find((s) => s.id === i)?.op)) p.push(`${i} makes a table, not data`);
  p.push(...op.shape(step));
  if (step.save !== undefined && TABLES.has(step.op)) p.push(`${step.op} writes its table, not a dataset`);
  if (step.save !== undefined && !TABLES.has(step.op) && !(typeof step.save === "string" && /\.(dta|parquet|csv)$/.test(step.save))) p.push("`save` is the path of a .dta, .parquet or .csv file");
  if (step.guard !== undefined && step.guard !== true) p.push("`guard` is true: the step is kept to guard against a later extract, and changes nothing in this one");
  if (step.why !== undefined && typeof step.why !== "string") p.push("`why` is a sentence on why the step is there");
  if (step.reference !== undefined && typeof step.reference !== "string") p.push("`reference` is a citation, e.g. Fama and French (1993)");
  return p;
}

// --- The plan as text ------------------------------------------------------

const COLUMN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const tomlValue = (v) => {
  if (Array.isArray(v)) return `[${v.map(tomlValue).join(", ")}]`;
  if (v && typeof v === "object") return `{ ${Object.entries(v).map(([k, x]) => `${COLUMN.test(k) ? k : JSON.stringify(k)} = ${tomlValue(x)}`).join(", ")} }`;
  if (typeof v === "string") return JSON.stringify(v);
  return String(v);
};

/** The plan as the text of its file, in the version it is in. A step's id and op come first. */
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
    const { id, op, kind, ...rest } = s;
    for (const [k, v] of Object.entries({ id, ...(op !== undefined ? { op } : { kind }), ...rest })) if (v !== undefined) out.push(`${k} = ${tomlValue(v)}`);
  }
  return out.join("\n") + "\n";
}

/**
 * A plan file read: { plan, problems, notes }. The plan comes back in the
 * current version of the blueprint language, upgraded if it was written in an
 * older one (`notes` say what changed); saving it writes the current version.
 */
export function readPlan(text) {
  const t = parseToml(text);
  const read = { study: t.study ?? {}, steps: t.step ?? [], constants: t.constants, expressions: t.expressions, templates: t.template };
  const up = upgradePlan(read);
  const plan = up.plan;
  const problems = [...up.problems];
  if (!plan.study.name) problems.push("[study] needs a name");
  if (!["stata", "python"].includes(plan.study.language)) problems.push("[study] language is stata or python");
  if (typeof plan.study.script !== "string") problems.push("[study] script is the path the compiled script is to be written to, without its extension");
  if (!problems.length) {
    const ex = expandPlan(plan);
    problems.push(...ex.problems);
    ex.steps.forEach((s, i) => problems.push(...shapeProblems(s, ex.steps.slice(0, i)).map((m) => `step ${s.id ?? i + 1}: ${m}`)));
  }
  return { plan, problems, notes: up.notes };
}

/** A new plan, in the current version. */
export const newPlan = (study) => ({ study: { ...study, version: PLAN_VERSION }, steps: [] });

// --- Checks ----------------------------------------------------------------

const q = (c) => `"${c.replace(/"/g, '""')}"`;
const view = (id) => `s_${id}`;

/**
 * Check every step in order against the data. Each result: { id, op, state
 * (ok | failed | waiting), facts, problems, warnings }, and, for compiling,
 * what was found (`info`) and the plan as it was checked (`expanded`). A plan
 * in an older version is upgraded first.
 */
export async function checkPlan(given, db, project) {
  await db.reset();
  // Steps checked before, by key: what a step is, what its inputs are, and (for a file) when it last changed. A step whose key is
  // the same is not checked again: its data are stored (a table _m_<key>), and its facts kept. Only changed steps, and the steps
  // after them, are worked out, so adding a step to a long plan, or compiling it, costs the new work only.
  db.cache ??= new Map();
  const keys = new Map();
  const results = [];
  const info = new Map();
  const up = upgradePlan(given);
  const plan = up.plan;
  const ex = expandPlan(plan);
  const problems = [...up.problems, ...ex.problems];
  if (problems.length || ex.warnings.length) results.push({ id: "(plan)", op: "plan", state: problems.length ? "failed" : "ok", facts: [], problems, warnings: ex.warnings });
  if (problems.length) return { results, info, expanded: ex, plan };
  for (const [i, step] of ex.steps.entries()) {
    const r = { id: step.id, op: step.op ?? step.kind, state: "ok", facts: [], problems: [], warnings: [] };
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
    const key = stepKey(step, keys, project);
    keys.set(step.id, key);
    const hit = db.cache.get(key);
    if (hit) {
      if (!TABLES.has(step.op)) await db.exec(`create or replace view ${view(step.id)} as select * from ${q(`_m_${key}`)}`);
      r.facts.push(...hit.facts);
      r.warnings.push(...hit.warnings);
      info.set(step.id, hit.found);
      continue;
    }
    try {
      const found = await OPS[step.op].check(step, { db, project, info, r });
      if (r.problems.length) r.state = "failed";
      else {
        // The step's data stored once, so the steps after it read a table, not a chain of views back to the files.
        if (found && !TABLES.has(step.op)) {
          await db.exec(`create or replace table ${q(`_m_${key}`)} as select * from ${view(step.id)}`);
          await db.exec(`create or replace view ${view(step.id)} as select * from ${q(`_m_${key}`)}`);
          for (const [t] of await db.rows(`select table_name from duckdb_tables() where starts_with(table_name, '${view(step.id)}__')`)) await db.exec(`drop table if exists ${q(t)}`);
        }
        if (found && !TABLES.has(step.op)) found.unit = await unitOf(step, found, info, db);
        // The review: does the step change what it seems to, and is its why a why?
        const rv = found ? await reviewStep(step, found, info, db) : { warnings: [], notes: [] };
        const pv = ex.provenance.get(step.id);
        const pw = purposeWarning(step, what(step, step.op === "estimate" ? modelsOf(step) : [], pv).join(" "));
        r.warnings.push(...rv.warnings, ...(pw ? [pw] : []));
        if (found) Object.assign(found, { notes: rv.notes, warnings: [...r.warnings] });
        info.set(step.id, found);
        if (found) db.cache.set(key, { found, facts: [...r.facts], warnings: [...r.warnings] });
      }
    } catch (e) {
      r.state = "failed";
      r.problems.push(e.message);
    }
  }
  // Steps neither this check nor the one before used are let go, with their stored data: the cache holds the plan as it is and as it was
  // (so going back to it, or compiling the plan an agent was changing, costs nothing).
  const live = new Set([...keys.values(), ...(db.lastKeys ?? [])]);
  for (const k of [...db.cache.keys()]) if (!live.has(k)) (db.cache.delete(k), await db.exec(`drop table if exists ${q(`_m_${k}`)}`));
  db.lastKeys = [...keys.values()];
  // A definition named as a column: a formula's meaning would depend on which the reader thinks of.
  const clash = nameClashes(ex.definitions, info);
  if (clash.length) {
    const d = results.find((x) => x.id === "(plan)") ?? (results.unshift({ id: "(plan)", op: "plan", state: "ok", facts: [], problems: [], warnings: [] }), results[0]);
    d.warnings.push(...clash);
  }
  return { results, info, expanded: ex, plan };
}

/** A step's key: a mark of what it is, its inputs' keys, and for a file its size and when it changed. */
function stepKey(step, keys, project) {
  let file = null;
  if (step.op === "load") {
    try {
      const st = statSync(resolve(project, step.file));
      file = [st.size, st.mtimeMs];
    } catch {
      file = "missing";
    }
  }
  return mark({ step, inputs: inputsOf(step).map((i) => keys.get(i) ?? i), file, project: step.op === "load" ? resolve(project) : null });
}

/**
 * What one row of a step's data is: the columns it is identified by, from
 * what the step does (a load's roles, the first row of each group, an
 * aggregation's groups, a join onto its left side's rows, a reshape's i and
 * j), and only where the data are found to have one row per those columns.
 * [] for a single row; null when nothing can be said.
 */
async function unitOf(step, found, info, db) {
  const input = (id) => info.get(id)?.unit ?? null;
  let keys = null;
  switch (step.op) {
    case "load":
      keys = step.roles?.entity ? [step.roles.entity, ...(step.roles.time ? [step.roles.time] : [])] : null;
      break;
    case "select": {
      const u = input(step.from);
      const kept = step.columns ?? null;
      keys = u && (!kept || u.every((c) => kept.includes(c))) && !u.some((c) => (step.drop ?? []).includes(c)) ? u.map((c) => step.rename?.[c] ?? c) : null;
      break;
    }
    case "filter":
      keys = found.first ? found.first.keys : input(step.from);
      break;
    case "aggregate":
      keys = step.by ?? [];
      break;
    case "join":
      // The left side's rows, where each keeps at most one: verified on the data below, so a m:m join with a condition qualifies when it does.
      keys = step.keep === "unmatched" || step.relation === "m:m" || ((step.relation === "m:1" || step.relation === "1:1") && step.keep !== "all") ? input(step.left) : null;
      break;
    case "append":
      keys = null;
      break;
    case "reshape":
      keys = step.to === "long" ? [...step.i, step.j] : step.i;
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

// --- Compiling -------------------------------------------------------------

/** A short mark of a step's specification, so a section of the script can be told from an edited one. */
export function mark(step) {
  const s = JSON.stringify(step);
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(16).padStart(8, "0");
}

/** The script for a plan in a language: { path, text }, or { problems } when a step did not pass its check. */
export async function compilePlan(given, db, project, language = given.study.language) {
  const { results, info, expanded, plan } = await checkPlan(given, db, project);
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

/** Which steps' data the script keeps for later (a Stata tempfile): every input that is not the step just before. */
function kept(plan) {
  const order = plan.steps.map((s) => s.id);
  const keep = new Set();
  plan.steps.forEach((s, j) => {
    inputsOf(s).forEach((id, k) => {
      if (k > 0 || order.indexOf(id) !== j - 1) keep.add(id);
    });
  });
  return keep;
}

const sectionHeader = (c, plan, s, info) => {
  const pv = plan.provenance?.get(s.id);
  return header(c, plan.steps.indexOf(s) + 1, s, mark(pv?.original ?? s), inputsOf(s), info.get(s.id), (id) => info.get(id), s.op === "estimate" ? modelsOf(s) : [], pv);
};

function stata(plan, info) {
  const out = [
    `* ${plan.study.name}`,
    `* Compiled by frds from the study's blueprint (blueprint language version ${plan.study.version ?? PLAN_VERSION}); change the blueprint and compile again rather than this file.`,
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
  const keep = kept(plan);
  let current = null;
  const use = (id) => (current === id ? [] : [`use \`${id}', clear`]);
  for (const s of plan.steps) {
    const i = info.get(s.id);
    out.push("", ...sectionHeader("*", plan, s, info));
    out.push(...OPS[s.op].stata(s, i, use, info));
    if (s.save) {
      const parts = s.save.split("/").slice(0, -1);
      out.push(...parts.map((_, k) => `capture mkdir "${parts.slice(0, k + 1).join("/")}"`), s.save.endsWith(".csv") ? `export delimited using "${s.save}", replace` : `save "${s.save}", replace`);
    }
    if (keep.has(s.id)) out.push(`tempfile ${s.id}`, `save \`${s.id}'`);
    // A table's step leaves its input in memory, having loaded it if it was not there.
    current = TABLES.has(s.op) ? s.from : s.id;
  }
  return out.join("\n") + "\n";
}

function python(plan, info) {
  const out = [
    `# ${plan.study.name}`,
    `# Compiled by frds from the study's blueprint (blueprint language version ${plan.study.version ?? PLAN_VERSION}); change the blueprint and compile again rather than this file.`,
    `# Run from the project's folder. Needs pandas and pyfixest.`,
    `#`,
    ...contents("#", plan, info),
    ...definitions("#", plan.definitions, plan.templateList),
    ``,
    `import os`,
    `import numpy as np`,
    `import pandas as pd`,
    `import pyfixest as pf`,
    ``,
    `d = {}  # each step's data, by its id`,
  ];
  const uses = (pred) => plan.steps.some(pred);
  if (uses((s) => s.op === "derive" && info.get(s.id)?.made.some((m) => m.calls.some((c) => c.fn === "winsor"))))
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
  if (uses((s) => TABLES.has(s.op)))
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
  if (uses((s) => s.op === "estimate"))
    out.push(
      ``,
      ``,
      `def regression_table(fits, xs, labels, depvar, fe_rows, notes):`,
      `    """Coefficients with stars and standard errors in parentheses, a row for each kind of fixed effect,`,
      `    observations and R-squared: a table as journals set them (booktabs, threeparttable)."""`,
      // A negative number keeps its sign even where it rounds to zero (-0.000), as esttab writes it.
      String.raw`    num = lambda v: ("$-$" + f"{abs(v):.3f}") if v < 0 else f"{abs(v):.3f}"`,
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
  if (uses((s) => s.op === "table"))
    out.push(
      ``,
      ``,
      `def summary_table(df, columns, labels, path, caption=None, label=None, notes=None, stats=("count", "mean", "sd", "p25", "p50", "p75")):`,
      `    """Statistics of each column over its rows with a value (quantiles as Stata's), as a LaTeX table."""`,
      `    heads = {"count": "N", "mean": "Mean", "sd": "SD", "p25": "P25", "p50": "Median", "p75": "P75"}`,
      ``,
      `    def cell(v, s):`,
      `        if s == "count":`,
      `            return f"{len(v):,}"`,
      `        if s == "mean":`,
      `            return f"{v.mean():.3f}"`,
      `        if s == "sd":`,
      `            return f"{v.std(ddof=1):.3f}"`,
      `        return f"{np.quantile(v, {'p25': 0.25, 'p50': 0.5, 'p75': 0.75}[s], method='averaged_inverted_cdf'):.3f}"`,
      ``,
      String.raw`    rows = [labels.get(c, c) + " & " + " & ".join(cell(df[c].dropna().to_numpy(), s) for s in stats) + " \\\\" for c in columns]`,
      String.raw`    head = "\\begin{tabular}{l*{%d}{r}}\n\\toprule\n & " % len(stats) + " & ".join(heads[s] for s in stats) + " \\\\\n\\midrule"`,
      String.raw`    body = "\n".join([head, *rows, "\\bottomrule", "\\end{tabular}"])`,
      String.raw`    if notes:`,
      String.raw`        body += "\n\\par\\smallskip\\begin{minipage}{\\linewidth}\\footnotesize " + notes + "\\end{minipage}"`,
      `    write_table(body, path, caption, label)`,
    );
  for (const s of plan.steps) {
    const i = info.get(s.id);
    out.push("", ...sectionHeader("#", plan, s, info));
    out.push(...OPS[s.op].python(s, i, info));
    if (!TABLES.has(s.op)) out.push(`d["${s.id}"] = df`);
    if (s.save) {
      const e = s.save.split(".").pop().toLowerCase();
      out.push(`os.makedirs(os.path.dirname("${s.save}") or ".", exist_ok=True)`);
      out.push(e === "dta" ? `df.to_stata("${s.save}", write_index=False)` : e === "parquet" ? `df.to_parquet("${s.save}", index=False)` : `df.to_csv("${s.save}", index=False)`);
    }
  }
  return out.join("\n") + "\n";
}
