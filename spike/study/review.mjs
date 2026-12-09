// A review of each step once its check has passed: not whether the step can
// run (the check says that) but whether it does what a reader would take it
// to do, and whether its why is a why. Its findings are warnings for the
// author, who either changes the step or says why it stands, and notes for
// the reader, printed in the step's docstring (Found).
//
//   Every operation changes something. A condition that removes no row, a
//   statistic over values that never differ, a column that is the same in
//   every row: each is a sign the step is not what its author believed, and
//   frds says so rather than compile it quietly.
//
//   What an operation discards is reported. Where a statistic reduces values
//   that do differ, the docstring says in how many groups, so the choice of
//   statistic is visibly a choice that needs its reason in Purpose.
//
//   Purpose is why, Operation is what. A Purpose that only describes the
//   step's result is flagged: frds writes the what itself.

import { exprColumns, parseExpr, sqlTruth } from "./expr.mjs";

const q = (c) => `"${String(c).replace(/"/g, '""')}"`;
const view = (id) => `s_${id}`;
const fmt = (n) => Number(n).toLocaleString("en-US");
const isText = (t) => /CHAR|TEXT|STRING/i.test(String(t ?? ""));
const nonMissing = (c, t) => (isText(t) ? `coalesce(${q(c)}, '') <> ''` : /DOUBLE|FLOAT|REAL/i.test(String(t ?? "")) ? `${q(c)} is not null and not isnan(${q(c)})` : `${q(c)} is not null`);

// Statistics that pick or blend one value from several: over values that never differ, they change nothing.
const REDUCING = new Set(["mean", "median", "min", "max", "mode"]);
const SAY = { mean: "the mean", median: "the median", min: "the smallest", max: "the largest", mode: "the most frequent" };

// Words a Purpose begins with when it describes the step instead of giving a reason.
const WHAT_OPENINGS = /^(one (row|record|value)|keep(s)?|make(s)?|join(s)?|read(s)?|drop(s)?|rename(s)?|add(s)?|estimate(s)?|write(s)?|the (mean|median|sum|count|number|rows)|each \w+'s \w+ (and|on)|how many|which)\b/i;
const STOP = new Set("the a an of to in on and or for with by from that this its it is are be as at each per one their there which".split(" "));

/** Content words of a text, lower-cased. */
const words = (text) => String(text).toLowerCase().match(/[a-z_][a-z0-9_]*/g)?.filter((w) => w.length > 2 && !STOP.has(w)) ?? [];

/**
 * Whether a Purpose only says what the step does: it opens as a description
 * of the result, or nearly all its words are the operation's own (its
 * columns, its statistic, its operation). Returns the warning, or null.
 */
export function purposeWarning(step, operationText) {
  const why = String(step.why ?? step.note ?? "").trim();
  if (!why) return "say why the step is there (`why`): Purpose is the reason, Operation is what it does";
  const own = new Set(words(operationText));
  const ws = words(why);
  const shared = ws.filter((w) => own.has(w) || own.has(w.replace(/s$/, ""))).length;
  if (WHAT_OPENINGS.test(why) || (ws.length && shared / ws.length >= 0.6))
    return `Purpose describes the step ("${why.length > 60 ? `${why.slice(0, 57)}...` : why}"); Operation already says what it does. Say why: what in the data or the study needs it, and why this way rather than another`;
  return null;
}

/**
 * The review of one checked step: { warnings, notes }. `found` is what the
 * check found for the step; `info` what it found for the steps before.
 */
export async function reviewStep(step, found, info, db) {
  const warnings = [];
  const notes = [];
  // What changes nothing in this data: a warning, unless the step is declared a guard (kept for a later extract).
  const noop = [];
  const input = info.get(step.from);
  switch (step.op) {
    case "filter": {
      if (!input) break;
      const types = input.types;
      const kept = step.where !== undefined ? Number(await db.one(`select count(*) from ${view(step.from)} where ${sqlTruth(parseExpr(String(step.where)), types)}`)) : input.rows;
      if (step.where !== undefined && kept === input.rows) noop.push(`the condition keeps every row of ${step.from}: it removes nothing`);
      const distinct = step.distinct ? Number(await db.one(`select count(*) from (select distinct * from ${view(step.from)}${step.where !== undefined ? ` where ${sqlTruth(parseExpr(String(step.where)), types)}` : ""})`)) : kept;
      if (step.distinct && distinct === kept) noop.push("distinct drops no row: no row repeats another");
      if (found.first && found.rows === distinct) noop.push(`${step.from} is already one row per ${found.first.keys.join(" × ")}${step.where !== undefined || step.distinct ? " at that point" : ""}: choosing the one with the ${found.first.desc ? "largest" : "smallest"} ${found.first.col} removes nothing`);
      break;
    }

    case "aggregate": {
      if (!input) break;
      const by = step.by ?? [];
      if (by.length && found.rows === input.rows) noop.push(`every ${by.join(" × ")} is one row of ${step.from} already: the aggregation combines nothing`);
      if (!by.length) break;
      const g = by.map(q).join(", ");
      for (const s of found.stats ?? []) {
        if (!REDUCING.has(s.fn) || !s.arg) continue;
        const t = input.types.get(s.arg);
        // Groups with two or more values of the column, and those whose values differ.
        const [several, differ] = (await db.rows(`select count(*) filter (where n > 1), count(*) filter (where d > 1) from (select count(*) filter (where ${nonMissing(s.arg, t)}) as n, count(distinct ${q(s.arg)}) as d from ${view(step.from)} group by ${g})`))[0].map(Number);
        if (!several) continue;
        if (!differ) warnings.push(`${s.arg} is the same in every row of a ${by.join(" × ")}: ${s.fn}() changes nothing. Use same(${s.arg}), which checks it, and say in Purpose why the rows repeat it`);
        else notes.push(`${s.arg} differs within ${fmt(differ)} of ${fmt(found.rows)} ${by.join(" × ")} groups; ${SAY[s.fn]} is taken`);
      }
      break;
    }

    case "derive": {
      for (const m of found.made ?? []) {
        const t = found.types?.get(m.name);
        const [values, missing] = (await db.rows(`select count(distinct ${q(m.name)}), count(*) filter (where not (${nonMissing(m.name, t)})) from ${view(step.id)}`))[0].map(Number);
        const formula = String(step.define[m.name]);
        if (values === 0) warnings.push(`${m.name} is missing in every row`);
        else if (values === 1 && !missing && exprColumns(parseExpr(formula)).size && !m.calls.some((c) => c.kind === "group" && !(step.by ?? []).length)) warnings.push(`${m.name} has one value in every row: it carries no information here`);
        if (m.replace) {
          const changed = m.calls.filter((c) => c.fn === "winsor").reduce((n, c) => n + c.low + c.high, 0);
          if (m.calls.length && m.calls.every((c) => c.fn === "winsor") && changed === 0) noop.push(`${m.name}: winsor() changes no value`);
        }
      }
      break;
    }
  }
  if (step.guard === true) {
    if (noop.length) notes.push(...noop.map((n) => `${n}; kept as a guard`));
    else warnings.push("declared a guard, but it changes the data here: it is a real step, so drop `guard` and say why it is needed");
  } else warnings.push(...noop.map((n) => `${n}. Leave it out, or, if it guards against a later extract, declare guard = true and say so in Purpose`));
  return { warnings, notes };
}

/**
 * Names that are both a definition and a column: a reader of the plan
 * cannot tell which a formula means. Returns warnings.
 */
export function nameClashes(definitions, info) {
  const out = [];
  for (const d of definitions ?? [])
    for (const [id, i] of info)
      if (i?.types?.has(d.name)) {
        out.push(`${d.kind} ${d.name} has the name of a column of ${id}: rename one, so a formula is not ambiguous`);
        break;
      }
  return out;
}
