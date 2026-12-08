// Reuse in a plan, without indirection in the script: constants, named
// expressions and templates are written once in the plan and expanded in
// place before the plan is checked and compiled. The compiled script holds
// no macro, program or function: a reader sees every value and formula where
// it is used, and each step's docstring says which definitions it uses
// (Uses) and which template it came from (From).
//
//   [constants]
//   event = { value = "ym(2020, 3)", why = "The month the stress began." }
//
//   [expressions]
//   in_stress = { expr = "month == event", why = "The stress month." }
//
//   [[template]]
//   id = "event_windows"
//   why = "A treatment in the stress and relief windows."
//   params = { treatment = "column", name = "text" }
//   steps = [{ kind = "construct", id = "make", define = { "{name}_stress" = "{treatment} * in_stress" } }]
//
//   [[step]]
//   id = "treated_windows"
//   kind = "use"
//   template = "event_windows"
//   from = "panel_base"
//   with = { treatment = "treated", name = "treated" }
//   why = "..."
//
// What keeps reuse from being abused:
//   - a constant is a value (a number, a text, a date), no column in it; an
//     expression is a formula; neither does anything but stand for its text;
//   - every definition and template says why it is there;
//   - a definition or template no step uses is an error, and an expression
//     or template used once a warning: write it where it is used (a
//     constant names a parameter of the study, worth naming even if used once);
//   - a template is made of frds's own step types, takes typed parameters
//     (column, number, text), and cannot use another template;
//   - everything expands into ordinary steps, each checked and asserted.

import { exprColumns, parseExpr } from "./expr.mjs";

const NAME = /^[a-z][a-z0-9_]*$/;
const KINDS_IN_TEMPLATES = new Set(["select", "restrict", "construct", "aggregate", "annotate", "winsorise", "merge"]);

/** Identifiers in an expression's text that are not functions and not inside quotes, with where they are. */
function identifiers(text) {
  const out = [];
  const re = /"[^"]*"|'[^']*'|([A-Za-z_][A-Za-z0-9_]*)(\s*\()?/g;
  let m;
  while ((m = re.exec(text))) if (m[1] && !m[2]) out.push({ name: m[1], at: m.index });
  return out;
}

/** The text with each defined name replaced by its definition, bracketed. */
function substitute(text, table) {
  let out = "";
  let last = 0;
  for (const { name, at } of identifiers(text)) {
    if (!(name in table)) continue;
    out += text.slice(last, at) + `(${table[name]})`;
    last = at + name.length;
  }
  return out + text.slice(last);
}

/** Every string in a value, keys of tables included, with {param} replaced. */
function fill(value, params) {
  const f = (s) => s.replace(/\{([a-z][a-z0-9_]*)\}/g, (all, p) => (p in params ? String(params[p]) : all));
  if (typeof value === "string") return f(value);
  if (Array.isArray(value)) return value.map((v) => fill(v, params));
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [f(k), fill(v, params)]));
  return value;
}

/** The fields of a step that hold expressions, as [path, text] pairs. */
function expressionsOf(step) {
  const out = [];
  if (step.kind === "restrict" && step.keep !== undefined) out.push([["keep"], String(step.keep)]);
  if (step.kind === "construct") for (const [n, f] of Object.entries(step.define ?? {})) out.push([["define", n], String(f)]);
  if (step.kind === "annotate")
    for (const [n, st] of Object.entries(step.add ?? {})) {
      const m = /^\s*(\w+)\s*\((.*)\)\s*$/.exec(String(st));
      if (m && m[2].trim()) out.push([["add", n], String(st)]);
    }
  return out;
}

/**
 * The plan with its definitions and templates expanded: { steps, problems,
 * warnings, provenance }. provenance maps each expanded step's id to
 * { original, written, template, with, uses }: the plan's own step (whose
 * mark the script carries), the step as written (a template's with its
 * arguments filled in, definitions still by name), the template and its arguments it came from, and the
 * definitions it uses, each { name, kind, text } as the plan writes it.
 */
export function expandPlan(plan) {
  const problems = [];
  const warnings = [];
  const raw = (v, key) => (v && typeof v === "object" && !Array.isArray(v) ? { text: v[key], why: v.why } : { text: v, why: undefined });
  const defs = new Map();
  for (const [name, v] of Object.entries(plan.constants ?? {})) {
    const { text, why } = raw(v, "value");
    defs.set(name, { name, kind: "constant", text: typeof text === "number" ? String(text) : typeof text === "string" && !/^[-\d.]/.test(text) && !/\(/.test(text) ? JSON.stringify(text) : String(text), why });
  }
  for (const [name, v] of Object.entries(plan.expressions ?? {})) {
    const { text, why } = raw(v, "expr");
    if (defs.has(name)) problems.push(`${name} is both a constant and an expression`);
    defs.set(name, { name, kind: "expression", text: String(text), why });
  }
  for (const d of defs.values()) {
    if (!NAME.test(d.name)) problems.push(`${d.name}: a name is lower-case letters, digits and _, starting with a letter`);
    if (!d.why) problems.push(`${d.kind} ${d.name}: say why it is there (why = "...")`);
    if (d.text === undefined || d.text === "undefined") problems.push(`${d.kind} ${d.name}: give its ${d.kind === "constant" ? "value" : "expr"}`);
  }

  // Each definition in full, its own uses of others expanded; a cycle is an error.
  const full = {};
  const resolving = new Set();
  const resolve = (name) => {
    if (name in full) return full[name];
    if (resolving.has(name)) {
      problems.push(`${name} is defined by way of itself`);
      return "0";
    }
    resolving.add(name);
    const d = defs.get(name);
    const inner = {};
    for (const { name: n } of identifiers(d.text)) if (defs.has(n)) inner[n] = resolve(n);
    full[name] = substitute(d.text, inner);
    resolving.delete(name);
    return full[name];
  };
  for (const name of defs.keys()) resolve(name);
  for (const d of defs.values()) {
    try {
      const tree = parseExpr(full[d.name]);
      if (d.kind === "constant" && exprColumns(tree).size) problems.push(`constant ${d.name} reads the column${exprColumns(tree).size > 1 ? "s" : ""} ${[...exprColumns(tree)].join(", ")}: a constant is a value; make it an expression`);
    } catch (e) {
      problems.push(`${d.kind} ${d.name}: ${e.message}`);
    }
  }

  // Templates.
  const templates = new Map();
  for (const t of plan.templates ?? []) {
    if (!NAME.test(t.id ?? "")) problems.push(`a template's id is lower-case letters, digits and _`);
    if (!t.why) problems.push(`template ${t.id}: say why it is there`);
    for (const [p, type] of Object.entries(t.params ?? {})) if (!["column", "number", "text"].includes(type)) problems.push(`template ${t.id}: parameter ${p} is a column, a number or a text`);
    if (!Array.isArray(t.steps) || !t.steps.length) problems.push(`template ${t.id}: give its steps`);
    else
      for (const s of t.steps) {
        if (s.kind === "use") problems.push(`template ${t.id}: a template cannot use another template`);
        else if (!KINDS_IN_TEMPLATES.has(s.kind)) problems.push(`template ${t.id}: ${s.kind} steps cannot be in a template`);
      }
    templates.set(t.id, t);
  }

  const uses = new Map([...defs.keys()].map((n) => [n, 0]));
  const templateUses = new Map([...templates.keys()].map((n) => [n, 0]));
  const steps = [];
  const provenance = new Map();
  const usesOf = (step) => {
    const found = new Map();
    const walk = (text) => {
      for (const { name } of identifiers(text))
        if (defs.has(name) && !found.has(name)) {
          found.set(name, defs.get(name));
          walk(defs.get(name).text);
        }
    };
    for (const [, text] of expressionsOf(step)) walk(text);
    return [...found.values()];
  };
  const expandExprs = (step) => {
    const out = structuredClone(step);
    for (const [path, text] of expressionsOf(step)) {
      let target = out;
      for (const k of path.slice(0, -1)) target = target[k];
      target[path[path.length - 1]] = substitute(text, full);
    }
    return out;
  };

  for (const step of plan.steps) {
    if (step.kind !== "use") {
      const used = usesOf(step);
      for (const d of used) uses.set(d.name, uses.get(d.name) + 1);
      steps.push(expandExprs(step));
      provenance.set(step.id, { original: step, written: step, uses: used });
      continue;
    }
    const t = templates.get(step.template);
    if (!t) {
      problems.push(`step ${step.id}: no template ${step.template}`);
      continue;
    }
    templateUses.set(t.id, templateUses.get(t.id) + 1);
    const args = step.with ?? {};
    for (const [p, type] of Object.entries(t.params ?? {})) {
      if (!(p in args)) problems.push(`step ${step.id}: template ${t.id} needs ${p}`);
      else if (type === "number" && !/^-?\d+(\.\d+)?$/.test(String(args[p]))) problems.push(`step ${step.id}: ${p} is a number`);
      else if (type === "column" && !/^[A-Za-z_][A-Za-z0-9_]*$/.test(String(args[p]))) problems.push(`step ${step.id}: ${p} is a column name`);
    }
    for (const p of Object.keys(args)) if (!(p in (t.params ?? {}))) problems.push(`step ${step.id}: template ${t.id} takes no ${p}`);
    // The template's steps, renamed: the last takes the use's id, the others the use's id and their own.
    const ids = new Map(t.steps.map((s, k) => [s.id, k === t.steps.length - 1 ? step.id : `${step.id}__${s.id}`]));
    t.steps.forEach((inner, k) => {
      const s = fill(structuredClone(inner), args);
      s.id = ids.get(inner.id);
      for (const ref of ["from", "left", "right"]) if (typeof s[ref] === "string") s[ref] = ids.get(s[ref]) ?? s[ref];
      if (k === 0 && s.kind !== "merge" && !s.from) s.from = step.from;
      if (k === 0 && s.kind === "merge" && !s.left) s.left = step.from;
      if (!s.why && !s.note) s.why = k === t.steps.length - 1 ? step.why : t.why;
      const used = usesOf(s);
      for (const d of used) uses.set(d.name, uses.get(d.name) + 1);
      steps.push(expandExprs(s));
      provenance.set(s.id, { original: k === t.steps.length - 1 ? step : s, written: s, template: t.id, with: args, uses: used });
    });
  }

  for (const [name, n] of uses) {
    if (n === 0) problems.push(`${defs.get(name).kind} ${name} is not used: remove it`);
    // A constant names a parameter of the study, worth naming even if used once; an expression used once could be written where it is used.
    else if (n === 1 && defs.get(name).kind === "expression") warnings.push(`expression ${name} is used once: it could be written where it is used`);
  }
  for (const [name, n] of templateUses) {
    if (n === 0) problems.push(`template ${name} is not used: remove it`);
    else if (n === 1) warnings.push(`template ${name} is used once: its steps could be written in the plan`);
  }
  return { steps, problems, warnings, provenance, definitions: [...defs.values()], templates: [...templates.values()] };
}
