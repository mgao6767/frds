// Versions of the blueprint language, and the upgrades between them.
//
// A plan says which version of the blueprint language it is written in
// (`[study] version = 1`); a plan without one is version 0, the language
// before the operations were redesigned. frds reads every version it has
// ever written: reading a plan upgrades it one version at a time, by the
// upgrades below, which are kept forever and tested on plans saved in each
// version. An upgrade keeps a plan's meaning: the upgraded plan compiles to
// scripts whose results are the original's.
//
// The rules that keep old plans working:
//   - Within a version, changes are additive only: a new operation, a new
//     function, a new optional parameter whose absence means what it meant
//     before.
//   - Anything that would change what an existing plan means (a name, a
//     default, a removal) takes a new version, and an upgrade that rewrites
//     old plans so they keep their meaning.
//   - A plan written for a newer version than this frds knows is refused,
//     not read wrongly.

/** The version this frds writes. */
export const PLAN_VERSION = 1;

/** Each upgrade takes a plan of version `from` to `from + 1`: { plan, notes, problems }. */
const UPGRADES = [{ from: 0, up: v0to1 }];

/**
 * The plan in the current version: { plan, notes, problems }. `notes` say
 * what an upgrade changed, for the user; `problems` what it could not.
 * A plan already current is returned as it is.
 */
export function upgradePlan(plan) {
  const notes = [];
  const problems = [];
  let p = plan;
  let v = versionOf(plan);
  if (!Number.isInteger(v) || v < 0) return { plan, notes, problems: [`[study] version is a whole number (this frds writes ${PLAN_VERSION})`] };
  if (v > PLAN_VERSION) return { plan, notes, problems: [`the blueprint is written in version ${v} of the blueprint language, and this frds knows versions up to ${PLAN_VERSION}: update frds to read it`] };
  while (v < PLAN_VERSION) {
    const u = UPGRADES.find((x) => x.from === v);
    const r = u.up(structuredClone(p));
    p = r.plan;
    notes.push(...r.notes.map((n) => `version ${v} to ${v + 1}: ${n}`));
    problems.push(...r.problems);
    v++;
    p.study = { ...p.study, version: v };
  }
  return { plan: p, notes, problems };
}

/** The version a plan is written in: its [study] version, or 0 where it has none (and its steps have a kind). */
export function versionOf(plan) {
  return plan?.study?.version ?? 0;
}

// --- 0 to 1: the operations redesigned ---------------------------------------------------
//
// kind -> op; restrict -> filter; select's distinct -> its own filter;
// construct -> derive; annotate -> derive with by; winsorise -> derive with
// winsor(); merge -> join (expect -> relation); regress -> estimate;
// summarize -> table; note -> why.

function v0to1(plan) {
  const notes = [];
  const problems = [];
  // The roles (entity, time) each step's data has, as version 0 passed them on: latest, lag and winsorise depend on them.
  const roles = new Map();
  const rolesOf = (s) => {
    switch (s.kind) {
      case "load":
        return s.roles ?? {};
      case "select": {
        const r = roles.get(s.from) ?? {};
        const kept = s.columns ?? null;
        return Object.fromEntries(Object.entries(r).filter(([, c]) => !kept || kept.includes(c)).map(([k, c]) => [k, s.rename?.[c] ?? c]));
      }
      case "merge":
        return roles.get(s.left) ?? {};
      case "aggregate":
      case "regress":
      case "summarize":
        return {};
      default:
        return roles.get(s.from) ?? {};
    }
  };
  const common = (s) => {
    const out = {};
    for (const k of ["why", "reference", "guard", "save"]) if (s[k] !== undefined) out[k] = s[k];
    if (s.note !== undefined && s.why === undefined) out.why = s.note;
    return out;
  };
  // Measures' formula language had only(x, c): x where c holds.
  const formula = (f) => String(f).replace(/\bonly\s*\(/g, "only(").replace(/only\(([^,()]+),\s*([^()]+)\)/g, "if($2, $1, missing)");

  const convert = (s) => {
    const base = { id: s.id };
    switch (s.kind) {
      case "load":
        return [{ ...base, op: "load", file: s.file, ...(s.roles ? { roles: s.roles } : {}), ...common(s) }];
      case "select": {
        const sel = { op: "select", from: s.from, ...(s.columns ? { columns: s.columns } : {}), ...(s.rename ? { rename: s.rename } : {}) };
        if (!s.distinct) return [{ ...base, ...sel, ...common(s) }];
        if (!s.columns && !s.rename) return [{ ...base, op: "filter", from: s.from, distinct: true, ...common(s) }];
        notes.push(`${s.id}: select with distinct is now a select (${s.id}_columns) and a filter with distinct (${s.id})`);
        return [
          { id: `${s.id}_columns`, ...sel, why: `The columns ${s.id} keeps, before its repeated rows are dropped.` },
          { ...base, op: "filter", from: `${s.id}_columns`, distinct: true, ...common(s) },
        ];
      }
      case "restrict": {
        const f = { ...base, op: "filter", from: s.from };
        if (s.keep !== undefined) f.where = s.keep;
        if (s.one_per) Object.assign(f, { by: s.one_per.keys, first: `-${s.one_per.largest}` });
        if (s.latest) {
          const r = roles.get(s.from) ?? {};
          if (!r.entity || !r.time) problems.push(`${s.id}: latest needs the entity and time of ${s.from}, and none are named`);
          Object.assign(f, { by: [r.entity, r.time], first: `-${s.latest.by}` });
        }
        return [{ ...f, ...common(s) }];
      }
      case "construct":
        return [{ ...base, op: "derive", from: s.from, define: Object.fromEntries(Object.entries(s.define).map(([n, f]) => [n, formula(f)])), ...common(s) }];
      case "annotate":
        return [{ ...base, op: "derive", from: s.from, by: s.by, define: s.add, ...common(s) }];
      case "winsorise": {
        const [lo, hi] = s.at ?? [0.01, 0.99];
        return [{ ...base, op: "derive", from: s.from, ...(s.by ? { by: [s.by] } : {}), define: Object.fromEntries(s.columns.map((c) => [c, `winsor(${c}, ${lo}, ${hi})`])), ...common(s) }];
      }
      case "aggregate":
        return [{ ...base, op: "aggregate", from: s.from, ...(s.by ? { by: s.by } : {}), compute: s.compute, ...common(s) }];
      case "merge":
        return [{ ...base, op: "join", left: s.left, right: s.right, on: s.on, relation: s.expect, keep: s.keep, ...common(s) }];
      case "regress": {
        const { id, kind, note, why, reference, guard, save, ...rest } = s;
        void id, kind, note, why, reference, guard, save;
        return [{ ...base, op: "estimate", ...rest, ...common(s) }];
      }
      case "summarize": {
        const { id, kind, note, why, reference, guard, save, ...rest } = s;
        void id, kind, note, why, reference, guard, save;
        return [{ ...base, op: "table", ...rest, ...common(s) }];
      }
      case "use": {
        const { kind, note, ...rest } = s;
        void kind, note;
        return [{ ...rest, op: "use", ...common(s) }];
      }
      default:
        problems.push(`${s.id}: no step kind ${s.kind} in version 0`);
        return [];
    }
  };

  const steps = [];
  for (const s of plan.steps ?? []) {
    if (s.op !== undefined) {
      problems.push(`${s.id}: a version 0 blueprint has kind, not op: give [study] version = 1 if the blueprint is written in version 1`);
      continue;
    }
    steps.push(...convert(s));
    roles.set(s.id, rolesOf(s));
  }
  // A template's steps are steps too.
  const templates = (plan.templates ?? []).map((t) => ({ ...t, steps: t.steps.flatMap((s) => convert(s).map(({ id, ...rest }) => ({ id: id ?? s.id, ...rest }))) }));
  const kinds = new Set((plan.steps ?? []).map((s) => s.kind));
  notes.push(`steps now say their operation (op) instead of their kind${["restrict", "construct", "annotate", "winsorise", "merge", "regress", "summarize"].some((k) => kinds.has(k)) ? "; restrict is filter, construct, annotate and winsorise are derive, merge is join, regress is estimate, summarize is table" : ""}`);
  return { plan: { ...plan, steps, ...(plan.templates ? { templates } : {}) }, notes, problems };
}
