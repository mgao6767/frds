// The operations of the blueprint language, version 1: eight that change data,
// each with one kind of effect, and two that write tables.
//
//   load       read a project file
//   select     keep, drop or rename columns (rows unchanged)
//   filter     remove rows: a condition, repeated rows, or all but the first row of each group
//   derive     add or replace columns (rows unchanged), with group and panel functions
//   aggregate  one row per group
//   join       combine two datasets side by side
//   append     stack datasets
//   reshape    long to wide, or wide to long
//   estimate   regression models, one table
//   table      a table of descriptive statistics
//
// New computations are functions of the expression language (expr.mjs), not
// new operations. Each operation records the version of the blueprint language it
// arrived in (`since`); within a version, an operation only gains optional
// parameters whose absence means what it meant before (see upgrade.mjs).
//
// Each operation: { since, doc, params, example, inputs(step), shape(step),
// check(step, ctx) -> what was found, stata(step, found, use, info) and
// python(step, found, info) -> lines of code }.

import { existsSync } from "node:fs";
import { extname, relative, resolve } from "node:path";
import { hoist, parseExpr, pythonOf, special, sqlOf, sqlTruth, stataOf, stataTruth, typeOf } from "./expr.mjs";

/** An order as given (a column, -column for descending, or a list of them): [{ col, desc }]. */
export const orderOf = (o) => (o === undefined ? [] : (Array.isArray(o) ? o : [o]).map((x) => ({ col: String(x).replace(/^-/, ""), desc: String(x).startsWith("-") })));

const COLUMN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const fmt = (n) => Number(n).toLocaleString("en-US");
const q = (c) => `"${String(c).replace(/"/g, '""')}"`;
const view = (id) => `s_${id}`;
const isText = (t) => /VARCHAR/i.test(t ?? "");
const isDate = (t) => /DATE|TIMESTAMP/i.test(t ?? "");
const cols = (v) => Array.isArray(v) && v.length > 0 && v.every((c) => COLUMN.test(c));
const pyList = (xs) => `[${xs.map((x) => JSON.stringify(x)).join(", ")}]`;
// A value: text other than "", a number other than NaN (DuckDB's isnan is for floating numbers only), any other value not missing.
const valid = (c, t) => (isText(t) ? `coalesce(${q(c)}, '') <> ''` : /DOUBLE|FLOAT|REAL/i.test(t ?? "") ? `${q(c)} is not null and not isnan(${q(c)})` : `${q(c)} is not null`);
/** 1st, 2nd, 3rd, 99th; a fraction as it is (0.5th). */
export const ordinal = (n) => {
  const r = +n.toFixed(2);
  if (!Number.isInteger(r)) return `${r}th`;
  const t = r % 100;
  return `${r}${t >= 11 && t <= 13 ? "th" : ({ 1: "st", 2: "nd", 3: "rd" }[r % 10] ?? "th")}`;
};
/** Text as a Stata string: compound quotes, and $ and ` escaped so no macro is expanded. */
const stataText = (t) => "`\"" + String(t).replace(/[$`]/g, (c) => "\\" + c) + "\"'";
/** Stata makes one folder at a time: each folder on the way to a file. */
export const mkdirsStata = (file) => {
  const parts = file.split("/").slice(0, -1);
  return parts.map((_, i) => `capture mkdir "${parts.slice(0, i + 1).join("/")}"`);
};

async function described(db, id) {
  const types = await db.describe(view(id));
  const rows = Number(await db.one(`select count(*) from ${view(id)}`));
  return { types, rows };
}
async function repeats(db, from, keys) {
  return Number(await db.one(`select count(*) from (select 1 from ${from} group by ${keys.map(q).join(", ")} having count(*) > 1)`));
}
function exprProblems(text, types, what) {
  try {
    const tree = parseExpr(String(text));
    const found = [];
    const walk = (x) => {
      if (!x || typeof x !== "object") return;
      if (special(x)) found.push(x.fn);
      [x.a, x.b, ...(x.parts ?? []), ...(x.args ?? [])].forEach(walk);
    };
    walk(tree);
    if (found.length) return [`${what}: ${found[0]}() is computed over other rows: make it a column with derive first`];
    return typeOf(tree, types).problems.map((p) => `${what}: ${p}`);
  } catch (e) {
    return [`${what}: ${e.message}`];
  }
}
const parses = (text, what) => {
  try {
    parseExpr(String(text));
    return [];
  } catch (e) {
    return [`${what}: ${e.message}`];
  }
};

/** A regression step's models, one or several, each { y, x, fe, cluster, title }. */
export const modelsOf = (s) => (Array.isArray(s.models) ? s.models : [{ y: s.y, x: s.x, fe: s.fe, cluster: s.cluster, title: s.title, where: s.where }]).map((m) => ({ y: m.y, x: m.x ?? [], fe: m.fe ?? [], cluster: m.cluster ?? [], title: m.title, where: m.where }));
/** A fixed effect's columns: `a#b` is a and b together. */
export const feCols = (f) => f.split("#");

/** The statistics of aggregate: name(column). */
const STAT = /^\s*(count|sum|mean|median|min|max|mode|count_distinct|same)\s*\(\s*(.*?)\s*\)\s*$/;
export function readStat(text) {
  const m = STAT.exec(String(text));
  if (!m) return { problem: `"${text}" is not a statistic: count(), count(x), sum(x), mean(x), median(x), min(x), max(x), mode(x), count_distinct(x) or same(x)` };
  const [, fn, arg] = m;
  if (fn === "count" && arg === "") return { fn: "rows" };
  if (arg === "") return { problem: `${fn}() takes a column` };
  if (!COLUMN.test(arg)) return { problem: `${fn}(${arg}): give a column (make it with derive first)` };
  return { fn, arg };
}

const TABLE_STATS = { count: ["N", "count(fmt(%9.0fc))"], mean: ["Mean", "mean(fmt(%9.3f))"], sd: ["SD", "sd(fmt(%9.3f))"], p25: ["P25", "p25(fmt(%9.3f))"], p50: ["Median", "p50(fmt(%9.3f))"], p75: ["P75", "p75(fmt(%9.3f))"] };
const DEFAULT_STATS = ["count", "mean", "sd", "p25", "p50", "p75"];

const tableShape = (step, p) => {
  if (step.labels !== undefined && (typeof step.labels !== "object" || !Object.values(step.labels).every((l) => typeof l === "string"))) p.push("`labels` is { column = label }");
  if (typeof step.table !== "string" || !step.table.endsWith(".tex")) p.push("`table` is the path of a .tex file to write");
  for (const k of ["caption", "label", "notes"]) if (step[k] !== undefined && typeof step[k] !== "string") p.push(`\`${k}\` is text`);
};
const TABLE_PARAMS = { labels: "{ column = label }, optional", table: "path of the table to write (.tex)", caption: "the table's caption, optional", label: "its LaTeX label, e.g. tab:main, optional", notes: "the notes under it, optional" };

export const OPS = {
  // --- load ----------------------------------------------------------------------------
  load: {
    since: 0,
    doc: "Read a file of the project (Stata .dta, CSV or Parquet). `roles` names the entity and time columns where the data are a panel (lag and lead need them); leave it out otherwise.",
    params: { file: "path in the project", roles: "{ entity = column, time = column }, optional" },
    example: { id: "funda", op: "load", file: "data/raw/funda.dta", roles: { entity: "gvkey", time: "fyear" } },
    inputs: () => [],
    shape(step) {
      const p = [];
      if (typeof step.file !== "string") p.push("`file` is the path of a file in the project");
      else if (!/\.(dta|csv|csv\.gz|parquet)$/i.test(step.file)) p.push("`file` is a .dta, .csv (or .csv.gz) or .parquet file");
      if (step.roles !== undefined && (typeof step.roles !== "object" || (step.roles.entity !== undefined && !COLUMN.test(step.roles.entity)) || (step.roles.time !== undefined && !COLUMN.test(step.roles.time)))) p.push("`roles` is { entity = column, time = column }");
      return p;
    },
    async check(step, { db, project, r }) {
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
      return { types, rows, roles };
    },
    stata(s, i) {
      const e = extname(s.file.replace(/\.gz$/i, "")).toLowerCase();
      if (/\.gz$/i.test(s.file)) return [`* Stata cannot read a compressed file: give ${s.file} uncompressed (or as .parquet), or compile for Python.`, `error 610`];
      const read = e === ".dta" ? `use "${s.file}", clear` : e === ".parquet" ? `import parquet using "${s.file}", clear` : `import delimited using "${s.file}", clear varnames(1) case(preserve) bindquote(strict) stringcols(${[...i.types].map(([, t], k) => (isText(t) ? k + 1 : null)).filter(Boolean).join(" ") || "_none"})`;
      const out = [read.replace(" stringcols(_none)", "")];
      // A CSV's dates are text to Stata: as dates (days since 1960), as frds checked them.
      if (e === ".csv") for (const [c, t] of i.types) if (isDate(t)) out.push(`generate double _d = date(substr(${c}, 1, 10), "YMD")`, `drop ${c}`, `rename _d ${c}`, `format ${c} %td`);
      return [...out, `assert _N == ${i.rows}`];
    },
    python(s, i) {
      const e = extname(s.file.replace(/\.gz$/i, "")).toLowerCase();
      const textCols = [...i.types].filter(([, t]) => isText(t)).map(([c]) => c);
      const read = e === ".dta" ? `pd.read_stata("${s.file}", convert_categoricals=False)` : e === ".parquet" ? `pd.read_parquet("${s.file}")` : `pd.read_csv("${s.file}"${textCols.length ? `, dtype={${textCols.map((c) => `"${c}": str`).join(", ")}}` : ""})`;
      const text = [...i.types].filter(([, t]) => isText(t)).map(([c]) => c);
      const dates = [...i.types].filter(([, t]) => isDate(t)).map(([c]) => c);
      return [
        `df = ${read}`,
        ...(text.length ? [`# Text as Stata has it: "" for missing.`, `df[${pyList(text)}] = df[${pyList(text)}].fillna("")`] : []),
        ...dates.map((c) => `df["${c}"] = pd.to_datetime(df["${c}"])`),
        `assert len(df) == ${i.rows}`,
      ];
    },
  },

  // --- select ----------------------------------------------------------------------------
  select: {
    since: 0,
    doc: "Keep some columns (`columns`) or drop some (`drop`), and rename some (`rename`, old = new). Rows are unchanged.",
    params: { from: "step id", columns: "[columns] to keep, optional", drop: "[columns] to drop, optional", rename: "{ old = new }, optional" },
    example: { id: "borrower", op: "select", from: "company", columns: ["companyid", "country"], rename: { companyid: "borrowercompanyid", country: "borrower_country" } },
    inputs: (s) => [s.from],
    shape(step) {
      const p = [];
      if (step.columns === undefined && step.drop === undefined && step.rename === undefined) p.push("select needs `columns`, `drop` or `rename`");
      if (step.columns !== undefined && step.drop !== undefined) p.push("give `columns` (to keep) or `drop`, not both");
      if (step.columns !== undefined && !cols(step.columns)) p.push("`columns` is a list of column names");
      if (step.drop !== undefined && !cols(step.drop)) p.push("`drop` is a list of column names");
      if (step.rename !== undefined && (typeof step.rename !== "object" || !Object.entries(step.rename).every(([a, b]) => COLUMN.test(a) && COLUMN.test(String(b))))) p.push("`rename` is { old = new }");
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      for (const c of [...(step.columns ?? []), ...(step.drop ?? [])]) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      const kept = step.columns ?? [...input.types.keys()].filter((c) => !(step.drop ?? []).includes(c));
      for (const c of Object.keys(step.rename ?? {})) if (!kept.includes(c)) r.problems.push(`rename: no column ${c} among those kept`);
      const names = kept.map((c) => step.rename?.[c] ?? c);
      const twice = names.filter((c, k) => names.indexOf(c) !== k);
      if (twice.length) r.problems.push(`two columns would be called ${twice[0]}`);
      if (!kept.length) r.problems.push("no column is kept");
      if (r.problems.length) return null;
      await db.exec(`create or replace view ${view(step.id)} as select ${kept.map((c) => `${q(c)}${step.rename?.[c] ? ` as ${q(step.rename[c])}` : ""}`).join(", ")} from ${view(step.from)}`);
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${kept.length} of ${input.types.size} columns`);
      const roles = Object.fromEntries(Object.entries(input.roles ?? {}).filter(([, c]) => kept.includes(c)).map(([k, c]) => [k, step.rename?.[c] ?? c]));
      return { types, rows, roles };
    },
    stata(s, i, use) {
      const out = [...use(s.from)];
      if (s.columns) out.push(`keep ${s.columns.join(" ")}`);
      if (s.drop) out.push(`drop ${s.drop.join(" ")}`);
      const ren = Object.entries(s.rename ?? {});
      if (ren.length) out.push(`rename (${ren.map(([a]) => a).join(" ")}) (${ren.map(([, b]) => b).join(" ")})`);
      out.push(`assert _N == ${i.rows}`);
      return out;
    },
    python(s, i) {
      const out = [`df = d["${s.from}"]${s.columns ? `[${pyList(s.columns)}]` : s.drop ? `.drop(columns=${pyList(s.drop)})` : ""}`];
      if (s.rename) out.push(`df = df.rename(columns={${Object.entries(s.rename).map(([a, b]) => `"${a}": "${b}"`).join(", ")}})`);
      out.push(`assert len(df) == ${i.rows}`);
      return out;
    },
  },

  // --- filter ----------------------------------------------------------------------------
  filter: {
    since: 1,
    doc: "Remove rows, in this order: keep the rows where `where` holds (an expression; a comparison with a missing number is false); drop rows that repeat another in every column (`distinct = true`); keep the first row of each group of `by` in the order `first` gives (a column, or -column for the largest first; a missing value counts as the largest, as Stata and pandas sort it). A tie for the first row fails the check: which row survives would differ between languages.",
    params: { from: "step id", where: "expression, optional", distinct: "true to drop repeated rows, optional", by: "[columns], with first", first: "column or -column: the row of each group to keep" },
    example: { id: "latest", op: "filter", from: "funda", where: "indfmt == 'INDL' and at > 0", by: ["gvkey", "fyear"], first: "-datadate" },
    inputs: (s) => [s.from],
    shape(step) {
      const p = [];
      if (step.where === undefined && step.distinct === undefined && step.first === undefined) p.push("filter needs `where`, `distinct` or `first`");
      if (step.where !== undefined) p.push(...parses(step.where, "where"));
      if (step.distinct !== undefined && step.distinct !== true) p.push("`distinct` is true");
      if ((step.by === undefined) !== (step.first === undefined)) p.push("`by` and `first` go together: the first row of each group");
      if (step.by !== undefined && !cols(step.by)) p.push("`by` is a list of column names");
      if (step.first !== undefined && !/^-?[A-Za-z_][A-Za-z0-9_]*$/.test(String(step.first))) p.push("`first` is a column, or -column for the largest first");
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      if (step.where !== undefined) r.problems.push(...exprProblems(step.where, input.types, "where"));
      const first = step.first ? { keys: step.by, col: String(step.first).replace(/^-/, ""), desc: String(step.first).startsWith("-") } : null;
      if (first) for (const c of [...first.keys, first.col]) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      if (r.problems.length) return null;
      let base = `select * from ${view(step.from)}${step.where !== undefined ? ` where ${sqlTruth(parseExpr(String(step.where)), input.types)}` : ""}`;
      if (step.distinct) base = `select distinct * from (${base})`;
      if (first) {
        const keys = first.keys.map(q).join(", ");
        const c = q(first.col);
        // The row chosen: the largest (a missing value counting as largest) or the smallest (missing only if every value is). Two rows sharing it: a tie.
        const chosen = first.desc ? `case when bool_or(${c} is null) over w then null else max(${c}) over w end` : `min(${c}) over w`;
        const ties = Number(await db.one(`select count(*) from (select 1 from (select *, ${chosen} as _top, count(*) over w as _n from (${base}) window w as (partition by ${keys})) where _n > 1 and (${c} = _top or (_top is null and ${c} is null)) group by ${keys} having count(*) > 1)`));
        if (ties) r.problems.push(`the first row cannot be chosen in ${fmt(ties)} ${first.keys.join(" × ")} groups: two or more of their rows share the ${first.desc ? "largest" : "smallest"} ${first.col}. Add a column that tells them apart, or filter first`);
        if (r.problems.length) return null;
        base = `${base} qualify row_number() over (partition by ${keys} order by ${c} ${first.desc ? "desc nulls first" : "asc nulls last"}) = 1`;
      }
      await db.exec(`create or replace view ${view(step.id)} as ${base}`);
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${fmt(input.rows)} rows in, ${fmt(rows)} kept`);
      if (!rows) r.problems.push("no row is kept");
      return { types, rows, roles: input.roles ?? {}, first };
    },
    stata(s, i, use, info) {
      const out = [...use(s.from)];
      if (s.where !== undefined) out.push(`keep if ${stataTruth(parseExpr(String(s.where)), info.get(s.from).types)}`);
      if (s.distinct) out.push(`duplicates drop`);
      if (i.first) out.push(`bysort ${i.first.keys.join(" ")} (${i.first.col}): keep if _n == ${i.first.desc ? "_N" : "1"}`);
      out.push(`assert _N == ${i.rows}`);
      return out;
    },
    python(s, i, info) {
      const out = [`df = d["${s.from}"]`];
      if (s.where !== undefined) out.push(`df = df[${pythonOf(parseExpr(String(s.where)), info.get(s.from).types).truth}].copy()`);
      if (s.distinct) out.push(`df = df.drop_duplicates()`);
      if (i.first) out.push(`df = df.sort_values(${pyList([...i.first.keys, i.first.col])}, na_position="last", kind="stable").drop_duplicates(${pyList(i.first.keys)}, keep="${i.first.desc ? "last" : "first"}")`);
      out.push(`assert len(df) == ${i.rows}`);
      return out;
    },
  },

  // --- derive ----------------------------------------------------------------------------
  derive: {
    since: 1,
    doc: "Add or replace columns, in order (a later one may use an earlier one). Each is an expression: row-wise functions; group functions over the rows of each group of `by` (or of all rows): count(), count(x), sum, mean, median, min(x), max(x), sd, winsor(x, low, high); panel functions over the data's entity and time: lag(x, n), lead(x, n), the value n periods away (missing where that period has no row); rank(x), the average rank within the group; ordered functions over the rows of each group in the order `order` gives: previous(x), cumsum(x), cummax(x) (the order must tell every two rows of a group apart, and have no missing value, so every language orders them alike). Rows are unchanged. A column given the name of one that exists replaces it.",
    params: { from: "step id", define: "{ name = expression, ... } in order", by: "[columns]: the groups of group and ordered functions, optional", order: "column, -column or a list of them: the order of ordered functions, optional" },
    example: { id: "vars", op: "derive", from: "screened", define: { lev: "(dltt + dlc) / at", roa: "ib / lag(at)", roa_w: "winsor(roa, 0.01, 0.99)" }, by: ["fyear"] },
    inputs: (s) => [s.from],
    shape(step) {
      const p = [];
      if (!step.define || typeof step.define !== "object" || !Object.keys(step.define).length) return ["`define` is { name = expression, ... }"];
      for (const [name, f] of Object.entries(step.define)) {
        if (!COLUMN.test(name)) p.push(`${name} is not a column name`);
        p.push(...parses(f, name));
      }
      if (step.by !== undefined && !cols(step.by)) p.push("`by` is a list of column names");
      if (step.order !== undefined && !(Array.isArray(step.order) ? step.order : [step.order]).every((o) => /^-?[A-Za-z_][A-Za-z0-9_]*$/.test(String(o)))) p.push("`order` is a column, -column for descending, or a list of them");
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      const by = step.by ?? [];
      const order = orderOf(step.order);
      for (const c of [...by, ...order.map((o) => o.col)]) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      if (r.problems.length) return null;
      let ordered = false;
      const types = new Map(input.types);
      let n = 0;
      let stage = 0;
      // Each stage a table, not a view on the one before: a view of views would be worked out again, whole, by every query on it.
      const stageView = () => `${view(step.id)}__${stage++}`;
      let prev = view(step.from);
      const made = [];
      const temps = [];
      let panel = null;
      let groupsUsed = false;
      const part = `over (${by.length ? `partition by ${by.map(q).join(", ")}` : ""})`;
      for (const [name, text] of Object.entries(step.define)) {
        const tree = parseExpr(String(text));
        const t = typeOf(tree, types);
        r.problems.push(...t.problems.map((p) => `${name}: ${p}`));
        if (by.includes(name)) r.problems.push(`${name} is a column of by: it cannot be replaced here`);
        if (r.problems.length) return null;
        const replace = types.has(name);
        const h = hoist(tree, () => n++);
        const calls = [];
        for (const c of h.calls) {
          const call = { temp: c.temp, fn: c.fn, kind: c.kind };
          const arg = c.args[0];
          if (arg) {
            if (arg.k === "col" && types.has(arg.name)) call.col = arg.name;
            else {
              call.col = `_a${c.temp.slice(2)}`;
              call.argTree = arg;
              call.argTypes = new Map(types);
              const at = typeOf(arg, types).type;
              const v = stageView();
              await db.exec(`create or replace table ${v} as select *, ${sqlOf(arg, types)} as ${q(call.col)} from ${prev}`);
              prev = v;
              types.set(call.col, at === "text" ? "VARCHAR" : "DOUBLE");
              temps.push(call.col);
            }
          }
          call.text = call.col ? isText(types.get(call.col)) : false;
          if (c.kind === "group" && call.text && c.fn !== "count") r.problems.push(`${name}: ${c.fn}() takes numbers`);
          if (r.problems.length) return null;
          const v = stageView();
          if (c.kind === "ordered") {
            if (!order.length) {
              r.problems.push(`${name}: ${c.fn}() needs an order: give the step \`order\``);
              return null;
            }
            groupsUsed = true;
            if (!ordered) {
              // Every language must put the rows of a group in the same order: no missing value in the order, and no two rows alike in it.
              const miss = Number(await db.one(`select count(*) from ${view(step.from)} where ${order.map((o) => `${q(o.col)} is null`).join(" or ")}`));
              if (miss) r.problems.push(`${fmt(miss)} rows have no ${order.map((o) => o.col).join(" or ")}: the order must have a value in every row`);
              const ties = await repeats(db, view(step.from), [...by, ...order.map((o) => o.col)]);
              if (ties) r.problems.push(`the order does not tell rows apart in ${fmt(ties)} ${[...by].join(" × ") || "data"}${by.length ? " groups" : ""}: two rows share ${order.map((o) => o.col).join(" and ")}. Add a column to the order`);
              if (r.problems.length) return null;
              ordered = true;
            }
            const w = `over (${by.length ? `partition by ${by.map(q).join(", ")} ` : ""}order by ${order.map((o) => `${q(o.col)} ${o.desc ? "desc" : "asc"}`).join(", ")} rows between unbounded preceding and current row)`;
            const col = q(call.col);
            const e = { previous: `lag(${col}) over (${by.length ? `partition by ${by.map(q).join(", ")} ` : ""}order by ${order.map((o) => `${q(o.col)} ${o.desc ? "desc" : "asc"}`).join(", ")})`, cumsum: `sum(coalesce(${col}, 0)) ${w}`, cummax: `max(${col}) ${w}` }[c.fn];
            await db.exec(`create or replace table ${v} as select *, (${e})::DOUBLE as ${q(call.temp)} from ${prev}`);
          } else if (c.kind === "panel") {
            const { entity, time } = input.roles ?? {};
            if (!entity || !time) {
              r.problems.push(`${name}: ${c.fn}() needs the data's entity and time: name them in the roles of the file it comes from`);
              return null;
            }
            if (!panel) {
              if (isText(types.get(time))) r.problems.push(`${c.fn}() counts periods, and ${time} is text`);
              const rep = await repeats(db, view(step.from), [entity, time]);
              if (rep) r.problems.push(`${c.fn}() needs one row per ${entity} × ${time}, and ${fmt(rep)} ${entity} × ${time} keys repeat in ${step.from}. Filter first (for Compustat, the standard screens and the latest record per firm and year)`);
              if (r.problems.length) return null;
              panel = { entity, time };
            }
            call.n = c.args[1] ? Number(c.args[1].v) : 1;
            Object.assign(call, panel);
            const shift = c.fn === "lag" ? "+" : "-";
            await db.exec(`create or replace table ${v} as select p.*, s._v as ${q(call.temp)} from ${prev} p left join (select ${q(entity)} as _e, ${q(time)} ${shift} ${call.n} as _t, ${q(call.col)} as _v from ${prev}) s on s._e is not distinct from p.${q(entity)} and s._t = p.${q(time)}`);
          } else if (c.fn === "winsor") {
            groupsUsed = true;
            call.bp = [Number(c.args[1].v), Number(c.args[2].v)].map((x) => Math.round(x * 10000));
            // Stata's default quantile (Hyndman and Fan's type 2), exactly: n × p as a whole number of ten-thousandths.
            const at = (bp) => `case when (n * ${bp}) % 10000 = 0 and n * ${bp} >= 10000 then (max(x) filter (where k = (n * ${bp}) // 10000) + max(x) filter (where k = (n * ${bp}) // 10000 + 1)) / 2 else max(x) filter (where k = (n * ${bp}) // 10000 + 1) end`;
            const keys = by.length ? by.map(q).join(", ") : "1";
            const cuts = `select ${by.map(q).join(", ")}${by.length ? ", " : ""}${at(call.bp[0])} as lo, ${at(call.bp[1])} as hi from (select ${by.map(q).join(", ")}${by.length ? ", " : ""}${q(call.col)} as x, row_number() over (partition by ${keys} order by ${q(call.col)}) as k, count(*) over (partition by ${keys}) as n from ${prev} where ${valid(call.col, "DOUBLE")}) group by ${by.length ? `${by.map(q).join(", ")}, ` : ""}n`;
            const on = by.length ? by.map((b) => `c.${q(b)} is not distinct from p.${q(b)}`).join(" and ") : "true";
            const x = `p.${q(call.col)}`;
            await db.exec(`create or replace table ${v} as select p.*, case when ${x} is null or isnan(${x}) then ${x} when ${x} < c.lo then c.lo when ${x} > c.hi then c.hi else ${x} end as ${q(call.temp)} from ${prev} p left join (${cuts}) c on ${on}`);
            const [low, high] = (await db.rows(`select count(*) filter (where ${x} < c.lo), count(*) filter (where ${x} > c.hi) from ${prev} p left join (${cuts}) c on ${on} where ${x} is not null and not isnan(${x})`))[0].map(Number);
            Object.assign(call, { low, high });
            r.facts.push(`${name}: ${fmt(low)} values raised to the ${ordinal(call.bp[0] / 100)} percentile of ${call.col}, ${fmt(high)} lowered to the ${ordinal(call.bp[1] / 100)}${by.length ? ` (within each ${by.join(" × ")})` : ""}`);
          } else {
            groupsUsed = true;
            const col = call.col ? q(call.col) : null;
            const agg = {
              count: call.col ? `count(${call.text ? `nullif(${col}, '')` : col}) ${part}` : `count(*) ${part}`,
              sum: `coalesce(sum(${col}) ${part}, 0)`,
              mean: `avg(${col}) ${part}`,
              median: `median(${col}) ${part}`,
              min: `min(${col}) ${part}`,
              max: `max(${col}) ${part}`,
              sd: `stddev_samp(${col}) ${part}`,
              // The average rank among the group's rows with a value, as Stata's egen rank() and pandas' rank().
              rank: `case when ${col} is null then null else rank() over (${by.length ? `partition by ${by.map(q).join(", ")} ` : ""}order by ${col}) + (count(*) over (partition by ${[...by.map(q), col].join(", ")}) - 1) / 2.0 end`,
            }[c.fn];
            await db.exec(`create or replace table ${v} as select *, (${agg})::DOUBLE as ${q(call.temp)} from ${prev}`);
          }
          prev = v;
          types.set(call.temp, "DOUBLE");
          temps.push(call.temp);
          calls.push(call);
        }
        const before = new Map(types);
        const e = sqlOf(h.tree, types);
        const v = stageView();
        await db.exec(`create or replace table ${v} as select ${replace ? `* replace (${e} as ${q(name)})` : `*, ${e} as ${q(name)}`} from ${prev}`);
        prev = v;
        types.set(name, t.type === "text" ? "VARCHAR" : t.type === "date" ? "DATE" : "DOUBLE");
        made.push({ name, replace, tree: h.tree, calls, before, type: t.type });
      }
      if (by.length && !groupsUsed) r.warnings.push("`by` is given, but no group function uses it");
      await db.exec(`create or replace view ${view(step.id)} as select * ${temps.length ? `exclude (${temps.map(q).join(", ")})` : ""} from ${prev}`);
      const { types: outTypes, rows } = await described(db, step.id);
      for (const m of made) {
        const missing = Number(await db.one(`select count(*) from ${view(step.id)} where not (${valid(m.name, outTypes.get(m.name))})`));
        r.facts.push(`${m.name}${m.replace ? " (replaced)" : ""}: ${missing ? `missing in ${fmt(missing)} of ${fmt(rows)} rows` : "never missing"}`);
      }
      return { types: outTypes, rows, roles: input.roles ?? {}, made, temps, panel, order: ordered ? order : null };
    },
    stata(s, i, use) {
      const out = [...use(s.from)];
      const by = s.by ?? [];
      const pre = by.length ? `bysort ${by.join(" ")}: ` : "";
      // The order of ordered functions: a descending column through a negated copy, as bysort sorts up.
      const okeys = (i.order ?? []).map((o, k) => (o.desc ? `_o${k}` : o.col));
      if (i.order) i.order.forEach((o, k) => o.desc && out.push(`generate double _o${k} = -${o.col}`));
      const opre = `${by.length ? `bysort ${by.join(" ")} (${okeys.join(" ")})` : `sort ${okeys.join(" ")}\n`}`;
      const oby = (line) => (by.length ? `${opre}: ${line}` : `${line}`);
      if (i.panel) out.push(`isid ${i.panel.entity} ${i.panel.time}`);
      const EGEN = { count: "count", sum: "total", mean: "mean", median: "median", min: "min", max: "max", sd: "sd" };
      for (const m of i.made) {
        for (const c of m.calls) {
          if (c.argTree) out.push(`generate ${c.text ? "" : "double "}${c.col} = ${stataOf(c.argTree, c.argTypes)}`);
          if (c.kind === "panel") {
            // The value n periods away: the data shifted by n periods, merged back on entity and time.
            out.push(
              `preserve`,
              `keep ${c.entity} ${c.time} ${c.col}`,
              `quietly replace ${c.time} = ${c.time} ${c.fn === "lag" ? "+" : "-"} ${c.n}`,
              `rename ${c.col} ${c.temp}`,
              `tempfile ${c.temp}`,
              `quietly save \`${c.temp}'`,
              `restore`,
              `merge 1:1 ${c.entity} ${c.time} using \`${c.temp}', keep(master match) nogenerate`,
            );
          } else if (c.fn === "winsor") {
            const g = by.join(" ");
            // Stata's default quantile, worked out exactly from the sorted values (not with _pctile, which rounds it to float).
            const cut = (b, name) => `${by.length ? `by ${g}: ` : ""}generate double ${name} = cond(mod(_w_n * ${b}, 10000) == 0 & _w_n * ${b} >= 10000, (${c.col}[floor(_w_n * ${b} / 10000)] + ${c.col}[floor(_w_n * ${b} / 10000) + 1]) / 2, ${c.col}[floor(_w_n * ${b} / 10000) + 1])`;
            out.push(
              `* ${c.col}: values below its ${ordinal(c.bp[0] / 100)} percentile and above its ${ordinal(c.bp[1] / 100)}${by.length ? ` within each ${by.join(" × ")}` : ""} set to them`,
              by.length ? `bysort ${g}: egen long _w_n = count(${c.col})` : `egen long _w_n = count(${c.col})`,
              by.length ? `sort ${g} ${c.col}` : `sort ${c.col}`,
              cut(c.bp[0], "_w_lo"),
              cut(c.bp[1], "_w_hi"),
              `quietly count if ${c.col} < _w_lo & !missing(${c.col}, _w_lo)`,
              `local low = r(N)`,
              `quietly count if ${c.col} > _w_hi & !missing(${c.col}, _w_hi)`,
              `local high = r(N)`,
              `generate double ${c.temp} = cond(missing(${c.col}), ${c.col}, cond(${c.col} < _w_lo & !missing(_w_lo), _w_lo, cond(${c.col} > _w_hi & !missing(_w_hi), _w_hi, ${c.col})))`,
              `drop _w_n _w_lo _w_hi`,
              `assert \`low' == ${c.low} & \`high' == ${c.high}`,
            );
          } else if (c.kind === "ordered") {
            if (!by.length) out.push(`sort ${okeys.join(" ")}`);
            if (c.fn === "previous") out.push(oby(`generate double ${c.temp} = ${c.col}[_n - 1]`));
            else if (c.fn === "cumsum") out.push(oby(`generate double ${c.temp} = sum(${c.col})`));
            else out.push(oby(`generate double ${c.temp} = ${c.col}`), `${by.length ? `by ${by.join(" ")}: ` : ""}replace ${c.temp} = max(${c.temp}[_n - 1], ${c.col}) if _n > 1`);
          } else if (c.fn === "rank") out.push(`${pre}egen double ${c.temp} = rank(${c.col})`);
          else if (c.fn === "count" && !c.col) out.push(`${pre}generate double ${c.temp} = _N`);
          else if (c.fn === "count" && c.text) out.push(`${pre}egen double ${c.temp} = total(${c.col} != "")`);
          else out.push(`${pre}egen double ${c.temp} = ${EGEN[c.fn]}(${c.col})`);
        }
        out.push(`${m.replace ? "replace" : `generate${m.type === "text" ? "" : " double"}`} ${m.name} = ${stataOf(m.tree, m.before)}`);
      }
      const drops = [...i.temps, ...(i.order ?? []).flatMap((o, k) => (o.desc ? [`_o${k}`] : []))];
      if (drops.length) out.push(`drop ${drops.join(" ")}`);
      return out;
    },
    python(s, i) {
      const out = [`df = d["${s.from}"].copy()`];
      const by = s.by ?? [];
      // Ordered functions: the rows sorted (by groups, then the order), each function worked out on them, set back by row.
      const sorted = i.order ? `df.sort_values(${pyList([...by, ...i.order.map((o) => o.col)])}, ascending=[${[...by.map(() => "True"), ...i.order.map((o) => (o.desc ? "False" : "True"))].join(", ")}], kind="stable")` : null;
      const okeys = (frame) => (by.length ? `[${frame}[k] for k in ${pyList(by)}]` : `np.zeros(len(${frame}))`);
      const grouped = (col) => `df.groupby(${pyList(by)}, dropna=False)["${col}"]`;
      if (i.panel) out.push(`assert not df.duplicated(${pyList([i.panel.entity, i.panel.time])}).any()`);
      const PD = { count: "count", sum: "sum", mean: "mean", median: "median", min: "min", max: "max", sd: "std" };
      for (const m of i.made) {
        for (const c of m.calls) {
          if (c.argTree) out.push(`df["${c.col}"] = ${pythonOf(c.argTree, c.argTypes).series}`);
          if (c.kind === "panel")
            out.push(
              `# The value ${c.n} period${c.n > 1 ? "s" : ""} ${c.fn === "lag" ? "earlier" : "later"}: the data shifted by ${c.n}, merged back on entity and time.`,
              `shifted = df[${pyList([c.entity, c.time, c.col])}].rename(columns={"${c.col}": "${c.temp}"})`,
              `shifted["${c.time}"] = shifted["${c.time}"] ${c.fn === "lag" ? "+" : "-"} ${c.n}`,
              `df = df.merge(shifted, on=${pyList([c.entity, c.time])}, how="left", validate="1:1")`,
            );
          else if (c.fn === "winsor") {
            if (by.length)
              out.push(
                `parts = [winsorise(g, ${c.bp[0]}, ${c.bp[1]}) for _, g in ${grouped(c.col)}]`,
                `df["${c.temp}"] = pd.concat([p[0] for p in parts])`,
                `assert sum(p[1] for p in parts) == ${c.low} and sum(p[2] for p in parts) == ${c.high}`,
              );
            else out.push(`df["${c.temp}"], low, high = winsorise(df["${c.col}"], ${c.bp[0]}, ${c.bp[1]})`, `assert low == ${c.low} and high == ${c.high}`);
          } else if (c.kind === "ordered") {
            out.push(`o = ${sorted}`);
            if (c.fn === "previous") out.push(`df["${c.temp}"] = o["${c.col}"].groupby(${okeys("o")}, dropna=False).shift(1).astype(float)`);
            else if (c.fn === "cumsum") out.push(`df["${c.temp}"] = o["${c.col}"].fillna(0).groupby(${okeys("o")}, dropna=False).cumsum().astype(float)`);
            else out.push(`df["${c.temp}"] = o["${c.col}"].groupby(${okeys("o")}, dropna=False).cummax().groupby(${okeys("o")}, dropna=False).ffill().astype(float)`);
          } else if (c.fn === "rank") out.push(by.length ? `df["${c.temp}"] = ${grouped(c.col)}.rank(method="average")` : `df["${c.temp}"] = df["${c.col}"].rank(method="average")`);
          else if (c.fn === "count" && !c.col) out.push(by.length ? `df["${c.temp}"] = ${grouped(by[0])}.transform("size").astype(float)` : `df["${c.temp}"] = float(len(df))`);
          else if (c.fn === "count" && c.text) out.push(by.length ? `df["${c.temp}"] = (df["${c.col}"] != "").groupby([df[k] for k in ${pyList(by)}], dropna=False).transform("sum").astype(float)` : `df["${c.temp}"] = float((df["${c.col}"] != "").sum())`);
          else out.push(by.length ? `df["${c.temp}"] = ${grouped(c.col)}.transform("${PD[c.fn]}").astype(float)` : `df["${c.temp}"] = float(df["${c.col}"].${PD[c.fn]}())`);
        }
        out.push(`df["${m.name}"] = ${pythonOf(m.tree, m.before).series}`);
      }
      if (i.temps.length) out.push(`df = df.drop(columns=${pyList(i.temps)})`);
      return out;
    },
  },

  // --- aggregate ---------------------------------------------------------------------------
  aggregate: {
    since: 0,
    doc: "One row per group of `by` (or a single row without it), with statistics of the group: count() for its rows, count(x) for its rows with x, sum(x), mean(x), median(x), min(x), max(x), mode(x) (the most frequent value with one, the smallest of a tie, as Stata's mode with minmode), count_distinct(x), same(x) (the value every row of the group has, a missing one included; the check fails where a group's rows differ, and the script asserts it). Missing values are left out of every statistic; a sum of none is 0. As Stata's collapse.",
    params: { from: "step id", by: "[columns], optional", compute: "{ name = statistic }" },
    example: { id: "by_industry", op: "aggregate", from: "firms", by: ["sic2", "fyear"], compute: { firms: "count()", median_lev: "median(lev)" } },
    inputs: (s) => [s.from],
    shape(step) {
      const p = [];
      if (step.by !== undefined && !cols(step.by)) p.push("`by` is a list of column names");
      if (!step.compute || typeof step.compute !== "object" || !Object.keys(step.compute).length) p.push("`compute` is { name = statistic }");
      else
        for (const [name, st] of Object.entries(step.compute)) {
          if (!COLUMN.test(name)) p.push(`${name} is not a column name`);
          const s = readStat(st);
          if (s.problem) p.push(`${name}: ${s.problem}`);
        }
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      const by = step.by ?? [];
      for (const c of by) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      const stats = Object.entries(step.compute).map(([name, text]) => ({ name, ...readStat(text) }));
      for (const s of stats) {
        if (s.arg && !input.types.has(s.arg)) r.problems.push(`${s.name}: no column ${s.arg} in ${step.from}`);
        else if (s.arg && isText(input.types.get(s.arg)) && !["mode", "count", "count_distinct", "min", "max", "same"].includes(s.fn)) r.problems.push(`${s.name}: ${s.fn}() of text`);
        if (by.includes(s.name)) r.problems.push(`${s.name} is also a column of by`);
      }
      if (r.problems.length) return null;
      const g = by.map(q).join(", ");
      const has = (c) => valid(c, input.types.get(c));
      const agg = (s) => {
        const c = q(s.arg ?? "");
        return {
          rows: "count(*)::DOUBLE",
          count: `count(${s.arg && isText(input.types.get(s.arg)) ? `nullif(${c}, '')` : c})::DOUBLE`,
          sum: `coalesce(sum(${c}), 0)`,
          mean: `avg(${c})`,
          median: `median(${c})`,
          min: `min(${c})`,
          max: `max(${c})`,
          count_distinct: `count(distinct ${s.arg && isText(input.types.get(s.arg)) ? `nullif(${c}, '')` : c})::DOUBLE`,
          same: `min(${c})`,
        }[s.fn];
      };
      const plain = stats.filter((s) => s.fn !== "mode");
      let sql = `select ${[...by.map(q), ...plain.map((s) => `${agg(s)} as ${q(s.name)}`)].join(", ")} from ${view(step.from)}${by.length ? ` group by ${g}` : ""}`;
      // A mode: the most frequent value with one, the smallest of a tie; none where the group has no value.
      for (const s of stats.filter((x) => x.fn === "mode")) {
        const m = `(select ${by.map(q).join(", ")}${by.length ? ", " : ""}first(v order by n desc, v asc) as ${q(s.name)} from (select ${g}${by.length ? ", " : ""}${q(s.arg)} as v, count(*) as n from ${view(step.from)} where ${has(s.arg)} group by ${by.length ? `${g}, ` : ""}${q(s.arg)})${by.length ? ` group by ${g}` : ""})`;
        sql = by.length ? `select a.*, m.${q(s.name)} from (${sql}) a left join ${m} m on ${by.map((c) => `a.${q(c)} is not distinct from m.${q(c)}`).join(" and ")}` : `select a.*, m.${q(s.name)} from (${sql}) a, ${m} m`;
      }
      // same(x): every row of a group has one value of x, a missing value counting as one.
      for (const s of stats.filter((x) => x.fn === "same")) {
        const differ = Number(await db.one(`select count(*) from (select 1 from ${view(step.from)}${by.length ? ` group by ${g}` : ""} having count(distinct ${q(s.arg)}) + max(case when ${q(s.arg)} is null then 1 else 0 end) > 1)`));
        if (differ) r.problems.push(`${s.name}: ${s.arg} differs between the rows of ${fmt(differ)} group${differ === 1 ? "" : "s"}, so same() has no one value. Use another statistic, or group more finely`);
      }
      if (r.problems.length) return null;
      await db.exec(`create or replace view ${view(step.id)} as ${sql}`);
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${fmt(input.rows)} rows into ${fmt(rows)} ${by.length ? `groups of ${by.join(" × ")}` : "row"}`);
      return { types, rows, roles: {}, stats, inTypes: input.types };
    },
    stata(s, i, use) {
      const by = s.by ?? [];
      const out = [...use(s.from)];
      if (by.length && i.stats.every((st) => st.fn === "same")) {
        // Every column is the same in every row of a group (as the check found, and as asserted here): the group's first row is the group.
        for (const st of i.stats) out.push(`bysort ${by.join(" ")} (${st.arg}): assert ${st.arg}[1] == ${st.arg}[_N]`);
        out.push(`bysort ${by.join(" ")}: keep if _n == 1`, `keep ${[...by, ...i.stats.map((st) => st.arg)].join(" ")}`);
        const ren = i.stats.filter((st) => st.name !== st.arg);
        if (ren.length) out.push(`rename (${ren.map((st) => st.arg).join(" ")}) (${ren.map((st) => st.name).join(" ")})`);
        out.push(`assert _N == ${i.rows}`);
        return out;
      }
      const parts = [];
      const extraBy = [];
      // same(x) claims x never differs within a group: asserted, not assumed.
      for (const st of i.stats.filter((x) => x.fn === "same")) out.push(...(by.length ? [`bysort ${by.join(" ")} (${st.arg}): assert ${st.arg}[1] == ${st.arg}[_N]`] : [`sort ${st.arg}`, `assert ${st.arg}[1] == ${st.arg}[_N]`]));
      for (const [k, st] of i.stats.entries()) {
        if (st.fn === "mode") {
          // Under a short name of its own first (Stata's names are 32 characters at most): the mode may take its source's name, which egen cannot make while the source is there.
          out.push(`${by.length ? `bysort ${by.join(" ")}: ` : ""}egen _m${k} = mode(${st.arg}), minmode`);
          extraBy.push(`_m${k}`);
        } else if (st.fn === "rows") {
          out.push(`generate byte _a${k} = 1`);
          parts.push(`(count) ${st.name}=_a${k}`);
        } else if (st.fn === "count_distinct") {
          out.push(`egen byte _a${k} = tag(${[...by, st.arg].join(" ")})`, `quietly replace _a${k} = 0 if missing(${st.arg})`);
          parts.push(`(sum) ${st.name}=_a${k}`);
        } else {
          if (["mean", "median", "sum"].includes(st.fn) && !isText(i.inTypes.get(st.arg))) out.push(`quietly recast double ${st.arg}`);
          parts.push(`(${st.fn === "same" ? (isText(i.inTypes.get(st.arg)) ? "firstnm" : "min") : st.fn}) ${st.name}=${st.arg}`);
        }
      }
      const allBy = [...by, ...extraBy];
      if (!by.length && extraBy.length) out.push(`* (a mode without groups is the same in every row, so it is kept as a group)`);
      out.push(`collapse ${parts.join(" ")}${allBy.length ? `, by(${allBy.join(" ")})` : ""}`);
      for (const [k, st] of i.stats.entries()) if (st.fn === "mode") out.push(`rename _m${k} ${st.name}`);
      out.push(`assert _N == ${i.rows}`);
      return out;
    },
    python(s, i) {
      const by = s.by ?? [];
      if (by.length && i.stats.every((st) => st.fn === "same")) {
        const ren = i.stats.filter((st) => st.name !== st.arg);
        return [
          `# Every column is the same in every row of a group (as the check found, and as asserted here): the group's first row is the group.`,
          `assert (d["${s.from}"].groupby(${pyList(by)}, dropna=False)[${pyList(i.stats.map((st) => st.arg))}].nunique(dropna=False) <= 1).all().all()`,
          `df = d["${s.from}"].drop_duplicates(${pyList(by)})[${pyList([...by, ...i.stats.map((st) => st.arg)])}]${ren.length ? `.rename(columns={${ren.map((st) => `"${st.arg}": "${st.name}"`).join(", ")}})` : ""}`,
          `assert len(df) == ${i.rows}`,
        ];
      }
      const keys = by.length ? by : ["_all"];
      const sames = i.stats.filter((x) => x.fn === "same").map((x) => x.arg);
      const out = [...(sames.length ? [`assert (d["${s.from}"]${by.length ? "" : ".assign(_all=0)"}.groupby(${pyList(keys)}, dropna=False)[${pyList(sames)}].nunique(dropna=False) <= 1).all().all()`] : []), `g = d["${s.from}"]${by.length ? "" : ".assign(_all=0)"}.groupby(${pyList(keys)}, dropna=False)`];
      const plain = i.stats.filter((st) => st.fn !== "mode");
      const named = plain.map((st) => {
        const col = st.arg ?? keys[0];
        const how = { rows: '"size"', count: `lambda v: (v != "").sum() if v.dtype == object else v.count()`, sum: '"sum"', mean: '"mean"', median: '"median"', min: '"min"', max: '"max"', count_distinct: `lambda v: v[v != ""].nunique() if v.dtype == object else v.nunique()`, same: '"first"' }[st.fn];
        return `${st.name}=("${col}", ${how})`;
      });
      out.push(named.length ? `df = g.agg(${named.join(", ")}).reset_index()` : `df = g.size().reset_index()[${pyList(keys)}]`);
      // A mode: the most frequent value with one, the smallest of a tie (as Stata's minmode); counted in one pass, not group by group.
      for (const st of i.stats.filter((x) => x.fn === "mode")) {
        const text = isText(i.inTypes.get(st.arg));
        out.push(
          `src = d["${s.from}"]${by.length ? "" : ".assign(_all=0)"}`,
          `src = src[${text ? `src["${st.arg}"] != ""` : `src["${st.arg}"].notna()`}]`,
          `counts = src.groupby(${pyList([...keys, st.arg])}, dropna=False).size().reset_index(name="_n")`,
          `top = counts.sort_values(${pyList([...keys, "_n", st.arg])}, ascending=[${[...keys.map(() => "True"), "False", "True"].join(", ")}]).drop_duplicates(${pyList(keys)})`,
          `df = df.merge(top[${pyList([...keys, st.arg])}].rename(columns={"${st.arg}": "${st.name}"}), on=${pyList(keys)}, how="left")`,
          ...(text ? [`df["${st.name}"] = df["${st.name}"].fillna("")`] : []),
        );
      }
      if (!by.length) out.push(`df = df.drop(columns="_all")`);
      out.push(`df = df[${pyList([...by, ...i.stats.map((st) => st.name)])}]`);
      out.push(`assert len(df) == ${i.rows}`);
      return out;
    },
  },

  // --- join --------------------------------------------------------------------------------
  join: {
    since: 1,
    doc: "Combine two datasets side by side on key columns. `relation` is what the data must be: 1:1, m:1 (keys unique on the right), 1:m (unique on the left), or m:m (every pair of rows with the same keys, as Stata's joinby; with keep = matched only). `keep`: left (every left row), matched (rows found on both sides), all (every row of both), unmatched (the left rows with no match, with the left's columns only). `where` keeps only the pairs where a condition on both sides' columns holds (with keep = matched), e.g. a date inside a period: w_start >= run_start and w_end <= run_end. Columns other than the keys must not be on both sides. A missing key matches a missing key, as in Stata and pandas; the check says how many there are.",
    params: { left: "step id", right: "step id", on: "[key columns]", relation: "1:1 | m:1 | 1:m | m:m", keep: "left | matched | all | unmatched", where: "a condition on the pairs, with keep = matched, optional" },
    example: { id: "panel", op: "join", left: "firms", right: "company", on: ["gvkey"], relation: "m:1", keep: "matched" },
    inputs: (s) => [s.left, s.right],
    shape(step) {
      const p = [];
      if (!cols(step.on)) p.push("`on` is a list of column names");
      if (!["1:1", "m:1", "1:m", "m:m"].includes(step.relation)) p.push("`relation` is 1:1, m:1, 1:m or m:m");
      if (!["left", "matched", "all", "unmatched"].includes(step.keep)) p.push("`keep` is left, matched, all or unmatched");
      if (step.relation === "m:m" && step.keep !== "matched") p.push("a m:m join pairs every row with every row of the same keys: keep = matched");
      if (step.where !== undefined && step.keep !== "matched") p.push("`where` keeps pairs that hold a condition: keep = matched");
      if (step.where !== undefined) p.push(...parses(step.where, "where"));
      return p;
    },
    async check(step, { db, info, r }) {
      const [L, R] = [info.get(step.left), info.get(step.right)];
      for (const k of step.on) {
        if (!L.types.has(k)) r.problems.push(`no key ${k} in ${step.left}`);
        if (!R.types.has(k)) r.problems.push(`no key ${k} in ${step.right}`);
        if (L.types.has(k) && R.types.has(k) && isText(L.types.get(k)) !== isText(R.types.get(k))) r.problems.push(`${k} is text on one side and a number on the other`);
      }
      const both = [...R.types.keys()].filter((c) => !step.on.includes(c) && L.types.has(c));
      if (both.length) r.problems.push(`${both.join(", ")} ${both.length > 1 ? "are" : "is"} in both ${step.left} and ${step.right}: leave ${both.length > 1 ? "them" : "it"} out of one side (select first)`);
      if (r.problems.length) return null;
      const [lRep, rRep] = [await repeats(db, view(step.left), step.on), await repeats(db, view(step.right), step.on)];
      const holds = lRep && rRep ? "m:m" : lRep ? "m:1" : rRep ? "1:m" : "1:1";
      const k = step.on.join(" × ");
      if (step.relation === "m:m") r.facts.push(`${fmt(lRep)} keys repeat in ${step.left} and ${fmt(rRep)} in ${step.right}: every pair of their rows is formed`);
      if ((step.relation === "1:1" || step.relation === "1:m") && lRep) r.problems.push(`relation = "${step.relation}" needs ${step.left} to have one row per ${k}, but ${fmt(lRep)} keys repeat there. The data are ${holds}`);
      if ((step.relation === "1:1" || step.relation === "m:1") && rRep) r.problems.push(`relation = "${step.relation}" needs ${step.right} to have one row per ${k}, but ${fmt(rRep)} keys repeat there. The data are ${holds}`);
      const noKey = (id, T) => db.one(`select count(*) from ${view(id)} where ${step.on.map((c) => (isText(T.get(c)) ? `coalesce(${q(c)}, '') = ''` : `${q(c)} is null`)).join(" or ")}`);
      // Missing keys match only where both sides have them.
      const missingKeys = Number(await noKey(step.left, L.types)) && Number(await noKey(step.right, R.types)) ? Number(await noKey(step.left, L.types)) : 0;
      if (missingKeys) r.warnings.push(`${fmt(missingKeys)} rows of ${step.left} have a missing key; they match rows of ${step.right} with a missing key, as Stata and pandas match them`);
      if (r.problems.length) return null;
      const on = step.on.map((c) => `l.${q(c)} is not distinct from r.${q(c)}`).join(" and ");
      const rightCols = [...R.types.keys()].filter((c) => !step.on.includes(c));
      if (step.where !== undefined) {
        const both = new Map([...L.types, ...R.types]);
        r.problems.push(...exprProblems(step.where, both, "where"));
        if (r.problems.length) return null;
      }
      if (step.keep === "unmatched") await db.exec(`create or replace view ${view(step.id)} as select l.* from ${view(step.left)} l where not exists (select 1 from ${view(step.right)} r where ${on})`);
      else {
        const keyCols = step.on.map((c) => (step.keep === "all" ? `coalesce(l.${q(c)}, r.${q(c)}) as ${q(c)}` : `l.${q(c)}`));
        const leftCols = [...L.types.keys()].filter((c) => !step.on.includes(c)).map((c) => `l.${q(c)}`);
        const how = { left: "left join", matched: "join", all: "full join" }[step.keep];
        const joined = `select ${[...keyCols, ...leftCols, ...rightCols.map((c) => `r.${q(c)}`)].join(", ")} from ${view(step.left)} l ${how} ${view(step.right)} r on ${on}`;
        await db.exec(`create or replace view ${view(step.id)} as ${step.where !== undefined ? `select * from (${joined}) where ${sqlTruth(parseExpr(String(step.where)), new Map([...L.types, ...R.types]))}` : joined}`);
      }
      const pairs = Number(await db.one(`select count(*) from ${view(step.left)} l join ${view(step.right)} r on ${on}`));
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${fmt(L.rows)} rows of ${step.left}; ${fmt(pairs)} rows found on both sides; ${fmt(rows)} rows after`);
      if (!pairs && step.keep !== "unmatched") r.problems.push(`no row of ${step.left} matched ${step.right} on ${k}`);
      const text = [...types].filter(([, t]) => isText(t)).map(([c]) => c);
      return { types, rows, roles: L.roles ?? {}, pairs, text, rightCols, bothTypes: new Map([...L.types, ...R.types]) };
    },
    stata(s, i, use) {
      if (s.relation === "m:m") return [...use(s.left), `joinby ${s.on.join(" ")} using \`${s.right}'`, `assert _N == ${i.pairs}`, ...(s.where !== undefined ? [`keep if ${stataTruth(parseExpr(String(s.where)), i.bothTypes)}`] : []), `assert _N == ${i.rows}`];
      if (s.keep === "unmatched") return [...use(s.left), `merge ${s.relation} ${s.on.join(" ")} using \`${s.right}', keep(master)`, `assert _N == ${i.rows}`, `drop _merge${i.rightCols.length ? ` ${i.rightCols.join(" ")}` : ""}`];
      const keepOpt = { left: "master match", matched: "match", all: "master using match" }[s.keep];
      if (s.where !== undefined) return [...use(s.left), `merge ${s.relation} ${s.on.join(" ")} using \`${s.right}', keep(${keepOpt})`, `assert _N == ${i.pairs}`, `drop _merge`, `keep if ${stataTruth(parseExpr(String(s.where)), i.bothTypes)}`, `assert _N == ${i.rows}`];
      return [...use(s.left), `merge ${s.relation} ${s.on.join(" ")} using \`${s.right}', keep(${keepOpt})`, `assert _N == ${i.rows}`, `quietly count if _merge == 3`, `assert r(N) == ${i.pairs}`, `drop _merge`];
    },
    python(s, i) {
      if (s.keep === "unmatched")
        return [
          `df = d["${s.left}"].merge(d["${s.right}"][${pyList(s.on)}].drop_duplicates(), on=${pyList(s.on)}, how="left", indicator=True)`,
          `df = df[df["_merge"] == "left_only"].drop(columns="_merge")`,
          `assert len(df) == ${i.rows}`,
        ];
      const how = { left: "left", matched: "inner", all: "outer" }[s.keep];
      if (s.relation === "m:m" || s.where !== undefined)
        return [
          `df = d["${s.left}"].merge(d["${s.right}"], on=${pyList(s.on)}, how="inner"${s.relation === "m:m" ? "" : `, validate="${s.relation}"`})`,
          `assert len(df) == ${i.pairs}`,
          ...(s.where !== undefined ? [`df = df[${pythonOf(parseExpr(String(s.where)), i.bothTypes).truth}].copy()`] : []),
          `assert len(df) == ${i.rows}`,
        ];
      return [
        `df = d["${s.left}"].merge(d["${s.right}"], on=${pyList(s.on)}, how="${how}", validate="${s.relation}", indicator=True)`,
        `assert len(df) == ${i.rows}`,
        `assert (df["_merge"] == "both").sum() == ${i.pairs}`,
        `df = df.drop(columns="_merge")`,
        ...(i.text.length ? [`# Text as Stata has it after a merge: "" where a row found no match.`, `df[${pyList(i.text)}] = df[${pyList(i.text)}].fillna("")`] : []),
      ];
    },
  },

  // --- append ------------------------------------------------------------------------------
  append: {
    since: 1,
    doc: "Stack datasets: the rows of each, in the order given. A column missing from one of them is missing in its rows. `tag` names a column that says which dataset each row came from (its step id).",
    params: { from: "[step ids], two or more", tag: "column naming each row's source, optional" },
    example: { id: "years", op: "append", from: ["y2019", "y2020"], tag: "source" },
    inputs: (s) => (Array.isArray(s.from) ? s.from : [s.from]),
    shape(step) {
      const p = [];
      if (!Array.isArray(step.from) || step.from.length < 2) p.push("`from` is a list of two or more steps");
      if (step.tag !== undefined && !COLUMN.test(step.tag)) p.push("`tag` is a column name");
      return p;
    },
    async check(step, { db, info, r }) {
      const ins = step.from.map((id) => [id, info.get(id)]);
      const kinds = new Map();
      for (const [id, x] of ins)
        for (const [c, t] of x.types) {
          const k = isText(t) ? "text" : isDate(t) ? "date" : "number";
          if (kinds.has(c) && kinds.get(c).k !== k) r.problems.push(`${c} is ${kinds.get(c).k} in ${kinds.get(c).id} and ${k} in ${id}`);
          else if (!kinds.has(c)) kinds.set(c, { k, id });
        }
      if (step.tag && kinds.has(step.tag)) r.problems.push(`${step.tag} is already a column: give the tag another name`);
      if (r.problems.length) return null;
      for (const c of kinds.keys()) {
        const without = ins.filter(([, x]) => !x.types.has(c)).map(([id]) => id);
        if (without.length) r.warnings.push(`${c} is not in ${without.join(", ")}: missing in their rows`);
      }
      await db.exec(`create or replace view ${view(step.id)} as ${ins.map(([id]) => `select *${step.tag ? `, '${id}' as ${q(step.tag)}` : ""} from ${view(id)}`).join(" union all by name ")}`);
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${ins.map(([id, x]) => `${fmt(x.rows)} rows of ${id}`).join(", ")}: ${fmt(rows)} rows`);
      const text = [...types].filter(([, t]) => isText(t)).map(([c]) => c);
      return { types, rows, roles: {}, text };
    },
    stata(s, i, use) {
      const out = [...use(s.from[0])];
      if (s.tag) out.push(`generate ${s.tag} = "${s.from[0]}"`);
      for (const id of s.from.slice(1)) {
        out.push(`append using \`${id}'`);
        if (s.tag) out.push(`replace ${s.tag} = "${id}" if ${s.tag} == ""`);
      }
      out.push(`assert _N == ${i.rows}`);
      return out;
    },
    python(s, i) {
      return [
        `df = pd.concat([${s.from.map((id) => `d["${id}"]${s.tag ? `.assign(${s.tag}="${id}")` : ""}`).join(", ")}], ignore_index=True)`,
        ...(i.text.length ? [`# Text as Stata has it after an append: "" where a dataset had no such column.`, `df[${pyList(i.text)}] = df[${pyList(i.text)}].fillna("")`] : []),
        `assert len(df) == ${i.rows}`,
      ];
    },
  },

  // --- reshape -----------------------------------------------------------------------------
  reshape: {
    since: 1,
    doc: "Long to wide or wide to long, as Stata's reshape. Wide to long (`to = \"long\"`): columns named stub and a whole number (sale2019, sale2020) become rows, one per `i` and number, the number in column `j`. Long to wide (`to = \"wide\"`): the rows of each `i` become columns stub and `j` (whole numbers); other columns must be the same in every row of an `i`.",
    params: { from: "step id", to: "long | wide", i: "[columns]: what one row is, before going long or after going wide", j: "column of the numbers", stubs: "[stubs]: the names before the number" },
    example: { id: "long", op: "reshape", from: "wide", to: "long", i: ["gvkey"], j: "year", stubs: ["sale", "at"] },
    inputs: (s) => [s.from],
    shape(step) {
      const p = [];
      if (!["long", "wide"].includes(step.to)) p.push("`to` is long or wide");
      if (!cols(step.i)) p.push("`i` is a list of column names");
      if (!COLUMN.test(step.j ?? "")) p.push("`j` is a column name");
      if (!cols(step.stubs)) p.push("`stubs` is a list of names");
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      for (const c of step.i) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      if (r.problems.length) return null;
      if (step.to === "long") {
        if (input.types.has(step.j)) r.problems.push(`${step.j} is already a column of ${step.from}`);
        const found = new Map(step.stubs.map((st) => [st, new Map()]));
        for (const c of input.types.keys())
          for (const st of step.stubs) {
            const m = new RegExp(`^${st}(\\d+)$`).exec(c);
            if (m) found.get(st).set(Number(m[1]), c);
          }
        for (const [st, m] of found) if (!m.size) r.problems.push(`no column of ${step.from} is ${st} and a number`);
        const rep = await repeats(db, view(step.from), step.i);
        if (rep) r.problems.push(`${step.from} must have one row per ${step.i.join(" × ")} to go long, and ${fmt(rep)} keys repeat`);
        if (r.problems.length) return null;
        const js = [...new Set([...found.values()].flatMap((m) => [...m.keys()]))].sort((a, b) => a - b);
        const stubCols = new Set([...found.values()].flatMap((m) => [...m.values()]));
        const others = [...input.types.keys()].filter((c) => !stubCols.has(c));
        const kinds = step.stubs.map((st) => new Set([...found.get(st).values()].map((c) => isText(input.types.get(c)))));
        kinds.forEach((k, n) => k.size > 1 && r.problems.push(`the ${step.stubs[n]} columns are text in some and numbers in others`));
        if (r.problems.length) return null;
        const part = (j) => `select ${others.map(q).join(", ")}${others.length ? ", " : ""}${j}::DOUBLE as ${q(step.j)}, ${step.stubs.map((st) => (found.get(st).has(j) ? `${q(found.get(st).get(j))} as ${q(st)}` : `NULL as ${q(st)}`)).join(", ")} from ${view(step.from)}`;
        await db.exec(`create or replace view ${view(step.id)} as ${js.map(part).join(" union all ")}`);
        const { types, rows } = await described(db, step.id);
        r.facts.push(`${fmt(input.rows)} rows of ${step.i.join(" × ")}, ${js.length} values of ${step.j}: ${fmt(rows)} rows`);
        return { types, rows, roles: {}, js, others };
      }
      // to wide
      for (const c of [step.j, ...step.stubs]) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      if (r.problems.length) return null;
      const rep = await repeats(db, view(step.from), [...step.i, step.j]);
      if (rep) r.problems.push(`${step.from} must have one row per ${[...step.i, step.j].join(" × ")} to go wide, and ${fmt(rep)} keys repeat`);
      const js = (await db.rows(`select distinct ${q(step.j)} from ${view(step.from)} order by 1`)).map((x) => x[0]);
      if (js.some((v) => v === null || !Number.isInteger(Number(v)) || Number(v) < 0)) r.problems.push(`${step.j} must be whole numbers of 0 or more, to name the columns`);
      const others = [...input.types.keys()].filter((c) => ![...step.i, step.j, ...step.stubs].includes(c));
      for (const c of others) {
        const differ = Number(await db.one(`select count(*) from (select 1 from ${view(step.from)} group by ${step.i.map(q).join(", ")} having count(distinct ${q(c)}) + max(case when ${q(c)} is null then 1 else 0 end) > 1)`));
        if (differ) r.problems.push(`${c} differs within ${fmt(differ)} ${step.i.join(" × ")}: leave it out first (select), or add it to stubs`);
      }
      if (r.problems.length) return null;
      const g = step.i.map(q).join(", ");
      const wide = js.flatMap((v) => step.stubs.map((st) => `max(case when ${q(step.j)} = ${v} then ${q(st)} end) as ${q(`${st}${Number(v)}`)}`));
      await db.exec(`create or replace view ${view(step.id)} as select ${g}${others.map((c) => `, min(${q(c)}) as ${q(c)}`).join("")}, ${wide.join(", ")} from ${view(step.from)} group by ${g}`);
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${fmt(input.rows)} rows into ${fmt(rows)} of ${step.i.join(" × ")}, with ${wide.length} columns for ${js.length} values of ${step.j}`);
      return { types, rows, roles: {}, js: js.map(Number), others };
    },
    stata(s, i, use) {
      return [...use(s.from), `reshape ${s.to} ${s.stubs.join(" ")}, i(${s.i.join(" ")}) j(${s.j})`, `assert _N == ${i.rows}`];
    },
    python(s, i) {
      if (s.to === "long")
        return [
          `df = pd.wide_to_long(d["${s.from}"], stubnames=${pyList(s.stubs)}, i=${pyList(s.i)}, j="${s.j}").reset_index()`,
          `df["${s.j}"] = df["${s.j}"].astype(float)`,
          `assert len(df) == ${i.rows}`,
        ];
      return [
        `src = d["${s.from}"]`,
        `wide = src.pivot(index=${pyList(s.i)}, columns="${s.j}", values=${pyList(s.stubs)})`,
        `wide.columns = [f"{stub}{int(j)}" for stub, j in wide.columns]`,
        `df = ${i.others.length ? `src[${pyList([...s.i, ...i.others])}].drop_duplicates(${pyList(s.i)}).merge(wide.reset_index(), on=${pyList(s.i)})` : "wide.reset_index()"}`,
        `assert len(df) == ${i.rows}`,
      ];
    },
  },

  // --- estimate ----------------------------------------------------------------------------
  estimate: {
    since: 1,
    doc: "Regression models, each a column of one table: linear regressions (method = ols, the default) with fixed effects absorbed and standard errors clustered (reghdfe in Stata, pyfixest in Python). Give one model (y, x, fe, cluster) or several (`models`, a list of { y, x, fe, cluster, title }). A fixed effect may be an interaction, `sic2#fyear` for industry-by-year. With `same_sample` (the default for several models) every model uses the rows that have every variable of every model. Rows with a missing value are left out, and so are singletons, as reghdfe and pyfixest do. `labels` names variables and fixed effects in the table.",
    params: { from: "step id", method: "ols (the default)", y: "column (one model)", x: "[columns] (one model)", fe: "[columns or a#b], optional", cluster: "[columns], optional", where: "the model's rows: a condition, optional (one model)", models: "[{ y, x, fe, cluster, title, where }] (several models)", same_sample: "true or false", ...TABLE_PARAMS },
    example: { id: "main", op: "estimate", from: "panel", models: [{ y: "roa", x: ["lev", "size"], fe: ["fyear"], cluster: ["gvkey"] }, { y: "roa", x: ["lev", "size"], fe: ["gvkey", "fyear"], cluster: ["gvkey"] }], labels: { lev: "Book leverage", gvkey: "Firm", fyear: "Year" }, table: "out/table2.tex" },
    table: true,
    inputs: (s) => [s.from],
    shape(step) {
      const p = [];
      if (step.method !== undefined && step.method !== "ols") p.push("`method` is ols");
      if (step.models !== undefined && (step.y !== undefined || step.x !== undefined)) p.push("give either one model (y, x, fe, cluster) or `models`, not both");
      if (step.models !== undefined && (!Array.isArray(step.models) || !step.models.length)) p.push("`models` is a list of { y, x, fe, cluster, title }");
      else
        modelsOf(step).forEach((m, k) => {
          const at = step.models ? `model ${k + 1}: ` : "";
          if (!COLUMN.test(m.y ?? "")) p.push(`${at}\`y\` is a column`);
          if (!Array.isArray(m.x) || !m.x.length || !m.x.every((c) => COLUMN.test(c))) p.push(`${at}\`x\` is a list of column names`);
          if (!Array.isArray(m.fe) || !m.fe.every((f) => feCols(f).every((c) => COLUMN.test(c)))) p.push(`${at}\`fe\` is a list of columns, or of a#b for an interaction`);
          if (!Array.isArray(m.cluster) || !m.cluster.every((c) => COLUMN.test(c))) p.push(`${at}\`cluster\` is a list of column names`);
          if (m.where !== undefined) p.push(...parses(m.where, `${at}where`));
        });
      if (step.same_sample === true && modelsOf(step).some((m) => m.where !== undefined)) p.push("same_sample uses the same rows for every model, and a model's where chooses its own: give one or the other");
      if (step.same_sample !== undefined && typeof step.same_sample !== "boolean") p.push("`same_sample` is true or false");
      tableShape(step, p);
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      const models = modelsOf(step);
      const vars = (m) => [m.y, ...m.x, ...m.fe.flatMap(feCols), ...m.cluster];
      for (const [k, m] of models.entries()) {
        const at = models.length > 1 ? `model ${k + 1}: ` : "";
        for (const c of new Set(vars(m))) if (!input.types.has(c)) r.problems.push(`${at}no column ${c} in ${step.from}${m.x.includes(c) || c === m.y ? " (derive it first, or check its name)" : ""}`);
        for (const c of [m.y, ...m.x]) if (input.types.has(c) && isText(input.types.get(c))) r.problems.push(`${at}${c} is text, not a number`);
        if (m.where !== undefined) r.problems.push(...exprProblems(m.where, input.types, `${at}where`));
      }
      if (r.problems.length) return null;
      const same = step.same_sample ?? (models.length > 1 && !models.some((m) => m.where !== undefined));
      const allVars = [...new Set(models.flatMap(vars))];
      // A row with a missing value of any of a model's variables is left out; a blank text (a fixed effect, a cluster) is missing, as Stata's egen group has it.
      const has = (c) => valid(c, input.types.get(c));
      if (same) {
        const n = Number(await db.one(`select count(*) from ${view(step.from)} where ${allVars.map(has).join(" and ")}`));
        r.facts.push(`the same rows for every model: ${fmt(n)} with every variable of every model`);
      }
      const out = [];
      for (const [k, m] of models.entries()) {
        const at = models.length > 1 ? `model ${k + 1}: ` : "";
        const used = same ? allVars : [...new Set(vars(m))];
        const t = `r_${step.id}_${k}`;
        const feExpr = m.fe.map((f, j) => `${feCols(f).length > 1 ? `concat_ws('#', ${feCols(f).map((c) => `${q(c)}::varchar`).join(", ")})` : q(f)} as _fe${j}`);
        await db.exec(`create or replace table ${t} as select ${[...new Set([m.y, ...m.x, ...m.cluster])].map(q).join(", ")}${feExpr.length ? `, ${feExpr.join(", ")}` : ""} from ${view(step.from)} where ${used.map(has).join(" and ")}${m.where !== undefined ? ` and ${sqlTruth(parseExpr(String(m.where)), input.types)}` : ""}`);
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
    stata(s, i, use) {
      const out = [...use(s.from)];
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
        const cond = [...(i.same ? ["_sample"] : []), ...(m.where !== undefined ? [stataTruth(parseExpr(String(m.where)), t)] : [])];
        out.push(`reghdfe ${m.y} ${m.x.join(" ")}${cond.length ? ` if ${cond.join(" & ")}` : ""}, ${absorb}${vce}`, `assert e(N) == ${i.models[k].n}`, ...m.x.map((v) => `assert _se[${v}] > 0 & _se[${v}] < .`));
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
      return out;
    },
    python(s, i) {
      const out = [];
      const models = modelsOf(s);
      const data = i.same ? "sample" : `d["${s.from}"]`;
      if (i.same) out.push(`# Every model on the rows that have every variable of every model.`, `sample = d["${s.from}"].dropna(subset=[${i.allVars.map((c) => `"${c}"`).join(", ")}])`);
      const names = [];
      models.forEach((m, k) => {
        const name = models.length > 1 ? `fit_${s.id}_${k + 1}` : `fit_${s.id}`;
        names.push(name);
        const fe = m.fe.length ? ` | ${m.fe.map((f) => feCols(f).join("^")).join(" + ")}` : "";
        const vcov = m.cluster.length ? `{"CRV1": "${m.cluster.join("+")}"}` : `"iid"`;
        // Rows with a blank text fixed effect or cluster are left out, as Stata's egen group leaves them; pyfixest would keep "" as a group.
        const blank = [...new Set([...m.fe.flatMap(feCols), ...m.cluster])].filter((c) => isText(i.types.get(c))).map((c) => `(${data}["${c}"] != "")`);
        const conds = [...(m.where !== undefined ? [pythonOf(parseExpr(String(m.where)), i.types, data).truth] : []), ...blank];
        const rows = conds.length ? `${data}[${conds.join(" & ")}]` : data;
        out.push(
          `${name} = pf.feols("${m.y} ~ ${m.x.join(" + ")}${fe}", data=${rows}, vcov=${vcov})`,
          `assert ${name}._N == ${i.models[k].n}`,
          `# pyfixest leaves out a regressor the fixed effects absorb: each must have been estimated.`,
          `assert set([${m.x.map((v) => `"${v}"`).join(", ")}]) <= set(${name}.coef().index)`,
          ...(i.models[k].clusters !== null && m.cluster.length === 1 ? [`assert ${name}._G[0] == ${i.models[k].clusters}`] : []),
          ...(m.cluster.length > 1 ? [`if np.linalg.eigvalsh(${name}._vcov).min() < 0:`, `    print("${name}: the two-way clustered variance is not positive semi-definite; reghdfe adjusts it and pyfixest does not, so these standard errors differ from Stata's")`] : []),
        );
      });
      const clusterNote = models.every((m) => m.cluster.join() === models[0].cluster.join()) && models[0].cluster.length ? `Standard errors clustered by ${models[0].cluster.map((c) => (s.labels?.[c] ?? c).replace(/^[A-Z](?![A-Z])/, (x) => x.toLowerCase())).join(" and ")} in parentheses.` : "Standard errors in parentheses.";
      const notes = `${clusterNote} *, ** and *** denote significance at the 10\\%, 5\\% and 1\\% levels.${s.notes ? ` ${s.notes}` : ""}`;
      const allFe = [...new Set(models.flatMap((m) => m.fe))];
      const feName = (f) => `${feCols(f).map((c) => s.labels?.[c] ?? c).join(" $\\times$ ")} fixed effects`;
      const feRows = `[${allFe.map((f) => `(${JSON.stringify(feName(f))}, [${models.map((m) => (m.fe.includes(f) ? "True" : "False")).join(", ")}])`).join(", ")}]`;
      const xs = [...new Set(models.flatMap((m) => m.x))];
      const sameY = models.every((m) => m.y === models[0].y);
      out.push(
        `table = regression_table([${names.join(", ")}], [${xs.map((x) => `"${x}"`).join(", ")}], {${Object.entries(s.labels ?? {}).map(([c, l]) => `${JSON.stringify(c)}: ${JSON.stringify(l)}`).join(", ")}}, ${sameY ? JSON.stringify(s.labels?.[models[0].y] ?? models[0].y) : "None"}, ${feRows}, ${JSON.stringify(notes)})`,
        `write_table(table, "${s.table}", ${JSON.stringify(s.caption ?? null).replace("null", "None")}, ${JSON.stringify(s.label ?? null).replace("null", "None")})`,
      );
      return out;
    },
  },

  // --- table -------------------------------------------------------------------------------
  table: {
    since: 1,
    doc: "A table of descriptive statistics of numeric columns, each over the rows where the column has a value: `stats` from count, mean, sd, p25, p50 and p75 (all six by default; quantiles as Stata's). `labels` names the columns in the table.",
    params: { from: "step id", columns: "[columns]", stats: "[count, mean, sd, p25, p50, p75], optional", ...TABLE_PARAMS },
    example: { id: "stats", op: "table", from: "trimmed", columns: ["roa", "lev", "size"], labels: { roa: "Return on assets" }, table: "out/table1.tex" },
    table: true,
    inputs: (s) => [s.from],
    shape(step) {
      const p = [];
      if (!cols(step.columns)) p.push("`columns` is a list of column names");
      if (step.stats !== undefined && !(Array.isArray(step.stats) && step.stats.length && step.stats.every((x) => x in TABLE_STATS))) p.push(`\`stats\` is a list of ${Object.keys(TABLE_STATS).join(", ")}`);
      tableShape(step, p);
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      for (const c of step.columns) {
        if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
        else if (isText(input.types.get(c))) r.problems.push(`${c} is text, not a number`);
      }
      if (r.problems.length) return null;
      const counts = [];
      for (const c of step.columns) counts.push(Number(await db.one(`select count(*) from ${view(step.from)} where ${valid(c, "DOUBLE")}`)));
      r.facts.push(`${step.columns.length} columns, each over its rows with a value`);
      return { types: input.types, counts };
    },
    stata(s, i, use) {
      const stats = s.stats ?? DEFAULT_STATS;
      const out = [...use(s.from)];
      s.columns.forEach((c, k) => out.push(`quietly count if !missing(${c})`, `assert r(N) == ${i.counts[k]}`));
      for (const [c, l] of Object.entries(s.labels ?? {})) out.push(`label variable ${c} "${l.replace(/"/g, "'")}"`);
      out.push(
        `estpost tabstat ${s.columns.join(" ")}, statistics(${stats.join(" ")}) columns(statistics)`,
        ...mkdirsStata(s.table),
        `esttab using "${s.table}", replace booktabs label nonumber nomtitle noobs cells("${stats.map((x) => TABLE_STATS[x][1]).join(" ")}") collabels(${stats.map((x) => `"${TABLE_STATS[x][0]}"`).join(" ")})${s.caption ? ` title(${stataText(`${s.caption}${s.label ? `\\label{${s.label}}` : ""}`)})` : ""}${s.notes ? ` addnotes(${stataText(s.notes)})` : ""}`,
        `estimates clear`,
      );
      return out;
    },
    python(s, i) {
      const stats = s.stats ?? DEFAULT_STATS;
      const out = [`df = d["${s.from}"]`];
      s.columns.forEach((c, k) => out.push(`assert df["${c}"].notna().sum() == ${i.counts[k]}`));
      out.push(`summary_table(df, [${s.columns.map((c) => `"${c}"`).join(", ")}], {${Object.entries(s.labels ?? {}).map(([c, l]) => `"${c}": "${l.replace(/"/g, "'")}"`).join(", ")}}, "${s.table}", ${JSON.stringify(s.caption ?? null).replace("null", "None")}, ${JSON.stringify(s.label ?? null).replace("null", "None")}, ${JSON.stringify(s.notes ?? null).replace("null", "None")}${s.stats ? `, ${pyList(stats)}` : ""})`);
      return out;
    },
  },
};

/** The operations that write a table, not data: no step reads them. */
export const TABLES = new Set(Object.entries(OPS).filter(([, o]) => o.table).map(([k]) => k));
