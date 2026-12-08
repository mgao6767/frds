// Step types for pipelines that are not one firm-year panel: rows and columns
// selected, one row per key, new columns from the expression language,
// statistics of groups (collapsed, or added to each row), and merges that
// match missing keys as Stata and pandas do. Each step type has its shape
// check, its check against the data (in DuckDB), and its Stata and Python.
//
// A step type here takes over the engine's own (load, restrict, merge, and
// construct without lags); the engine calls `handles(step)` to know.

import { existsSync } from "node:fs";
import { extname, relative, resolve } from "node:path";
import { exprColumns, parseExpr, pythonOf, sqlOf, sqlTruth, stataOf, stataTruth, typeOf } from "./expr.mjs";

const COLUMN = /^[A-Za-z_][A-Za-z0-9_]*$/;
const fmt = (n) => Number(n).toLocaleString("en-US");
const q = (c) => `"${c.replace(/"/g, '""')}"`;
const view = (id) => `s_${id}`;
const isText = (t) => /VARCHAR/i.test(t ?? "");
const isDate = (t) => /DATE|TIMESTAMP/i.test(t ?? "");
const cols = (v) => Array.isArray(v) && v.length > 0 && v.every((c) => COLUMN.test(c));
const pyList = (xs) => `[${xs.map((x) => JSON.stringify(x)).join(", ")}]`;

async function described(db, id) {
  const types = await db.describe(view(id));
  const rows = Number(await db.one(`select count(*) from ${view(id)}`));
  return { types, rows };
}

/** Problems with an expression, given the input's types. */
function exprProblems(text, types, what) {
  try {
    const tree = parseExpr(String(text));
    return typeOf(tree, types).problems.map((p) => `${what}: ${p}`);
  } catch (e) {
    return [`${what}: ${e.message}`];
  }
}

/** The statistics a group can have: name(argument). */
const STAT = /^\s*(count|sum|mean|median|min|max|mode|count_distinct|same)\s*\(\s*(.*?)\s*\)\s*$/;
function readStat(text, allowExpr) {
  const m = STAT.exec(String(text));
  if (!m) return { problem: `"${text}" is not a statistic: count(), count(x), sum(x), mean(x), median(x), min(x), max(x), mode(x) or count_distinct(x) or same(x)` };
  const [, fn, arg] = m;
  if (fn === "count" && arg === "") return { fn: "rows" };
  if (arg === "") return { problem: `${fn}() takes a ${allowExpr ? "column or an expression" : "column"}` };
  if (!allowExpr && !COLUMN.test(arg)) return { problem: `${fn}(${arg}): give a column (make it with construct first)` };
  return { fn, arg };
}

export const EXTRA = {
  // --- load: any file, with Stata reading Parquet too ---------------------------
  load: {
    handles: () => true,
    doc: "Read a file of the project (Stata .dta, CSV or Parquet). `roles` names the entity and time columns where the data are a panel; leave it out otherwise.",
    params: { file: "path in the project", roles: "{ entity = column, time = column }, optional" },
    example: { id: "facility", kind: "load", file: "data/raw/facility.parquet" },
    shape(step) {
      const p = [];
      if (typeof step.file !== "string") p.push("`file` is the path of a file in the project");
      else if (!/\.(dta|csv|parquet)$/i.test(step.file)) p.push("`file` is a .dta, .csv or .parquet file");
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
      for (const [role, c] of Object.entries(roles)) if (!types.has(c)) r.problems.push(`the ${role} column ${c} is not in ${step.file}`);
      r.facts.push(`${fmt(rows)} rows, ${types.size} columns`);
      return { types, rows, roles };
    },
    stata(s, i) {
      const e = extname(s.file).toLowerCase();
      const read = e === ".dta" ? `use "${s.file}", clear` : e === ".parquet" ? `import parquet using "${s.file}", clear` : `import delimited using "${s.file}", clear varnames(1) case(preserve)`;
      return [read, `assert _N == ${i.rows}`];
    },
    python(s, i) {
      const e = extname(s.file).toLowerCase();
      const read = e === ".dta" ? `pd.read_stata("${s.file}", convert_categoricals=False)` : e === ".parquet" ? `pd.read_parquet("${s.file}")` : `pd.read_csv("${s.file}")`;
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

  // --- select: columns kept, renamed, exact duplicates dropped ------------------------
  select: {
    handles: () => true,
    doc: "Keep some columns (`columns`), rename some (`rename`, old = new), and drop rows that repeat another in every column kept (`distinct = true`), in that order.",
    params: { from: "step id", columns: "[columns], optional", rename: "{ old = new }, optional", distinct: "true to drop repeated rows" },
    example: { id: "borrower", kind: "select", from: "company", columns: ["companyid", "country"], rename: { companyid: "borrowercompanyid", country: "borrower_country" } },
    shape(step) {
      const p = [];
      if (step.columns === undefined && step.rename === undefined && !step.distinct) p.push("select needs `columns`, `rename` or `distinct`");
      if (step.columns !== undefined && !cols(step.columns)) p.push("`columns` is a list of column names");
      if (step.rename !== undefined && (typeof step.rename !== "object" || !Object.entries(step.rename).every(([a, b]) => COLUMN.test(a) && COLUMN.test(String(b))))) p.push("`rename` is { old = new }");
      if (step.distinct !== undefined && typeof step.distinct !== "boolean") p.push("`distinct` is true or false");
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      const kept = step.columns ?? [...input.types.keys()];
      for (const c of kept) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      for (const c of Object.keys(step.rename ?? {})) if (!kept.includes(c)) r.problems.push(`rename: no column ${c} among those kept`);
      const names = kept.map((c) => step.rename?.[c] ?? c);
      const twice = names.filter((c, k) => names.indexOf(c) !== k);
      if (twice.length) r.problems.push(`two columns would be called ${twice[0]}`);
      if (r.problems.length) return null;
      await db.exec(`create or replace view ${view(step.id)} as select ${step.distinct ? "distinct " : ""}${kept.map((c) => `${q(c)}${step.rename?.[c] ? ` as ${q(step.rename[c])}` : ""}`).join(", ")} from ${view(step.from)}`);
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${kept.length} columns${step.distinct ? `; ${fmt(input.rows - rows)} repeated rows dropped` : ""}; ${fmt(rows)} rows`);
      const roles = Object.fromEntries(Object.entries(input.roles ?? {}).filter(([, c]) => kept.includes(c)).map(([k, c]) => [k, step.rename?.[c] ?? c]));
      return { types, rows, roles };
    },
    stata(s, i, use) {
      const out = [...use(s.from)];
      if (s.columns) out.push(`keep ${s.columns.join(" ")}`);
      if (s.distinct) out.push(`duplicates drop`);
      const ren = Object.entries(s.rename ?? {});
      if (ren.length) out.push(`rename (${ren.map(([a]) => a).join(" ")}) (${ren.map(([, b]) => b).join(" ")})`);
      out.push(`assert _N == ${i.rows}`);
      return out;
    },
    python(s, i) {
      const out = [`df = d["${s.from}"]${s.columns ? `[${pyList(s.columns)}]` : ""}`];
      if (s.distinct) out.push(`df = df.drop_duplicates()`);
      if (s.rename) out.push(`df = df.rename(columns={${Object.entries(s.rename).map(([a, b]) => `"${a}": "${b}"`).join(", ")}})`);
      out.push(`assert len(df) == ${i.rows}`);
      return out;
    },
  },

  // --- restrict: rows kept by an expression, and one row per key ------------------
  restrict: {
    handles: () => true,
    doc: "Keep the rows where `keep` holds (an expression: comparisons, and, or, not, inrange(), contains(), missing(); a comparison with a missing number is false), then, with `one_per`, one row per value of its `keys`: the one with the largest `largest` (a missing value counting as largest, as Stata and pandas sort it). A tie fails the check: which row survives would differ between languages. `latest = { by = column }` is one_per over the entity and time.",
    params: { from: "step id", keep: "expression, optional", one_per: "{ keys = [columns], largest = column }, optional", latest: "{ by = column }, optional (a panel's entity and time)" },
    example: { id: "decade", kind: "restrict", from: "funda", keep: "inrange(year(datadate), 2010, 2019) and at > 0" },
    shape(step) {
      const p = [];
      if (step.keep === undefined && step.one_per === undefined && step.latest === undefined) p.push("restrict needs `keep`, `one_per` or `latest`");
      if (step.keep !== undefined) {
        try {
          parseExpr(String(step.keep));
        } catch (e) {
          p.push(`keep: ${e.message}`);
        }
      }
      if (step.one_per !== undefined && !(typeof step.one_per === "object" && cols(step.one_per.keys) && COLUMN.test(step.one_per.largest ?? ""))) p.push("`one_per` is { keys = [columns], largest = column }");
      if (step.latest !== undefined && !COLUMN.test(step.latest?.by ?? "")) p.push("`latest` is { by = column }");
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      if (step.keep !== undefined) r.problems.push(...exprProblems(step.keep, input.types, "keep"));
      let one = step.one_per ? { keys: step.one_per.keys, largest: step.one_per.largest } : null;
      if (step.latest) {
        if (!input.roles?.entity || !input.roles?.time) r.problems.push("`latest` keeps one row per entity and time: the input's roles name no entity and time (use one_per)");
        else one = { keys: [input.roles.entity, input.roles.time], largest: step.latest.by };
      }
      if (one) for (const c of [...one.keys, one.largest]) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      if (r.problems.length) return null;
      const where = step.keep !== undefined ? `where ${sqlTruth(parseExpr(String(step.keep)), input.types)}` : "";
      const base = `select * from ${view(step.from)} ${where}`;
      if (one) {
        const keys = one.keys.map(q).join(", ");
        const by = q(one.largest);
        const ties = Number(await db.one(`select count(*) from (select 1 from (select *, max(${by}) over w as _top, bool_or(${by} is null) over w as _na, count(*) over w as _n from (${base}) window w as (partition by ${keys})) where _n > 1 and ((_na and ${by} is null) or (not _na and ${by} = _top)) group by ${keys} having count(*) > 1)`));
        if (ties) r.problems.push(`one_per cannot choose in ${fmt(ties)} ${one.keys.join(" × ")} keys: two or more of their rows share the largest ${one.largest}. Add a step that tells them apart, or restrict first`);
        if (r.problems.length) return null;
        await db.exec(`create or replace view ${view(step.id)} as ${base} qualify row_number() over (partition by ${keys} order by ${by} desc nulls first) = 1`);
      } else await db.exec(`create or replace view ${view(step.id)} as ${base}`);
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${fmt(input.rows)} rows in, ${fmt(rows)} kept`);
      if (!rows) r.problems.push("no row is kept");
      return { types, rows, roles: input.roles ?? {}, one };
    },
    stata(s, i, use, info) {
      const out = [...use(s.from)];
      if (s.keep !== undefined) out.push(`keep if ${stataTruth(parseExpr(String(s.keep)), info.get(s.from).types)}`);
      if (i.one) out.push(`bysort ${i.one.keys.join(" ")} (${i.one.largest}): keep if _n == _N`);
      out.push(`assert _N == ${i.rows}`);
      return out;
    },
    python(s, i, info) {
      const out = [`df = d["${s.from}"]`];
      if (s.keep !== undefined) out.push(`df = df[${pythonOf(parseExpr(String(s.keep)), info.get(s.from).types).truth}].copy()`);
      if (i.one) out.push(`df = df.sort_values(${pyList([...i.one.keys, i.one.largest])}, na_position="last", kind="stable").drop_duplicates(${pyList(i.one.keys)}, keep="last")`);
      out.push(`assert len(df) == ${i.rows}`);
      return out;
    },
  },

  // --- construct: new columns from expressions (lags stay with the Measures engine) ---
  construct: {
    handles: (step) => !Object.values(step.define ?? {}).some((f) => /\blag\s*\(/.test(String(f))),
    shape(step) {
      const p = [];
      if (!step.define || typeof step.define !== "object" || !Object.keys(step.define).length) return ["`define` is { name = expression, ... }"];
      for (const [name, f] of Object.entries(step.define)) {
        if (!COLUMN.test(name)) p.push(`${name} is not a column name`);
        try {
          parseExpr(String(f));
        } catch (e) {
          p.push(`${name}: ${e.message}`);
        }
      }
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      const types = new Map(input.types);
      let sql = `select * from ${view(step.from)}`;
      const made = [];
      for (const [name, f] of Object.entries(step.define)) {
        if (input.types.has(name)) r.problems.push(`${name} is already a column of ${step.from}: give the new one another name`);
        const tree = parseExpr(String(f));
        const t = typeOf(tree, types);
        r.problems.push(...t.problems.map((p) => `${name}: ${p}`));
        if (r.problems.length) return null;
        sql = `select *, ${sqlOf(tree, types)} as ${q(name)} from (${sql})`;
        types.set(name, t.type === "text" ? "VARCHAR" : t.type === "date" ? "DATE" : "DOUBLE");
        made.push({ name, tree, type: t.type, before: new Map(types) });
      }
      await db.exec(`create or replace view ${view(step.id)} as ${sql}`);
      const { types: outTypes, rows } = await described(db, step.id);
      for (const m of made) {
        const missing = Number(await db.one(`select count(*) from ${view(step.id)} where ${m.type === "text" ? `coalesce(${q(m.name)}, '') = ''` : `${q(m.name)} is null or isnan(${q(m.name)})`}`));
        r.facts.push(`${m.name}: ${missing ? `missing in ${fmt(missing)} of ${fmt(rows)} rows` : "never missing"}`);
      }
      return { types: outTypes, rows, roles: input.roles ?? {}, made };
    },
    stata(s, i, use) {
      const out = [...use(s.from)];
      for (const m of i.made) out.push(`generate ${m.type === "text" ? "" : "double "}${m.name} = ${stataOf(m.tree, m.before)}`);
      return out;
    },
    python(s, i) {
      const out = [`df = d["${s.from}"].copy()`];
      for (const m of i.made) out.push(`df["${m.name}"] = ${pythonOf(m.tree, m.before).series}`);
      return out;
    },
  },

  // --- aggregate: one row per group ------------------------------------------------------
  aggregate: {
    handles: () => true,
    doc: "One row per group of `by` (or a single row without it), with statistics of the group: count() for its rows, count(x) for its rows with x, sum(x), mean(x), median(x), min(x), max(x), mode(x) (the most frequent value with one, the smallest of a tie, as Stata's mode with minmode), count_distinct(x), same(x) (the value every row of the group has, a missing one included; the check fails where a group's rows differ). Missing values are left out of every statistic; a sum of none is 0. As Stata's collapse.",
    params: { from: "step id", by: "[columns], optional", compute: "{ name = statistic }" },
    example: { id: "by_industry", kind: "aggregate", from: "firms", by: ["sic2", "fyear"], compute: { firms: "count()", median_lev: "median(lev)" } },
    shape(step) {
      const p = [];
      if (step.by !== undefined && !cols(step.by)) p.push("`by` is a list of column names");
      if (!step.compute || typeof step.compute !== "object" || !Object.keys(step.compute).length) p.push("`compute` is { name = statistic }");
      else for (const [name, st] of Object.entries(step.compute)) {
        if (!COLUMN.test(name)) p.push(`${name} is not a column name`);
        const s = readStat(st, false);
        if (s.problem) p.push(`${name}: ${s.problem}`);
      }
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      const by = step.by ?? [];
      for (const c of by) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      const stats = Object.entries(step.compute).map(([name, text]) => ({ name, ...readStat(text, false) }));
      for (const s of stats) {
        if (s.arg && !input.types.has(s.arg)) r.problems.push(`${s.name}: no column ${s.arg} in ${step.from}`);
        else if (s.arg && isText(input.types.get(s.arg)) && !["mode", "count", "count_distinct", "min", "max"].includes(s.fn)) r.problems.push(`${s.name}: ${s.fn}() of text`);
        if (by.includes(s.name)) r.problems.push(`${s.name} is also a column of by`);
      }
      if (r.problems.length) return null;
      const g = by.map(q).join(", ");
      const has = (c) => (isText(input.types.get(c)) ? `coalesce(${q(c)}, '') <> ''` : `${q(c)} is not null and not isnan(${q(c)})`);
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
        sql = by.length
          ? `select a.*, m.${q(s.name)} from (${sql}) a left join ${m} m on ${by.map((c) => `a.${q(c)} is not distinct from m.${q(c)}`).join(" and ")}`
          : `select a.*, m.${q(s.name)} from (${sql}) a, ${m} m`;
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
      for (const st of i.stats.filter((x) => x.fn === "same")) out.push(by.length ? `bysort ${by.join(" ")} (${st.arg}): assert ${st.arg}[1] == ${st.arg}[_N]` : `sort ${st.arg}`, ...(by.length ? [] : [`assert ${st.arg}[1] == ${st.arg}[_N]`]));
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
      if (!parts.length) out.push(`* (only modes: the groups themselves are the result)`);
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
      const named = i.stats.map((st) => {
        const col = st.arg ?? keys[0];
        const how = { rows: '"size"', count: `lambda v: (v != "").sum() if v.dtype == object else v.count()`, sum: '"sum"', mean: '"mean"', median: '"median"', min: '"min"', max: '"max"', count_distinct: `lambda v: v[v != ""].nunique() if v.dtype == object else v.nunique()`, mode: "mode_of", same: '"first"' }[st.fn];
        return `${st.name}=("${col}", ${how})`;
      });
      if (i.stats.some((st) => st.fn === "mode")) out.unshift(`mode_of = lambda v: (lambda c: min(c[c == c.max()].index) if len(c) else (np.nan if v.dtype != object else ""))(v[(v != "") if v.dtype == object else v.notna()].value_counts())`);
      out.push(`df = g.agg(${named.join(", ")}).reset_index()${by.length ? "" : '.drop(columns="_all")'}`);
      out.push(`assert len(df) == ${i.rows}`);
      return out;
    },
  },

  // --- annotate: a group's statistics on each of its rows --------------------------------
  annotate: {
    handles: () => true,
    doc: "Add to each row statistics of its group of `by`: count() for the group's rows, count(e) for its rows where e has a value, sum(e) (0 when none has one), mean(e), min(e), max(e), where e is a column or an expression, e.g. max(if(dvc > 0, at, missing)). As Stata's egen with by.",
    params: { from: "step id", by: "[columns]", add: "{ name = statistic }" },
    example: { id: "industry_totals", kind: "annotate", from: "firms", by: ["sic2", "fyear"], add: { industry_sales: "sum(sale)", firms: "count()" } },
    shape(step) {
      const p = [];
      if (!cols(step.by)) p.push("`by` is a list of column names");
      if (!step.add || typeof step.add !== "object" || !Object.keys(step.add).length) p.push("`add` is { name = statistic }");
      else for (const [name, st] of Object.entries(step.add)) {
        if (!COLUMN.test(name)) p.push(`${name} is not a column name`);
        const s = readStat(st, true);
        if (s.problem) p.push(`${name}: ${s.problem}`);
        else if (["median", "mode", "count_distinct"].includes(s.fn)) p.push(`${name}: annotate takes count, sum, mean, min or max`);
        else if (s.arg) {
          try {
            parseExpr(s.arg);
          } catch (e) {
            p.push(`${name}: ${e.message}`);
          }
        }
      }
      return p;
    },
    async check(step, { db, info, r }) {
      const input = info.get(step.from);
      for (const c of step.by) if (!input.types.has(c)) r.problems.push(`no column ${c} in ${step.from}`);
      const stats = Object.entries(step.add).map(([name, text]) => {
        const s = readStat(text, true);
        const tree = s.arg ? parseExpr(s.arg) : null;
        if (tree) r.problems.push(...typeOf(tree, input.types).problems.map((p) => `${name}: ${p}`));
        if (input.types.has(name)) r.problems.push(`${name} is already a column of ${step.from}`);
        return { name, fn: s.fn, tree };
      });
      if (r.problems.length) return null;
      const w = `over (partition by ${step.by.map(q).join(", ")})`;
      const exprs = stats.map((s) => {
        const e = s.tree ? sqlOf(s.tree, input.types) : null;
        return `${{ rows: `count(*) ${w}`, count: `count(${e}) ${w}`, sum: `coalesce(sum(${e}) ${w}, 0)`, mean: `avg(${e}) ${w}`, min: `min(${e}) ${w}`, max: `max(${e}) ${w}` }[s.fn]}::DOUBLE as ${q(s.name)}`;
      });
      await db.exec(`create or replace view ${view(step.id)} as select *, ${exprs.join(", ")} from ${view(step.from)}`);
      const { types, rows } = await described(db, step.id);
      for (const s of stats) {
        const missing = Number(await db.one(`select count(*) from ${view(step.id)} where ${q(s.name)} is null`));
        r.facts.push(`${s.name}: ${missing ? `missing in ${fmt(missing)} of ${fmt(rows)} rows` : "in every row"}`);
      }
      return { types, rows, roles: input.roles ?? {}, stats, inTypes: input.types };
    },
    stata(s, i, use) {
      const out = [...use(s.from)];
      for (const st of i.stats) {
        if (st.fn === "rows") out.push(`bysort ${s.by.join(" ")}: generate double ${st.name} = _N`);
        else out.push(`bysort ${s.by.join(" ")}: egen double ${st.name} = ${{ count: "count", sum: "total", mean: "mean", min: "min", max: "max" }[st.fn]}(${stataOf(st.tree, i.inTypes)})`);
      }
      return out;
    },
    python(s, i) {
      const out = [`df = d["${s.from}"].copy()`, `keys = [df[c] for c in ${pyList(s.by)}]`];
      for (const st of i.stats) {
        if (st.fn === "rows") out.push(`df["${st.name}"] = df.groupby(keys, dropna=False)["${s.by[0]}"].transform("size").astype(float)`);
        else out.push(`df["${st.name}"] = ${pythonOf(st.tree, i.inTypes).series}.groupby(keys, dropna=False).transform("${st.fn}").astype(float)`);
      }
      return out;
    },
  },

  // --- merge: missing keys match missing keys, as in Stata and pandas ----------------------
  merge: {
    handles: () => true,
    doc: "Join two steps on key columns. `expect` is the relation the data must have: 1:1, m:1 (keys unique on the right) or 1:m (unique on the left). `keep`: left (all left rows), matched (rows found on both sides), all. Columns other than the keys must not be on both sides. A missing key matches a missing key, as in Stata and pandas; the check says how many there are.",
    params: { left: "step id", right: "step id", on: "[key columns]", expect: "1:1 | m:1 | 1:m", keep: "left | matched | all" },
    example: { id: "panel", kind: "merge", left: "firms", right: "company", on: ["gvkey"], expect: "m:1", keep: "matched" },
    shape(step) {
      const p = [];
      if (!cols(step.on)) p.push("`on` is a list of column names");
      if (!["1:1", "m:1", "1:m"].includes(step.expect)) p.push("`expect` is 1:1, m:1 or 1:m");
      if (!["left", "matched", "all"].includes(step.keep)) p.push("`keep` is left, matched or all");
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
      const keys = step.on.map(q).join(", ");
      const rep = async (id) => Number(await db.one(`select count(*) from (select 1 from ${view(id)} group by ${keys} having count(*) > 1)`));
      const [lRep, rRep] = [await rep(step.left), await rep(step.right)];
      const holds = lRep && rRep ? "m:m" : lRep ? "m:1" : rRep ? "1:m" : "1:1";
      const k = step.on.join(" × ");
      if ((step.expect === "1:1" || step.expect === "1:m") && lRep) r.problems.push(`expect = "${step.expect}" needs ${step.left} to have one row per ${k}, but ${fmt(lRep)} keys repeat there. The data are ${holds}`);
      if ((step.expect === "1:1" || step.expect === "m:1") && rRep) r.problems.push(`expect = "${step.expect}" needs ${step.right} to have one row per ${k}, but ${fmt(rRep)} keys repeat there. The data are ${holds}`);
      const missingKeys = Number(await db.one(`select count(*) from ${view(step.left)} where ${step.on.map((c) => (isText(L.types.get(c)) ? `coalesce(${q(c)}, '') = ''` : `${q(c)} is null`)).join(" or ")}`));
      if (missingKeys) r.warnings.push(`${fmt(missingKeys)} rows of ${step.left} have a missing key; they match rows of ${step.right} with a missing key, as Stata and pandas match them`);
      if (r.problems.length) return null;
      const on = step.on.map((c) => `l.${q(c)} is not distinct from r.${q(c)}`).join(" and ");
      const rightCols = [...R.types.keys()].filter((c) => !step.on.includes(c));
      const keyCols = step.on.map((c) => (step.keep === "all" ? `coalesce(l.${q(c)}, r.${q(c)}) as ${q(c)}` : `l.${q(c)}`));
      const leftCols = [...L.types.keys()].filter((c) => !step.on.includes(c)).map((c) => `l.${q(c)}`);
      const how = { left: "left join", matched: "join", all: "full join" }[step.keep];
      await db.exec(`create or replace view ${view(step.id)} as select ${[...keyCols, ...leftCols, ...rightCols.map((c) => `r.${q(c)}`)].join(", ")} from ${view(step.left)} l ${how} ${view(step.right)} r on ${on}`);
      const pairs = Number(await db.one(`select count(*) from ${view(step.left)} l join ${view(step.right)} r on ${on}`));
      const { types, rows } = await described(db, step.id);
      r.facts.push(`${fmt(L.rows)} rows of ${step.left}; ${fmt(pairs)} rows found on both sides; ${fmt(rows)} rows after`);
      if (!pairs) r.problems.push(`no row of ${step.left} matched ${step.right} on ${k}`);
      const text = [...types].filter(([, t]) => isText(t)).map(([c]) => c);
      return { types, rows, roles: L.roles ?? {}, pairs, text };
    },
    stata(s, i, use) {
      const keepOpt = { left: "master match", matched: "match", all: "master using match" }[s.keep];
      return [...use(s.left), `merge ${s.expect} ${s.on.join(" ")} using \`${s.right}', keep(${keepOpt})`, `assert _N == ${i.rows}`, `quietly count if _merge == 3`, `assert r(N) == ${i.pairs}`, `drop _merge`];
    },
    python(s, i) {
      const how = { left: "left", matched: "inner", all: "outer" }[s.keep];
      return [
        `df = d["${s.left}"].merge(d["${s.right}"], on=${pyList(s.on)}, how="${how}", validate="${s.expect}", indicator=True)`,
        `assert len(df) == ${i.rows}`,
        `assert (df["_merge"] == "both").sum() == ${i.pairs}`,
        `df = df.drop(columns="_merge")`,
        ...(i.text.length ? [`# Text as Stata has it after a merge: "" where a row found no match.`, `df[${pyList(i.text)}] = df[${pyList(i.text)}].fillna("")`] : []),
      ];
    },
  },
};
