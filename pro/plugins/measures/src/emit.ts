// A measure's code in Stata, SAS, R, Python and SQL, written from its
// formula so the five say the same thing, with the columns named as the
// user's own file names them.
//
// What the languages do differently is settled here, once:
//   - Division by zero gives a missing value. Stata does so itself; SAS is
//     kept from dividing; R, Python and SQL are given a missing divisor.
//   - The logarithm of zero or less is missing, the same ways.
//   - An earlier period is found by its period (the fiscal year less one,
//     the month two before), not by counting rows back: it is missing only
//     when the firm has no record of that period, whatever is missing between.
//   - Numbers are kept in double precision, which Stata has to be asked for.
// pro/measures/verify runs all but the Stata on real data and compares them.

import type { Dataset, Entry, Fit, Lang, Step, Table, Variant } from "./catalogue.ts";
import { columns, has, type Cmp, type Fn, type Node } from "./formula.ts";

/** What code is written for: a file of the user's, or no file in particular. */
export interface Target {
  /** The file's own name for each column, by its lower-case name. */
  names: Record<string, string>;
  /** The file, to load it; null for code about no file in particular. */
  path: string | null;
  /** Whether the table's filter is written: the file has the columns it reads, or there is no file. */
  filter: boolean;
  /** Whether one record a firm and period can be kept: the file has the column that says which, or there is no file. */
  latest: boolean;
}

export function target(table: Table, data?: Dataset, fit?: Fit): Target {
  if (!data || !fit) return { names: {}, path: null, filter: !!table.filter, latest: !!table.latest };
  return {
    names: fit.names,
    path: data.path.replace(/\\/g, "/"),
    filter: !!table.filter && table.filter.columns.every((c) => fit.names[c]),
    latest: !!table.latest && !!fit.names[table.latest.by],
  };
}

type Show = (n: Node, prec?: number) => string;
interface Hooks {
  col(name: string, lag: number): string;
  /** A division whose divisor may be zero; null to write it plainly. `atomic`: needs no brackets anywhere. */
  div(left: Node, right: Node, show: Show): { text: string; atomic: boolean } | null;
  /** A function; its text stands by itself, needing no brackets anywhere. */
  call(fn: Fn, args: Node[], show: Show): string;
  /** A comparison, missing where a side is; its text stands by itself too. */
  cmp(op: Cmp, left: Node, right: Node, show: Show): string;
}

const constant = (n: Node) => columns(n).length === 0;

/** Writes a tree with the brackets it needs. `prec`: 1 in a sum, 2 in a product, 3 after a minus sign, 4 where only one thing may stand. */
function printer(h: Hooks): Show {
  const wrap = (s: string, mine: number, prec: number) => (mine < prec ? `(${s})` : s);
  const show: Show = (n, prec = 0) => {
    switch (n.kind) {
      case "num":
        return n.text;
      case "col":
        return h.col(n.name, n.lag);
      case "neg":
        return wrap(`-${show(n.of, 3)}`, 3, prec);
      case "call":
        return h.call(n.fn, n.args, show);
      case "cmp":
        return h.cmp(n.op, n.left, n.right, show);
      case "bin": {
        if (n.op === "/" && !constant(n.right)) {
          const d = h.div(n.left, n.right, show);
          if (d) return d.atomic ? d.text : wrap(d.text, 2, prec);
        }
        const p = n.op === "+" || n.op === "-" ? 1 : 2;
        const right = show(n.right, n.op === "-" || n.op === "/" ? p + 1 : p);
        return wrap(`${show(n.left, p)} ${n.op} ${right}`, p, prec);
      }
    }
  };
  return show;
}

/** The lags of columns a step looks at, each once. */
const lagged = (s: Step) => columns(s.tree).filter((c) => c.lag > 0);

const PERIOD: Record<Table["period"], string> = { year: "year", month: "month" };

interface Ctx {
  table: Table;
  variant: Variant;
  /** A column's name as written: the file's own for a field, the step's for a step. */
  name(column: string): string;
  entity: string;
  time: string;
  /** The column whose latest record of a firm and period is kept first; null when that is not done. */
  latest: string | null;
}

function context(table: Table, variant: Variant, to: Target): Ctx {
  const name = (c: string) => to.names[c] ?? c;
  return { table, variant, name, entity: name(table.entity), time: name(table.time), latest: (variant.lags || variant.groups) && table.latest && to.latest ? name(table.latest.by) : null };
}

// Stata

function stata(c: Ctx): string[] {
  const out: string[] = [];
  const show = printer({
    col: (name, lag) => (lag ? `L${lag === 1 ? "" : lag}.${c.name(name)}` : c.name(name)),
    div: () => null,
    // A missing value is the largest number to Stata, and min() and max() pass it by: each is made missing here.
    call: (fn, a, show) => {
      const s = a.map((x) => show(x));
      if (fn === "coalesce") return `cond(missing(${s[0]}), ${s[1]}, ${s[0]})`;
      if (fn === "log") return `ln(${s[0]})`;
      if (fn === "abs") return `abs(${s[0]})`;
      if (fn === "if") return `cond(missing(${s[0]}), ., cond(${s[0]}, ${s[1]}, ${s[2]}))`;
      if (fn === "only") return `cond(missing(${s[1]}) | ${show(a[1], 4)} == 0, ., ${s[0]})`;
      if (fn === "floor") return `floor(${s[0]})`;
      return `cond(missing(${s[0]}, ${s[1]}), ., ${fn}(${s[0]}, ${s[1]}))`;
    },
    cmp: (op, l, r, show) => `cond(missing(${show(l)}, ${show(r)}), ., ${show(l, 2)} ${op} ${show(r, 2)})`,
  });
  const drop: string[] = [];
  if (c.latest) out.push(`* ${c.table.latest!.note}`, `bysort ${c.entity} ${c.time} (${c.latest}): keep if _n == _N`);
  // The sums within a group, before the data is set as a panel: sorting by the group would undo that.
  for (const s of c.variant.steps.filter((x) => x.within)) {
    out.push(
      `* The sum over the records of the same group and ${PERIOD[c.table.period]}; missing where the group is, or none has a value.`,
      `gen double _group = ${show(s.within!)}`,
      `gen double _of = ${show(s.tree)}`,
      `bysort _group ${c.time}: egen double ${s.name} = total(_of)`,
      `by _group ${c.time}: egen long _have = count(_of)`,
      `replace ${s.name} = . if missing(_group) | _have == 0`,
      `drop _group _of _have`,
    );
    if (s.label) out.push(`label variable ${s.name} "${s.label}"`);
  }
  if (c.variant.lags) {
    let id = c.entity;
    let t = c.time;
    if (c.table.entityText) {
      out.push(`egen long _firm = group(${c.entity})`);
      id = "_firm";
      drop.push(id);
    }
    if (c.table.period === "month") {
      out.push(`gen _month = mofd(${c.time})`);
      t = "_month";
      drop.push(t);
    }
    out.push(`xtset ${id} ${t}`);
  }
  for (const s of c.variant.steps.filter((x) => !x.within)) {
    out.push(`gen double ${s.name} = ${show(s.tree)}`);
    if (s.label) out.push(`label variable ${s.name} "${s.label}"`);
  }
  if (drop.length) out.push(`drop ${drop.join(" ")}`);
  return out;
}

// SAS

/** A name SAS takes (32 characters at most) for a lagged column. */
const sasLag = (name: string, lag: number) => `_l${lag}_${name}`.slice(0, 32);

function sas(c: Ctx, frame: string): string[] {
  const out: string[] = [];
  if (c.latest)
    out.push(`/* ${c.table.latest!.note} */`, `proc sort data=${frame};`, `  by ${c.entity} ${c.time} ${c.latest};`, `run;`, `data ${frame};`, `  set ${frame};`, `  by ${c.entity} ${c.time};`, `  if last.${c.time};`, `run;`);
  const sums = c.variant.steps.filter((x) => x.within);
  // Where the sums within a group go: before the sort the looking back needs, which their join would undo.
  const before = out.length;
  if (c.variant.lags && (sums.length || !c.latest)) out.push(`proc sort data=${frame};`, `  by ${c.entity} ${c.time};`, `run;`);
  const main = out.length;
  out.push(`data ${frame};`, `  set ${frame};`);
  const body: string[] = [];
  let made = 0;
  const hooks: Hooks = {
    col: (name, lag) => (lag ? sasLag(c.name(name), lag) : c.name(name)),
    // SAS writes a note and an error flag when it divides by zero, so it is kept from doing so.
    div: (l, r, show) => {
      const [left, right] = [show(l, 2), show(r)];
      const k = ++made;
      body.push(`_d${k} = ${right};`, `if _d${k} then _q${k} = ${left} / _d${k}; else _q${k} = .;`);
      return { text: `_q${k}`, atomic: true };
    },
    call: (fn, a, show) => {
      if (fn === "coalesce") return `coalesce(${show(a[0])}, ${show(a[1])})`;
      if (fn === "abs") return `abs(${show(a[0])})`;
      const k = ++made;
      if (fn === "log") {
        body.push(`_x${k} = ${show(a[0])};`, `if _x${k} > 0 then _g${k} = log(_x${k}); else _g${k} = .;`);
        return `_g${k}`;
      }
      // A missing value is the smallest number to SAS, and min() and max() pass it by: each is made missing here.
      const s = a.map((x) => show(x));
      if (fn === "floor") return `floor(${s[0]})`;
      if (fn === "if") body.push(`_i${k} = ${s[0]};`, `if missing(_i${k}) then _r${k} = .; else if _i${k} then _r${k} = ${s[1]}; else _r${k} = ${s[2]};`);
      else if (fn === "only") body.push(`_i${k} = ${s[1]};`, `if _i${k} then _r${k} = ${s[0]}; else _r${k} = .;`);
      else body.push(`_a${k} = ${s[0]};`, `_b${k} = ${s[1]};`, `if missing(_a${k}) or missing(_b${k}) then _r${k} = .; else _r${k} = ${fn}(_a${k}, _b${k});`);
      return `_r${k}`;
    },
    cmp: (op, l, r, show) => {
      const [left, right] = [show(l), show(r)];
      const k = ++made;
      const sasOp = op === "==" ? "=" : op === "!=" ? "ne" : op;
      body.push(`_a${k} = ${left};`, `_b${k} = ${right};`, `if missing(_a${k}) or missing(_b${k}) then _r${k} = .; else _r${k} = (_a${k} ${sasOp} _b${k});`);
      return `_r${k}`;
    },
  };
  const show = printer(hooks);
  let t = c.time;
  if (c.variant.lags && c.table.period === "month") {
    body.push(`_month = intck('month', '01jan1960'd, ${c.time});`);
    t = "_month";
  }
  // Each sum: the group and what is summed are made in a step of their own, summed by the group and period, and joined back.
  const pre: string[] = [];
  for (const s of sums) {
    const start = body.length;
    const [group, of] = [show(s.within!), show(s.tree)];
    const made0 = body.splice(start);
    pre.push(
      `/* The sum over the records of the same group and ${PERIOD[c.table.period]}; missing where the group is, or none has a value. */`,
      `data ${frame};`,
      `  set ${frame};`,
      ...made0.map((l) => `  ${l}`),
      `  _group = ${group};`,
      `  _of = ${of};`,
      `run;`,
      `proc sql;`,
      `  create table _sums as select _group, ${c.time}, sum(_of) as ${s.name} from ${frame} where _group is not null group by _group, ${c.time};`,
      `  create table _joined as select a.*, b.${s.name} from ${frame} as a left join _sums as b on a._group = b._group and a.${c.time} = b.${c.time};`,
      `quit;`,
      `data ${frame};`,
      `  set _joined;`,
      `  drop _:;`,
      ...(s.label ? [`  label ${s.name} = "${s.label}";`] : []),
      `run;`,
    );
  }
  const keyed = new Set<number>();
  const done = new Set<string>();
  for (const s of c.variant.steps.filter((x) => !x.within)) {
    // A column n periods earlier is, of the n rows before, the one of the same firm and that period:
    // the row n back only when no period between is missing. Each lag is taken on every row.
    for (const l of lagged(s)) {
      const v = sasLag(c.name(l.name), l.lag);
      if (done.has(v)) continue;
      done.add(v);
      for (let j = 1; j <= l.lag; j++) {
        if (keyed.has(j)) continue;
        keyed.add(j);
        const f = j === 1 ? "lag" : `lag${j}`;
        body.push(`_e${j} = ${f}(${c.entity});`, `_t${j} = ${f}(${t});`);
      }
      if (l.lag === 1) body.push(`${v} = lag(${c.name(l.name)});`, `if _e1 ne ${c.entity} or _t1 ne ${t} - 1 then ${v} = .;`);
      else {
        body.push(`${v} = .;`);
        for (let j = 1; j <= l.lag; j++) {
          const k = ++made;
          body.push(`_c${k} = ${j === 1 ? "lag" : `lag${j}`}(${c.name(l.name)});`, `if _e${j} = ${c.entity} and _t${j} = ${t} - ${l.lag} then ${v} = _c${k};`);
        }
      }
    }
    // A step that is one division is put straight into its variable.
    if (s.tree.kind === "bin" && s.tree.op === "/" && !constant(s.tree.right)) {
      const [left, right] = [show(s.tree.left, 2), show(s.tree.right)];
      const k = ++made;
      body.push(`_d${k} = ${right};`, `if _d${k} then ${s.name} = ${left} / _d${k}; else ${s.name} = .;`);
    } else body.push(`${s.name} = ${show(s.tree)};`);
    if (s.label) body.push(`label ${s.name} = "${s.label}";`);
  }
  if (body.length && (made || done.size || t !== c.time)) body.push(`drop _:;`);
  if (body.length) out.push(...body.map((l) => `  ${l}`), `run;`);
  else out.splice(main);
  out.splice(before, 0, ...pre);
  return out;
}

// R, with dplyr

const rName = (n: string) => (/^[A-Za-z.][A-Za-z0-9._]*$/.test(n) ? n : `\`${n}\``);

function r(c: Ctx): string[] {
  const out: string[] = [];
  const month = c.variant.lags && c.table.period === "month";
  const t = month ? ".month" : rName(c.time);
  const show = printer({
    col: (name, lag) => (lag ? `prev(${rName(c.name(name))}, ${t}${lag === 1 ? "" : `, ${lag}`})` : rName(c.name(name))),
    div: (l, r, show) => ({ text: `${show(l, 2)} / na_if(${show(r)}, 0)`, atomic: false }),
    call: (fn, a, show) => {
      const s = a.map((x) => show(x));
      if (fn === "coalesce") return `coalesce(${s[0]}, ${s[1]})`;
      if (fn === "log") return `log(positive(${s[0]}))`;
      if (fn === "abs") return `abs(${s[0]})`;
      if (fn === "if") return `if_else(${show(a[0], 4)} != 0, as.numeric(${s[1]}), as.numeric(${s[2]}))`;
      if (fn === "only") return `if_else(${show(a[1], 4)} != 0, as.numeric(${s[0]}), NA_real_)`;
      if (fn === "floor") return `floor(${s[0]})`;
      return `p${fn}(${s[0]}, ${s[1]})`;
    },
    cmp: (op, l, r, show) => `as.numeric(${show(l, 2)} ${op} ${show(r, 2)})`,
  });
  if (c.variant.steps.some((s) => has(s.tree, "log"))) out.push(`# Zero and less have no logarithm.`, `positive <- function(x) if_else(x > 0, x, NA)`);
  if (c.variant.lags) {
    out.push(`# The value n ${PERIOD[c.table.period]}s earlier; missing when that ${PERIOD[c.table.period]} is not there.`, `prev <- function(x, t, n = 1) x[match(t - n, t)]`);
  }
  const steps = c.variant.steps.filter((x) => !x.within).map((s) => `${s.name} = ${show(s.tree)}`);
  const sums = c.variant.steps.filter((x) => x.within);
  if (c.latest)
    out.push(`# ${c.table.latest!.note}`, `df <- df |>`, `  group_by(${rName(c.entity)}, ${rName(c.time)}) |>`, `  slice_max(${rName(c.latest)}, n = 1, with_ties = FALSE) |>`, `  ungroup()`);
  for (const s of sums)
    out.push(
      `# The sum over the records of the same group and ${PERIOD[c.table.period]}; missing where the group is, or none has a value.`,
      `df <- df |>`,
      `  group_by(.group = ${show(s.within!)}, ${rName(c.time)}) |>`,
      `  mutate(${s.name} = if (all(is.na(${show(s.tree)}))) NA_real_ else sum(${show(s.tree)}, na.rm = TRUE)) |>`,
      `  ungroup() |>`,
      `  mutate(${s.name} = if_else(is.na(.group), NA_real_, ${s.name})) |>`,
      `  select(-.group)`,
    );
  if (!steps.length) return out;
  out.push(`df <- df |>`);
  if (month) out.push(`  mutate(.month = as.integer(format(${rName(c.time)}, "%Y")) * 12L + as.integer(format(${rName(c.time)}, "%m"))) |>`);
  if (c.variant.lags) out.push(`  group_by(${rName(c.entity)}) |>`);
  out.push(`  mutate(`, ...steps.map((s, i) => `    ${s}${i < steps.length - 1 ? "," : ""}`), `  )${c.variant.lags ? " |>" : ""}`);
  if (c.variant.lags) out.push(month ? `  ungroup() |>` : `  ungroup()`);
  if (month) out.push(`  select(-.month)`);
  return out;
}

// Python, with pandas

function python(c: Ctx): string[] {
  const out: string[] = [];
  const q = (n: string) => JSON.stringify(n);
  const df = (n: string) => `df[${q(c.name(n))}]`;
  const show: Show = printer({
    col: (name, lag) => (lag ? `prev(${q(c.name(name))}${lag === 1 ? "" : `, ${lag}`})` : df(name)),
    div: (l, r, show) => ({ text: `${show(l, 2)} / ${show(r, 4)}.where(lambda s: s != 0)`, atomic: false }),
    call: (fn, a, show) => {
      if (fn === "coalesce") return `${show(a[0], 4)}.fillna(${show(a[1])})`;
      if (fn === "log") return `np.log(${show(a[0], 4)}.where(lambda s: s > 0))`;
      if (fn === "abs") return `${show(a[0], 4)}.abs()`;
      // A missing condition chooses neither: the result is missing there.
      if (fn === "if") return `pd.Series(np.where(${show(a[0], 4)} != 0, ${show(a[1])}, ${show(a[2])}), index=df.index).where(${show(a[0], 4)}.notna())`;
      if (fn === "only") return `(${show(a[0])} + 0 * ${show(a[1], 2)}).where(${show(a[1], 4)}.fillna(0) != 0)`;
      if (fn === "floor") return `np.floor(${show(a[0])})`;
      return `np.${fn === "min" ? "minimum" : "maximum"}(${show(a[0])}, ${show(a[1])})`;
    },
    // The difference is missing where a side is, and it is the difference that is compared with zero.
    cmp: (op, l, r, show) => `(${show(l, 1)} - ${show(r, 2)}).pipe(lambda d: (d ${op} 0).astype(float).where(d.notna()))`,
  });
  if (c.latest) out.push(`# ${c.table.latest!.note}`, `df = df.sort_values(${q(c.latest)}).drop_duplicates([${q(c.entity)}, ${q(c.time)}], keep="last")`);
  if (c.variant.lags) {
    const unit = PERIOD[c.table.period];
    out.push(
      `firm = df[${q(c.entity)}]`,
      c.table.period === "month" ? `period = df[${q(c.time)}].dt.year * 12 + df[${q(c.time)}].dt.month` : `period = df[${q(c.time)}]`,
      ``,
      `def prev(column, n=1):`,
      `    """The column n ${unit}s earlier; missing when that ${unit} is not there."""`,
      `    values = pd.Series(df[column].to_numpy(), index=pd.MultiIndex.from_arrays([firm, period]))`,
      `    return pd.Series(values.reindex(pd.MultiIndex.from_arrays([firm, period - n])).to_numpy(), index=df.index)`,
      ``,
    );
  }
  for (const s of c.variant.steps)
    if (s.within)
      out.push(
        `# The sum over the records of the same group and ${PERIOD[c.table.period]}; missing where the group is, or none has a value.`,
        `df[${q(s.name)}] = (${show(s.tree)}).groupby([${show(s.within)}, df[${q(c.time)}]]).transform("sum", min_count=1)`,
      );
    else out.push(`df[${q(s.name)}] = ${show(s.tree)}`);
  return out;
}

// SQL, as DuckDB and frds's own Query read it

function sql(c: Ctx, from: string, where: string | null): string[] {
  const id = (n: string) => `"${n.replace(/"/g, '""')}"`;
  const t = c.table.period === "month" ? `(year(${id(c.time)}) * 12 + month(${id(c.time)}))` : id(c.time);
  // A window that holds the one row n periods earlier, if it is there: by the period, not by rows.
  let windows = new Set<number>();
  const show = printer({
    col: (name, lag) => {
      if (!lag) return id(c.name(name));
      windows.add(lag);
      return `first_value(${id(c.name(name))}) over back${lag}`;
    },
    div: (l, r, show) => ({ text: `${show(l, 2)} / nullif(${show(r)}, 0)`, atomic: false }),
    call: (fn, a, show) => {
      const s = a.map((x) => show(x));
      if (fn === "coalesce") return `coalesce(${s[0]}, ${s[1]})`;
      if (fn === "log") return `(case when ${s[0]} > 0 then ln(${s[0]}) end)`;
      if (fn === "abs") return `abs(${s[0]})`;
      if (fn === "if") return `(case when ${show(a[0], 4)} <> 0 then ${s[1]} when ${show(a[0], 4)} = 0 then ${s[2]} end)`;
      if (fn === "only") return `(case when ${show(a[1], 4)} <> 0 then ${s[0]} end)`;
      if (fn === "floor") return `floor(${s[0]})`;
      // least() and greatest() pass a missing value by.
      return `(case when ${show(a[0], 4)} is not null and ${show(a[1], 4)} is not null then ${fn === "min" ? "least" : "greatest"}(${s[0]}, ${s[1]}) end)`;
    },
    cmp: (op, l, r, show) => `cast(${show(l, 2)} ${op === "==" ? "=" : op === "!=" ? "<>" : op} ${show(r, 2)} as integer)`,
  });
  // Each step reads the one before; the first reads the file, or its records kept.
  const blocks: { name: string; lines: string[] }[] = [];
  let source = from;
  if (c.latest) {
    blocks.push({
      name: "records",
      lines: [`select *`, `from ${from}`, ...(where ? [`where ${where}`] : []), `qualify row_number() over (partition by ${id(c.entity)}, ${id(c.time)} order by ${id(c.latest)} desc) = 1`],
    });
    source = "records";
    where = null;
  }
  const steps = c.variant.steps;
  let last: string[] = [];
  steps.forEach((s, i) => {
    windows = new Set();
    // A sum within a group: over the rows of the same group and period, where the group is known.
    const value = s.within ? `case when ${show(s.within)} is not null then sum(${show(s.tree)}) over (partition by ${show(s.within)}, ${id(c.time)}) end` : show(s.tree);
    const lines = [`select *, ${value} as ${id(s.name)}`, `from ${source}`];
    if (where) lines.push(`where ${where}`);
    where = null;
    const named = [...windows].sort((a, b) => a - b).map((n) => `back${n} as (partition by ${id(c.entity)} order by ${t} range between ${n} preceding and ${n} preceding)`);
    if (named.length) lines.push(`window ${named.join(", ")}`);
    if (i === steps.length - 1) last = lines;
    else {
      blocks.push({ name: `step${i + 1}`, lines });
      source = `step${i + 1}`;
    }
  });
  const out: string[] = [];
  blocks.forEach((b, i) => out.push(`${i === 0 ? "with" : "    "} ${b.name} as (`, ...b.lines.map((l) => `  ${l}`), `)${i < blocks.length - 1 ? "," : ""}`));
  return [...out, ...last];
}

// The whole of it: what it is, the file loaded, the records kept, the measure.

const COMMENT: Record<Lang, (s: string) => string> = {
  stata: (s) => `* ${s}`,
  sas: (s) => `/* ${s} */`,
  r: (s) => `# ${s}`,
  python: (s) => `# ${s}`,
  sql: (s) => `-- ${s}`,
};

const ext = (path: string) => (path.split("/").pop() ?? "").split(".").pop()!.toLowerCase();
const stem = (path: string) => (path.split("/").pop() ?? "").replace(/\.[^.]*$/, "");
const folder = (path: string) => path.split("/").slice(0, -1).join("/");

/**
 * The lines that load a file, or say it has to be loaded another way; and
 * for SAS, what the data is then called. A CSV has no types, so its `dates`
 * are read as dates and its `texts` (a firm's code with leading zeros) as
 * text, in the languages that would guess otherwise.
 */
function load(lang: Lang, path: string, frame: string, dates: string[], texts: string[], numbers: string[] = []): { lines: string[]; from: string } {
  const e = ext(path);
  const note = (how: string) => [COMMENT[lang](how)];
  const q = (n: string) => JSON.stringify(n);
  switch (lang) {
    case "stata":
      if (e === "dta") return { lines: [`use "${path}", clear`], from: frame };
      if (e === "sas7bdat") return { lines: [`import sas using "${path}", clear`], from: frame };
      if (e === "csv")
        return {
          lines: [
            // Stata would put the names in lower case, and reads a date as text.
            `import delimited "${path}", clear case(preserve)`,
            ...dates.flatMap((d) => [`* A date in a CSV is read as text: this takes it as year-month-day.`, `gen _date = date(${d}, "YMD")`, `drop ${d}`, `rename _date ${d}`, `format ${d} %td`]),
          ],
          from: frame,
        };
      if (e === "xlsx" || e === "xls") return { lines: [`import excel "${path}", firstrow clear`], from: frame };
      return { lines: note(`Load ${path} first: Stata does not read this kind of file itself.`), from: frame };
    case "sas":
      if (e === "sas7bdat") return { lines: [`libname src "${folder(path)}" access=readonly;`], from: `src.${stem(path)}` };
      if (e === "csv") return { lines: [`proc import datafile="${path}" out=${frame} dbms=csv replace;`, `  guessingrows=max;`, `run;`], from: frame };
      if (e === "dta" || e === "xlsx") return { lines: [`proc import datafile="${path}" out=${frame} dbms=${e} replace;`, `run;`], from: frame };
      return { lines: note(`Load ${path} into ${frame} first: SAS does not read this kind of file itself.`), from: frame };
    case "r":
      if (e === "dta") return { lines: [`df <- haven::read_dta("${path}")`], from: "df" };
      if (e === "sas7bdat") return { lines: [`df <- haven::read_sas("${path}")`], from: "df" };
      if (e === "sav") return { lines: [`df <- haven::read_sav("${path}")`], from: "df" };
      if (e === "csv") {
        const types = [...texts.map((c) => `${rName(c)} = readr::col_character()`), ...dates.map((c) => `${rName(c)} = readr::col_date()`)];
        return { lines: [`df <- readr::read_csv("${path}"${types.length ? `, col_types = readr::cols(${types.join(", ")})` : ""})`], from: "df" };
      }
      if (e === "parquet") return { lines: [`df <- arrow::read_parquet("${path}")`], from: "df" };
      if (e === "feather" || e === "arrow") return { lines: [`df <- arrow::read_feather("${path}")`], from: "df" };
      if (e === "rds") return { lines: [`df <- readRDS("${path}")`], from: "df" };
      return { lines: note(`Load ${path} into df first.`), from: "df" };
    case "python":
      if (e === "dta") return { lines: [`df = pd.read_stata("${path}")`], from: "df" };
      if (e === "sas7bdat") return { lines: [`df = pd.read_sas("${path}", encoding="latin-1")`], from: "df" };
      if (e === "csv") {
        const types = [...(texts.length ? [`dtype={${texts.map((c) => `${q(c)}: str`).join(", ")}}`] : []), ...(dates.length ? [`parse_dates=[${dates.map(q).join(", ")}]`] : [])];
        return { lines: [`df = pd.read_csv("${path}"${types.map((t) => `, ${t}`).join("")})`], from: "df" };
      }
      if (e === "parquet") return { lines: [`df = pd.read_parquet("${path}")`], from: "df" };
      if (e === "feather" || e === "arrow") return { lines: [`df = pd.read_feather("${path}")`], from: "df" };
      return { lines: [`# Load ${path} into df first.`], from: "df" };
    case "sql": {
      const file = `'${path.replace(/'/g, "''")}'`;
      // A CSV column with no value in any row is taken for text, which a number cannot then stand in for: the numbers are said to be numbers.
      if (ext(path) === "csv" && numbers.length) return { lines: [], from: `read_csv(${file}, types={${numbers.map((n) => `'${n.replace(/'/g, "''")}': 'DOUBLE'`).join(", ")}})` };
      return { lines: [], from: file };
    }
  }
}

/** Text with `{field}` put as the file's own name for the field. */
const named = (text: string, names: Record<string, string>) => text.replace(/\{([a-z_][a-z0-9_]*)\}/g, (_, f: string) => names[f] ?? f);

/** The code for a measure in a language, for a file or for none in particular. */
export function write(entry: Entry, variant: Variant, table: Table, lang: Lang, to: Target): string {
  const c = context(table, variant, to);
  const say = COMMENT[lang];
  const out: string[] = [say(`${entry.name}${variant.id === "standard" ? "" : `: ${variant.name}`}`), say(`From ${table.name}. Written by frds Measures.`)];
  // What a file with no types of its own has to be told: the dates the code reckons with, and codes that are text.
  const used = (fields: string[]) => fields.filter((f) => variant.fields.includes(f)).map((f) => to.names[f] ?? f);
  const dates = [...(table.period === "month" ? [c.time] : []), ...(c.latest ? [c.latest] : []), ...used(table.dates)];
  const texts = [...(table.entityText && to.names[table.entity] ? [c.entity] : []), ...used(table.texts)];
  // The fields that are numbers, as the file names them: all but its dates, its codes and the firm's code.
  const other = new Set([...table.dates, ...table.texts, ...(table.entityText ? [table.entity] : []), ...(table.period === "month" ? [table.time] : []), ...(table.latest ? [table.latest.by] : [])]);
  const numbers = variant.fields.filter((f) => table.fields[f] && !other.has(f) && to.names[f]).map((f) => to.names[f]);
  const loaded = to.path ? load(lang, to.path, table.frame, dates, texts, numbers) : { lines: [], from: lang === "sql" || lang === "sas" ? table.frame : "df" };
  const keep = to.filter && table.filter ? named(table.filter.code[lang], to.names) : null;
  const why = keep && table.filter!.note ? say(table.filter!.note) : null;
  const parts = variant.steps.flatMap((s) => (s.within ? [s.tree, s.within] : [s.tree]));
  const logs = parts.some((n) => has(n, "log") || has(n, "choice"));
  const frames = parts.some((n) => has(n, "choice"));
  // A recipe's own code, with the file's names for its columns.
  const recipe = (extra: Record<string, string> = {}) => named(entry.code[lang] ?? "", { ...to.names, ...extra }).split("\n");

  if (lang === "sql") {
    if (why) out.push(why);
    out.push(...(entry.kind === "recipe" ? recipe({ source: loaded.from, where: keep ? `where ${keep}` : "" }).filter((l) => l.trim()) : sql(c, loaded.from, keep)));
    return out.join("\n");
  }
  if (lang === "sas") {
    out.push(...loaded.lines);
    // The file is read into a work dataset, with the records kept, and left as it is.
    if (loaded.from !== table.frame || keep) {
      if (why) out.push(why);
      out.push(`data ${table.frame};`, `  set ${loaded.from};`, ...(keep ? [`  where ${keep};`] : []), `run;`);
    }
    out.push(...(entry.kind === "recipe" ? recipe({ data: table.frame }) : sas(c, table.frame)));
    return out.join("\n");
  }
  if (lang === "r") out.push(`library(dplyr)`);
  if (lang === "python" && logs) out.push(`import numpy as np`);
  if (lang === "python" && (to.path || variant.lags || frames)) out.push(`import pandas as pd`);
  out.push(...loaded.lines);
  if (keep) {
    if (why) out.push(why);
    out.push(lang === "stata" ? `keep if ${keep}` : lang === "r" ? `df <- df |> filter(${keep})` : `df = df[${keep}].copy()`);
  }
  if (lang !== "stata" && (loaded.lines.length || keep)) out.push(``);
  out.push(...(entry.kind === "recipe" ? recipe() : lang === "stata" ? stata(c) : lang === "r" ? r(c) : python(c)));
  return out.join("\n");
}

/**
 * A mark of an entry's code as it is written now, in every language and
 * variant: the record of a run on real data (pro/measures/verified.json)
 * holds for this code and no other.
 */
export function stamp(entry: Entry, table: Table): string {
  const all = entry.variants.flatMap((v) => (["stata", "sas", "r", "python", "sql"] as Lang[]).map((l) => write(entry, v, table, l, target(table)))).join("\n\u0000");
  let [a, b] = [0x811c9dc5, 0x01000193];
  for (let i = 0; i < all.length; i++) {
    const ch = all.charCodeAt(i);
    a = Math.imul(a ^ ch, 0x01000193);
    b = Math.imul(b + ch, 0x85ebca6b) ^ (b >>> 13);
  }
  return (a >>> 0).toString(16).padStart(8, "0") + (b >>> 0).toString(16).padStart(8, "0");
}
