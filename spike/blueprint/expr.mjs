// The study's expression language: one language for which rows to keep, new
// columns, and the statistics of groups, written the same way in DuckDB (for
// the checks), Stata and Python.
//
//   curcd == "USD"
//   inrange(year(datadate), 2010, 2019) and at != missing
//   if(dvc > 0, dvc / at, missing)
//   contains(conm, "Bank", "Bancorp", "Trust")
//
// What it means, in every language:
//   - Text is never missing: a missing text is "" (as Stata has it), so
//     country != "USA" holds where the country is blank.
//   - A comparison, `and`, `or`, `not`, inrange, contains and missing() give
//     1 or 0. A comparison with a missing number is 0 (false). In `and`, `or`,
//     `not` and if(), a missing number counts as false.
//   - Arithmetic keeps missing values missing; division by zero and the log
//     of zero or less are missing; min and max of a missing value are missing.
//   - month(d) is Stata's monthly date (months since January 1960), and
//     ym(2020, 3) the same for a given year and month, so month windows
//     compare as numbers.
//
// Three kinds of function:
//   - row-wise: log, abs, floor, min(a, b), max(a, b), if, coalesce, year,
//     month, ym, inrange, contains, lower, trim, missing;
//   - group functions, over the rows of a group (derive's `by`, or all rows):
//     count(), count(x), sum, mean, median, min(x), max(x), sd, and
//     winsor(x, low, high), x with values beyond its low and high quantiles
//     set to them (Stata's default quantile, worked out exactly);
//   - panel functions, over the data's entity and time (its roles): lag(x, n)
//     and lead(x, n), the value n periods away, by period and not by row,
//     missing where that period has no row.
//   - ordered functions, over the rows of each group in derive's `order`:
//     previous(x) (the row before's value), cumsum(x) (missing counting as
//     0), cummax(x) (the largest so far);
//   - and: rank(x), a group function (average ranks among the rows with a
//     value, 1 the smallest), days(d) (days since 1 January 1960, as Stata
//     counts them), ymd(y, m, d) (the same for a given day), number(x) (text
//     as a number, missing where it is not one), inlist(x, a, b, ...) (x is
//     one of them), upper(x).
// Group, panel and ordered functions are computed into a temporary column
// first (`hoist`), so they may sit inside a larger expression: x - mean(x).
// min and max are row-wise with two arguments, group functions with one.
//
// Each function says the version of the blueprint language it arrived in.

const FUNCS = {
  log: [1], abs: [1], floor: [1], min: [1, 2], max: [1, 2], if: [3], coalesce: [2],
  year: [1], month: [1], ym: [2], inrange: [3], contains: [2, 99], lower: [1], trim: [1], missing: [1],
  count: [0, 1], sum: [1], mean: [1], median: [1], sd: [1], winsor: [3], lag: [1, 2], lead: [1, 2],
  rank: [1], previous: [1], cumsum: [1], cummax: [1], days: [1], ymd: [3], number: [1], inlist: [2, 99], upper: [1],
};
/** The version of the blueprint language each function arrived in. */
export const SINCE = Object.fromEntries(Object.keys(FUNCS).map((f) => [f, ["count", "sum", "mean", "median", "sd", "winsor", "lag", "lead", "rank", "previous", "cumsum", "cummax", "days", "ymd", "number", "inlist", "upper"].includes(f) ? 1 : 0]));

const GROUP = new Set(["count", "sum", "mean", "median", "sd", "winsor", "min", "max", "rank"]);
const PANEL = new Set(["lag", "lead"]);
export const ORDERED = new Set(["previous", "cumsum", "cummax"]);
/** Every function, for a reference: its numbers of arguments, the version it arrived in, and what rows it is computed over. */
export const FUNCTIONS = Object.fromEntries(
  Object.entries(FUNCS).map(([f, args]) => [f, { args, since: SINCE[f], kind: PANEL.has(f) ? "panel" : ORDERED.has(f) ? "ordered" : GROUP.has(f) ? (f === "min" || f === "max" ? "row or group" : "group") : "row" }]),
);
/** "group", "panel", "ordered" or null: whether a call is computed over rows other than its own. */
export function special(x) {
  if (x?.k !== "call") return null;
  if (PANEL.has(x.fn)) return "panel";
  if (ORDERED.has(x.fn)) return "ordered";
  if (GROUP.has(x.fn) && !((x.fn === "min" || x.fn === "max") && x.args.length === 2)) return "group";
  return null;
}

/**
 * The expression with each group and panel call replaced by a temporary
 * column, innermost first: { tree, calls }, each call { temp, fn, kind,
 * args } (its arguments with their own calls already replaced). `next`
 * numbers the temporaries across a step.
 */
export function hoist(tree, next) {
  const calls = [];
  const walk = (x) => {
    if (!x || typeof x !== "object") return x;
    const y = { ...x };
    if (y.a) y.a = walk(y.a);
    if (y.b) y.b = walk(y.b);
    if (y.parts) y.parts = y.parts.map(walk);
    if (y.args) y.args = y.args.map(walk);
    const kind = special(y);
    if (!kind) return y;
    const temp = `_w${next()}`;
    calls.push({ temp, fn: y.fn, kind, args: y.args });
    return { k: "col", name: temp };
  };
  return { tree: walk(tree), calls };
}

export function parseExpr(text) {
  const toks = [];
  const re = /\s*(?:(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\.\d+)|"([^"]*)"|'([^']*)'|(==|!=|>=|<=|[-+*/(),<>])|([A-Za-z_][A-Za-z0-9_]*))/y;
  let at = 0;
  while (at < text.length) {
    if (/^\s*$/.test(text.slice(at))) break;
    re.lastIndex = at;
    const m = re.exec(text);
    if (!m) throw new Error(`cannot read "${text.slice(at).trim().slice(0, 16)}"`);
    at = re.lastIndex;
    if (m[1] !== undefined) toks.push({ t: "num", v: m[1] });
    else if (m[2] !== undefined || m[3] !== undefined) toks.push({ t: "str", v: m[2] ?? m[3] });
    else if (m[4]) toks.push({ t: "op", v: m[4] });
    else toks.push({ t: "name", v: m[5] });
  }
  let i = 0;
  const peek = (v) => toks[i] && (toks[i].v === v || (toks[i].t === "name" && toks[i].v.toLowerCase() === v));
  const eat = (v) => {
    if (!peek(v)) throw new Error(`expected ${v}${toks[i] ? ` at "${toks[i].v}"` : " at the end"}`);
    i++;
  };
  const or = () => {
    const parts = [and()];
    while (peek("or")) (i++, parts.push(and()));
    return parts.length > 1 ? { k: "or", parts } : parts[0];
  };
  const and = () => {
    const parts = [not()];
    while (peek("and")) (i++, parts.push(not()));
    return parts.length > 1 ? { k: "and", parts } : parts[0];
  };
  const not = () => (peek("not") ? (i++, { k: "not", a: not() }) : cmp());
  const cmp = () => {
    const a = sum();
    const op = toks[i];
    if (op?.t === "op" && ["==", "!=", ">", ">=", "<", "<="].includes(op.v)) {
      i++;
      const b = sum();
      return { k: "cmp", op: op.v, a, b };
    }
    return a;
  };
  const sum = () => {
    let a = prod();
    while (toks[i]?.t === "op" && (toks[i].v === "+" || toks[i].v === "-")) {
      const op = toks[i++].v;
      a = { k: "bin", op, a, b: prod() };
    }
    return a;
  };
  const prod = () => {
    let a = unary();
    while (toks[i]?.t === "op" && (toks[i].v === "*" || toks[i].v === "/")) {
      const op = toks[i++].v;
      a = { k: "bin", op, a, b: unary() };
    }
    return a;
  };
  const unary = () => (toks[i]?.v === "-" && toks[i].t === "op" ? (i++, { k: "neg", a: unary() }) : atom());
  const atom = () => {
    const k = toks[i++];
    if (!k) throw new Error("the expression ends too soon");
    if (k.t === "num") return { k: "num", v: k.v };
    if (k.t === "str") return { k: "str", v: k.v };
    if (k.t === "op" && k.v === "(") {
      const e = or();
      eat(")");
      return e;
    }
    if (k.t === "name") {
      const name = k.v.toLowerCase();
      if (name === "missing" && !(toks[i]?.v === "(")) return { k: "missing" };
      if (toks[i]?.v === "(") {
        if (!FUNCS[name]) throw new Error(`no function ${k.v} (there are ${Object.keys(FUNCS).join(", ")})`);
        i++;
        const args = [];
        if (toks[i]?.v !== ")") {
          args.push(or());
          while (toks[i]?.v === ",") (i++, args.push(or()));
        }
        eat(")");
        const [lo, hi = lo] = FUNCS[name];
        if (args.length < lo || args.length > hi) throw new Error(`${name} takes ${lo === hi ? lo : `${lo} or more`} argument${lo === 1 && hi === 1 ? "" : "s"}`);
        if (name === "ym" && !args.every((a) => a.k === "num")) throw new Error("ym takes a year and a month, as numbers");
        if (name === "contains" && !args.slice(1).every((a) => a.k === "str")) throw new Error("contains takes a text and the words to look for, in quotes");
        if ((name === "lag" || name === "lead") && args[1] && !(args[1].k === "num" && /^[1-9]\d*$/.test(args[1].v))) throw new Error(`${name}(x, n) takes n as a whole number of periods, 1 or more`);
        if (name === "winsor" && !args.slice(1).every((a) => a.k === "num" && Number(a.v) > 0 && Number(a.v) < 1 && Math.abs(Number(a.v) * 10000 - Math.round(Number(a.v) * 10000)) < 1e-9)) throw new Error("winsor(x, low, high) takes low and high as fractions between 0 and 1, to a hundredth of a percent (0.01 for the 1st percentile)");
        if (name === "winsor" && Number(args[1].v) >= Number(args[2].v)) throw new Error("winsor(x, low, high): low comes first");
        if (name === "ymd" && !args.every((a) => a.k === "num")) throw new Error("ymd takes a year, a month and a day, as numbers");
        if (name === "inlist" && !args.slice(1).every((a) => a.k === "str" || a.k === "num")) throw new Error("inlist(x, a, b, ...) takes the values to look for as numbers or texts in quotes");
        return { k: "call", fn: name, args };
      }
      return { k: "col", name: k.v };
    }
    throw new Error(`unexpected "${k.v}"`);
  };
  const tree = or();
  if (i !== toks.length) throw new Error(`something is left over at "${toks[i].v}"`);
  return tree;
}

/** The columns an expression reads. */
export function exprColumns(n, into = new Set()) {
  if (n.k === "col") into.add(n.name);
  for (const c of [n.a, n.b, ...(n.parts ?? []), ...(n.args ?? [])]) if (c) exprColumns(c, into);
  return into;
}

const kindOf = (t) => (/VARCHAR|STRING/i.test(t ?? "") ? "text" : /DATE|TIMESTAMP/i.test(t ?? "") ? "date" : "number");
const LOGICAL = new Set(["cmp", "and", "or", "not"]);
const isLogical = (n) => LOGICAL.has(n.k) || (n.k === "call" && ["inrange", "contains", "missing", "inlist"].includes(n.fn));
/** A month as Stata numbers it: months since January 1960. */
const ymValue = (n) => (Number(n.args[0].v) - 1960) * 12 + Number(n.args[1].v) - 1;
/** A day as Stata numbers it: days since 1 January 1960. */
const ymdValue = (n) => (Date.UTC(Number(n.args[0].v), Number(n.args[1].v) - 1, Number(n.args[2].v)) - Date.UTC(1960, 0, 1)) / 86400000;

/** The type of an expression ("number", "text" or "date") and what is wrong with it, given the input's columns and their DuckDB types. */
export function typeOf(n, types) {
  const problems = [];
  const walk = (x) => {
    switch (x.k) {
      case "num":
        return "number";
      case "str":
        return "text";
      case "missing":
        return "missing";
      case "col":
        if (!types.has(x.name)) {
          problems.push(`no column ${x.name}`);
          return "number";
        }
        return kindOf(types.get(x.name));
      case "neg":
      case "bin": {
        const kinds = [x.a, x.b].filter(Boolean).map(walk);
        if (kinds.some((t) => t === "text" || t === "date")) problems.push(`arithmetic on ${kinds.includes("text") ? "text" : "a date"}: use year() or month() for a date`);
        return "number";
      }
      case "cmp": {
        const [a, b] = [walk(x.a), walk(x.b)];
        if (a !== "missing" && b !== "missing" && a !== b && !(a === "date" && b === "number") && !(a === "number" && b === "date")) problems.push(`compares ${a} with ${b}`);
        if ((a === "missing" || b === "missing") && !["==", "!="].includes(x.op)) problems.push("missing is compared with == or !=");
        return "number";
      }
      case "and":
      case "or":
        x.parts.forEach(walk);
        return "number";
      case "not":
        walk(x.a);
        return "number";
      case "call": {
        const kinds = x.args.map(walk);
        switch (x.fn) {
          case "year":
          case "month":
            if (kinds[0] !== "date") problems.push(`${x.fn}() takes a date`);
            return "number";
          case "lower":
          case "upper":
          case "trim":
            if (kinds[0] !== "text") problems.push(`${x.fn}() takes text`);
            return "text";
          case "days":
            if (kinds[0] !== "date") problems.push("days() takes a date");
            return "number";
          case "number":
            if (kinds[0] !== "text") problems.push("number() takes text");
            return "number";
          case "inlist":
            if (x.args.slice(1).some((a) => (a.k === "str") !== (kinds[0] === "text"))) problems.push(`inlist() looks for ${kinds[0] === "text" ? "texts" : "numbers"} in ${kinds[0] === "text" ? "a text" : "a number"}`);
            return "number";
          case "ymd":
            return "number";
          case "contains":
            if (kinds[0] !== "text") problems.push("contains() looks in text");
            return "number";
          case "if":
            return kinds[1] === "missing" ? kinds[2] : kinds[1];
          case "coalesce":
            return kinds[0] === "missing" ? kinds[1] : kinds[0];
          case "missing":
          case "ym":
          case "inrange":
            return "number";
          case "count":
            return "number";
          default:
            if (kinds.some((t) => t === "text")) problems.push(`${x.fn}() takes numbers`);
            return "number";
        }
      }
    }
    return "number";
  };
  const type = walk(n);
  return { type: type === "missing" ? "number" : type, problems };
}

// --- DuckDB -------------------------------------------------------------------------

const qi = (c) => `"${c.replace(/"/g, '""')}"`;
const ql = (s) => `'${s.replace(/'/g, "''")}'`;

export function sqlOf(n, types, alias = "") {
  const kind = (x) => typeOf(x, types).type;
  const col = (c) => `${alias}${qi(c)}`;
  const truth = (x) => (isLogical(x) ? `(${s(x)} = 1)` : `(coalesce(${s(x)}, 0) <> 0)`);
  const s = (x) => {
    switch (x.k) {
      case "num":
        return `${x.v}::DOUBLE`;
      case "str":
        return ql(x.v);
      case "missing":
        return "NULL";
      case "col":
        return kind(x) === "text" ? `coalesce(${col(x.name)}, '')` : col(x.name);
      case "neg":
        return `(-${s(x.a)})`;
      case "bin":
        return x.op === "/" ? `(${s(x.a)} / nullif(${s(x.b)}, 0))` : `(${s(x.a)} ${x.op} ${s(x.b)})`;
      case "cmp": {
        if (x.a.k === "missing" || x.b.k === "missing") {
          const v = x.a.k === "missing" ? x.b : x.a;
          const isMissing = kind(v) === "text" ? `(${s(v)} = '')` : `(${s(v)} IS NULL)`;
          return `(CASE WHEN ${isMissing} THEN ${x.op === "==" ? 1 : 0} ELSE ${x.op === "==" ? 0 : 1} END)::DOUBLE`;
        }
        const op = { "==": "=", "!=": "<>" }[x.op] ?? x.op;
        if (kind(x.a) === "text") return `(CASE WHEN ${s(x.a)} ${op} ${s(x.b)} THEN 1 ELSE 0 END)::DOUBLE`;
        return `(CASE WHEN ${s(x.a)} IS NULL OR ${s(x.b)} IS NULL THEN 0 WHEN ${s(x.a)} ${op} ${s(x.b)} THEN 1 ELSE 0 END)::DOUBLE`;
      }
      case "and":
      case "or":
        return `(CASE WHEN ${x.parts.map(truth).join(` ${x.k.toUpperCase()} `)} THEN 1 ELSE 0 END)::DOUBLE`;
      case "not":
        return `(CASE WHEN ${truth(x.a)} THEN 0 ELSE 1 END)::DOUBLE`;
      case "call": {
        const a = x.args;
        switch (x.fn) {
          case "log":
            return `(CASE WHEN ${s(a[0])} > 0 THEN ln(${s(a[0])}) END)`;
          case "abs":
            return `abs(${s(a[0])})`;
          case "floor":
            return `floor(${s(a[0])})`;
          case "min":
          case "max":
            return `(CASE WHEN ${s(a[0])} IS NULL OR ${s(a[1])} IS NULL THEN NULL ELSE ${x.fn === "min" ? "least" : "greatest"}(${s(a[0])}, ${s(a[1])}) END)`;
          case "if":
            return `(CASE WHEN ${truth(a[0])} THEN ${s(a[1])} ELSE ${s(a[2])} END)`;
          case "coalesce":
            return `coalesce(${s(a[0])}, ${s(a[1])})`;
          case "year":
            return `year(${s(a[0])})::DOUBLE`;
          case "month":
            return `((year(${s(a[0])}) - 1960) * 12 + month(${s(a[0])}) - 1)::DOUBLE`;
          case "ym":
            return `${ymValue(x)}::DOUBLE`;
          case "inrange":
            return `(CASE WHEN ${s(a[0])} IS NULL THEN 0 WHEN ${s(a[0])} >= ${s(a[1])} AND ${s(a[0])} <= ${s(a[2])} THEN 1 ELSE 0 END)::DOUBLE`;
          case "contains":
            return `(CASE WHEN ${a.slice(1).map((w) => `contains(lower(${s(a[0])}), ${ql(w.v.toLowerCase())})`).join(" OR ")} THEN 1 ELSE 0 END)::DOUBLE`;
          case "lower":
            return `lower(${s(a[0])})`;
          case "upper":
            return `upper(${s(a[0])})`;
          case "trim":
            return `trim(${s(a[0])})`;
          case "missing":
            return kind(a[0]) === "text" ? `(CASE WHEN ${s(a[0])} = '' THEN 1 ELSE 0 END)::DOUBLE` : `(CASE WHEN ${s(a[0])} IS NULL THEN 1 ELSE 0 END)::DOUBLE`;
          case "days":
            return `date_diff('day', DATE '1960-01-01', (${s(a[0])})::DATE)::DOUBLE`;
          case "ymd":
            return `${ymdValue(x)}::DOUBLE`;
          case "number":
            return `try_cast(trim(${s(a[0])}) AS DOUBLE)`;
          case "inlist":
            return `(CASE WHEN ${s(a[0])} IN (${a.slice(1).map(s).join(", ")}) THEN 1 ELSE 0 END)::DOUBLE`;
        }
      }
    }
    throw new Error(`cannot write ${x.k}`);
  };
  return s(n);
}

/** True where the expression holds, for a WHERE clause. */
export const sqlTruth = (n, types, alias = "") => (isLogical(n) ? `(${sqlOf(n, types, alias)} = 1)` : `(coalesce(${sqlOf(n, types, alias)}, 0) <> 0)`);

// --- Stata --------------------------------------------------------------------------

export function stataOf(n, types) {
  const kind = (x) => typeOf(x, types).type;
  const constant = (x) => x.k === "num" || x.k === "str" || (x.k === "call" && (x.fn === "ym" || x.fn === "ymd"));
  const truth = (x) => (isLogical(x) ? s(x) : `(!missing(${s(x)}) & ${s(x)} != 0)`);
  const str = (v) => `"${v.replace(/"/g, "'")}"`;
  const s = (x) => {
    switch (x.k) {
      case "num":
        return x.v;
      case "str":
        return str(x.v);
      case "missing":
        return ".";
      case "col":
        return x.name;
      case "neg":
        return `(-${s(x.a)})`;
      case "bin":
        return `(${s(x.a)} ${x.op} ${s(x.b)})`;
      case "cmp": {
        if (x.a.k === "missing" || x.b.k === "missing") {
          const v = x.a.k === "missing" ? x.b : x.a;
          return `${x.op === "==" ? "" : "!"}missing(${s(v)})`;
        }
        if (kind(x.a) === "text") return `(${s(x.a)} ${x.op} ${s(x.b)})`;
        // A missing number is larger than every number in Stata: a side needs a guard only where that would make the comparison hold.
        const guardA = !constant(x.a) && (x.op === ">" || x.op === ">=" || x.op === "!=" || (x.op === "==" && !constant(x.b)));
        const guardB = !constant(x.b) && (x.op === "<" || x.op === "<=" || x.op === "!=");
        const guards = [...(guardA ? [x.a] : []), ...(guardB ? [x.b] : [])].map((y) => `!missing(${s(y)})`);
        return guards.length ? `(${[...guards, `${s(x.a)} ${x.op} ${s(x.b)}`].join(" & ")})` : `(${s(x.a)} ${x.op} ${s(x.b)})`;
      }
      case "and":
      case "or":
        return `(${x.parts.map(truth).join(x.k === "and" ? " & " : " | ")})`;
      case "not":
        return `!${truth(x.a)}`;
      case "call": {
        const a = x.args;
        switch (x.fn) {
          case "log":
            return `ln(${s(a[0])})`;
          case "abs":
          case "floor":
            return `${x.fn}(${s(a[0])})`;
          case "min":
          case "max":
            return `cond(missing(${s(a[0])}) | missing(${s(a[1])}), ., ${x.fn}(${s(a[0])}, ${s(a[1])}))`;
          case "if":
            return `cond(${truth(a[0])}, ${s(a[1])}, ${s(a[2])})`;
          case "coalesce":
            return `cond(missing(${s(a[0])}), ${s(a[1])}, ${s(a[0])})`;
          case "year":
            return `year(${s(a[0])})`;
          case "month":
            return `mofd(${s(a[0])})`;
          case "ym":
            return String(ymValue(x));
          case "inrange":
            return `(!missing(${s(a[0])}) & ${s(a[0])} >= ${s(a[1])} & ${s(a[0])} <= ${s(a[2])})`;
          case "contains":
            return `(${a.slice(1).map((w) => `strpos(lower(${s(a[0])}), ${str(w.v.toLowerCase())}) > 0`).join(" | ")})`;
          case "lower":
            return `lower(${s(a[0])})`;
          case "trim":
            return `strtrim(${s(a[0])})`;
          case "upper":
            return `upper(${s(a[0])})`;
          case "missing":
            return `missing(${s(a[0])})`;
          case "days":
            // A Stata date is already the days since 1 January 1960.
            return s(a[0]);
          case "ymd":
            return String(ymdValue(x));
          case "number":
            return `real(${s(a[0])})`;
          case "inlist":
            return `(${a.slice(1).map((v) => `${s(a[0])} == ${s(v)}`).join(" | ")})`;
        }
      }
    }
    throw new Error(`cannot write ${x.k}`);
  };
  return s(n);
}

export const stataTruth = (n, types) => (isLogical(n) ? stataOf(n, types) : `(!missing(${stataOf(n, types)}) & ${stataOf(n, types)} != 0)`);

// --- Python (pandas) ------------------------------------------------------------

/**
 * pandas code for an expression over the data frame `frame`. Text columns are
 * kept with "" for missing (the script fills them so as it reads a file and
 * after a merge), so they need no care here.
 */
export function pythonOf(n, types, frame = "df") {
  const kind = (x) => typeOf(x, types).type;
  const scalar = (x) => x.k === "num" || x.k === "str" || x.k === "missing" || (x.k === "call" && (x.fn === "ym" || x.fn === "ymd"));
  const asFloat = (code) => `(${code}).astype(float)`;
  const truth = (x) => (isLogical(x) ? `(${p(x)} == 1)` : `(${p(x)}.fillna(0) != 0)`);
  const series = (x) => (scalar(x) ? `pd.Series(${p(x)}, index=${frame}.index, dtype=${kind(x) === "text" ? "object" : "float"})` : p(x));
  const p = (x) => {
    switch (x.k) {
      case "num":
        return x.v;
      case "str":
        return JSON.stringify(x.v);
      case "missing":
        return "np.nan";
      case "col":
        return `${frame}["${x.name}"]`;
      case "neg":
        return `(-${p(x.a)})`;
      case "bin":
        if (x.op === "/") return scalar(x.b) ? `(${p(x.a)} / ${p(x.b)})` : `(${p(x.a)} / ${p(x.b)}.where(${p(x.b)} != 0))`;
        return `(${p(x.a)} ${x.op} ${p(x.b)})`;
      case "cmp": {
        if (x.a.k === "missing" || x.b.k === "missing") {
          const v = x.a.k === "missing" ? x.b : x.a;
          const isMissing = kind(v) === "text" ? `(${series(v)} == "")` : `${series(v)}.isna()`;
          return asFloat(x.op === "==" ? isMissing : `~${isMissing}`);
        }
        if (kind(x.a) === "text") return asFloat(`${series(x.a)} ${x.op} ${p(x.b)}`);
        // NaN compares false in pandas, except NaN != x, which is true: only != needs a guard.
        const guards = x.op === "!=" ? [x.a, x.b].filter((y) => !scalar(y)).map((y) => `${p(y)}.notna()`) : [];
        return asFloat([...guards, `(${series(x.a)} ${x.op} ${p(x.b)})`].join(" & "));
      }
      case "and":
      case "or":
        return asFloat(x.parts.map(truth).join(x.k === "and" ? " & " : " | "));
      case "not":
        return asFloat(`~${truth(x.a)}`);
      case "call": {
        const a = x.args;
        switch (x.fn) {
          case "log":
            return `np.log(${series(a[0])}.where(${series(a[0])} > 0))`;
          case "abs":
            return `${series(a[0])}.abs()`;
          case "floor":
            return `np.floor(${series(a[0])})`;
          case "min":
          case "max":
            return `np.${x.fn === "min" ? "minimum" : "maximum"}(${series(a[0])}, ${series(a[1])})`;
          case "if":
            return `pd.Series(np.where(${truth(a[0])}, ${p(a[1])}, ${p(a[2])}), index=${frame}.index)`;
          case "coalesce":
            return `${series(a[0])}.fillna(${p(a[1])})`;
          case "year":
            return `${p(a[0])}.dt.year.astype(float)`;
          case "month":
            return `((${p(a[0])}.dt.year - 1960) * 12 + ${p(a[0])}.dt.month - 1).astype(float)`;
          case "ym":
            return String(ymValue(x));
          case "inrange":
            return asFloat(`${series(a[0])}.notna() & (${series(a[0])} >= ${p(a[1])}) & (${series(a[0])} <= ${p(a[2])})`);
          case "contains":
            return asFloat(a.slice(1).map((w) => `${series(a[0])}.str.lower().str.contains(${JSON.stringify(w.v.toLowerCase())}, regex=False)`).join(" | "));
          case "lower":
            return `${series(a[0])}.str.lower()`;
          case "trim":
            return `${series(a[0])}.str.strip()`;
          case "upper":
            return `${series(a[0])}.str.upper()`;
          case "missing":
            return asFloat(kind(a[0]) === "text" ? `${series(a[0])} == ""` : `${series(a[0])}.isna()`);
          case "days":
            return `(${p(a[0])} - pd.Timestamp("1960-01-01")).dt.days.astype(float)`;
          case "ymd":
            return String(ymdValue(x));
          case "number":
            return `pd.to_numeric(${series(a[0])}.str.strip(), errors="coerce")`;
          case "inlist":
            return asFloat(`${series(a[0])}.isin([${a.slice(1).map(p).join(", ")}])`);
        }
      }
    }
    throw new Error(`cannot write ${x.k}`);
  };
  return { code: p(n), series: series(n), truth: truth(n) };
}
