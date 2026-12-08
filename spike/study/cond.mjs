// A restriction's condition: comparisons of a column with a number, a text or
// another column, joined by `and` and `or`, with brackets.
//
//   indfmt == 'INDL' and at > 0 and (sale > 0 or sale == 0)
//
// A comparison with a missing value is false in every language, so a row
// with a missing value in a compared column is not kept by that comparison:
// Stata (where a missing number is larger than every number) and pandas
// (where NaN != x is true) are told so; SQL does it by itself.

export function parseCond(text) {
  const toks = [];
  const re = /\s*(?:(\d+(?:\.\d+)?)|'([^']*)'|"([^"]*)"|(==|!=|>=|<=|>|<|\(|\))|([A-Za-z_][A-Za-z0-9_]*))/y;
  let at = 0;
  while (at < text.length) {
    if (/^\s*$/.test(text.slice(at))) break;
    re.lastIndex = at;
    const m = re.exec(text);
    if (!m) throw new Error(`cannot read the condition at "${text.slice(at).trim().slice(0, 20)}"`);
    at = re.lastIndex;
    if (m[1] !== undefined) toks.push({ t: "num", v: m[1] });
    else if (m[2] !== undefined || m[3] !== undefined) toks.push({ t: "str", v: m[2] ?? m[3] });
    else if (m[4]) toks.push({ t: "op", v: m[4] });
    else if (["and", "or"].includes(m[5].toLowerCase())) toks.push({ t: m[5].toLowerCase() });
    else if (m[5].toLowerCase() === "missing") toks.push({ t: "missing", v: "missing" });
    else if (m[5].toLowerCase() === "not") throw new Error("`not` is not part of a condition: write the comparison the other way (`!=` for `==`, `<=` for `>`)");
    else toks.push({ t: "col", v: m[5] });
  }
  let i = 0;
  const peek = () => toks[i];
  const expectTok = (t, v) => {
    const k = toks[i++];
    if (!k || k.t !== t || (v && k.v !== v)) throw new Error(`expected ${v ?? t} in the condition`);
    return k;
  };
  const operand = () => {
    const k = toks[i++];
    if (!k || !["num", "str", "col", "missing"].includes(k.t)) throw new Error("expected a column, a number, a 'text' or missing in the condition");
    return k;
  };
  const atom = () => {
    if (peek()?.t === "op" && peek().v === "(") {
      i++;
      const e = or();
      expectTok("op", ")");
      return e;
    }
    const left = operand();
    const op = toks[i++];
    if (!op || op.t !== "op" || ["(", ")"].includes(op.v)) throw new Error(`expected a comparison (==, !=, >, >=, <, <=) after ${left.v}`);
    const right = operand();
    if (left.t !== "col" && right.t !== "col") throw new Error("a comparison needs a column on one side");
    if (left.t === "missing" || right.t === "missing") {
      if (!["==", "!="].includes(op.v) || (left.t === "missing") === (right.t === "missing")) throw new Error("missing is compared with a column, with == or != (x != missing keeps the rows where x has a value)");
      return { kind: "missing", col: left.t === "col" ? left.v : right.v, has: op.v === "!=" };
    }
    return { kind: "cmp", op: op.v, left, right };
  };
  const and = () => {
    const parts = [atom()];
    while (peek()?.t === "and") (i++, parts.push(atom()));
    return parts.length === 1 ? parts[0] : { kind: "and", parts };
  };
  const or = () => {
    const parts = [and()];
    while (peek()?.t === "or") (i++, parts.push(and()));
    return parts.length === 1 ? parts[0] : { kind: "or", parts };
  };
  const tree = or();
  if (i !== toks.length) throw new Error("the condition has something left over at its end");
  return tree;
}

export function condColumns(n, into = new Set()) {
  if (n.kind === "missing") into.add(n.col);
  else if (n.kind === "cmp") {
    for (const s of [n.left, n.right]) if (s.t === "col") into.add(s.v);
  } else {
    n.parts.forEach((p) => condColumns(p, into));
  }
  return into;
}

/** Problems with the condition against the input's columns and their types (DuckDB's names). */
export function condProblems(n, types) {
  const out = [];
  const isText = (t) => /VARCHAR|STRING/i.test(t);
  const walk = (x) => {
    if (x.kind === "missing") {
      if (!types.has(x.col)) out.push(`no column ${x.col} in the input`);
      return;
    }
    if (x.kind !== "cmp") return x.parts.forEach(walk);
    for (const s of [x.left, x.right]) if (s.t === "col" && !types.has(s.v)) out.push(`no column ${s.v} in the input`);
    const kind = (s) => (s.t === "col" ? (types.has(s.v) ? (isText(types.get(s.v)) ? "text" : "number") : null) : s.t === "str" ? "text" : "number");
    const [a, b] = [kind(x.left), kind(x.right)];
    if (a && b && a !== b) out.push(`${x.left.v} ${x.op} ${x.right.t === "str" ? `'${x.right.v}'` : x.right.v} compares text with a number`);
    if (a === "text" && b === "text" && !["==", "!="].includes(x.op)) out.push(`texts can only be compared with == or !=`);
  };
  walk(n);
  return out;
}

const SQL_OP = { "==": "=", "!=": "<>" };
const quoteSql = (s) => (s.t === "col" ? `"${s.v}"` : s.t === "str" ? `'${s.v.replace(/'/g, "''")}'` : s.v);

export function condSql(n) {
  if (n.kind === "missing") return `${quoteSql({ t: "col", v: n.col })} is ${n.has ? "not " : ""}null`;
  if (n.kind === "cmp") return `${quoteSql(n.left)} ${SQL_OP[n.op] ?? n.op} ${quoteSql(n.right)}`;
  const inner = n.parts.map((p) => (p.kind === "cmp" || p.kind === "missing" || p.kind === n.kind ? condSql(p) : `(${condSql(p)})`));
  return inner.join(` ${n.kind} `);
}

/** Stata: `& !missing(x)` for each number column compared, since a missing number is larger than every number there. */
export function condStata(n, types) {
  if (n.kind === "missing") return `${n.has ? "!" : ""}missing(${n.col})`;
  if (n.kind === "cmp") {
    const side = (s) => (s.t === "str" ? `"${s.v}"` : s.v);
    const guards = [n.left, n.right].filter((s) => s.t === "col" && !/VARCHAR/i.test(types.get(s.v) ?? "")).map((s) => `!missing(${s.v})`);
    const cmp = `${side(n.left)} ${n.op} ${side(n.right)}`;
    return guards.length ? `(${[...guards, cmp].join(" & ")})` : cmp;
  }
  return n.parts.map((p) => (p.kind === "cmp" || p.kind === "missing" ? condStata(p, types) : `(${condStata(p, types)})`)).join(n.kind === "and" ? " & " : " | ");
}

/** pandas: a mask; `.notna()` for each column compared, since NaN != x is true there. */
export function condPython(n, frame = "df") {
  if (n.kind === "missing") return `${frame}["${n.col}"].${n.has ? "notna" : "isna"}()`;
  if (n.kind === "cmp") {
    const side = (s) => (s.t === "col" ? `${frame}["${s.v}"]` : s.t === "str" ? `"${s.v}"` : s.v);
    const guards = [n.left, n.right].filter((s) => s.t === "col").map((s) => `${frame}["${s.v}"].notna()`);
    return `(${[...guards, `(${side(n.left)} ${n.op} ${side(n.right)})`].join(" & ")})`;
  }
  return `(${n.parts.map((p) => condPython(p, frame)).join(n.kind === "and" ? " & " : " | ")})`;
}
