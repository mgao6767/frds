// A formula: a small language of columns, numbers, + - * /,
// brackets, comparisons and a few functions, read into a tree that each
// derive step is drawn from (tex.ts). It began as the formula language of
// frds Pro's Measures, since removed.
//
//   lag(x)         x one period earlier for the same firm (lag(x, 2): two)
//   coalesce(x, y) x, or y where x is missing
//   log(x)         the natural logarithm; missing unless x is positive
//   abs(x)         the absolute value
//   x > y          1 where it holds and 0 where it does not (also >= < <= == !=)
//   if(c, x, y)    x where c is not zero, y where it is
//   min(x, y), max(x, y)
//   only(x, c)     x where c is not zero, missing elsewhere
//   floor(x)       the whole number below
//
// A missing input gives a missing result, and so does division by zero. The
// languages disagree on how a missing value compares (it is the largest
// number in Stata, the smallest in SAS, and neither in the others), so here
// a comparison with a missing side is missing, in every language; and so is
// if() of a missing condition, and min() or max() of a missing value. Where
// a missing value should count as "no", say so: coalesce(x > 0, 0).

export type Node =
  | { kind: "num"; text: string }
  /** A column: a field of the table, or an earlier step. `lag` periods earlier when not 0. */
  | { kind: "col"; name: string; lag: number }
  | { kind: "neg"; of: Node }
  | { kind: "bin"; op: "+" | "-" | "*" | "/"; left: Node; right: Node }
  /** 1 where the comparison holds, 0 where it does not, missing where a side is. */
  | { kind: "cmp"; op: Cmp; left: Node; right: Node }
  | { kind: "call"; fn: Fn; args: Node[] };

export type Cmp = ">" | ">=" | "<" | "<=" | "==" | "!=";
export type Fn = "coalesce" | "log" | "abs" | "if" | "min" | "max" | "only" | "floor";

const FUNCTIONS: Record<string, number[]> = { lag: [1, 2], coalesce: [2], log: [1], abs: [1], if: [3], min: [2], max: [2], only: [2], floor: [1] };

type Token = { kind: "num" | "name" | "op"; text: string };

function tokens(text: string): Token[] {
  const out: Token[] = [];
  const re = /\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(>=|<=|==|!=|[-+*/(),<>]))/y;
  let at = 0;
  while (at < text.length) {
    if (/^\s*$/.test(text.slice(at))) break;
    re.lastIndex = at;
    const m = re.exec(text);
    if (!m) throw new Error(`cannot read "${text.slice(at).trim().slice(0, 12)}" in "${text}"`);
    out.push(m[1] !== undefined ? { kind: "num", text: m[1] } : m[2] !== undefined ? { kind: "name", text: m[2] } : { kind: "op", text: m[3] });
    at = re.lastIndex;
  }
  return out;
}

/** Read a formula. Throws with what is wrong, for the entries' check. */
export function parse(text: string): Node {
  const toks = tokens(text);
  let i = 0;
  const peek = () => toks[i];
  const take = (op?: string) => {
    const t = toks[i];
    if (!t || (op !== undefined && !(t.kind === "op" && t.text === op))) throw new Error(`expected ${op ?? "more"} in "${text}"`);
    i++;
    return t;
  };
  const isOp = (...ops: string[]) => peek()?.kind === "op" && ops.includes(peek().text);

  // A comparison binds least, and does not chain: a > b > c is refused.
  const compare = (): Node => {
    const left = sum();
    if (!isOp(">", ">=", "<", "<=", "==", "!=")) return left;
    const op = take().text as Cmp;
    return { kind: "cmp", op, left, right: sum() };
  };
  const sum = (): Node => {
    let left = product();
    while (isOp("+", "-")) left = { kind: "bin", op: take().text as "+" | "-", left, right: product() };
    return left;
  };
  const product = (): Node => {
    let left = unary();
    while (isOp("*", "/")) left = { kind: "bin", op: take().text as "*" | "/", left, right: unary() };
    return left;
  };
  const unary = (): Node => {
    if (isOp("-")) {
      take();
      return { kind: "neg", of: unary() };
    }
    return atom();
  };
  const atom = (): Node => {
    const t = take();
    if (t.kind === "num") return { kind: "num", text: t.text };
    if (t.kind === "op" && t.text === "(") {
      const inside = compare();
      take(")");
      return inside;
    }
    if (t.kind !== "name") throw new Error(`unexpected "${t.text}" in "${text}"`);
    if (!isOp("(")) return { kind: "col", name: t.text.toLowerCase(), lag: 0 };
    const fn = t.text.toLowerCase();
    if (!FUNCTIONS[fn]) throw new Error(`no function "${t.text}" (there are ${Object.keys(FUNCTIONS).join(", ")})`);
    take("(");
    const args: Node[] = [compare()];
    while (isOp(",")) {
      take();
      args.push(compare());
    }
    take(")");
    if (!FUNCTIONS[fn].includes(args.length)) throw new Error(`${fn}() takes ${FUNCTIONS[fn].join(" or ")} values, in "${text}"`);
    if (fn === "lag") {
      const by = args[1];
      if (by && !(by.kind === "num" && /^[1-9]\d?$/.test(by.text))) throw new Error(`lag(x, n) takes a whole number of periods, in "${text}"`);
      return shift(args[0], by ? Number((by as { text: string }).text) : 1);
    }
    return { kind: "call", fn: fn as Fn, args };
  };

  const tree = compare();
  if (i < toks.length) throw new Error(`unexpected "${toks[i].text}" in "${text}"`);
  return tree;
}

/** A tree one more lag back: the lag of a sum is the sum of the lags, so lags end on columns. */
function shift(n: Node, by: number): Node {
  switch (n.kind) {
    case "num":
      return n;
    case "col":
      return { ...n, lag: n.lag + by };
    case "neg":
      return { kind: "neg", of: shift(n.of, by) };
    case "bin":
    case "cmp":
      return { ...n, left: shift(n.left, by), right: shift(n.right, by) };
    case "call":
      return { ...n, args: n.args.map((a) => shift(a, by)) };
  }
}

/** Every column a tree names, with its lag: `at` and `at` a year earlier are two. */
export function columns(n: Node, into: { name: string; lag: number }[] = []): { name: string; lag: number }[] {
  if (n.kind === "col") {
    if (!into.some((c) => c.name === n.name && c.lag === n.lag)) into.push({ name: n.name, lag: n.lag });
  } else if (n.kind === "neg") columns(n.of, into);
  else if (n.kind === "bin" || n.kind === "cmp") {
    columns(n.left, into);
    columns(n.right, into);
  } else if (n.kind === "call") n.args.forEach((a) => columns(a, into));
  return into;
}

/** Whether a tree divides, takes a logarithm, or chooses (if, min, max): where a language needs care, or a library. */
export function has(n: Node, what: "div" | "log" | "choice"): boolean {
  if (n.kind === "bin") return (what === "div" && n.op === "/") || has(n.left, what) || has(n.right, what);
  if (n.kind === "cmp") return has(n.left, what) || has(n.right, what);
  if (n.kind === "neg") return has(n.of, what);
  if (n.kind === "call") return (what === "log" && n.fn === "log") || (what === "choice" && (n.fn === "if" || n.fn === "min" || n.fn === "max" || n.fn === "floor")) || n.args.some((a) => has(a, what));
  return false;
}

/** What a language could not write: a function of, or a division by, numbers alone. */
export function unwritable(n: Node): string | null {
  const bare = (x: Node) => columns(x).length === 0;
  if (n.kind === "call") return bare(n.args[0]) ? `${n.fn}() of a number` : n.args.map(unwritable).find(Boolean) ?? null;
  if (n.kind === "neg") return unwritable(n.of);
  if (n.kind === "bin") return unwritable(n.left) ?? unwritable(n.right);
  if (n.kind === "cmp") return bare(n) ? "a comparison of numbers" : unwritable(n.left) ?? unwritable(n.right);
  return null;
}
