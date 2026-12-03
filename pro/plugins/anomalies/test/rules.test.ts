// Rules learnt from real files: CRSP's conventions are not errors, counts are
// never in other units, a series that trends is not out of place, a panel
// that grows is not thin, and values at a bound are told as that.
import { test } from "node:test";
import assert from "node:assert/strict";
import { examineAll, planOf, type Data } from "../src/examine.ts";
import { isCount, scoreCells } from "../src/cells.ts";
import { atBound, atEdge } from "../src/checks.ts";
import { makeCrsp } from "../../../bench/crsp.ts";

function run(d: Data) {
  const plan = planOf(d);
  const s = plan.shape;
  return examineAll(d, plan, { within: s.entity ? [s.entity] : [], time: s.time, level: "balanced", exclude: [] });
}

test("a clean CRSP monthly file: negative prices, a growing panel and trending prices are not errors", () => {
  for (const seed of [1, 6, 7]) {
    const e = run(makeCrsp(seed, "date").d);
    assert.deepEqual(e.issues.filter((i) => i.weight === 3).map((i) => i.kind), [], `seed ${seed}: likely errors`);
    assert.ok(!e.issues.some((i) => i.kind === "thin-periods"), `seed ${seed}: a growing panel called thin`);
    assert.ok(!e.issues.some((i) => i.kind === "values" && (i.p as { reason: string }).reason === "spike"), `seed ${seed}: a bid/ask price called a spike`);
    assert.ok(e.issues.filter((i) => i.kind === "values").reduce((s, i) => s + i.count, 0) <= 2, `seed ${seed}: values called out of place`);
  }
});

test("the planted errors in it are found: prices in other units, codes for missing, a month mostly lost", () => {
  const e = run(makeCrsp(2, "date", true).d);
  assert.ok(e.issues.some((i) => i.kind === "values" && i.column === "prc" && (i.p as { reason: string }).reason === "shift"));
  assert.ok(e.issues.some((i) => i.kind === "missing-code" && i.column === "shrout"));
  assert.ok(e.issues.some((i) => i.kind === "thin-periods"));
});

test("counts are known by the words of their names", () => {
  const whole = Float64Array.from([0, 1, 2, 5]);
  const frac = Float64Array.from([0.5, 1.5]);
  for (const n of ["DealersQuotesCountTenor1WMA", "trade_count", "nobs"]) assert.ok(isCount(n, frac), n);
  for (const n of ["n_firms", "num_employees"]) assert.ok(isCount(n, whole), n);
  assert.ok(!isCount("n_firms", frac));
  for (const n of ["compensation", "discount", "account_balance", "contribution", "loan", "return"]) assert.ok(!isCount(n, whole), n);
});

test("a value a thousand times its firm's usual is a change of units, in an amount named like a count too", () => {
  for (const name of ["compensation", "dealer_count"]) {
    const n = 2000;
    const firm = Float64Array.from({ length: n }, (_, i) => Math.floor(i / 20));
    let s = 7;
    const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
    const v = Float64Array.from({ length: n }, () => Math.round(50 + 20 * r()));
    v[333] *= 1000;
    const order = Array.from({ length: 100 }, (_, f) => Array.from({ length: 20 }, (_, k) => f * 20 + k));
    const f = scoreCells([{ name, values: v }], firm, { order }).cells.find((c) => c.row === 333);
    assert.ok(f, name);
    const ratio = (f!.reason as { ratio?: number | null }).ratio ?? null;
    if (name === "compensation") assert.equal(ratio, 1000);
    else assert.equal(ratio, null);
  }
});

test("values at a bound: found, counted as their condition picks them, round bounds for context", () => {
  let s = 3;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const n = 3000;
  // A fitted spread held at its floor of 0.015, stored as a float32 would, and one stopping just short.
  const sd = Float64Array.from({ length: n }, () => 0.05 + 0.2 * r());
  for (const i of [10, 400, 900, 1500]) sd[i] = 0.015000000279;
  sd[2000] = 0.0150001012;
  const [b] = atBound("sd", sd).issues;
  assert.ok(b);
  assert.equal(b.weight, 2);
  assert.equal(b.count, 5);
  assert.equal([...sd].filter((x) => atEdge(x, b.p.value as number)).length, b.count);
  // Returns with total losses: -1 is the nature of a return.
  const ret = Float64Array.from({ length: n }, () => 0.2 * (r() - 0.5));
  for (const i of [5, 50, 500]) ret[i] = -1;
  const [lost] = atBound("ret", ret).issues;
  assert.equal(lost.weight, 1);
  // Zero is a value, not a bound; nor is a lone extreme.
  const sales = Float64Array.from({ length: n }, () => r() * 100);
  for (const i of [1, 2, 3, 4]) sales[i] = 0;
  assert.equal(atBound("sales", sales).issues.length, 0);
});

test("a winsorized dataset is one issue naming its columns", () => {
  let s = 11;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const n = 2000;
  const winsor = () => {
    const v = Float64Array.from({ length: n }, () => r() * 10 + Math.sqrt(-2 * Math.log(r() + 1e-12)));
    const sorted = Float64Array.from(v).sort();
    const lo = sorted[Math.floor(n * 0.01)];
    const hi = sorted[Math.floor(n * 0.99)];
    return v.map((x) => Math.min(hi, Math.max(lo, x)));
  };
  const d: Data = { rows: n, columns: [{ name: "id", dtype: "BIGINT", numbers: Float64Array.from({ length: n }, (_, i) => i + 1) }, ...["a", "b", "c", "d"].map((name) => ({ name, dtype: "DOUBLE", numbers: winsor() }))] };
  const e = run(d);
  const bounds = e.issues.filter((i) => i.kind === "at-bound");
  assert.equal(bounds.length, 1);
  assert.deepEqual(bounds[0].p.columns, ["a", "b", "c", "d"]);
  assert.equal(bounds[0].weight, 1);
});
