import { test } from "node:test";
import assert from "node:assert/strict";
import { analyseObservations, analyseValues, groupCodes, keyText, type KeyColumn } from "../src/analyse.ts";
import { looksLikeIdentifier } from "../src/cells.ts";
import { makePanel } from "../../../bench/panel.ts";

const dtype = (n: string) => (n === "date" ? "DATE" : "DOUBLE");

function run(plant: boolean, seed = 1) {
  const { names, cols, planted } = makePanel(1000, 60, seed, plant, true);
  const col = (n: string) => cols[names.indexOf(n)];
  const measured = names.filter((n) => !looksLikeIdentifier(n, dtype(n), col(n), col(n).length)).map((name) => ({ name, values: col(name) }));
  const keys: KeyColumn[] = ["permno", "date", "sic"].map((name) => ({ name, dtype: dtype(name), values: col(name) }));
  const opts = { within: ["permno"], time: "date", level: "balanced" as const };
  const a = analyseObservations(analyseValues(measured, keys, opts), measured, opts);
  return { a, planted };
}

test("finds each kind of planted error, as values, observations or repeated keys", () => {
  const { a, planted } = run(true);
  const values = new Map<number, string[]>();
  for (const f of a.values) values.set(f.row, [...(values.get(f.row) ?? []), f.column]);
  const obs = new Set(a.observations!.map((o) => o.row));
  const kinds = new Map<string, [number, number]>();
  for (const p of planted) {
    const k = kinds.get(p.kind) ?? [0, 0];
    k[1]++;
    if ((values.get(p.row) ?? []).some((c) => p.vars.includes(c)) || obs.has(p.row)) k[0]++;
    kinds.set(p.kind, k);
  }
  const at = (kind: string) => kinds.get(kind)![0];
  for (const kind of ["price x100", "negative price", "date 90 years off", "price x3 one month"]) assert.ok(at(kind) >= 36, `${kind}: ${at(kind)}/40`);
  assert.ok(at("another firm's values") >= 34, `another firm: ${at("another firm's values")}/40`);
  assert.ok(at("mktcap not prc x shrout") >= 30, `mktcap: ${at("mktcap not prc x shrout")}/40`);
  assert.equal(a.repeatedKeys?.sets, 40, "every repeated firm-month");
  assert.deepEqual(a.repeatedKeys?.key, ["permno", "date"]);
  // Where they gather: price has the most, and groups are labelled by their key.
  assert.equal(a.byColumn[0].column, "prc");
  assert.ok(a.byGroup.length > 0 && /^\d+$/.test(a.byGroup[0].label));
  // A tripled price is a spike between its neighbours; a market value out of
  // line with price says what would be usual.
  assert.ok(a.values.some((f) => f.reason.kind === "spike" && f.column === "prc"));
  const pair = a.values.find((f) => f.reason.kind === "pair" && f.column === "mktcap");
  assert.ok(pair && pair.reason.kind === "pair" && pair.reason.expected > 0);
});

test("a panel without errors lists few observations and no repeats", () => {
  const { a } = run(false);
  assert.ok(a.observations!.length <= 5, `${a.observations!.length} observations`);
  assert.equal(a.repeatedKeys?.sets, 0);
  assert.equal(a.repeatedRows?.sets, 0);
});

test("groups by a combination of keys, leaving small groups to the column", () => {
  const firm = Float64Array.from({ length: 100 }, (_, i) => i % 4);
  const year = Float64Array.from({ length: 100 }, (_, i) => (i < 90 ? 2000 : 2001));
  const g = groupCodes([{ name: "f", dtype: "BIGINT", values: firm }, { name: "y", dtype: "BIGINT", values: year }], 100);
  assert.equal(g.sizes.length, 8);
  const x = Float64Array.from({ length: 100 }, (_, i) => i);
  const a = analyseValues([{ name: "x", values: x }], [{ name: "f", dtype: "BIGINT", values: firm }, { name: "y", dtype: "BIGINT", values: year }], { within: ["f", "y"], time: null, level: "balanced" });
  assert.deepEqual(a.grouping, { within: ["f", "y"], groups: 4, typical: 23, ungrouped: 10 });
  assert.equal(keyText({ name: "d", dtype: "DATE", values: Float64Array.of(0) }, 0), "1970-01-01");
  assert.equal(keyText({ name: "t", dtype: "VARCHAR", values: Float64Array.of(1), labels: ["a", "b"] }, 0), "b");
});

test("finds rows repeated whole, and copes with nothing", () => {
  const x = Float64Array.from({ length: 60 }, (_, i) => i);
  x[50] = x[10];
  const y = Float64Array.from({ length: 60 }, (_, i) => i * 2);
  y[50] = y[10];
  const a = analyseValues([{ name: "x", values: x }, { name: "y", values: y }], [], { within: [], time: null, level: "balanced" });
  assert.deepEqual(a.repeatedRows?.examples, [[10, 50]]);
  const e = analyseObservations(analyseValues([], [], { within: [], time: null, level: "more" }), [], { within: [], time: null, level: "more" });
  assert.deepEqual([e.values, e.observations], [[], []]);
});
