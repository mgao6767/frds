import { test } from "node:test";
import assert from "node:assert/strict";
import { examineAll, planOf, type Data } from "../src/examine.ts";
import { SHAPES, type Dataset } from "../../../bench/shapes.ts";

function run(ds: Dataset) {
  const n = ds.columns[0].values.length;
  const d: Data = { rows: n, columns: ds.columns.map((c) => (c.values instanceof Float64Array ? { name: c.name, dtype: c.dtype, numbers: c.values } : { name: c.name, dtype: c.dtype, texts: c.values })) };
  const plan = planOf(d);
  const s = plan.shape;
  const e = examineAll(d, plan, { within: (s.kind === "panel" || s.kind === "events") && s.entity ? [s.entity] : [], time: s.time, level: "balanced", exclude: [] });
  return { plan, e };
}

const has = (e: ReturnType<typeof run>["e"], kind: string, column?: string) => e.issues.some((i) => i.kind === kind && (column === undefined || i.column === column));

test("works out what each dataset is", () => {
  const shape = (ds: Dataset) => run(ds).plan.shape;
  const cs = shape(SHAPES.crossSection(2, false));
  assert.deepEqual([cs.kind, cs.key], ["cross-section", ["gvkey"]]);
  const se = shape(SHAPES.series(2, false));
  assert.deepEqual([se.kind, se.time, se.frequency], ["series", "date", "day"]);
  const ev = shape(SHAPES.events(2, false));
  assert.deepEqual([ev.kind, ev.entity, ev.frequency], ["events", "customer_id", "irregular"]);
  const sv = run(SHAPES.survey(2, false)).plan;
  assert.equal(sv.shape.kind, "cross-section");
  assert.equal(sv.roles.find((r) => r.name === "q1")?.role, "code", "answers on a scale are codes, not identifiers");
  assert.equal(sv.roles.find((r) => r.name === "respondent")?.role, "id");
});

test("finds what is planted in each shape", () => {
  const cs = run(SHAPES.crossSection(2, true)).e;
  for (const [k, c] of [["missing-code", "employees"], ["text-variants", "industry"], ["misspelt", "industry"], ["identical", "sales_usd"]]) assert.ok(has(cs, k, c), `${k} ${c}`);
  const se = run(SHAPES.series(2, true)).e;
  for (const [k, c] of [["level-shift", "volume"], ["placeholder-date", "date"], ["missing-stretch", "ret"]]) assert.ok(has(se, k, c), `${k} ${c}`);
  assert.ok(se.issues.some((i) => i.kind === "values" && i.column === "price" && (i.p as { reason: string }).reason === "shift"), "a price ten times its neighbours");
  const ev = run(SHAPES.events(2, true)).e;
  for (const k of ["repeated-rows", "text-variants"]) assert.ok(has(ev, k), k);
  assert.ok(ev.issues.some((i) => i.kind === "values" && i.column === "amount" && (i.p as { reason: string }).reason === "shift"), "amounts in cents");
  const sv = run(SHAPES.survey(2, true)).e;
  for (const [k, c] of [["missing-code", "q3"], ["missing-code", "income"], ["missing-code", "age"], ["text-variants", "region"], ["off-scale", "q7"]]) assert.ok(has(sv, k, c), `${k} ${c}`);
  // A code for missing is one issue, not hundreds of unusual values.
  assert.ok(!sv.issues.some((i) => i.kind === "values" && i.column === "q3"));
});

test("lists nothing likely wrong in the same datasets without errors", () => {
  for (const make of Object.values(SHAPES)) {
    const e = run(make(2, false)).e;
    const wrong = e.issues.filter((i) => i.weight === 3);
    assert.deepEqual(wrong.map((i) => `${i.kind} ${i.column}`), [], make.name);
  }
});

test("calls rows copies only if they are equal in every column read", () => {
  const n = 400;
  const x = Float64Array.from({ length: n }, (_, i) => i % 50);
  const note: (string | null)[] = Array.from({ length: n }, (_, i) => `note ${i}`);
  const kept = Float64Array.from({ length: n }, (_, i) => i);
  // Rows 0 and 50 differ only in free text; 1 and 51 only in a column left out; 2 and 52 in nothing.
  for (const [a, b] of [[0, 50], [1, 51], [2, 52]]) {
    kept[b] = kept[a];
  }
  note[51] = note[1];
  note[52] = note[2];
  kept[51] = 999;
  const d: Data = {
    rows: n,
    columns: [
      { name: "x", dtype: "DOUBLE", numbers: x },
      { name: "kept", dtype: "DOUBLE", numbers: kept },
      { name: "note", dtype: "VARCHAR", texts: note },
    ],
  };
  const plan = planOf(d);
  const e = examineAll(d, plan, { within: [], time: null, level: "balanced", exclude: ["kept"] });
  assert.deepEqual(e.repeatedRows?.examples, [[2, 52]]);
});
