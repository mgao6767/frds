import { test } from "node:test";
import assert from "node:assert/strict";
import { atypicalRows } from "../src/atypical.ts";
import { unusualCells } from "../src/cells.ts";
import { rng } from "../src/iforest.ts";

test("finds a row whose values are each ordinary but rare together, and names them", () => {
  const r = rng(9);
  const normal = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
  const n = 20_000;
  const x = Float64Array.from({ length: n }, () => normal());
  const y = Float64Array.from(x, (v) => v + 0.1 * normal());
  const z = Float64Array.from({ length: n }, () => normal());
  // Row 777: x high and y low, each well inside its column's range.
  x[777] = 1.5;
  y[777] = -1.5;
  const cols = [
    { name: "x", values: x },
    { name: "y", values: y },
    { name: "z", values: z },
  ];
  assert.ok(!unusualCells(cols, null, 200).findings.some((f) => f.row === 777), "the cell checks cannot see it");
  const { rows } = atypicalRows(cols, null, 20);
  const found = rows.find((a) => a.row === 777);
  assert.ok(found, `row 777 among the 20 least like the others: ${rows.map((a) => a.row)}`);
  const named = found.because.map((b) => b.column);
  assert.ok(named.includes("x") && named.includes("y") && !named.includes("z"), JSON.stringify(found.because));
});

test("names the variables of each row in wide data too", () => {
  const r = rng(4);
  const n = 5_000;
  const cols = Array.from({ length: 60 }, (_, j) => ({
    name: `v${j}`,
    values: Float64Array.from({ length: n }, () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r())),
  }));
  const { rows } = atypicalRows(cols, null, 20);
  assert.equal(rows.length, 20);
  assert.ok(rows.every((a) => a.because.length > 0), "every row names at least one variable");
});
