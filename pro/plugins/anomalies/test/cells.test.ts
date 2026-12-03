import { test } from "node:test";
import assert from "node:assert/strict";
import { guessGroup, looksLikeIdentifier, unusualCells } from "../src/cells.ts";
import { makePanel } from "../../../bench/panel.ts";

const dtype = (name: string) => (name === "date" ? "DATE" : "DOUBLE");

const { names, cols, planted } = makePanel(2000, 60);
const col = (name: string) => cols[names.indexOf(name)];

test("finds the panel's firm and leaves identifiers and codes out", () => {
  const candidates = ["permno", "sic", "exchcd", "date"].map((name) => ({ name, keys: col(name) }));
  assert.equal(guessGroup(candidates), "permno");
  for (const id of ["permno", "sic", "exchcd"]) assert.ok(looksLikeIdentifier(id, dtype(id), col(id), col(id).length), id);
  for (const m of ["prc", "ret", "date", "bm"]) assert.ok(!looksLikeIdentifier(m, dtype(m), col(m), col(m).length), m);
  // Years are measurements, even stored as whole numbers with few values.
  const years = Float64Array.from({ length: 10_000 }, (_, i) => 1990 + (i % 30));
  assert.ok(!looksLikeIdentifier("fyear", "BIGINT", years, years.length));
  assert.ok(!looksLikeIdentifier("date", "BIGINT", col("date"), col("date").length), "dates stored as day numbers");
});

test("lists planted errors above the cut and names the variable, and little in a clean panel", () => {
  const inputs = names.filter((n) => !looksLikeIdentifier(n, dtype(n), col(n), col(n).length)).map((name) => ({ name, values: col(name) }));
  const { findings, checked } = unusualCells(inputs, col("permno"), 200);
  assert.ok(!checked.includes("const"), "a constant column is not checked");
  const truth = new Map(planted.map((p) => [p.row, p]));
  const hits = findings.filter((f) => truth.has(f.row));
  assert.ok(hits.length >= 165, `${hits.length} of 200 planted rows listed`);
  assert.ok(findings.length - hits.length <= 120, `${findings.length - hits.length} other values listed`);
  const clean = makePanel(2000, 60, 1, false);
  const cleanCol = (name: string) => clean.cols[clean.names.indexOf(name)];
  const listed = unusualCells(inputs.map((c) => ({ name: c.name, values: cleanCol(c.name) })), cleanCol("permno"), 1000).findings.length;
  assert.ok(listed <= 120, `${listed} listed in a panel without errors`);
  for (const f of hits) assert.ok(truth.get(f.row)!.vars.includes(f.column), `row ${f.row}: blamed ${f.column}, planted ${truth.get(f.row)!.kind}`);
  // A price in cents reads as a hundred times the firm's usual price.
  const cents = hits.find((f) => truth.get(f.row)!.kind === "price x100" && f.reason.kind === "group");
  assert.ok(cents && cents.reason.kind === "group" && cents.reason.ratio === 100, JSON.stringify(cents));
  // A negative price as a rare sign.
  assert.ok(hits.some((f) => truth.get(f.row)!.kind === "negative price" && f.reason.kind === "sign"));
});

test("works without a panel, and on tiny or empty input", () => {
  const { findings } = unusualCells([{ name: "x", values: Float64Array.from([1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 900]) }], null, 5);
  assert.equal(findings[0]?.row, 10);
  assert.deepEqual(unusualCells([], null).findings, []);
  assert.deepEqual(unusualCells([{ name: "x", values: new Float64Array(3).fill(NaN) }], null).findings, []);
});
