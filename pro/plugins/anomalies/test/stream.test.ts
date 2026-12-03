// Checking a file a chunk at a time must find what checking it whole finds,
// whatever the size of the chunks.
import { test } from "node:test";
import assert from "node:assert/strict";
import { examineAll, planOf, type Data, type Examined } from "../src/examine.ts";
import { calibrate, Stream, type StreamOptions } from "../src/stream.ts";
import type { InColumn } from "../src/plan.ts";
import { makeCrsp } from "../../../bench/crsp.ts";

function setup(d: Data) {
  const plan = planOf(d);
  const s = plan.shape;
  const opts: StreamOptions = { within: s.entity ? [s.entity] : [], time: s.time, level: "balanced", exclude: [] };
  const times = new Set(plan.roles.filter((r) => r.role === "time").map((r) => r.name));
  return { plan, opts, times, whole: examineAll(d, plan, opts) };
}

function streamed(d: Data, chunk: number): Examined {
  const { plan, opts, times, whole } = setup(d);
  const stream = new Stream(plan, opts, calibrate(d, plan, opts));
  for (let a = 0; a < d.rows; a += chunk) {
    const b = Math.min(d.rows, a + chunk);
    const cols: InColumn[] = d.columns.map((c) => (c.numbers ? { ...c, numbers: c.numbers.slice(a, b) } : { ...c, texts: c.texts!.slice(a, b) }));
    stream.add(cols, b - a, b === d.rows);
  }
  return stream.result(whole, "balanced", null, times);
}

/** Each issue as what it says: kind, column, reason and count. */
const said = (e: Examined) =>
  e.issues
    .filter((i) => i.p?.scope !== "sample")
    .map((i) => `${i.kind}|${i.column ?? ""}|${i.p?.reason ?? ""}|${i.count}`)
    .sort();

test("a file sorted by entity, checked a chunk at a time, gives what checking it whole gives", () => {
  const { d } = makeCrsp(2, "date", true);
  const { whole } = setup(d);
  const parts = said(streamed(d, 7000));
  // Rows that don't fit, values out of line with a related column, and patterns over time come from the sample.
  const fromSample = ["rows|", "gaps|", "thin-periods|", "missing-stretch|", "level-shift|", "identical|"];
  const inMemory = said(whole).filter((x) => !fromSample.some((k) => x.startsWith(k)) && !x.includes("|pair|"));
  assert.deepEqual(parts, inMemory);
});

test("the size of the chunks changes nothing", () => {
  const { d } = makeCrsp(3, "int", true);
  const a = streamed(d, 5000);
  const b = streamed(d, 23_000);
  assert.deepEqual(said(a), said(b));
  assert.deepEqual(
    a.values.map((f) => `${f.row}|${f.column}|${f.score.toFixed(6)}`),
    b.values.map((f) => `${f.row}|${f.column}|${f.score.toFixed(6)}`),
  );
});

test("the planted errors are found in every row's checks", () => {
  const e = streamed(makeCrsp(2, "date", true).d, 9000);
  assert.ok(e.issues.some((i) => i.kind === "missing-code" && i.column === "shrout" && i.count === 4));
  assert.ok(e.issues.some((i) => i.kind === "values" && i.column === "prc" && i.p.reason === "shift"));
});
