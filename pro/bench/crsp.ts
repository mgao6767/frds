// A CRSP monthly stock file with its own conventions, none of them errors:
// prc negative when it is the bid/ask midpoint (about a fifth of rows),
// ret as text with "C" on a firm's first month and "B" now and then, dates as
// yyyymmdd numbers or as dates, shrout in thousands, share and exchange
// codes. Run with or without planted errors to see what Data check says.
//
//   node bench/crsp.ts [seed] [date|int] [plant]
//
// makeCrsp gives the same file to the tests.

import { examineAll, planOf, type Data } from "../plugins/anomalies/src/examine.ts";

/** The file, with the planted errors (if any) named. */
export function makeCrsp(seed: number, dateAs: "date" | "int" = "int", plant = false) {
  let s = seed * 9301 + 49297;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const norm = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

  const firms = 1500, months = 120;
  const permno: number[] = [], date: number[] = [], prc: number[] = [], ret: (string | null)[] = [], shrout: number[] = [], vol: number[] = [], shrcd: number[] = [], exchcd: number[] = [], siccd: number[] = [], cfacpr: number[] = [];
  for (let f = 0; f < firms; f++) {
    const start = Math.floor(rnd() * 60), end = start + 30 + Math.floor(rnd() * (months - start - 30));
    let p = Math.exp(1 + 3 * rnd()), sh = Math.exp(7 + 3 * rnd());
    const exch = [1, 1, 2, 3, 3, 3][Math.floor(rnd() * 6)], sic = 1000 + Math.floor(rnd() * 8000), illiquid = exch === 3 && rnd() < 0.6;
    const code = rnd() < 0.85 ? (rnd() < 0.5 ? 10 : 11) : [12, 14, 18, 31][Math.floor(rnd() * 4)];
    for (let m = start; m <= end; m++) {
      const r = 0.01 + 0.12 * norm();
      // Planted: most rows of one month in the middle lost.
      if (plant && m === 70 && rnd() < 0.7) continue;
      p = Math.max(0.05, p * (1 + r));
      if (rnd() < 0.01) sh *= 1.1;
      const y = 2000 + Math.floor(m / 12), mo = (m % 12) + 1, d = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][mo - 1];
      permno.push(10000 + f * 7);
      date.push(y * 10000 + mo * 100 + d);
      const mid = illiquid ? rnd() < 0.5 : rnd() < 0.05;
      prc.push(mid ? -Math.round(p * 1000) / 1000 : Math.round(p * 100) / 100);
      ret.push(m === start ? "C" : rnd() < 0.003 ? "B" : r.toFixed(6));
      shrout.push(Math.round(sh));
      vol.push(Math.round(sh * (0.02 + 0.3 * rnd()) / (illiquid ? 10 : 1)));
      shrcd.push(code); exchcd.push(exch); siccd.push(sic); cfacpr.push(1);
    }
  }
  const n = permno.length;
  const planted: string[] = [];
  if (plant) {
    planted.push("month 70 mostly lost");
    for (let k = 0; k < 6; k++) { const i = Math.floor(rnd() * n); prc[i] = Math.abs(prc[i]) * 1000; planted.push(`prc ×1000 @${i}`); }
    for (let k = 0; k < 4; k++) { const i = Math.floor(rnd() * n); shrout[i] = -99; planted.push(`shrout -99 @${i}`); }
  }
  const days = (v: number) => Date.UTC(Math.floor(v / 10000), (Math.floor(v / 100) % 100) - 1, v % 100) / 86400000;
  const F = (a: number[]) => Float64Array.from(a);
  const d: Data = {
    rows: n,
    columns: [
      { name: "permno", dtype: "BIGINT", numbers: F(permno) },
      dateAs === "date" ? { name: "date", dtype: "DATE", numbers: F(date.map(days)) } : { name: "date", dtype: "BIGINT", numbers: F(date) },
      { name: "shrcd", dtype: "BIGINT", numbers: F(shrcd) },
      { name: "exchcd", dtype: "BIGINT", numbers: F(exchcd) },
      { name: "siccd", dtype: "BIGINT", numbers: F(siccd) },
      { name: "prc", dtype: "DOUBLE", numbers: F(prc) },
      { name: "ret", dtype: "VARCHAR", texts: ret },
      { name: "shrout", dtype: "BIGINT", numbers: F(shrout) },
      { name: "vol", dtype: "BIGINT", numbers: F(vol) },
      { name: "cfacpr", dtype: "DOUBLE", numbers: F(cfacpr) },
    ],
  };
  return { d, planted, permno, prc };
}

if (import.meta.main) {
  const seed = Number(process.argv[2] ?? 1);
  const dateAs = process.argv[3] === "date" ? "date" : "int";
  const { d, planted, permno, prc } = makeCrsp(seed, dateAs, process.argv[4] === "plant");
  const n = d.rows;
  const t = performance.now();
  const plan = planOf(d);
  const sh = plan.shape;
  console.log(`${n} rows: ${sh.kind}, entity ${sh.entity}, time ${sh.time} ${sh.frequency ?? ""}, key ${sh.key?.join("+") ?? "-"}`);
  console.log(`roles: ${plan.roles.map((r) => `${r.name}=${r.role}`).join(" ")}`);
  const e = examineAll(d, plan, { within: sh.entity ? [sh.entity] : [], time: sh.time, level: "balanced", exclude: [] });
  console.log(`${((performance.now() - t) / 1000).toFixed(1)} s`);
  for (const i of e.issues) {
    const p = i.p as { reason?: string; ratio?: number };
    console.log(`  w${i.weight} ${i.kind}${p?.reason ? " " + p.reason : ""}${p?.ratio ? " ×" + p.ratio : ""} ${i.column ?? ""}: ${i.count}`);
  }
  if (process.env.SHOW) for (const i of e.issues.filter((i) => i.column === "prc")) for (const r of i.rows.slice(0, 3)) {
    const f = permno[r];
    const own = prc.map((x, j) => [j, x] as const).filter(([j]) => permno[j] === f).map(([j, x]) => (j === r ? `[${x}]` : String(x)));
    console.log(`   ${i.kind} ${(i.p as { reason?: string }).reason} row ${r}: ${own.join(" ")}`);
  }
  for (const p of planted) console.log(`  planted: ${p}`);
}
