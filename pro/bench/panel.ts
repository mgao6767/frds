// A synthetic firm-month panel with planted errors whose rows and variables
// are known, to measure whether anomalies are found and the right variable
// is blamed.
//
//   node bench/panel.ts <out-folder> [firms] [months]
//
// Writes panel.csv and truth.json: for each planted row, the kind of error
// and the variables it touched.

import { writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import { rng } from "../plugins/anomalies/src/iforest.ts";

export interface Planted {
  row: number;
  kind: string;
  vars: string[];
}

/**
 * `extra` adds row-level errors after the cell-level ones: a price three
 * times its month's (and back the next), a row carrying another firm's
 * values, a firm-month repeated, and a market value that no longer equals
 * price times shares.
 */
export function makePanel(firms: number, months: number, seed = 1, plant = true, extra = false): { names: string[]; cols: Float64Array[]; planted: Planted[] } {
  const r = rng(seed);
  const normal = () => {
    const u = Math.max(r(), 1e-12);
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  };
  // Student t with 4 degrees of freedom, for returns.
  const t4 = () => normal() / Math.sqrt((normal() ** 2 + normal() ** 2 + normal() ** 2 + normal() ** 2) / 4);
  const n = firms * months;
  const names = ["permno", "date", "ret", "prc", "shrout", "mktcap", "vol", "bm", "lev", "sic", "exchcd", "const"];
  const cols = names.map(() => new Float64Array(n));
  const [permno, date, ret, prc, shrout, mktcap, vol, bm, lev, sic, exchcd, konst] = cols;
  let row = 0;
  for (let f = 0; f < firms; f++) {
    const size = normal() * 1.5;
    let p = Math.exp(3 + normal());
    const sh = Math.exp(9 + size);
    const industry = 1000 + Math.floor(r() * 90) * 100;
    const exch = 1 + Math.floor(r() * 3);
    const leverage = Math.min(0.95, Math.max(0.01, 0.3 + 0.15 * normal()));
    for (let m = 0; m < months; m++) {
      const rt = 0.01 + 0.08 * t4();
      p = Math.max(0.5, p * (1 + rt));
      permno[row] = 10000 + f;
      date[row] = 10957 + m * 30; // days since 1970, monthly from 2000
      ret[row] = r() < 0.02 ? NaN : rt;
      prc[row] = p;
      shrout[row] = sh * (1 + 0.01 * normal());
      mktcap[row] = prc[row] * shrout[row];
      vol[row] = Math.exp(Math.log(mktcap[row]) * 0.6 + normal() * 0.5);
      bm[row] = Math.exp(-0.5 + 0.6 * normal() - 0.1 * size);
      lev[row] = Math.min(0.99, Math.max(0, leverage + 0.02 * normal()));
      sic[row] = industry;
      exchcd[row] = exch;
      konst[row] = 1;
      row++;
    }
  }
  // Planted errors, in rows spread at random, 40 of each kind.
  const planted: Planted[] = [];
  const used = new Set<number>();
  const pick = () => {
    for (;;) {
      const i = Math.floor(r() * n);
      if (!used.has(i)) {
        used.add(i);
        return i;
      }
    }
  };
  for (let k = 0; k < (plant ? 40 : 0); k++) {
    let i = pick();
    prc[i] *= 100; // a price in cents; market cap left as it was
    planted.push({ row: i, kind: "price x100", vars: ["prc"] });
    i = pick();
    prc[i] = -prc[i]; // CRSP's bid-ask midpoint sign, kept
    planted.push({ row: i, kind: "negative price", vars: ["prc"] });
    i = pick();
    [bm[i], lev[i]] = [lev[i], bm[i]]; // two columns swapped
    planted.push({ row: i, kind: "bm and lev swapped", vars: ["bm", "lev"] });
    i = pick();
    if (!Number.isNaN(ret[i])) ret[i] *= 100; // in percent
    planted.push({ row: i, kind: "return in percent", vars: ["ret"] });
    i = pick();
    date[i] += 365 * 90; // a year typed as 20xx instead of 19xx/20xx
    planted.push({ row: i, kind: "date 90 years off", vars: ["date"] });
  }
  for (let k = 0; k < (plant && extra ? 40 : 0); k++) {
    let i = pick();
    prc[i] *= 3;
    planted.push({ row: i, kind: "price x3 one month", vars: ["prc"] });
    i = pick();
    let j = pick();
    while (permno[j] === permno[i]) j = pick();
    for (const c of [prc, shrout, mktcap, vol, bm, lev]) c[i] = c[j];
    planted.push({ row: i, kind: "another firm's values", vars: ["prc", "shrout", "mktcap", "vol", "bm", "lev"] });
    i = pick();
    if (i % months === 0) i++;
    used.add(i);
    date[i] = date[i - 1];
    planted.push({ row: i, kind: "firm-month repeated", vars: ["date"] });
    i = pick();
    mktcap[i] *= 1.8;
    planted.push({ row: i, kind: "mktcap not prc x shrout", vars: ["mktcap"] });
  }
  return { names, cols, planted };
}

if (import.meta.main) {
  const [out = "bench-out", firms = "2000", months = "60"] = process.argv.slice(2);
  mkdirSync(out, { recursive: true });
  const { names, cols, planted } = makePanel(Number(firms), Number(months));
  const n = cols[0].length;
  const lines = [names.join(",")];
  for (let i = 0; i < n; i++) lines.push(cols.map((c) => (Number.isNaN(c[i]) ? "" : String(c[i]))).join(","));
  writeFileSync(join(out, "panel.csv"), lines.join("\n") + "\n");
  writeFileSync(join(out, "truth.json"), JSON.stringify(planted));
  console.log(`${n} rows, ${planted.length} planted, in ${out}`);
}
