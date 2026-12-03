// Synthetic datasets of other shapes than the firm-month panel, each clean
// or with planted errors whose rows and columns are known: a cross-section
// of firms, a daily series, a log of transactions, and a survey.

import { rng } from "../plugins/anomalies/src/iforest.ts";

export interface Column {
  name: string;
  /** DuckDB's type name, as frds reports it. */
  dtype: string;
  /** Numbers (dates as days since 1970), or text. */
  values: Float64Array | (string | null)[];
}

export interface Planted {
  kind: string;
  column: string;
  rows: number[];
}

export interface Dataset {
  shape: "cross-section" | "series" | "events" | "survey";
  columns: Column[];
  planted: Planted[];
}

function tools(seed: number) {
  const r = rng(seed);
  const normal = () => Math.sqrt(-2 * Math.log(Math.max(r(), 1e-12))) * Math.cos(2 * Math.PI * r());
  const pick = <T,>(xs: T[]) => xs[Math.floor(r() * xs.length)];
  const used = new Set<number>();
  const rows = (n: number, k: number) => {
    const out: number[] = [];
    while (out.length < k) {
      const i = Math.floor(r() * n);
      if (!used.has(i)) {
        used.add(i);
        out.push(i);
      }
    }
    return out.sort((a, b) => a - b);
  };
  return { r, normal, pick, rows };
}

const day = (y: number, m: number, d: number) => Date.UTC(y, m - 1, d) / 86_400_000;

/** Firms in one year: identifiers, text categories, sizes and ratios. */
export function crossSection(seed = 1, plant = true, n = 20_000): Dataset {
  const { r, normal, pick, rows } = tools(seed);
  const industries = ["Retail", "Manufacturing", "Utilities", "Finance", "Energy", "Health", "Technology", "Transport", "Mining", "Media", "Telecom", "Construction"];
  const states = Array.from({ length: 50 }, (_, i) => `S${String(i).padStart(2, "0")}`);
  const gvkey = Float64Array.from({ length: n }, (_, i) => 1000 + i * 3);
  const industry: (string | null)[] = Array.from({ length: n }, () => pick(industries));
  const state: (string | null)[] = Array.from({ length: n }, () => pick(states));
  const assets = Float64Array.from({ length: n }, () => Math.exp(6 + 2 * normal()));
  const sales = Float64Array.from(assets, (a) => a * Math.exp(-0.3 + 0.4 * normal()));
  const employees = Float64Array.from(assets, (a) => Math.round(Math.exp(Math.log(a) * 0.7 + 0.5 * normal())));
  const roa = Float64Array.from({ length: n }, () => 0.04 + 0.06 * normal());
  const founded = Float64Array.from({ length: n }, () => Math.round(1950 + 70 * r()));
  const planted: Planted[] = [];
  const columns: Column[] = [
    { name: "gvkey", dtype: "BIGINT", values: gvkey },
    { name: "industry", dtype: "VARCHAR", values: industry },
    { name: "state", dtype: "VARCHAR", values: state },
    { name: "assets", dtype: "DOUBLE", values: assets },
    { name: "sales", dtype: "DOUBLE", values: sales },
    { name: "employees", dtype: "BIGINT", values: employees },
    { name: "roa", dtype: "DOUBLE", values: roa },
    { name: "founded", dtype: "BIGINT", values: founded },
  ];
  if (plant) {
    let rs = rows(n, 40);
    for (const i of rs) industry[i] = industry[i]!.toLowerCase() + (r() < 0.5 ? " " : "");
    planted.push({ kind: "text variants", column: "industry", rows: rs });
    rs = rows(n, 3);
    for (const i of rs) industry[i] = "Manufactring";
    planted.push({ kind: "rare level (typo)", column: "industry", rows: rs });
    rs = rows(n, 60);
    for (const i of rs) employees[i] = -99;
    planted.push({ kind: "missing code -99", column: "employees", rows: rs });
    rs = rows(n, 30);
    for (const i of rs) assets[i] *= 1000;
    planted.push({ kind: "assets x1000", column: "assets", rows: rs });
    const copy = Float64Array.from(sales);
    columns.push({ name: "sales_usd", dtype: "DOUBLE", values: copy });
    planted.push({ kind: "identical columns", column: "sales_usd", rows: [] });
  }
  return { shape: "cross-section", columns, planted };
}

/** One market's daily prices and volume over twenty years. */
export function series(seed = 1, plant = true, n = 5_000): Dataset {
  const { normal, rows } = tools(seed);
  const date = new Float64Array(n);
  let d = day(2000, 1, 3);
  for (let i = 0; i < n; i++) {
    date[i] = d;
    d += new Date(d * 86_400_000).getUTCDay() === 5 ? 3 : 1;
  }
  const ret = Float64Array.from({ length: n }, () => 0.0003 + 0.012 * normal());
  const price = new Float64Array(n);
  let p = 100;
  for (let i = 0; i < n; i++) price[i] = p = p * (1 + ret[i]);
  const volume = Float64Array.from({ length: n }, () => Math.exp(14 + 0.4 * normal()));
  const planted: Planted[] = [];
  if (plant) {
    let rs = rows(n, 5).filter((i) => i > 0 && i < n - 1);
    for (const i of rs) price[i] *= 10;
    planted.push({ kind: "price x10 one day", column: "price", rows: rs });
    for (let i = 3000; i < n; i++) volume[i] /= 1000;
    planted.push({ kind: "volume in thousands from day 3000", column: "volume", rows: [3000] });
    for (let i = 1000; i < 1100; i++) ret[i] = NaN;
    planted.push({ kind: "ret missing for 100 days", column: "ret", rows: [1000] });
    rs = rows(n, 5);
    for (const i of rs) date[i] = day(1900, 1, 1);
    planted.push({ kind: "placeholder date 1900-01-01", column: "date", rows: rs });
  }
  return {
    shape: "series",
    columns: [
      { name: "date", dtype: "DATE", values: date },
      { name: "price", dtype: "DOUBLE", values: price },
      { name: "ret", dtype: "DOUBLE", values: ret },
      { name: "volume", dtype: "DOUBLE", values: volume },
    ],
    planted,
  };
}

/** Customers' purchases: many rows per customer, at irregular times. */
export function events(seed = 1, plant = true, customers = 500): Dataset {
  const { r, normal, pick, rows } = tools(seed);
  const id: number[] = [];
  const time: number[] = [];
  const amount: number[] = [];
  const qty: number[] = [];
  const currency: (string | null)[] = [];
  for (let c = 0; c < customers; c++) {
    const k = 10 + Math.floor(r() * 60);
    let t = day(2020, 1, 1) * 86_400 + r() * 86_400 * 30;
    const cur = pick(["USD", "USD", "EUR", "GBP"]);
    const size = normal();
    for (let j = 0; j < k; j++) {
      t += -Math.log(Math.max(r(), 1e-9)) * 86_400 * 7;
      id.push(70_000 + c);
      time.push(Math.round(t));
      amount.push(Math.round(Math.exp(3.5 + 0.5 * size + 0.8 * normal()) * 100) / 100);
      qty.push(1 + Math.floor(-Math.log(Math.max(r(), 1e-9)) * 2));
      currency.push(cur);
    }
  }
  const n = id.length;
  const amt = Float64Array.from(amount);
  const q = Float64Array.from(qty);
  const planted: Planted[] = [];
  const columns = (): Column[] => [
    { name: "customer_id", dtype: "BIGINT", values: Float64Array.from(id) },
    { name: "ts", dtype: "TIMESTAMP", values: Float64Array.from(time) },
    { name: "amount", dtype: "DOUBLE", values: amt },
    { name: "qty", dtype: "BIGINT", values: q },
    { name: "currency", dtype: "VARCHAR", values: currency },
  ];
  if (plant) {
    let rs = rows(n, 30);
    for (const i of rs) amt[i] *= 100;
    planted.push({ kind: "amount in cents", column: "amount", rows: rs });
    rs = rows(n, 20);
    for (const i of rs) currency[i] = currency[i]!.toLowerCase();
    planted.push({ kind: "currency variants", column: "currency", rows: rs });
    rs = rows(n, 15);
    for (const i of rs) q[i] = -q[i];
    planted.push({ kind: "negative qty", column: "qty", rows: rs });
    // Rows entered twice.
    rs = rows(n, 25);
    const cols = columns();
    const out = cols.map((c) => (c.values instanceof Float64Array ? [...c.values] : [...c.values]));
    for (const i of rs) out.forEach((v, j) => (v as unknown[]).push((cols[j].values as ArrayLike<unknown>)[i]));
    planted.push({ kind: "rows entered twice", column: "", rows: rs });
    return {
      shape: "events",
      columns: cols.map((c, j) => ({ ...c, values: c.dtype === "VARCHAR" ? (out[j] as (string | null)[]) : Float64Array.from(out[j] as number[]) })),
      planted,
    };
  }
  return { shape: "events", columns: columns(), planted };
}

/** Answers to a survey: coded items, ages, incomes, regions. */
export function survey(seed = 1, plant = true, n = 3_000): Dataset {
  const { r, normal, pick, rows } = tools(seed);
  const respondent = Float64Array.from({ length: n }, (_, i) => i + 1);
  const items = Array.from({ length: 10 }, () => Float64Array.from({ length: n }, () => Math.min(5, Math.max(1, Math.round(3 + 1.1 * normal())))));
  const age = Float64Array.from({ length: n }, () => Math.round(18 + 60 * r()));
  const income = Float64Array.from({ length: n }, () => Math.round(Math.exp(10.5 + 0.6 * normal())));
  const region: (string | null)[] = Array.from({ length: n }, () => pick(["North", "South", "East", "West", "Central"]));
  const gender: (string | null)[] = Array.from({ length: n }, () => pick(["F", "M"]));
  const planted: Planted[] = [];
  if (plant) {
    let rs = rows(n, 150);
    for (const i of rs) items[2][i] = -99;
    planted.push({ kind: "missing code -99", column: "q3", rows: rs });
    rs = rows(n, 80);
    for (const i of rs) income[i] = -999;
    planted.push({ kind: "missing code -999", column: "income", rows: rs });
    rs = rows(n, 20);
    for (const i of rs) age[i] = 999;
    planted.push({ kind: "missing code 999", column: "age", rows: rs });
    rs = rows(n, 25);
    for (const i of rs) region[i] = region[i]!.toLowerCase() + " ";
    planted.push({ kind: "text variants", column: "region", rows: rs });
    rs = rows(n, 10);
    for (const i of rs) items[6][i] = 6;
    planted.push({ kind: "answer off the scale", column: "q7", rows: rs });
  }
  return {
    shape: "survey",
    columns: [
      { name: "respondent", dtype: "BIGINT", values: respondent },
      ...items.map((v, k) => ({ name: `q${k + 1}`, dtype: "BIGINT", values: v })),
      { name: "age", dtype: "BIGINT", values: age },
      { name: "income", dtype: "BIGINT", values: income },
      { name: "region", dtype: "VARCHAR", values: region },
      { name: "gender", dtype: "VARCHAR", values: gender },
    ],
    planted,
  };
}

export const SHAPES = { crossSection, series, events, survey };
