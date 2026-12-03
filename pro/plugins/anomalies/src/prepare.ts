// Which columns go into the forest, and on what scale.
//
// Research data are heavy-tailed: market values, volumes and prices span
// orders of magnitude, and on their raw scale the largest firms would fill
// the list of unusual rows. Each column is put on a robust, log-like scale,
// asinh((x - median) / scale), which keeps the middle linear and the tails
// logarithmic: a price recorded in cents, a sign flipped or a date ninety
// years off still stands far out, a large firm does not.

export interface Column {
  name: string;
  values: Float64Array;
}

export interface Prepared {
  /** The columns used, transformed. */
  columns: Float64Array[];
  names: string[];
  /** Why each other column was left out. */
  skipped: { name: string; why: "constant" | "missing" }[];
  /** The scale of each used column: x' = asinh((x - centre) / scale). */
  centre: number[];
  scale: number[];
}

export interface PrepareOptions {
  /** Put columns on the robust log-like scale (default true). */
  robust?: boolean;
  /**
   * A panel's entity, such as a firm identifier: each value is then
   * measured against the entity's own values (its median and spread), on
   * the same robust scale, so that a price a hundred times the firm's usual
   * one stands out even when other firms' prices are that high.
   */
  group?: Float64Array;
  /** Rows to estimate medians and scales from (default 20,000). */
  sample?: number;
}

function quantile(sorted: Float64Array, q: number): number {
  if (sorted.length === 0) return NaN;
  const i = (sorted.length - 1) * q;
  const lo = Math.floor(i);
  const hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

export function prepare(input: Column[], opts: PrepareOptions = {}): Prepared {
  const robust = opts.robust ?? true;
  const out: Prepared = { columns: [], names: [], skipped: [], centre: [], scale: [] };
  for (const col of input) {
    const v = col.values;
    const step = Math.max(1, Math.floor(v.length / (opts.sample ?? 20_000)));
    const seen: number[] = [];
    for (let i = 0; i < v.length; i += step) if (!Number.isNaN(v[i])) seen.push(v[i]);
    if (seen.length === 0) {
      out.skipped.push({ name: col.name, why: "missing" });
      continue;
    }
    const sorted = Float64Array.from(seen).sort();
    let constant = sorted[0] === sorted[sorted.length - 1];
    if (constant) {
      // The sample may have missed the rare different value.
      for (let i = 0; i < v.length && constant; i++) if (!Number.isNaN(v[i]) && v[i] !== sorted[0]) constant = false;
    }
    if (constant) {
      out.skipped.push({ name: col.name, why: "constant" });
      continue;
    }
    let centre = 0;
    let scale = 1;
    let values = v;
    if (robust) {
      centre = quantile(sorted, 0.5);
      const dev = Float64Array.from(seen, (x) => Math.abs(x - centre)).sort();
      scale = quantile(dev, 0.5) * 1.4826;
      if (!(scale > 0)) scale = (quantile(sorted, 0.95) - quantile(sorted, 0.05)) / 3.29;
      if (!(scale > 0)) scale = (sorted[sorted.length - 1] - sorted[0]) / 2 || 1;
      values = new Float64Array(v.length);
      for (let i = 0; i < v.length; i++) values[i] = Math.asinh((v[i] - centre) / scale);
    }
    if (opts.group && robust) values = withinGroup(v, opts.group, scale);
    out.columns.push(values);
    out.names.push(col.name);
    out.centre.push(centre);
    out.scale.push(scale);
  }
  return out;
}

/**
 * Each value's distance from its group's median, in units of the group's
 * median absolute deviation (or, for groups too small or too steady to have
 * one, of the column's), on the asinh scale. Values of a group with a single
 * row are 0: there is nothing to measure them against.
 */
function withinGroup(v: Float64Array, group: Float64Array, columnScale: number): Float64Array {
  const rows = new Map<number, number[]>();
  for (let i = 0; i < v.length; i++) {
    const g = group[i];
    let list = rows.get(g);
    if (!list) rows.set(g, (list = []));
    list.push(i);
  }
  const out = new Float64Array(v.length);
  for (const idx of rows.values()) {
    const vals = idx.map((i) => v[i]).filter((x) => !Number.isNaN(x));
    if (vals.length < 2) {
      for (const i of idx) out[i] = Number.isNaN(v[i]) ? NaN : 0;
      continue;
    }
    const sorted = Float64Array.from(vals).sort();
    const med = quantile(sorted, 0.5);
    const dev = Float64Array.from(vals, (x) => Math.abs(x - med)).sort();
    // A group's own spread, but never far below the column's: a firm whose
    // leverage barely moves should not make every tiny change look odd.
    const scale = Math.max(quantile(dev, 0.5) * 1.4826, columnScale * 0.05) || columnScale || 1;
    for (const i of idx) out[i] = Math.asinh((v[i] - med) / scale);
  }
  return out;
}
