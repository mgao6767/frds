//! Small statistics shared by the checks, as the TypeScript engine computed
//! them, so the two agree value for value.

/// Values sorted ascending, NaN left out.
pub fn sorted(v: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut s: Vec<f64> = v.into_iter().filter(|x| !x.is_nan()).collect();
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

/// Finite values sorted ascending.
pub fn sorted_finite(v: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut s: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

/// The middle value of a sorted list (the upper of two), NaN when empty.
pub fn median(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        f64::NAN
    } else {
        sorted[sorted.len() / 2]
    }
}

/// The median of finite values in any order, as `median` of them sorted would
/// give: found by selection, not a whole sort, where only the middle is wanted.
pub fn median_of(v: impl IntoIterator<Item = f64>) -> f64 {
    let mut s: Vec<f64> = v.into_iter().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    let k = s.len() / 2;
    *s.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

/// The value at share `q` of a sorted list, by index, NaN when empty.
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() as f64 * q).floor() as usize).min(sorted.len() - 1)]
}

/// The value at share `q`, between neighbours.
pub fn quantile_between(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = (sorted.len() - 1) as f64 * q;
    let (lo, hi) = (i.floor() as usize, i.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo as f64)
}

/// The distance a column's own extremes reach: its 99.9th percentile, or on a
/// short column, where that would be its largest value, the distance below
/// its few largest; held in by the tail's shape, so that errors, when there
/// are more than a few, cannot push it out and hide themselves; never under
/// 3.5 robust deviations.
pub fn extremes(distances: &[f64]) -> f64 {
    // Percentiles from an even sample of at most 400,000.
    let step = (distances.len() / 400_000).max(1);
    let d = sorted_finite(distances.iter().step_by(step).copied());
    let n = d.len() as f64;
    if d.len() < 200 {
        return quantile(&d, 0.5f64.max(1.0 - 5.0 / n)).max(3.5);
    }
    let (a, b, p) = if d.len() >= 5000 { (0.99, 0.995, 0.999) } else { (0.9, 0.95, 0.95f64.max(1.0 - 5.0 / n)) };
    let qa = quantile(&d, a);
    let qb = quantile(&d, b);
    let qp = quantile(&d, p);
    let shaped = if qa > 0.0 { qb * (qb / qa).powf(((1.0 - b) / (1.0 - p)).ln() / ((1.0 - a) / (1.0 - b)).ln()) } else { qp };
    qp.min(shaped).max(3.5)
}

/// JavaScript's `Math.round`: halves go up.
pub fn round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// A number to `digits` significant digits, as JavaScript's `toPrecision`.
pub fn to_precision(x: f64, digits: usize) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    format!("{:.*e}", digits - 1, x).parse().unwrap_or(x)
}

/// A key for a number as JavaScript's `Map` and `Set` compare them: every NaN
/// alike, and -0 the same as 0.
pub fn num_key(x: f64) -> u64 {
    if x.is_nan() {
        0x7ff8_0000_0000_0000
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// Whether a number is a whole one, as `Number.isInteger`.
pub fn is_integer(x: f64) -> bool {
    x.is_finite() && x.fract() == 0.0
}
