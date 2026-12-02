//! Column statistics in one pass over a file, on as many threads as asked,
//! the way SAS's PROC MEANS does it: the file is cut into parts that can be
//! read on their own (pages of a .sas7bdat file, ranges of fixed-width
//! records, Feather batches), each thread keeps a small summary per column
//! of the parts it reads, and the summaries are merged at the end. Nothing
//! is loaded or written.
//!
//! Per column: count and missing values, minimum and maximum, mean and
//! standard deviation (Welford's method, merged with Chan's formula), an
//! estimate of distinct values (HyperLogLog), and quartiles from a sample of
//! every k-th value, k doubling as the sample fills.

use std::path::Path;
use std::sync::Mutex;

use crate::engine::{ColumnStats, Format};
use crate::error::{Error, Result};
use crate::rows::{ColType, Sink, Value};

/// A part of a file whose rows can be read on their own, into a sink that
/// is first given the columns.
pub type Part = Box<dyn FnOnce(&mut dyn Sink) -> Result<()> + Send>;

/// Split `0..total` into at most `n` ranges of (start, count).
pub fn split(total: u64, n: usize) -> Vec<(u64, u64)> {
    let n = (n.max(1) as u64).min(total.max(1));
    let size = total.div_ceil(n);
    (0..n).map(|i| (i * size, size.min(total.saturating_sub(i * size)))).filter(|r| r.1 > 0).collect()
}

/// The parts of a file, aiming at `n`; one part for formats that can only
/// be read from the start.
fn parts(path: &Path, n: usize) -> Result<Vec<Part>> {
    let parts = match crate::rows::loadable(path) {
        Some(Format::Sas) => crate::meta::sas::parts(path, n)?,
        Some(Format::Stata) => crate::meta::stata::parts(path, n)?,
        Some(Format::Feather) => crate::meta::feather::parts(path, n)?,
        Some(Format::Spss) => crate::meta::spss::parts(path, n)?,
        _ => None,
    };
    Ok(parts.unwrap_or_else(|| {
        let path = path.to_path_buf();
        vec![Box::new(move |sink: &mut dyn Sink| crate::rows::read_rows(&path, sink)) as Part]
    }))
}

/// Statistics of every column of `path`, read on `threads` threads. `stop`
/// is asked now and then; once it says so, the work ends with an error.
pub fn profile(path: &Path, threads: usize, stop: &(dyn Fn() -> bool + Sync)) -> Result<Vec<ColumnStats>> {
    let threads = threads.max(1);
    // More parts than threads, so a thread that finishes early takes another.
    let queue = Mutex::new(parts(path, threads * 4)?);
    let per_thread = (SAMPLE / threads).max(4096);
    let background = crate::stats::in_background();
    let results: Vec<Result<Option<Summary>>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let queue = &queue;
                s.spawn(move || -> Result<Option<Summary>> {
                    if background {
                        crate::stats::background_priority();
                    }
                    let mut sum = Summary { cols: Vec::new(), rows: 0, target: per_thread, stop };
                    loop {
                        let Some(part) = queue.lock().unwrap().pop() else { break };
                        part(&mut sum)?;
                    }
                    Ok((!sum.cols.is_empty()).then_some(sum))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error::Other("statistics stopped".into())))).collect()
    });
    let mut merged: Option<Summary> = None;
    for r in results {
        if let Some(s) = r? {
            match &mut merged {
                None => merged = Some(s),
                Some(m) => m.merge(s),
            }
        }
    }
    let m = merged.ok_or_else(|| Error::Other("the file has no columns".into()))?;
    Ok(m.finish())
}

/// The sample kept for quartiles, across all threads.
const SAMPLE: usize = 131_072;

/// One thread's summary of the rows it has read.
struct Summary<'a> {
    cols: Vec<Col>,
    rows: u64,
    target: usize,
    stop: &'a (dyn Fn() -> bool + Sync),
}

impl Summary<'_> {
    fn merge(&mut self, other: Summary) {
        self.rows += other.rows;
        for (a, b) in self.cols.iter_mut().zip(other.cols) {
            a.merge(b);
        }
    }

    fn finish(self) -> Vec<ColumnStats> {
        let rows = self.rows;
        self.cols.into_iter().map(|c| c.finish(rows)).collect()
    }
}

impl Sink for Summary<'_> {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        if self.cols.is_empty() {
            self.cols = columns.iter().map(|(name, kind)| Col::new(name.clone(), *kind, self.target)).collect();
        }
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        self.rows += 1;
        if self.rows % 16_384 == 0 && (self.stop)() {
            return Err(Error::Other("Interrupted".into()));
        }
        for (c, v) in self.cols.iter_mut().zip(values) {
            c.add(v);
        }
        Ok(())
    }
}

/// HyperLogLog with 4096 registers: about 1.6% error.
struct Hll(Vec<u8>);

const HLL_BITS: u32 = 12;

impl Hll {
    fn new() -> Hll {
        Hll(vec![0; 1 << HLL_BITS])
    }

    fn add(&mut self, hash: u64) {
        let i = (hash >> (64 - HLL_BITS)) as usize;
        let rank = ((hash << HLL_BITS) | (1 << (HLL_BITS - 1))).leading_zeros() as u8 + 1;
        if rank > self.0[i] {
            self.0[i] = rank;
        }
    }

    fn merge(&mut self, other: &Hll) {
        for (a, b) in self.0.iter_mut().zip(&other.0) {
            *a = (*a).max(*b);
        }
    }

    fn estimate(&self) -> u64 {
        let m = self.0.len() as f64;
        let sum: f64 = self.0.iter().map(|&r| 2f64.powi(-(r as i32))).sum();
        let e = 0.7213 / (1.0 + 1.079 / m) * m * m / sum;
        let zeros = self.0.iter().filter(|&&r| r == 0).count();
        if e <= 2.5 * m && zeros > 0 {
            (m * (m / zeros as f64).ln()).round() as u64
        } else {
            e.round() as u64
        }
    }
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn hash_bytes(b: &[u8]) -> u64 {
    let mut h = b.len() as u64;
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        h = (h.rotate_left(5) ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let mut last = [0u8; 8];
    last[..chunks.remainder().len()].copy_from_slice(chunks.remainder());
    h = (h.rotate_left(5) ^ u64::from_le_bytes(last)).wrapping_mul(0x517c_c1b7_2722_0a95);
    mix(h)
}

/// The summary of one column.
struct Col {
    name: String,
    kind: ColType,
    /// Values that are not missing, and missing ones.
    n: u64,
    nulls: u64,
    mean: f64,
    m2: f64,
    /// The sum, with Neumaier's compensation, for a mean without the
    /// rounding a running mean gathers.
    sum: f64,
    carry: f64,
    /// The exact sum of whole numbers, as DuckDB keeps it.
    int_sum: i128,
    min: f64,
    max: f64,
    /// Exact ends of whole-number columns, which a double would round.
    min_i: i64,
    max_i: i64,
    min_text: Option<String>,
    max_text: Option<String>,
    hll: Hll,
    /// Every k-th value, for quartiles.
    sample: Vec<f64>,
    k: u64,
    target: usize,
}

impl Col {
    fn new(name: String, kind: ColType, target: usize) -> Col {
        Col {
            name,
            kind,
            n: 0,
            nulls: 0,
            mean: 0.0,
            m2: 0.0,
            sum: 0.0,
            carry: 0.0,
            int_sum: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            min_i: i64::MAX,
            max_i: i64::MIN,
            min_text: None,
            max_text: None,
            hll: Hll::new(),
            sample: Vec::new(),
            k: 1,
            target,
        }
    }

    fn add_sum(&mut self, x: f64) {
        let t = self.sum + x;
        self.carry += if self.sum.abs() >= x.abs() { (self.sum - t) + x } else { (x - t) + self.sum };
        self.sum = t;
    }

    fn number(&mut self, x: f64) {
        self.add_sum(x);
        let delta = x - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (x - self.mean);
        if x < self.min {
            self.min = x;
        }
        if x > self.max {
            self.max = x;
        }
        if self.n % self.k == 0 {
            self.sample.push(x);
            if self.sample.len() >= 2 * self.target {
                let mut i = 0;
                self.sample.retain(|_| {
                    i += 1;
                    i % 2 == 0
                });
                self.k *= 2;
            }
        }
    }

    fn add(&mut self, v: &Value) {
        if matches!(v, Value::Null) || matches!(v, Value::Float(f) if f.is_nan()) {
            self.nulls += 1;
            return;
        }
        self.n += 1;
        match v {
            Value::Int(i) => {
                self.hll.add(mix(*i as u64));
                self.min_i = self.min_i.min(*i);
                self.max_i = self.max_i.max(*i);
                self.int_sum += *i as i128;
                self.number(*i as f64);
            }
            Value::Float(f) => {
                let f = if *f == 0.0 { 0.0 } else { *f };
                self.hll.add(mix(f.to_bits()));
                self.number(f);
            }
            Value::Date(d) => {
                self.hll.add(mix(*d as i64 as u64));
                self.number(*d as f64);
            }
            Value::Timestamp(t) => {
                self.hll.add(mix(*t as u64));
                self.min_i = self.min_i.min(*t);
                self.max_i = self.max_i.max(*t);
                self.number(*t as f64);
            }
            Value::Bool(b) => {
                self.hll.add(mix(*b as u64));
                self.number(*b as u8 as f64);
            }
            Value::Text(s) => {
                self.hll.add(hash_bytes(s.as_bytes()));
                if self.min_text.as_ref().is_none_or(|m| s < m) {
                    self.min_text = Some(s.clone());
                }
                if self.max_text.as_ref().is_none_or(|m| s > m) {
                    self.max_text = Some(s.clone());
                }
            }
            Value::Null => {}
        }
    }

    fn merge(&mut self, b: Col) {
        let n = self.n + b.n;
        if b.n > 0 {
            let delta = b.mean - self.mean;
            self.mean += delta * b.n as f64 / n as f64;
            self.m2 += b.m2 + delta * delta * self.n as f64 * b.n as f64 / n as f64;
        }
        self.n = n;
        self.add_sum(b.sum);
        self.add_sum(b.carry);
        self.int_sum += b.int_sum;
        self.nulls += b.nulls;
        self.min = self.min.min(b.min);
        self.max = self.max.max(b.max);
        self.min_i = self.min_i.min(b.min_i);
        self.max_i = self.max_i.max(b.max_i);
        if let Some(t) = b.min_text {
            if self.min_text.as_ref().is_none_or(|m| &t < m) {
                self.min_text = Some(t);
            }
        }
        if let Some(t) = b.max_text {
            if self.max_text.as_ref().is_none_or(|m| &t > m) {
                self.max_text = Some(t);
            }
        }
        self.hll.merge(&b.hll);
        // Each value stands for k of the column's values; weights are kept
        // by repeating the sample of the smaller k.
        let (mut mine, other) = (std::mem::take(&mut self.sample), b.sample);
        let k = self.k.max(b.k);
        let thin = |s: Vec<f64>, from: u64| -> Vec<f64> { s.into_iter().step_by((k / from).max(1) as usize).collect() };
        mine = thin(mine, self.k);
        mine.extend(thin(other, b.k));
        self.sample = mine;
        self.k = k;
    }

    fn finish(mut self, rows: u64) -> ColumnStats {
        let numeric = matches!(self.kind, ColType::Int | ColType::Float);
        let has = self.n > 0;
        let mean = if self.kind == ColType::Int {
            self.int_sum as f64 / self.n.max(1) as f64
        } else {
            (self.sum + self.carry) / self.n.max(1) as f64
        };
        let show = |x: f64, kind: ColType| -> String {
            match kind {
                ColType::Int => (x.round() as i64).to_string(),
                ColType::Date => crate::window::date(x.round() as i64),
                ColType::Timestamp => crate::window::timestamp(x.round() as i64),
                ColType::Bool => (x != 0.0).to_string(),
                _ => crate::window::double(x),
            }
        };
        let (min, max) = match self.kind {
            _ if !has => (None, None),
            ColType::Text => (self.min_text.take(), self.max_text.take()),
            ColType::Int => (Some(self.min_i.to_string()), Some(self.max_i.to_string())),
            ColType::Timestamp => (Some(crate::window::timestamp(self.min_i)), Some(crate::window::timestamp(self.max_i))),
            k => (Some(show(self.min, k)), Some(show(self.max, k))),
        };
        self.sample.sort_by(|a, b| a.total_cmp(b));
        let quantile = |q: f64| -> Option<String> {
            if self.sample.is_empty() || matches!(self.kind, ColType::Text | ColType::Bool) {
                return None;
            }
            let i = ((q * self.sample.len() as f64).ceil() as usize).saturating_sub(1).min(self.sample.len() - 1);
            Some(show(self.sample[i], self.kind))
        };
        ColumnStats {
            dtype: self.kind.sql().to_string(),
            min,
            max,
            approx_unique: Some(self.hll.estimate().min(self.n).to_string()),
            // Like DuckDB, the mean of dates and times is a time.
            mean: match self.kind {
                _ if !has => None,
                ColType::Int | ColType::Float => Some(crate::window::double(mean)),
                ColType::Date => Some(crate::window::timestamp((mean * 86_400_000_000.0).round() as i64)),
                ColType::Timestamp => Some(crate::window::timestamp(mean.round() as i64)),
                _ => None,
            },
            std: (numeric && self.n > 1).then(|| crate::window::double((self.m2 / (self.n - 1) as f64).sqrt())),
            q25: quantile(0.25),
            q50: quantile(0.5),
            q75: quantile(0.75),
            null_percentage: Some(format!("{:.2}", if rows == 0 { 0.0 } else { self.nulls as f64 * 100.0 / rows as f64 })),
            name: self.name,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Statistics of FRDS_PROFILE_FILE: the old way (load into a database
    /// file, then summarize) against one pass on 1 and on all threads.
    #[test]
    #[ignore]
    fn bench_profile() {
        let Ok(f) = std::env::var("FRDS_PROFILE_FILE") else { return };
        let path = std::path::PathBuf::from(f);
        let stop = || false;
        if std::env::var("FRDS_OLD").is_ok() {
            let dir = tempfile::tempdir().unwrap();
            let conn = crate::engine::offline_connection().unwrap();
            let file = dir.path().join("t.duckdb");
            conn.execute_batch(&format!("SET threads = 1; ATTACH '{}' AS x; USE x;", file.display())).unwrap();
            let t = std::time::Instant::now();
            crate::rows::load(&conn, "t", &path).unwrap();
            let loaded = t.elapsed();
            crate::stats::summarize(&conn, "x.t").unwrap();
            println!("old way, 1 thread: load {:.1}s, total {:.1}s", loaded.as_secs_f64(), t.elapsed().as_secs_f64());
        }
        let all = std::thread::available_parallelism().unwrap().get();
        for threads in [1, all] {
            let t = std::time::Instant::now();
            let s = profile(&path, threads, &stop).unwrap();
            println!("one pass, {threads:>2} threads: {:.1}s ({} columns; {} {:?} {:?})", t.elapsed().as_secs_f64(), s.len(), s[0].name, s[0].mean, s[0].q50);
        }
    }

    #[test]
    fn splits_evenly() {
        assert_eq!(split(10, 3), [(0, 4), (4, 4), (8, 2)]);
        assert_eq!(split(2, 8), [(0, 1), (1, 1)]);
        assert!(split(0, 4).is_empty());
    }

    #[test]
    fn counts_distinct_values_closely() {
        for n in [10u64, 1_000, 100_000, 2_000_000] {
            let mut h = Hll::new();
            for i in 0..n {
                h.add(mix(i));
            }
            let e = h.estimate() as f64;
            assert!((e - n as f64).abs() / n as f64 <= 0.05, "{n}: {e}");
        }
    }

    #[test]
    fn merging_threads_gives_the_same_moments() {
        let values: Vec<f64> = (0..100_000).map(|i| ((i * 7919) % 1000) as f64 * 0.5 - 100.0).collect();
        let stop = || false;
        let mut one = Summary { cols: vec![Col::new("x".into(), ColType::Float, 4096)], rows: 0, target: 4096, stop: &stop };
        for v in &values {
            one.row(&[Value::Float(*v)]).unwrap();
        }
        let mut parts: Vec<Summary> = (0..4).map(|_| Summary { cols: vec![Col::new("x".into(), ColType::Float, 1024)], rows: 0, target: 1024, stop: &stop }).collect();
        for (i, v) in values.iter().enumerate() {
            parts[i % 4].row(&[Value::Float(*v)]).unwrap();
        }
        let mut merged = parts.remove(0);
        for p in parts {
            merged.merge(p);
        }
        let (a, b) = (one.finish().remove(0), merged.finish().remove(0));
        let num = |s: &Option<String>| s.as_deref().unwrap().parse::<f64>().unwrap();
        assert!((num(&a.mean) - num(&b.mean)).abs() < 1e-9);
        assert!((num(&a.std) - num(&b.std)).abs() < 1e-9);
        assert_eq!((a.min, a.max), (b.min, b.max));
        assert!((num(&b.q50) - 149.75).abs() < 5.0, "{:?}", b.q50);
    }
}
