//! Column statistics in one pass over a file, on as many threads as asked,
//! the way SAS's PROC MEANS does it: each thread keeps a small summary per
//! column of the rows it reads, and the summaries are merged at the end.
//! Nothing is loaded or written.
//!
//! The file is read front to back by one thread, in blocks of whole pages or
//! records of about 8 MB, which the other threads decode. A disk reads
//! fastest that way, a hard disk above all: threads each reading a part of
//! their own would send its head back and forth between the parts. Feather
//! files, read by batch, are cut into ranges of batches instead.
//!
//! Per column: count and missing values, minimum and maximum, mean and
//! standard deviation (Welford's method, merged with Chan's formula), an
//! estimate of distinct values (HyperLogLog), and quartiles from a sample of
//! every k-th value, k doubling as the sample fills.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::sync::Mutex;

use crate::engine::{ColumnStats, Format};
use crate::error::{Error, Result};
use crate::rows::{ColType, Sink, Value};

/// A part of a file whose rows can be read on their own, into a sink that
/// is first given the columns.
pub type Part = Box<dyn FnOnce(&mut dyn Sink) -> Result<()> + Send>;

/// Reads the next block of a file; `None` at the end.
pub type ReadBlock = Box<dyn FnMut() -> Result<Option<Vec<u8>>> + Send>;
/// Turns a block into rows.
pub type DecodeBlock = Box<dyn Fn(&[u8], &mut dyn Sink) -> Result<()> + Send + Sync>;

/// Reads block `i` wherever it lies, for disks that serve many reads at once; `None` past the end.
pub type ReadAt = std::sync::Arc<dyn Fn(usize) -> Result<Option<Vec<u8>>> + Send + Sync>;

/// A file read front to back in blocks, each decoded on its own.
pub struct Blocks {
    pub columns: Vec<(String, ColType)>,
    /// The next block of whole pages or records; `None` at the end.
    pub read: ReadBlock,
    /// Any block by its number, for formats whose blocks lie at known places.
    pub read_at: Option<ReadAt>,
    /// The rows of a block, into a sink already given the columns.
    pub decode: DecodeBlock,
}

/// About how much is read at a time.
pub const BLOCK_BYTES: usize = 8 << 20;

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
        Some(Format::Feather) => crate::meta::feather::parts(path, n)?,
        _ => None,
    };
    Ok(parts.unwrap_or_else(|| {
        let path = path.to_path_buf();
        vec![Box::new(move |sink: &mut dyn Sink| crate::rows::read_rows(&path, sink)) as Part]
    }))
}

/// The file as blocks to read in order and decode on their own, for formats that can be.
pub fn blocks_of(path: &Path) -> Result<Option<Blocks>> {
    match crate::rows::loadable(path) {
        Some(Format::Sas) => crate::meta::sas::blocks(path),
        Some(Format::Stata) => crate::meta::stata::blocks(path),
        Some(Format::Spss) => crate::meta::spss::blocks(path),
        _ => Ok(None),
    }
}

/// Some columns of every row, read in blocks by one thread and decoded on
/// all the others, handed on in file order: a chunk per block, then `None`.
/// Stops when nobody takes the chunks any more.
pub fn scan_blocks(b: Blocks, names: &[String], tx: &std::sync::mpsc::SyncSender<Result<Option<crate::columns::Columns>>>, coded: bool, disk: crate::disk::Disk) {
    use rayon::prelude::*;
    let Blocks { columns, mut read, decode, read_at } = b;
    let threads = rayon::current_num_threads().max(1);
    let collector = || if coded { crate::columns::Collector::coded(names) } else { crate::columns::Collector::new(names, 0, u64::MAX) };
    // A solid-state disk serves many reads at once: each thread reads a block and decodes it, in order.
    if let (crate::disk::Disk::Solid, Some(read_at)) = (disk, read_at) {
        let mut first = 0;
        loop {
            let got: Vec<Result<Option<crate::columns::Columns>>> = (first..first + threads * 2)
                .into_par_iter()
                .map(|k| {
                    let Some(block) = read_at(k)? else { return Ok(None) };
                    let mut c = collector();
                    c.columns(&columns)?;
                    decode(&block, &mut c)?;
                    Ok(Some(c.into_columns()))
                })
                .collect();
            for g in got {
                match g {
                    Ok(Some(c)) => {
                        if tx.send(Ok(Some(c))).is_err() {
                            return;
                        }
                    }
                    Ok(None) => {
                        let _ = tx.send(Ok(None));
                        return;
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                }
            }
            first += threads * 2;
        }
    }
    // A hard disk is read front to back by one thread, so its head never goes back and forth.
    // A few blocks ahead of the decoders, so the disk never waits for them.
    let (btx, brx) = sync_channel::<Vec<u8>>(threads * 2);
    let failed: Mutex<Option<Error>> = Mutex::new(None);
    std::thread::scope(|s| {
        let failed = &failed;
        s.spawn(move || loop {
            match read() {
                Ok(Some(block)) => {
                    if btx.send(block).is_err() {
                        return;
                    }
                }
                Ok(None) => return,
                Err(e) => {
                    *failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e);
                    return;
                }
            }
        });
        // Taking the receiver along: dropped on the way out, it stops the reader.
        let brx = brx;
        loop {
            let group: Vec<Vec<u8>> = brx.iter().take(threads).collect();
            if group.is_empty() {
                break;
            }
            let decoded: Vec<Result<crate::columns::Columns>> = group
                .par_iter()
                .map(|block| {
                    let mut c = collector();
                    c.columns(&columns)?;
                    decode(block, &mut c)?;
                    Ok(c.into_columns())
                })
                .collect();
            for d in decoded {
                let sent = match d {
                    Ok(c) => tx.send(Ok(Some(c))),
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                if sent.is_err() {
                    return;
                }
            }
        }
        match failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take() {
            Some(e) => {
                let _ = tx.send(Err(e));
            }
            None => {
                let _ = tx.send(Ok(None));
            }
        }
    });
}

/// Statistics of every column of `path`, read on `threads` threads. `stop`
/// is asked now and then; once it says so, the work ends with an error.
pub fn profile(path: &Path, threads: usize, stop: &(dyn Fn() -> bool + Sync)) -> Result<Vec<ColumnStats>> {
    let threads = threads.max(1);
    let blocks = match crate::rows::loadable(path) {
        Some(Format::Sas) => crate::meta::sas::blocks(path)?,
        Some(Format::Stata) => crate::meta::stata::blocks(path)?,
        Some(Format::Spss) => crate::meta::spss::blocks(path)?,
        _ => None,
    };
    let results = match blocks {
        Some(b) => run_blocks(b, threads, stop),
        None => run_parts(parts(path, threads * 4)?, threads, stop),
    };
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

/// One thread reads blocks in order; `threads` others decode them.
fn run_blocks<'a>(b: Blocks, threads: usize, stop: &'a (dyn Fn() -> bool + Sync)) -> Vec<Result<Option<Summary<'a>>>> {
    let Blocks { columns, mut read, decode, .. } = b;
    let per_thread = (SAMPLE / threads).max(4096);
    let background = crate::stats::in_background();
    // A few blocks ahead of the decoders, so the disk never waits for them.
    let (tx, rx) = sync_channel::<Vec<u8>>(threads * 2);
    let rx = Mutex::new(rx);
    let failed = AtomicBool::new(false);
    std::thread::scope(|s| {
        let (failed, rx, decode, columns) = (&failed, &rx, &decode, &columns);
        let reader = s.spawn(move || -> Result<()> {
            if background {
                crate::stats::background_priority();
            }
            while !failed.load(Ordering::Relaxed) {
                if stop() {
                    return Err(Error::Other("Interrupted".into()));
                }
                match read()? {
                    Some(block) => {
                        if tx.send(block).is_err() {
                            break;
                        }
                    }
                    None => break,
                }
            }
            Ok(())
        });
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(move || -> Result<Option<Summary>> {
                    if background {
                        crate::stats::background_priority();
                    }
                    let mut sum = Summary { cols: Vec::new(), rows: 0, target: per_thread, stop };
                    sum.columns(columns)?;
                    let mut result = Ok(());
                    loop {
                        let Ok(block) = rx.lock().unwrap_or_else(std::sync::PoisonError::into_inner).recv() else { break };
                        // After a failure, keep taking blocks so the reader,
                        // which stops on seeing it, is never left waiting.
                        if result.is_ok() {
                            result = decode(&block, &mut sum);
                            if result.is_err() {
                                failed.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                    result.map(|()| Some(sum))
                })
            })
            .collect();
        let mut out: Vec<Result<Option<Summary>>> =
            workers.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error::Other("statistics stopped".into())))).collect();
        if let Err(e) = reader.join().unwrap_or_else(|_| Err(Error::Other("statistics stopped".into()))) {
            out.push(Err(e));
        }
        out
    })
}

/// Each of `threads` threads reads parts of its own.
fn run_parts<'a>(parts: Vec<Part>, threads: usize, stop: &'a (dyn Fn() -> bool + Sync)) -> Vec<Result<Option<Summary<'a>>>> {
    // More parts than threads, so a thread that finishes early takes another.
    let queue = Mutex::new(parts);
    let per_thread = (SAMPLE / threads).max(4096);
    let background = crate::stats::in_background();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let queue = &queue;
                s.spawn(move || -> Result<Option<Summary>> {
                    if background {
                        crate::stats::background_priority();
                    }
                    let mut sum = Summary { cols: Vec::new(), rows: 0, target: per_thread, stop };
                    loop {
                        let Some(part) = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop() else { break };
                        part(&mut sum)?;
                    }
                    Ok((!sum.cols.is_empty()).then_some(sum))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error::Other("statistics stopped".into())))).collect()
    })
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
            self.cols = crate::rows::named(columns).into_iter().map(|(name, kind)| Col::new(name, kind, self.target)).collect();
        }
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        self.rows += 1;
        if self.rows.is_multiple_of(16_384) && (self.stop)() {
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
    let (chunks, rest) = b.as_chunks::<8>();
    for c in chunks {
        h = (h.rotate_left(5) ^ u64::from_le_bytes(*c)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let mut last = [0u8; 8];
    last[..rest.len()].copy_from_slice(rest);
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
        if self.n.is_multiple_of(self.k) {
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
        // An infinity is left out as a NaN is, as in the summary DuckDB makes (stats::summarize): it would make the mean and the deviation not numbers.
        if matches!(v, Value::Null) || matches!(v, Value::Float(f) if !f.is_finite()) {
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

    /// An infinity is left out as a NaN is, so the mean and the deviation stay numbers.
    #[test]
    fn an_infinity_is_left_out_of_a_columns_numbers() {
        let mut c = Col::new("x".into(), ColType::Float, 100);
        for v in [1.0, 2.0, f64::INFINITY, f64::NAN, f64::NEG_INFINITY] {
            c.add(&Value::Float(v));
        }
        let s = c.finish(5);
        assert_eq!((s.mean.as_deref(), s.min.as_deref(), s.max.as_deref()), (Some("1.5"), Some("1.0"), Some("2.0")), "{:?} {:?}", s.mean, s.std);
    }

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

    /// For each file in FRDS_BENCH_DIR read in blocks: the same statistics,
    /// but for quartiles, as a single sequential read; and the time each takes.
    #[test]
    #[ignore]
    fn blocks_match_a_plain_read() {
        let Ok(dir) = std::env::var("FRDS_BENCH_DIR") else { return };
        let stop = || false;
        for e in std::fs::read_dir(dir).unwrap() {
            let path = e.unwrap().path();
            if !matches!(crate::rows::loadable(&path), Some(Format::Sas | Format::Stata | Format::Spss)) {
                continue;
            }
            let t = std::time::Instant::now();
            let fast = profile(&path, 20, &stop).unwrap();
            let fast_t = t.elapsed();
            let t = std::time::Instant::now();
            let plain = run_parts(parts(&path, 1).unwrap(), 1, &stop).into_iter().flat_map(|r| r.unwrap()).next().unwrap().finish();
            let plain_t = t.elapsed();
            // Standard deviations agree to rounding: threads' sums merge in another order.
            let strip = |v: &[ColumnStats]| v.iter().map(|c| ColumnStats { q25: None, q50: None, q75: None, std: None, ..c.clone() }).collect::<Vec<_>>();
            assert_eq!(strip(&fast), strip(&plain), "{path:?}");
            for (a, b) in fast.iter().zip(&plain) {
                let (x, y) = (a.std.as_deref().map(|s| s.parse::<f64>().unwrap()), b.std.as_deref().map(|s| s.parse::<f64>().unwrap()));
                assert!(x.zip(y).is_none_or(|(x, y)| (x - y).abs() <= 1e-9 * y.abs()), "{path:?} {}", a.name);
            }
            println!("{:?}: blocks {:.2}s, plain {:.2}s", path.file_name().unwrap(), fast_t.as_secs_f64(), plain_t.as_secs_f64());
        }
    }

    /// How fast FRDS_DISK_FILE reads for 20 s each: in order, in 8 MB
    /// blocks, and as 80 parts read at once in 1 MB pieces.
    #[test]
    #[ignore]
    fn bench_disk_patterns() {
        let Ok(f) = std::env::var("FRDS_DISK_FILE") else { return };
        let file = std::fs::File::open(&f).unwrap();
        let size = file.metadata().unwrap().len();
        let secs = 20.0;
        // In order, from a third of the way in.
        let t = std::time::Instant::now();
        let (mut at, mut read) = (size / 3, 0u64);
        let mut buf = vec![0u8; BLOCK_BYTES];
        while t.elapsed().as_secs_f64() < secs {
            let n = crate::window::read_at(&file, at, &mut buf).unwrap() as u64;
            at += n;
            read += n;
        }
        println!("in order: {:.0} MB/s", read as f64 / t.elapsed().as_secs_f64() / 1e6);
        // 80 parts of the last third, read at once.
        let total = std::sync::atomic::AtomicU64::new(0);
        let t = std::time::Instant::now();
        std::thread::scope(|s| {
            for i in 0..80u64 {
                let (file, total) = (&file, &total);
                s.spawn(move || {
                    let mut at = size * 2 / 3 + i * (size / 3 / 80);
                    let mut buf = vec![0u8; 1 << 20];
                    while t.elapsed().as_secs_f64() < secs {
                        let n = crate::window::read_at(file, at, &mut buf).unwrap() as u64;
                        at += n;
                        total.fetch_add(n, Ordering::Relaxed);
                    }
                });
            }
        });
        println!("80 parts at once: {:.0} MB/s", total.load(Ordering::Relaxed) as f64 / t.elapsed().as_secs_f64() / 1e6);
    }

    /// Statistics of FRDS_PROFILE_FILE on all threads, with what frds uses
    /// every 10 s.
    #[test]
    #[ignore]
    fn bench_profile_watched() {
        let Ok(f) = std::env::var("FRDS_PROFILE_FILE") else { return };
        let path = std::path::PathBuf::from(f);
        let done = AtomicBool::new(false);
        let stop = || false;
        let t = std::time::Instant::now();
        let stats = std::thread::scope(|s| {
            s.spawn(|| {
                let mut m = crate::jobs::UsageMonitor::default();
                m.sample();
                while !done.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    let u = m.sample();
                    println!("{:>4.0}s  CPU {:>3.0}%  read {:>4.0} MB/s", t.elapsed().as_secs_f64(), u.cpu, u.read as f64 / 1e6);
                }
            });
            let r = profile(&path, std::thread::available_parallelism().unwrap().get(), &stop);
            done.store(true, Ordering::Relaxed);
            r
        })
        .unwrap();
        println!("{} columns in {:.0}s; first: {:?}", stats.len(), t.elapsed().as_secs_f64(), stats[0]);
    }

    /// FRDS_BLOCKS_FILE read through as a hard disk is and as a solid-state
    /// disk is: the same rows in the same order, and the time each takes.
    #[test]
    #[ignore]
    fn both_ways_of_reading_give_the_same_rows() {
        let Ok(f) = std::env::var("FRDS_BLOCKS_FILE") else { return };
        let path = std::path::PathBuf::from(f);
        let names: Vec<String> = blocks_of(&path).unwrap().unwrap().columns.iter().map(|c| c.0.clone()).collect();
        let mut got = Vec::new();
        for disk in [crate::disk::Disk::Hard, crate::disk::Disk::Solid] {
            let t = std::time::Instant::now();
            let (tx, rx) = sync_channel(4);
            let b = blocks_of(&path).unwrap().unwrap();
            let names = names.clone();
            let h = std::thread::spawn(move || scan_blocks(b, &names, &tx, true, disk));
            let mut bytes = Vec::new();
            let mut rows = 0;
            while let Ok(Some(c)) = rx.recv().unwrap() {
                rows += c.rows;
                bytes.extend(c.encode());
            }
            h.join().unwrap();
            println!("{disk:?}: {rows} rows in {:.2}s", t.elapsed().as_secs_f64());
            got.push(bytes);
        }
        assert!(got[0] == got[1], "the two ways differ");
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
