//! What a dataset was like at a mark, kept without its text: each column's missing values and distinct values
//! (estimated) and, for numbers and dates, min, max and mean; and Bloom filters of its rows and of its keys, so that
//! the rows added, dropped and changed since can be counted (about: a filter now and then takes a new row for one it
//! has seen, and the counts are corrected for that).
//!
//! A dataset is read once, row by row, on one thread and a DuckDB of its own limited to one thread and a little
//! memory, never loaded whole: frds's own readers for Stata, SPSS, SAS and the like, DuckDB for CSV and Parquet.
//! Gently, frds as a whole keeps to about a quarter of one processor while it reads. It stops when asked to.

use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::rows::{ColType, Sink, Value};

/// A filter takes about 10 bits a row (one new row in a hundred taken for one seen), and at most this many bytes.
const FILTER_MOST: u64 = 16 << 20;
const BITS_A_ROW: u64 = 10;
/// How rows are hashed; a filter is only compared with rows hashed the same way.
const HASHING: &str = "frds-1";
/// Formats read whole into memory by their readers: summarized only up to this size.
const WHOLE_MOST: u64 = 64 << 20;

/// How much a mark reads of each dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    /// Size and time only.
    #[default]
    Off,
    /// Each column's summary.
    Columns,
    /// And filters of the rows, to count rows added, dropped and changed.
    Rows,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct ColumnPrint {
    pub name: String,
    pub dtype: String,
    pub missing: u64,
    pub distinct: u64,
    /// For numbers and dates only: text is never kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
}

/// A Bloom filter kept in a file of its own beside the mark.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FilterOf {
    /// Its file, in the mark's folder.
    pub file: String,
    /// The columns hashed, as (name, type), in the order hashed.
    pub columns: Vec<(String, String)>,
    pub bits: u64,
    pub hashes: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct Print {
    pub rows: u64,
    pub columns: Vec<ColumnPrint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_filter: Option<FilterOf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_filter: Option<FilterOf>,
    /// How rows were hashed (`HASHING`).
    #[serde(default)]
    pub hashing: String,
}

/// How a column's summary changed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct ColumnShift {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<(u64, u64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distinct: Option<(u64, u64)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<(Option<String>, Option<String>)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<(Option<String>, Option<String>)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean: Option<(Option<f64>, Option<f64>)>,
}

/// Rows added, dropped and changed since the mark, about.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct RowShift {
    pub added: u64,
    pub dropped: u64,
    /// Rows whose key is still there with other values; only when the rows have a key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changed: Option<u64>,
    /// The columns making the key.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub key: Vec<String>,
    /// Rows now the same as another (or, with a key, sharing its key with another), about.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeated: Option<u64>,
}

/// What a dataset is now against its print.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct Since {
    pub columns: Vec<ColumnShift>,
    pub rows: Option<RowShift>,
    pub rows_now: u64,
}

// ---- Bloom filter and distinct counts ------------------------------------------------------------------------------

pub struct Bloom {
    words: Vec<u64>,
    bits: u64,
    hashes: u32,
}

/// Spread a hash's bits (splitmix64's finish).
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Bloom {
    pub fn for_rows(rows: u64) -> Bloom {
        let bits = (rows.max(1) * BITS_A_ROW).clamp(1024, FILTER_MOST * 8).div_ceil(64) * 64;
        let hashes = ((bits as f64 / rows.max(1) as f64) * std::f64::consts::LN_2).round().clamp(1.0, 8.0) as u32;
        Bloom { words: vec![0; (bits / 64) as usize], bits, hashes }
    }

    fn spot(&self, a: u64, b: u64, i: u64) -> u64 {
        a.wrapping_add(i.wrapping_mul(b)) % self.bits
    }

    pub fn add(&mut self, h: u64) {
        let (a, b) = (mix(h), mix(h ^ 0x9e37_79b9_7f4a_7c15) | 1);
        for i in 0..self.hashes as u64 {
            let s = self.spot(a, b, i);
            self.words[(s / 64) as usize] |= 1 << (s % 64);
        }
    }

    pub fn has(&self, h: u64) -> bool {
        let (a, b) = (mix(h), mix(h ^ 0x9e37_79b9_7f4a_7c15) | 1);
        (0..self.hashes as u64).all(|i| {
            let s = self.spot(a, b, i);
            self.words[(s / 64) as usize] & (1 << (s % 64)) != 0
        })
    }

    /// How often a value never added is taken for one that was.
    pub fn false_rate(&self) -> f64 {
        let set: u64 = self.words.iter().map(|w| w.count_ones() as u64).sum();
        (set as f64 / self.bits as f64).powi(self.hashes as i32)
    }

    fn save(&self, to: &Path) -> Result<()> {
        let bytes: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Ok(crate::own::write(to, bytes)?)
    }

    fn load(from: &Path, f: &FilterOf) -> Option<Bloom> {
        let bytes = std::fs::read(from).ok()?;
        if bytes.len() as u64 * 8 != f.bits || f.hashes == 0 {
            return None;
        }
        let words = bytes.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
        Some(Bloom { words, bits: f.bits, hashes: f.hashes })
    }
}

/// A HyperLogLog count of distinct values: 4 KB, about 1.6% off.
#[derive(Clone)]
struct Distinct {
    regs: Vec<u8>,
}

const DISTINCT_BITS: u32 = 12;

impl Distinct {
    fn new() -> Distinct {
        Distinct { regs: vec![0; 1 << DISTINCT_BITS] }
    }

    fn add(&mut self, h: u64) {
        let h = mix(h);
        let i = (h >> (64 - DISTINCT_BITS)) as usize;
        let rank = ((h << DISTINCT_BITS) | (1 << (DISTINCT_BITS - 1))).leading_zeros() as u8 + 1;
        if rank > self.regs[i] {
            self.regs[i] = rank;
        }
    }

    fn count(&self) -> u64 {
        let m = self.regs.len() as f64;
        let sum: f64 = self.regs.iter().map(|&r| 2f64.powi(-(r as i32))).sum();
        let raw = 0.7213 / (1.0 + 1.079 / m) * m * m / sum;
        let zeros = self.regs.iter().filter(|&&r| r == 0).count();
        // Few values: counted by the registers still empty, which is exact enough.
        if raw <= 2.5 * m && zeros > 0 {
            (m * (m / zeros as f64).ln()).round() as u64
        } else {
            raw.round() as u64
        }
    }
}

// ---- Hashing values ------------------------------------------------------------------------------------------------

const FNV: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// A value's hash, by its kind and what it holds (a number and the same number as text differ).
fn hash_value(v: &Value) -> u64 {
    match v {
        Value::Null => fnv(FNV, &[0]),
        Value::Float(x) if x.is_nan() => fnv(FNV, &[0]),
        Value::Int(x) => fnv(fnv(FNV, &[1]), &x.to_le_bytes()),
        // A whole number kept as a float hashes as the integer, so a column read as one or the other still matches.
        Value::Float(x) if x.fract() == 0.0 && x.abs() < 9e15 => fnv(fnv(FNV, &[1]), &(*x as i64).to_le_bytes()),
        Value::Float(x) => fnv(fnv(FNV, &[2]), &x.to_bits().to_le_bytes()),
        Value::Text(s) => fnv(fnv(FNV, &[3]), s.as_bytes()),
        Value::Date(d) => fnv(fnv(FNV, &[4]), &d.to_le_bytes()),
        Value::Timestamp(t) => fnv(fnv(FNV, &[5]), &t.to_le_bytes()),
        Value::Bool(b) => fnv(FNV, &[6, *b as u8]),
    }
}

fn combine(acc: u64, h: u64) -> u64 {
    mix(acc ^ h).wrapping_add(0x9e37_79b9_7f4a_7c15)
}

// ---- Reading -------------------------------------------------------------------------------------------------------

/// How hard a reading works: gently, frds as a whole uses about a quarter of one processor while it reads; otherwise
/// about one. Either way at background priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pace {
    pub gentle: bool,
}

/// Keeps the processor frds uses, all its threads together (DuckDB's included, and whatever the person is doing in
/// frds), to its share while a dataset is read: when frds has used more since the last look, reading waits.
struct Pacer {
    share: f64,
    /// When reading began, and the processor time used by then.
    start: Instant,
    cpu: Option<Duration>,
    last: Instant,
    system: sysinfo::System,
}

impl Pacer {
    fn new(pace: Pace) -> Pacer {
        let mut p = Pacer { share: if pace.gentle { 0.25 } else { 1.0 }, start: Instant::now(), cpu: None, last: Instant::now(), system: sysinfo::System::new() };
        p.cpu = p.used();
        p
    }

    /// The processor time this process has used so far.
    fn used(&mut self) -> Option<Duration> {
        let pid = sysinfo::Pid::from_u32(std::process::id());
        self.system.refresh_processes_specifics(sysinfo::ProcessesToUpdate::Some(&[pid]), false, sysinfo::ProcessRefreshKind::nothing().with_cpu());
        self.system.process(pid).map(|p| Duration::from_millis(p.accumulated_cpu_time()))
    }

    /// Since reading began, frds is to have used no more than its share of the time gone: when it has, wait until
    /// it has not (what DuckDB does while this thread waits counts too).
    fn rest(&mut self) {
        if self.last.elapsed() < Duration::from_millis(100) {
            return;
        }
        self.last = Instant::now();
        let (Some(before), Some(now)) = (self.cpu, self.used()) else { return };
        let used = now.saturating_sub(before);
        let due = used.div_f64(self.share);
        let gone = self.start.elapsed();
        if due > gone {
            std::thread::sleep((due - gone).min(Duration::from_secs(2)));
        }
    }
}

struct Col {
    name: String,
    ty: ColType,
    present: u64,
    distinct: Distinct,
    min: Option<f64>,
    max: Option<f64>,
    sum: f64,
    numbers: u64,
}

fn shown(ty: ColType, x: f64) -> String {
    match ty {
        ColType::Int => format!("{}", x as i64),
        ColType::Date => crate::window::date(x as i64),
        ColType::Timestamp => crate::window::timestamp(x as i64),
        _ => crate::window::double(x),
    }
}

/// Takes a dataset's rows: each column's summary, and the rows' and keys' hashes into filters (to keep, at a mark) or
/// looked up in them (since).
struct Reader<'a> {
    level: Level,
    rows: u64,
    cols: Vec<Col>,
    /// Columns by name, the order rows are hashed in.
    order: Vec<usize>,
    key: Vec<usize>,
    expected: u64,
    make: Option<(Bloom, Bloom)>,
    check_rows: Option<&'a Bloom>,
    check_keys: Option<&'a Bloom>,
    found_rows: u64,
    found_keys: u64,
    distinct_rows: Distinct,
    distinct_keys: Distinct,
    stop: &'a dyn Fn() -> bool,
    pace: Pacer,
}

impl Sink for Reader<'_> {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        // Said again when a file is read a second way: everything starts over.
        self.rows = 0;
        self.found_rows = 0;
        self.found_keys = 0;
        self.distinct_rows = Distinct::new();
        self.distinct_keys = Distinct::new();
        self.cols = columns.iter().map(|(n, t)| Col { name: n.clone(), ty: *t, present: 0, distinct: Distinct::new(), min: None, max: None, sum: 0.0, numbers: 0 }).collect();
        self.order = (0..columns.len()).collect();
        self.order.sort_by(|a, b| columns[*a].0.cmp(&columns[*b].0));
        let mut key: Vec<usize> = (0..columns.len()).filter(|i| frds_pro_compare::data::key_rank(&columns[*i].0) < 2).collect();
        key.sort_by_key(|i| frds_pro_compare::data::key_rank(&columns[*i].0));
        key.truncate(3);
        self.key = key;
        if self.check_rows.is_none() && self.check_keys.is_none() && self.level == Level::Rows {
            self.make = Some((Bloom::for_rows(self.expected), Bloom::for_rows(self.expected)));
        }
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        self.rows += 1;
        if self.rows.is_multiple_of(4096) {
            if (self.stop)() {
                return Err(Error::Other("Interrupted".into()));
            }
            self.pace.rest();
        }
        for (c, v) in self.cols.iter_mut().zip(values) {
            let x = match v {
                Value::Null => continue,
                Value::Float(f) if f.is_nan() => continue,
                Value::Int(i) => Some(*i as f64),
                Value::Float(f) if f.is_finite() => Some(*f),
                Value::Date(d) => Some(*d as f64),
                Value::Timestamp(t) => Some(*t as f64),
                _ => None,
            };
            c.present += 1;
            c.distinct.add(hash_value(v));
            if let Some(x) = x {
                c.min = Some(c.min.map_or(x, |m| m.min(x)));
                c.max = Some(c.max.map_or(x, |m| m.max(x)));
                if matches!(c.ty, ColType::Int | ColType::Float) {
                    c.sum += x;
                    c.numbers += 1;
                }
            }
        }
        if self.level != Level::Rows {
            return Ok(());
        }
        let row = self.order.iter().fold(FNV, |acc, &i| combine(acc, values.get(i).map_or(0, hash_value)));
        let key = (!self.key.is_empty()).then(|| self.key.iter().fold(FNV, |acc, &i| combine(acc, values.get(i).map_or(0, hash_value))));
        self.distinct_rows.add(row);
        if let Some(k) = key {
            self.distinct_keys.add(k);
        }
        if let Some((r, k)) = &mut self.make {
            r.add(row);
            if let Some(key) = key {
                k.add(key);
            }
        }
        if self.check_rows.is_some_and(|b| b.has(row)) {
            self.found_rows += 1;
        }
        if let (Some(b), Some(key)) = (self.check_keys, key) {
            if b.has(key) {
                self.found_keys += 1;
            }
        }
        Ok(())
    }
}

impl Reader<'_> {
    fn summaries(&self) -> Vec<ColumnPrint> {
        self.cols
            .iter()
            .map(|c| {
                let ranged = !matches!(c.ty, ColType::Text | ColType::Bool);
                ColumnPrint {
                    name: c.name.clone(),
                    dtype: c.ty.sql().into(),
                    missing: self.rows - c.present,
                    distinct: c.distinct.count().min(c.present),
                    min: c.min.filter(|_| ranged).map(|x| shown(c.ty, x)),
                    max: c.max.filter(|_| ranged).map(|x| shown(c.ty, x)),
                    mean: if c.numbers > 0 { Some(c.sum / c.numbers as f64) } else { None },
                }
            })
            .collect()
    }

    fn typed(&self, which: &[usize]) -> Vec<(String, String)> {
        which.iter().map(|&i| (self.cols[i].name.clone(), self.cols[i].ty.sql().to_string())).collect()
    }
}

/// How frds's readers give each DuckDB type, and the SQL type it is read as.
fn as_read(dtype: &str) -> (ColType, &'static str) {
    let d = dtype.to_ascii_uppercase();
    if d == "BOOLEAN" {
        (ColType::Bool, "BOOLEAN")
    } else if ["TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT", "USMALLINT", "UINTEGER"].contains(&d.as_str()) {
        (ColType::Int, "BIGINT")
    } else if d.starts_with("DECIMAL") || ["FLOAT", "DOUBLE", "REAL", "HUGEINT", "UBIGINT", "UHUGEINT"].contains(&d.as_str()) {
        (ColType::Float, "DOUBLE")
    } else if d == "DATE" {
        (ColType::Date, "DATE")
    } else if d.starts_with("TIMESTAMP") {
        (ColType::Timestamp, "TIMESTAMP")
    } else {
        (ColType::Text, "VARCHAR")
    }
}

/// Every row of a file DuckDB reads (CSV, Parquet, JSON), on a quiet connection, into `sink`.
fn read_with_duckdb(path: &Path, format: crate::engine::Format, work: &Path, sink: &mut dyn Sink) -> Result<()> {
    let conn = crate::stats::quiet_connection(work)?;
    conn.execute_batch("SET memory_limit = '128MB';")?;
    let attempt = |options: &str, sink: &mut dyn Sink| -> Result<()> {
        let relation = crate::engine::source_with(path, format, options);
        if relation.is_empty() {
            return Err(Error::Unsupported(path.display().to_string()));
        }
        let typed: Vec<(String, ColType, &str)> = crate::engine::describe(&conn, &relation)?
            .into_iter()
            .map(|c| {
                let (t, sql) = as_read(&c.dtype);
                (c.name, t, sql)
            })
            .collect();
        sink.columns(&typed.iter().map(|(n, t, _)| (n.clone(), *t)).collect::<Vec<_>>())?;
        if typed.is_empty() {
            return Ok(());
        }
        let select = typed.iter().map(|(n, _, sql)| format!("CAST({} AS {sql})", crate::engine::ident(n))).collect::<Vec<_>>().join(", ");
        let mut stmt = conn.prepare(&format!("SELECT {select} FROM {relation}"))?;
        // Fetched as it is taken, never gathered whole.
        for batch in stmt.stream_arrow([])? {
            let batch = batch?;
            sink.batch(batch.columns().to_vec())?;
        }
        Ok(())
    };
    match attempt("sample_size=20480", sink) {
        // A value late in a CSV file that does not fit the types guessed: read as text, all of it.
        Err(e) if !e.to_string().contains("Interrupted") && matches!(format, crate::engine::Format::Csv | crate::engine::Format::Tsv) => {
            attempt("all_varchar=true, null_padding=true, strict_mode=false, ignore_errors=true", sink)
        }
        r => r,
    }
}

/// Whether a dataset can be summarized quietly, and if not why: `large` for a format read whole into memory and
/// over 64 MB, `format` for one frds cannot read.
pub fn readable(path: &Path, size: u64) -> std::result::Result<(), &'static str> {
    use crate::engine::Format;
    match crate::rows::loadable(path).or_else(|| Format::from_path(path)) {
        Some(Format::Excel | Format::R) if size > WHOLE_MOST => Err("large"),
        Some(Format::Query) | None => Err("format"),
        Some(_) => Ok(()),
    }
}

fn read(path: &Path, work: &Path, sink: &mut dyn Sink) -> Result<()> {
    use crate::engine::Format;
    match crate::rows::loadable(path) {
        Some(_) => crate::rows::read_rows_as_saved(path, sink),
        None => match Format::from_path(path) {
            Some(f @ (Format::Csv | Format::Tsv | Format::Json | Format::Parquet)) => read_with_duckdb(path, f, work, sink),
            _ => Err(Error::Unsupported(path.display().to_string())),
        },
    }
}

fn reader<'a>(level: Level, expected: u64, pace: Pace, stop: &'a dyn Fn() -> bool) -> Reader<'a> {
    Reader {
        level,
        rows: 0,
        cols: Vec::new(),
        order: Vec::new(),
        key: Vec::new(),
        expected,
        make: None,
        check_rows: None,
        check_keys: None,
        found_rows: 0,
        found_keys: 0,
        distinct_rows: Distinct::new(),
        distinct_keys: Distinct::new(),
        stop,
        pace: Pacer::new(pace),
    }
}

/// Whether a count of distinct keys says they pick out every row (allowing for the count being an estimate).
fn picks_out(distinct: u64, rows: u64) -> bool {
    rows > 0 && distinct as f64 >= rows as f64 * 0.97
}

/// How a dataset is to be read.
pub struct Job<'a> {
    pub level: Level,
    pub pace: Pace,
    pub stop: &'a dyn Fn() -> bool,
    /// frds's own folder for DuckDB to spill to.
    pub work: &'a Path,
}

/// A dataset's print, its filters written into `dir` as `<stem>.rows` and `<stem>.keys`. `expected`: about how many
/// rows it has, to size the filters.
pub fn take(path: &Path, dir: &Path, stem: &str, expected: u64, job: &Job) -> Result<Print> {
    let mut r = reader(job.level, expected, job.pace, job.stop);
    read(path, job.work, &mut r)?;
    let mut print = Print { rows: r.rows, columns: r.summaries(), hashing: HASHING.into(), ..Default::default() };
    if let Some((rows, keys)) = r.make.take() {
        crate::own::create_dir_all(dir)?;
        let file = format!("{stem}.rows");
        rows.save(&dir.join(&file))?;
        print.row_filter = Some(FilterOf { file, columns: r.typed(&r.order), bits: rows.bits, hashes: rows.hashes });
        if !r.key.is_empty() && picks_out(r.distinct_keys.count(), r.rows) {
            let file = format!("{stem}.keys");
            keys.save(&dir.join(&file))?;
            print.key_filter = Some(FilterOf { file, columns: r.typed(&r.key), bits: keys.bits, hashes: keys.hashes });
        }
    }
    Ok(print)
}

/// A count of rows found in a filter, corrected for the rows a filter takes for ones it has seen.
fn corrected(found: u64, of: u64, rate: f64) -> u64 {
    if rate >= 1.0 {
        return 0;
    }
    (((found as f64 - rate * of as f64) / (1.0 - rate)).round().max(0.0) as u64).min(of)
}

/// How each column's summary moved.
fn shifts(before: &[ColumnPrint], now: &[ColumnPrint]) -> Vec<ColumnShift> {
    let mut out = Vec::new();
    for b in before {
        let Some(a) = now.iter().find(|c| c.name == b.name) else { continue };
        let mut s = ColumnShift { name: b.name.clone(), ..Default::default() };
        if a.missing != b.missing {
            s.missing = Some((b.missing, a.missing));
        }
        if a.min != b.min {
            s.min = Some((b.min.clone(), a.min.clone()));
        }
        if a.max != b.max {
            s.max = Some((b.max.clone(), a.max.clone()));
        }
        let moved = match (b.mean, a.mean) {
            (Some(x), Some(y)) => (x - y).abs() > 1e-9 * x.abs().max(y.abs()).max(1.0),
            (x, y) => x.is_some() != y.is_some(),
        };
        if moved {
            s.mean = Some((b.mean, a.mean));
        }
        // Distinct values are estimated: only a change past what the estimate might be off by.
        let (x, y) = (b.distinct as f64, a.distinct as f64);
        if (x - y).abs() > 0.05 * x.max(y) && x.max(y) >= 1.0 {
            s.distinct = Some((b.distinct, a.distinct));
        }
        if s != (ColumnShift { name: b.name.clone(), ..Default::default() }) {
            out.push(s);
        }
    }
    out
}

/// Rows repeated, about: reported only past what a distinct count might be off by.
fn repeated(rows: u64, distinct: u64) -> Option<u64> {
    let r = rows.saturating_sub(distinct.min(rows));
    (r as f64 > 0.03 * rows as f64).then_some(r)
}

/// What changed in a dataset since its print: each column's summary, and the rows added, dropped and changed. The
/// filters are read as the print's `level` allows; `job.level` is ignored.
pub fn since(path: &Path, before: &Print, dir: &Path, job: &Job) -> Result<Since> {
    let load = |f: &Option<FilterOf>| f.as_ref().filter(|_| before.hashing == HASHING).and_then(|f| Some((Bloom::load(&dir.join(&f.file), f)?, f.columns.clone())));
    let (rows_f, keys_f) = (load(&before.row_filter), load(&before.key_filter));
    let level = if rows_f.is_some() || keys_f.is_some() { Level::Rows } else { Level::Columns };
    let mut r = reader(level, before.rows, job.pace, job.stop);
    r.check_rows = rows_f.as_ref().map(|b| &b.0);
    r.check_keys = keys_f.as_ref().map(|b| &b.0);
    read(path, job.work, &mut r)?;
    let rows = r.rows;
    let columns = shifts(&before.columns, &r.summaries());
    // Each filter counts only over the same columns, of the same types, as at the mark.
    let same_rows = rows_f.as_ref().filter(|(_, cols)| *cols == r.typed(&r.order)).map(|(b, _)| corrected(r.found_rows, rows, b.false_rate()));
    let key_now = keys_f.as_ref().filter(|(_, cols)| *cols == r.typed(&r.key));
    let kept_keys = key_now.map(|(b, _)| corrected(r.found_keys, rows, b.false_rate()));
    let shift = match (same_rows, kept_keys) {
        (_, Some(k)) => {
            // Rows sharing a key count once: a key repeated is not a row kept twice.
            let distinct = r.distinct_keys.count().min(rows);
            let repeats = repeated(rows, distinct);
            let k = if repeats.is_some() { k.min(distinct) } else { k }.min(before.rows);
            Some(RowShift {
                added: rows.saturating_sub(k),
                dropped: before.rows.saturating_sub(k),
                changed: same_rows.map(|s| k.saturating_sub(s.min(k))),
                key: key_now.map(|k| k.1.iter().map(|c| c.0.clone()).collect()).unwrap_or_default(),
                repeated: repeats,
            })
        }
        (Some(s), None) => {
            let s = s.min(before.rows);
            Some(RowShift { added: rows.saturating_sub(s), dropped: before.rows.saturating_sub(s), repeated: repeated(rows, r.distinct_rows.count()), ..Default::default() })
        }
        (None, None) => None,
    };
    Ok(Since { columns, rows: shift, rows_now: rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filter_finds_what_was_added_and_seldom_what_was_not() {
        let mut b = Bloom::for_rows(10_000);
        for i in 0..10_000u64 {
            b.add(i);
        }
        assert!((0..10_000u64).all(|i| b.has(i)));
        let wrong = (10_000..110_000u64).filter(|i| b.has(*i)).count();
        assert!(wrong < 2_000, "about one in a hundred: {wrong}");
        assert!(b.false_rate() > 0.001 && b.false_rate() < 0.03, "{}", b.false_rate());
        assert_eq!(corrected(9_010, 10_000, 0.01), 9_000);
    }

    #[test]
    fn a_large_filter_stays_within_its_room() {
        let b = Bloom::for_rows(1_000_000_000);
        assert_eq!(b.words.len() as u64 * 8, FILTER_MOST);
        assert!(b.hashes >= 1);
    }

    #[test]
    fn distinct_values_counted_about() {
        for n in [1u64, 10, 400, 10_000, 1_000_000] {
            let mut d = Distinct::new();
            for i in 0..n {
                d.add(hash_value(&Value::Int(i as i64)));
                d.add(hash_value(&Value::Int(i as i64)));
            }
            let got = d.count() as f64;
            assert!((got - n as f64).abs() <= (n as f64 * 0.05).max(1.0), "{n}: {got}");
        }
    }

    /// The cost of reading a large dataset quietly: this process's processor time and memory while a mark reads a
    /// made-up CSV file of two million rows and then counts its changes, gently and at normal pace. Run by hand:
    /// `cargo test --lib prints::tests::quiet_on_a_large_dataset -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn quiet_on_a_large_dataset() {
        use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};
        let dir = tempfile::tempdir().unwrap();
        let own = tempfile::tempdir().unwrap();
        crate::own::claim(own.path());
        let csv = dir.path().join("big.csv");
        let conn = crate::engine::offline_connection().unwrap();
        conn.execute_batch(&format!(
            "COPY (SELECT i AS id, 2000 + i % 20 AS year, i * 0.37 AS x, 'firm ' || (i % 1000) AS name FROM range(2000000) t(i)) TO {} (HEADER)",
            crate::engine::literal(&csv.to_string_lossy())
        ))
        .unwrap();
        drop(conn);
        let pid = Pid::from_u32(std::process::id());
        let mut sys = System::new();
        let mut look = || {
            sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), false, ProcessRefreshKind::nothing().with_cpu().with_memory());
            sys.process(pid).map(|p| (p.accumulated_cpu_time(), p.memory())).unwrap()
        };
        for gentle in [true, false] {
            let (cpu0, mem0) = look();
            let start = Instant::now();
            let job = Job { level: Level::Rows, pace: Pace { gentle }, stop: &|| false, work: own.path() };
            let print = take(&csv, &own.path().join("p"), "0", 2_000_000, &job).unwrap();
            let (_, mem1) = look();
            let s = since(&csv, &print, &own.path().join("p"), &job).unwrap();
            let wall = start.elapsed();
            let (cpu1, mem2) = look();
            let share = (cpu1 - cpu0) as f64 / wall.as_millis() as f64 * 100.0;
            let mem = (mem1.max(mem2).saturating_sub(mem0)) >> 20;
            eprintln!("gentle={gentle}: {wall:.1?}, processor {share:.0}% of one core, memory {mem} MB more, {:?}", s.rows);
            assert!(share < if gentle { 35.0 } else { 130.0 }, "{share}%");
        }
    }
}
