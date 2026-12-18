//! What a dataset was like at a mark, kept without its values: each column's missing values, distinct values
//! (estimated) and, for numbers and dates, least, greatest and mean; and Bloom filters of its rows and of its keys, so
//! that the rows added, dropped and changed since can be counted (about: a filter now and then takes a new row for
//! one it has seen, and the counts are corrected for that).

use std::path::Path;

use duckdb::Connection;
use serde::{Deserialize, Serialize};

use crate::engine::{ident, DatasetInfo, Engine};
use crate::error::Result;

/// A filter takes about 10 bits a row (one new row in a hundred taken for one seen), and at most this many bytes.
const FILTER_MOST: u64 = 16 << 20;
const BITS_A_ROW: u64 = 10;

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
    /// DuckDB's version: its hashes are only compared with its own.
    pub engine: String,
}

/// How a column's summary changed.
#[derive(Debug, Clone, Serialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct ColumnShift {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub missing: Option<(u64, u64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distinct: Option<(u64, u64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<(Option<String>, Option<String>)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<(Option<String>, Option<String>)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean: Option<(Option<f64>, Option<f64>)>,
}

/// Rows added, dropped and changed since the mark, about.
#[derive(Debug, Clone, Serialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct RowShift {
    pub added: u64,
    pub dropped: u64,
    /// Rows whose key is still there with other values; only when the rows have a key.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub changed: Option<u64>,
    /// The columns making the key.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub key: Vec<String>,
}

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

    fn spots(&self, h: u64) -> impl Iterator<Item = u64> + '_ {
        let (a, b) = (mix(h), mix(h ^ 0x9e37_79b9_7f4a_7c15) | 1);
        (0..self.hashes as u64).map(move |i| a.wrapping_add(i.wrapping_mul(b)) % self.bits)
    }

    pub fn add(&mut self, h: u64) {
        let spots: Vec<u64> = self.spots(h).collect();
        for s in spots {
            self.words[(s / 64) as usize] |= 1 << (s % 64);
        }
    }

    pub fn has(&self, h: u64) -> bool {
        self.spots(h).all(|s| self.words[(s / 64) as usize] & (1 << (s % 64)) != 0)
    }

    /// How often a value never added is taken for one that was.
    pub fn false_rate(&self) -> f64 {
        let set: u64 = self.words.iter().map(|w| w.count_ones() as u64).sum();
        (set as f64 / self.bits as f64).powi(self.hashes as i32)
    }

    pub fn save(&self, to: &Path) -> Result<()> {
        let bytes: Vec<u8> = self.words.iter().flat_map(|w| w.to_le_bytes()).collect();
        Ok(crate::own::write(to, bytes)?)
    }

    pub fn load(from: &Path, f: &FilterOf) -> Option<Bloom> {
        let bytes = std::fs::read(from).ok()?;
        if bytes.len() as u64 * 8 != f.bits || f.hashes == 0 {
            return None;
        }
        let words = bytes.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
        Some(Bloom { words, bits: f.bits, hashes: f.hashes })
    }
}

fn engine_version(conn: &Connection) -> String {
    conn.query_row("SELECT version()", [], |r| r.get::<_, String>(0)).unwrap_or_default()
}

fn numeric(dtype: &str) -> bool {
    let d = dtype.to_ascii_uppercase();
    ["INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "NUMERIC", "HUGEINT", "BIGINT", "SMALLINT", "TINYINT", "UBIGINT"].iter().any(|t| d.contains(t))
}

fn temporal(dtype: &str) -> bool {
    let d = dtype.to_ascii_uppercase();
    d.starts_with("DATE") || d.starts_with("TIME")
}

/// Each column's summary, in one pass.
fn summarize(conn: &Connection, relation: &str, info: &DatasetInfo) -> Result<(u64, Vec<ColumnPrint>)> {
    let mut exprs = vec!["count(*)::BIGINT".to_string()];
    for c in &info.columns {
        let q = ident(&c.name);
        exprs.push(format!("count({q})::BIGINT"));
        exprs.push(format!("approx_count_distinct({q})::BIGINT"));
        if numeric(&c.dtype) || temporal(&c.dtype) {
            exprs.push(format!("min({q})::VARCHAR"));
            exprs.push(format!("max({q})::VARCHAR"));
        }
        if numeric(&c.dtype) {
            exprs.push(format!("avg({q})::DOUBLE"));
        }
    }
    let sql = format!("SELECT {} FROM {relation}", exprs.join(", "));
    conn.query_row(&sql, [], |r| {
        let rows = r.get::<_, i64>(0)? as u64;
        let mut i = 1;
        let mut out = Vec::new();
        for c in &info.columns {
            let present = r.get::<_, Option<i64>>(i)?.unwrap_or(0) as u64;
            let distinct = r.get::<_, Option<i64>>(i + 1)?.unwrap_or(0) as u64;
            i += 2;
            let mut p = ColumnPrint { name: c.name.clone(), dtype: c.dtype.clone(), missing: rows.saturating_sub(present), distinct: distinct.min(present), ..Default::default() };
            if numeric(&c.dtype) || temporal(&c.dtype) {
                p.min = r.get::<_, Option<String>>(i)?;
                p.max = r.get::<_, Option<String>>(i + 1)?;
                i += 2;
            }
            if numeric(&c.dtype) {
                p.mean = r.get::<_, Option<f64>>(i)?;
                i += 1;
            }
            out.push(p);
        }
        Ok((rows, out))
    })
    .map_err(Into::into)
}

/// The columns that name a row's entity and time, when together they pick out every row: up to three, IDs first.
fn key_of(conn: &Connection, relation: &str, info: &DatasetInfo, rows: u64) -> Option<Vec<(String, String)>> {
    let mut named: Vec<&crate::engine::Column> = info.columns.iter().filter(|c| frds_pro_compare::data::key_rank(&c.name) < 2).collect();
    named.sort_by_key(|c| frds_pro_compare::data::key_rank(&c.name));
    named.truncate(3);
    if named.is_empty() || rows == 0 {
        return None;
    }
    let cols = named.iter().map(|c| ident(&c.name)).collect::<Vec<_>>().join(", ");
    let sql = format!("SELECT count(*) FROM (SELECT DISTINCT {cols} FROM {relation})");
    let distinct = conn.query_row(&sql, [], |r| r.get::<_, i64>(0)).ok()? as u64;
    (distinct == rows).then(|| named.iter().map(|c| (c.name.clone(), c.dtype.clone())).collect())
}

/// Every row's hash over `columns`, in the order given.
fn each_hash(conn: &Connection, relation: &str, columns: &[(String, String)], mut f: impl FnMut(u64)) -> Result<()> {
    use duckdb::arrow::array::{Array, AsArray};
    let cols = columns.iter().map(|(n, _)| ident(n)).collect::<Vec<_>>().join(", ");
    let mut stmt = conn.prepare(&format!("SELECT hash({cols})::UBIGINT FROM {relation}"))?;
    for batch in stmt.query_arrow([])? {
        let a = batch.column(0).as_primitive::<duckdb::arrow::datatypes::UInt64Type>();
        for i in 0..a.len() {
            if a.is_valid(i) {
                f(a.value(i));
            }
        }
    }
    Ok(())
}

/// The columns a row filter hashes: all of them, by name, so that columns put in another order still match.
fn row_columns(info: &DatasetInfo) -> Vec<(String, String)> {
    let mut c: Vec<(String, String)> = info.columns.iter().map(|c| (c.name.clone(), c.dtype.clone())).collect();
    c.sort();
    c
}

/// A dataset's print, its filters written into `dir` as `<stem>.rows` and `<stem>.keys`.
pub fn take(engine: &Engine, path: &Path, dir: &Path, stem: &str) -> Result<Print> {
    engine.with_one(path, |conn, relation, info| {
        let (rows, columns) = summarize(conn, relation, info)?;
        let mut print = Print { rows, columns, engine: engine_version(conn), ..Default::default() };
        if info.columns.is_empty() {
            return Ok(print);
        }
        crate::own::create_dir_all(dir)?;
        let cols = row_columns(info);
        let mut bloom = Bloom::for_rows(rows);
        each_hash(conn, relation, &cols, |h| bloom.add(h))?;
        let file = format!("{stem}.rows");
        bloom.save(&dir.join(&file))?;
        print.row_filter = Some(FilterOf { file, columns: cols, bits: bloom.bits, hashes: bloom.hashes });
        if let Some(key) = key_of(conn, relation, info, rows) {
            let mut bloom = Bloom::for_rows(rows);
            each_hash(conn, relation, &key, |h| bloom.add(h))?;
            let file = format!("{stem}.keys");
            bloom.save(&dir.join(&file))?;
            print.key_filter = Some(FilterOf { file, columns: key, bits: bloom.bits, hashes: bloom.hashes });
        }
        Ok(print)
    })
}

/// A count of rows found in a filter, corrected for the rows a filter takes for ones it has seen.
fn corrected(found: u64, of: u64, rate: f64) -> u64 {
    if rate >= 1.0 {
        return 0;
    }
    (((found as f64 - rate * of as f64) / (1.0 - rate)).round().max(0.0) as u64).min(of)
}

/// What changed in a dataset since its print: each column's summary, and the rows added, dropped and changed.
pub fn since(engine: &Engine, path: &Path, before: &Print, dir: &Path) -> Result<(Vec<ColumnShift>, Option<RowShift>, u64)> {
    engine.with_one(path, |conn, relation, info| {
        let (rows, now) = summarize(conn, relation, info)?;
        let mut shifts = Vec::new();
        for b in &before.columns {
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
                shifts.push(s);
            }
        }
        let same_engine = before.engine == engine_version(conn);
        let load = |f: &Option<FilterOf>| -> Option<(Bloom, Vec<(String, String)>)> {
            let f = f.as_ref().filter(|_| same_engine)?;
            // Hashed again only over the same columns, of the same types.
            let have = |(n, t): &(String, String)| info.columns.iter().any(|c| &c.name == n && &c.dtype == t);
            f.columns.iter().all(have).then_some(())?;
            Some((Bloom::load(&dir.join(&f.file), f)?, f.columns.clone()))
        };
        let row = load(&before.row_filter).filter(|(_, cols)| *cols == row_columns(info));
        let key = load(&before.key_filter);
        let mut shift = None;
        if row.is_some() || key.is_some() {
            let count = |b: &(Bloom, Vec<(String, String)>)| -> Result<u64> {
                let mut n = 0u64;
                each_hash(conn, relation, &b.1, |h| n += b.0.has(h) as u64)?;
                Ok(corrected(n, rows, b.0.false_rate()))
            };
            let same = row.as_ref().map(count).transpose()?;
            let kept_keys = key.as_ref().map(count).transpose()?;
            shift = Some(match (same, kept_keys) {
                (same, Some(k)) => RowShift {
                    added: rows.saturating_sub(k),
                    dropped: before.rows.saturating_sub(k),
                    changed: same.map(|s| k.saturating_sub(s)),
                    key: key.map(|k| k.1.into_iter().map(|c| c.0).collect()).unwrap_or_default(),
                },
                (Some(s), None) => RowShift { added: rows.saturating_sub(s), dropped: before.rows.saturating_sub(s), ..Default::default() },
                (None, None) => unreachable!(),
            });
        }
        Ok((shifts, shift, rows))
    })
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
}
