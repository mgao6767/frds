//! Checks of whole columns, beside the value-by-value ones, by what they look
//! at: a column's values (`values`), its text (`text`), rows over time
//! (`time`), and what holds between columns (`orders`).
//!
//! Each returns issues: what was found, how many rows, a few example rows,
//! and, where it can be put as one, a condition that picks out those rows.
//! Here: the issue itself, and how values are written in a condition.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::plan::{is_sentinel, Frequency, Kind, Shape};
use crate::stats::{is_integer, num_key, quantile, sorted_finite, to_precision};

#[derive(Clone, Debug, Serialize)]
pub struct Issue {
    pub kind: &'static str,
    /// 3: likely an error; 2: worth checking; 1: for context.
    pub weight: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column: Option<String>,
    /// Rows affected.
    pub count: usize,
    /// A few rows to show, in the order read.
    pub rows: Vec<usize>,
    /// What the words need.
    pub p: Map<String, Value>,
    /// A condition picking out the rows, for the grid's filter (DuckDB SQL).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    /// Where the full list is, for issues made of findings.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drill: Option<Value>,
}

impl Issue {
    pub fn new(kind: &'static str, weight: u8, column: Option<&str>, count: usize, rows: Vec<usize>, p: Value) -> Issue {
        let p = match p {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        Issue { kind, weight, column: column.map(str::to_string), count, rows, p, condition: None, drill: None }
    }

    pub fn when(mut self, condition: String) -> Issue {
        self.condition = Some(condition);
        self
    }

    pub fn reason(&self) -> Option<&str> {
        self.p.get("reason").and_then(Value::as_str)
    }
}

/// A column's name in SQL.
pub fn q(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn lit(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

/// The civil date of a day counted from 1970-01-01.
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The day counted from 1970-01-01 of a civil date.
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// A day as yyyy-mm-dd, as JavaScript's toISOString().slice(0, 10).
pub fn iso(days: f64) -> String {
    let (y, m, d) = civil((days * 86_400_000.0).div_euclid(86_400_000.0) as i64);
    format!("{y:04}-{m:02}-{d:02}")
}

/// Seconds since 1970 as yyyy-mm-dd hh:mm:ss, with milliseconds when there are any.
pub fn iso_time(secs: f64) -> String {
    let ms = (secs * 1000.0).floor() as i64;
    let day = ms.div_euclid(86_400_000);
    let rest = ms.rem_euclid(86_400_000);
    let (h, mi, s, milli) = (rest / 3_600_000, rest / 60_000 % 60, rest / 1000 % 60, rest % 1000);
    let date = iso(day as f64);
    if milli == 0 {
        format!("{date} {h:02}:{mi:02}:{s:02}")
    } else {
        format!("{date} {h:02}:{mi:02}:{s:02}.{milli:03}")
    }
}

/// A time value as a SQL literal, for a column of `dtype`.
pub fn time_literal(v: f64, dtype: &str) -> String {
    let d = dtype.to_ascii_uppercase();
    if d == "DATE" {
        format!("DATE '{}'", iso(v))
    } else if d.starts_with("TIMESTAMP") {
        format!("TIMESTAMP '{}'", iso_time(v))
    } else {
        num(v)
    }
}

/// A number as JavaScript writes it in text: 3, 0.015, -99.
pub fn num(x: f64) -> String {
    if is_integer(x) && x.abs() < 1e21 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

fn first_rows(mask: impl Fn(usize) -> bool, n: usize) -> Vec<usize> {
    (0..n).filter(|&i| mask(i)).take(50).collect()
}

mod between;
mod text;
mod time;
mod values;

pub use between::*;
pub use text::*;
pub use time::*;
pub use values::*;
