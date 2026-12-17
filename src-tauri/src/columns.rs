//! Columns of an open dataset as numbers or text, for plugins that compute
//! with the data, such as one that looks for unusual values.
//!
//! Numbers are 64-bit floats with NaN for a missing value: dates as days
//! since 1970-01-01, times as seconds since then, true and false as 1 and 0.
//! Other columns are text.
//!
//! They travel to the window as one binary message: a little-endian u32
//! giving the length of a JSON header, the header (padded to a multiple of 8
//! bytes), then each number column's values in the header's order. The
//! header is `{"rows": n, "columns": [{"name", "kind": "number"} |
//! {"name", "kind": "text", "values": [...]}]}`.

use serde::Serialize;

use crate::error::{Error, Result};
use crate::rows::{ColType, Sink, Value};

pub enum Values {
    Numbers(Vec<f64>),
    Texts(Vec<Option<String>>),
    /// Text as codes into this chunk's own labels (`u32::MAX` for missing),
    /// for a reader of a whole file that should not make a string per cell.
    Coded(Vec<u32>, Vec<String>),
}

impl Values {
    pub fn len(&self) -> usize {
        match self {
            Values::Numbers(n) => n.len(),
            Values::Texts(t) => t.len(),
            Values::Coded(c, _) => c.len(),
        }
    }
}

pub struct Columns {
    pub rows: usize,
    pub columns: Vec<(String, Values)>,
}

#[derive(Serialize)]
struct Header<'a> {
    rows: usize,
    columns: Vec<HeaderColumn<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum HeaderColumn<'a> {
    Number { name: &'a str },
    Text { name: &'a str, values: &'a [Option<String>] },
}

impl Columns {
    pub fn encode(&self) -> Vec<u8> {
        // Coded text goes to the window as text.
        let expanded: Vec<Option<Vec<Option<String>>>> = self
            .columns
            .iter()
            .map(|(_, v)| match v {
                Values::Coded(c, l) => Some(c.iter().map(|&x| l.get(x as usize).cloned()).collect()),
                _ => None,
            })
            .collect();
        let header = Header {
            rows: self.rows,
            columns: self
                .columns
                .iter()
                .zip(&expanded)
                .map(|((name, v), e)| match (v, e) {
                    (Values::Numbers(_), _) => HeaderColumn::Number { name },
                    (Values::Texts(t), _) => HeaderColumn::Text { name, values: t },
                    (Values::Coded(..), Some(t)) => HeaderColumn::Text { name, values: t },
                    (Values::Coded(..), None) => HeaderColumn::Text { name, values: &[] },
                })
                .collect(),
        };
        let mut json = serde_json::to_vec(&header).unwrap_or_default();
        while !(4 + json.len()).is_multiple_of(8) {
            json.push(b' ');
        }
        let numbers: usize = self.columns.iter().filter(|(_, v)| matches!(v, Values::Numbers(_))).count();
        let mut out = Vec::with_capacity(4 + json.len() + numbers * self.rows * 8);
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&json);
        for (_, v) in &self.columns {
            if let Values::Numbers(n) = v {
                for x in n {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        out
    }
}

/// Whether a DuckDB type is read as numbers.
pub fn numeric(dtype: &str) -> bool {
    let t = dtype.to_ascii_uppercase();
    t.starts_with("DECIMAL")
        || t.starts_with("TIMESTAMP")
        || matches!(
            t.as_str(),
            "TINYINT" | "SMALLINT" | "INTEGER" | "BIGINT" | "HUGEINT" | "UTINYINT" | "USMALLINT" | "UINTEGER" | "UBIGINT"
                | "UHUGEINT" | "FLOAT" | "DOUBLE" | "REAL" | "DATE" | "BOOLEAN"
        )
}

/// The SQL that reads column `name` of type `dtype` as a double or as text.
pub fn select(name: &str, dtype: &str) -> String {
    let c = crate::engine::ident(name);
    let t = dtype.to_ascii_uppercase();
    if t == "DATE" {
        format!("CAST(date_diff('day', DATE '1970-01-01', {c}) AS DOUBLE)")
    } else if t.starts_with("TIMESTAMP") {
        format!("CAST(epoch({c}) AS DOUBLE)")
    } else if numeric(&t) {
        format!("CAST({c} AS DOUBLE)")
    } else {
        format!("CAST({c} AS VARCHAR)")
    }
}

/// Gathers some columns of rows `skip..skip+take` from frds's own readers.
pub struct Collector {
    want: Vec<String>,
    /// For each wanted column, its position among the reader's columns and
    /// whether it is read as numbers.
    at: Vec<(usize, bool)>,
    skip: u64,
    take: u64,
    seen: u64,
    pub out: Vec<Values>,
    /// Text as codes rather than strings, and each text column's codes so far.
    coded: bool,
    index: Vec<std::collections::HashMap<Box<str>, u32>>,
}

/// Raised to stop a reader once enough rows are gathered.
const ENOUGH: &str = "frds: enough rows";

impl Collector {
    pub fn new(want: &[String], skip: u64, take: u64) -> Collector {
        Collector { want: want.to_vec(), at: Vec::new(), skip, take, seen: 0, out: Vec::new(), coded: false, index: Vec::new() }
    }

    /// A collector of every row that gives text as codes (see `Values::Coded`).
    pub fn coded(want: &[String]) -> Collector {
        Collector { coded: true, ..Collector::new(want, 0, u64::MAX) }
    }

    /// Whether an error from the reader only says the collector had enough.
    pub fn is_enough(e: &Error) -> bool {
        e.to_string().contains(ENOUGH)
    }

    /// How many rows are gathered.
    pub fn len(&self) -> usize {
        self.out.first().map_or(0, Values::len)
    }

    /// The rows gathered so far, leaving the collector empty to gather more.
    pub fn drain(&mut self) -> Columns {
        let rows = self.len();
        let fresh: Vec<Values> = self
            .out
            .iter()
            .map(|v| match v {
                Values::Numbers(_) => Values::Numbers(Vec::new()),
                Values::Texts(_) => Values::Texts(Vec::new()),
                Values::Coded(..) => Values::Coded(Vec::new(), Vec::new()),
            })
            .collect();
        // Each chunk's codes are its own.
        for i in self.index.iter_mut() {
            i.clear();
        }
        let out = std::mem::replace(&mut self.out, fresh);
        Columns {
            rows,
            columns: self.want.iter().cloned().zip(out).collect(),
        }
    }

    pub fn into_columns(self) -> Columns {
        let rows = self.out.first().map_or(0, Values::len);
        Columns { rows, columns: self.want.into_iter().zip(self.out).collect() }
    }
}

impl Sink for Collector {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        self.at.clear();
        self.out.clear();
        self.index.clear();
        // The names wanted are those the columns are shown with.
        let columns = crate::rows::named(columns);
        for name in &self.want {
            let (i, (_, kind)) = columns
                .iter()
                .enumerate()
                .find(|(_, (n, _))| n == name)
                .ok_or_else(|| Error::Other(format!("no column {name}")))?;
            let number = !matches!(kind, ColType::Text);
            self.at.push((i, number));
            self.out.push(if number {
                Values::Numbers(Vec::new())
            } else if self.coded {
                Values::Coded(Vec::new(), Vec::new())
            } else {
                Values::Texts(Vec::new())
            });
            self.index.push(Default::default());
        }
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        if self.seen >= self.skip + self.take {
            return Err(Error::Other(ENOUGH.into()));
        }
        self.seen += 1;
        if self.seen <= self.skip {
            return Ok(());
        }
        for (((i, _), out), index) in self.at.iter().zip(self.out.iter_mut()).zip(self.index.iter_mut()) {
            match out {
                Values::Coded(codes, labels) => {
                    let owned;
                    let s: Option<&str> = match &values[*i] {
                        Value::Null => None,
                        Value::Text(s) => Some(s),
                        v => {
                            owned = crate::window::text(v);
                            owned.as_deref()
                        }
                    };
                    codes.push(match s {
                        None => u32::MAX,
                        Some(s) => match index.get(s) {
                            Some(&c) => c,
                            None => {
                                let c = labels.len() as u32;
                                index.insert(s.into(), c);
                                labels.push(s.to_string());
                                c
                            }
                        },
                    });
                }
                Values::Numbers(n) => n.push(match &values[*i] {
                    Value::Int(v) => *v as f64,
                    Value::Float(v) => *v,
                    Value::Date(d) => *d as f64,
                    Value::Timestamp(t) => *t as f64 / 1e6,
                    Value::Bool(b) => *b as u8 as f64,
                    Value::Text(_) | Value::Null => f64::NAN,
                }),
                Values::Texts(t) => t.push(match &values[*i] {
                    Value::Null => None,
                    Value::Text(s) => Some(s.clone()),
                    v => crate::window::text(v),
                }),
            }
        }
        Ok(())
    }
}

/// Raised to stop a reader when nobody takes its chunks any more.
const STOPPED: &str = "frds: scan stopped";

/// Rows handed on a chunk at a time, to read a whole file through once.
/// Handing one on waits until the one before it was taken, so the reader is
/// never more than a chunk ahead.
pub struct Chunks {
    c: Collector,
    chunk: usize,
    tx: std::sync::mpsc::SyncSender<Result<Option<Columns>>>,
}

impl Chunks {
    pub fn new(
        want: &[String],
        chunk: usize,
        tx: std::sync::mpsc::SyncSender<Result<Option<Columns>>>,
        coded: bool,
    ) -> Chunks {
        Chunks {
            c: if coded { Collector::coded(want) } else { Collector::new(want, 0, u64::MAX) },
            chunk: chunk.max(1),
            tx,
        }
    }

    /// Whether an error from the reader only says the scan was stopped.
    pub fn is_stopped(e: &Error) -> bool {
        e.to_string().contains(STOPPED)
    }

    /// Hand on the last rows, however few, and say the file is read through.
    pub fn finish(mut self) {
        if self.c.len() > 0 && self.tx.send(Ok(Some(self.c.drain()))).is_err() {
            return;
        }
        let _ = self.tx.send(Ok(None));
    }
}

impl Sink for Chunks {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        self.c.columns(columns)
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        if self.c.len() >= self.chunk {
            let full = self.c.drain();
            self.tx
                .send(Ok(Some(full)))
                .map_err(|_| Error::Other(STOPPED.into()))?;
        }
        self.c.row(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_numbers_after_an_aligned_header() {
        let c = Columns {
            rows: 2,
            columns: vec![
                ("x".into(), Values::Numbers(vec![1.5, f64::NAN])),
                ("s".into(), Values::Texts(vec![Some("a".into()), None])),
            ],
        };
        let b = c.encode();
        let len = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
        assert_eq!((4 + len) % 8, 0);
        let header: serde_json::Value = serde_json::from_slice(&b[4..4 + len]).unwrap();
        assert_eq!(header["rows"], 2);
        assert_eq!(header["columns"][1]["values"][0], "a");
        let x = f64::from_le_bytes(b[4 + len..12 + len].try_into().unwrap());
        assert_eq!(x, 1.5);
        assert!(f64::from_le_bytes(b[12 + len..20 + len].try_into().unwrap()).is_nan());
        assert_eq!(b.len(), 4 + len + 16);
    }
}
