//! Loading the rows of files DuckDB cannot read itself (Stata, SPSS, Excel)
//! into a DuckDB table, so they can be browsed, filtered and queried like any
//! other dataset.

use std::path::Path;

use duckdb::types::{TimeUnit, Value as DuckValue};
use duckdb::{appender_params_from_iter, Appender, Connection};

use crate::engine::{ident, Format};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColType {
    Int,
    Float,
    Text,
    /// Days since 1970-01-01.
    Date,
    /// Microseconds since 1970-01-01.
    Timestamp,
}

impl ColType {
    fn sql(self) -> &'static str {
        match self {
            ColType::Int => "BIGINT",
            ColType::Float => "DOUBLE",
            ColType::Text => "VARCHAR",
            ColType::Date => "DATE",
            ColType::Timestamp => "TIMESTAMP",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Date(i32),
    Timestamp(i64),
}

impl Value {
    fn to_duck(&self, ty: ColType) -> DuckValue {
        match (self, ty) {
            (Value::Null, _) => DuckValue::Null,
            (Value::Int(v), ColType::Int) => DuckValue::BigInt(*v),
            (Value::Int(v), ColType::Float) => DuckValue::Double(*v as f64),
            (Value::Float(v), ColType::Float) => DuckValue::Double(*v),
            (Value::Float(v), ColType::Int) => DuckValue::BigInt(*v as i64),
            (Value::Date(d), ColType::Date) => DuckValue::Date32(*d),
            (Value::Date(d), ColType::Timestamp) => DuckValue::Timestamp(TimeUnit::Microsecond, *d as i64 * 86_400_000_000),
            (Value::Timestamp(t), ColType::Timestamp) => DuckValue::Timestamp(TimeUnit::Microsecond, *t),
            (v, _) => DuckValue::Text(v.to_text()),
        }
    }

    fn to_text(&self) -> String {
        match self {
            Value::Null => String::new(),
            Value::Int(v) => v.to_string(),
            Value::Float(v) => v.to_string(),
            Value::Text(s) => s.clone(),
            Value::Date(d) => format!("{d}"),
            Value::Timestamp(t) => format!("{t}"),
        }
    }
}

/// Receives a file's columns once and then its rows.
pub trait Sink {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()>;
    fn row(&mut self, values: &[Value]) -> Result<()>;
}

/// Writes rows into a new DuckDB table.
pub struct TableSink<'a> {
    conn: &'a Connection,
    table: String,
    types: Vec<ColType>,
    appender: Option<Appender<'a>>,
}

impl<'a> TableSink<'a> {
    pub fn new(conn: &'a Connection, table: &str) -> Self {
        TableSink { conn, table: table.to_string(), types: Vec::new(), appender: None }
    }

    pub fn finish(mut self) -> Result<()> {
        if let Some(a) = self.appender.as_mut() {
            a.flush()?;
        }
        Ok(())
    }
}

impl Sink for TableSink<'_> {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        // Column names must be unique and non-empty in a table.
        let mut seen = std::collections::HashSet::new();
        let defs: Vec<String> = columns
            .iter()
            .enumerate()
            .map(|(i, (name, ty))| {
                let mut n = if name.trim().is_empty() { format!("column{}", i + 1) } else { name.clone() };
                while !seen.insert(n.to_lowercase()) {
                    n = format!("{n}_{}", i + 1);
                }
                format!("{} {}", ident(&n), ty.sql())
            })
            .collect();
        self.conn.execute_batch(&format!("CREATE TABLE {} ({})", self.table, defs.join(", ")))?;
        self.types = columns.iter().map(|c| c.1).collect();
        self.appender = Some(self.conn.appender(&self.table)?);
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        let types = &self.types;
        let a = self.appender.as_mut().ok_or_else(|| Error::Other("columns not set".into()))?;
        a.append_row(appender_params_from_iter(values.iter().zip(types).map(|(v, t)| v.to_duck(*t))))?;
        Ok(())
    }
}

/// The format frds uses to show rows of a file DuckDB cannot read itself.
pub fn loadable(path: &Path) -> Option<Format> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "dta" => Some(Format::Stata),
        "sav" | "zsav" => Some(Format::Spss),
        "xlsx" | "xlsm" | "xls" | "xlsb" | "ods" => Some(Format::Excel),
        "feather" | "arrow" | "ipc" => Some(Format::Feather),
        "sas7bdat" | "xpt" | "xport" => Some(Format::Sas),
        _ => None,
    }
}

/// Load every row of `path` into a new table.
pub fn load(conn: &Connection, table: &str, path: &Path) -> Result<()> {
    let mut sink = TableSink::new(conn, table);
    match loadable(path) {
        Some(Format::Stata) => crate::meta::stata::rows(path, &mut sink)?,
        Some(Format::Spss) => crate::meta::spss::rows(path, &mut sink)?,
        Some(Format::Excel) => crate::meta::excel::rows(path, &mut sink)?,
        Some(Format::Feather) => crate::meta::feather::rows(path, &mut sink)?,
        Some(Format::Sas) => crate::meta::sas::rows(path, &mut sink)?,
        _ => return Err(Error::Unsupported(path.display().to_string())),
    }
    sink.finish()
}

/// Collects rows in memory, for tests.
#[cfg(test)]
#[derive(Default)]
pub struct Collect {
    pub columns: Vec<(String, ColType)>,
    pub rows: Vec<Vec<Value>>,
}

#[cfg(test)]
impl Sink for Collect {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        self.columns = columns.to_vec();
        Ok(())
    }
    fn row(&mut self, values: &[Value]) -> Result<()> {
        self.rows.push(values.to_vec());
        Ok(())
    }
}
