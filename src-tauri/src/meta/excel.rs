//! Column headers from Excel and OpenDocument workbooks.
//!
//! The first row of each sheet is taken as its variable names. Each variable's
//! label is the name of the sheet it comes from.

use std::path::Path;

use calamine::{open_workbook_auto, Data, Reader};

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::t;
use crate::rows::{ColType, Sink, Value};

pub fn read(path: &Path) -> Result<DataMeta> {
    let mut book = open_workbook_auto(path).map_err(|e| Error::Other(t!("error.workbook", error = e)))?;
    let mut variables = Vec::new();
    let mut rows = None;
    for sheet in book.sheet_names().to_owned() {
        let Ok(range) = book.worksheet_range(&sheet) else { continue };
        let Some(header) = range.rows().next() else { continue };
        if rows.is_none() {
            rows = Some(range.height().saturating_sub(1) as u64);
        }
        for cell in header {
            let name = cell.to_string();
            if !name.trim().is_empty() {
                variables.push(Variable { name, label: Some(sheet.clone()), dtype: String::new() });
            }
        }
    }
    Ok(DataMeta { format: "Excel".into(), rows, label: None, variables })
}

/// Days from 1899-12-30, Excel's day zero, to 1970-01-01.
const EXCEL_EPOCH_DAYS: f64 = 25_569.0;

fn value_of(cell: &Data) -> Value {
    match cell {
        Data::Empty | Data::Error(_) => Value::Null,
        Data::Int(v) => Value::Int(*v),
        Data::Float(v) => Value::Float(*v),
        Data::String(s) => Value::Text(s.clone()),
        Data::Bool(b) => Value::Text(b.to_string()),
        // Durations are rare in data sheets and are shown as dates too.
        Data::DateTime(d) => {
            let serial = d.as_f64();
            if serial.fract() == 0.0 {
                Value::Date((serial - EXCEL_EPOCH_DAYS) as i32)
            } else {
                Value::Timestamp(((serial - EXCEL_EPOCH_DAYS) * 86_400_000_000.0).round() as i64)
            }
        }
        Data::DateTimeIso(s) | Data::DurationIso(s) => Value::Text(s.clone()),
    }
}

/// The narrowest column type that holds every value.
fn column_type(values: impl Iterator<Item = Value>) -> ColType {
    let mut ty: Option<ColType> = None;
    for v in values {
        let t = match v {
            Value::Null => continue,
            Value::Int(_) => ColType::Int,
            // Excel stores every number as a float; whole numbers make an integer column.
            Value::Float(f) if f.fract() == 0.0 && f.abs() < 9e15 => ColType::Int,
            Value::Float(_) => ColType::Float,
            Value::Date(_) => ColType::Date,
            Value::Timestamp(_) => ColType::Timestamp,
            Value::Bool(_) => ColType::Bool,
            Value::Text(_) => return ColType::Text,
        };
        ty = Some(match (ty, t) {
            (None, t) => t,
            (Some(a), b) if a == b => a,
            (Some(ColType::Int | ColType::Float), ColType::Int | ColType::Float) => ColType::Float,
            (Some(ColType::Date | ColType::Timestamp), ColType::Date | ColType::Timestamp) => ColType::Timestamp,
            _ => return ColType::Text,
        });
    }
    ty.unwrap_or(ColType::Text)
}

/// Read the rows of the first sheet that has any, taking its first row as
/// the column names.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let mut book = open_workbook_auto(path).map_err(|e| Error::Other(t!("error.workbook", error = e)))?;
    for sheet in book.sheet_names().to_owned() {
        let Ok(range) = book.worksheet_range(&sheet) else { continue };
        let mut it = range.rows();
        let Some(header) = it.next() else { continue };
        let names: Vec<String> = header.iter().map(|c| c.to_string()).collect();
        let body: Vec<Vec<Value>> = it.map(|r| (0..names.len()).map(|i| r.get(i).map(value_of).unwrap_or(Value::Null)).collect()).collect();
        let types: Vec<ColType> = (0..names.len()).map(|i| column_type(body.iter().map(|r| r[i].clone()))).collect();
        sink.columns(&names.into_iter().zip(types).collect::<Vec<_>>())?;
        for r in &body {
            sink.row(r)?;
        }
        return Ok(());
    }
    Err(Error::Other(t!("error.workbookEmpty")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;

    #[test]
    fn reads_headers_of_every_sheet() {
        let m = read(&fixture("crsp.xlsx")).unwrap();
        let names: Vec<_> = m.variables.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["permno", "ticker", "ret", "note"]);
        assert_eq!(m.variables[3].label.as_deref(), Some("notes"));
        assert_eq!(m.rows, Some(4));
    }

    #[test]
    fn reads_rows_of_the_first_sheet() {
        let mut c = crate::rows::Collect::default();
        rows(&fixture("crsp.xlsx"), &mut c).unwrap();
        let kinds: Vec<_> = c.columns.iter().map(|c| c.1).collect();
        assert_eq!(kinds, [ColType::Int, ColType::Text, ColType::Float]);
        assert_eq!(c.rows.len(), 4);
        assert_eq!(c.rows[1], [Value::Float(10001.0), Value::Text("T1".into()), Value::Float(0.01)]);
    }
}
