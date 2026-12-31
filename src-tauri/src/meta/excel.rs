//! Column headers from Excel and OpenDocument workbooks.
//!
//! The first row of each sheet is taken as its variable names. Each variable's
//! label is the name of the sheet it comes from.
//!
//! The rows shown of a workbook are those of one sheet: the first with any rows,
//! or another chosen while frds runs (`choose`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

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

/// A cell's value as its column's type: Excel keeps every number as a float and a whole day as a date, and
/// what reads the rows as they come (frds's own statistics, a mark's print) takes each value by its kind.
fn as_column(v: Value, ty: ColType) -> Value {
    match (v, ty) {
        (Value::Float(f), ColType::Int) => Value::Int(f as i64),
        (Value::Int(i), ColType::Float) => Value::Float(i as f64),
        (Value::Date(d), ColType::Timestamp) => Value::Timestamp(d as i64 * 86_400_000_000),
        (v, _) => v,
    }
}

/// The narrowest column type that holds every cell, read from the cells as they are (as `value_of` would
/// make them), so that no cell is copied to find it.
fn column_type<'a>(cells: impl Iterator<Item = &'a Data>) -> ColType {
    let mut ty: Option<ColType> = None;
    for cell in cells {
        let t = match cell {
            Data::Empty | Data::Error(_) => continue,
            Data::Int(_) => ColType::Int,
            // Excel stores every number as a float; whole numbers make an integer column.
            Data::Float(f) if f.fract() == 0.0 && f.abs() < 9e15 => ColType::Int,
            Data::Float(_) => ColType::Float,
            Data::DateTime(d) if d.as_f64().fract() == 0.0 => ColType::Date,
            Data::DateTime(_) => ColType::Timestamp,
            Data::String(_) | Data::Bool(_) | Data::DateTimeIso(_) | Data::DurationIso(_) => return ColType::Text,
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

/// A sheet chosen for a workbook, with a number that changes with every choice so that
/// what was worked out from the rows of the sheet before is not taken for this one's.
struct Choice {
    sheet: String,
    mark: u64,
}

/// What `rows` last read of a workbook, as the file was then: its sheet names and the sheet shown.
struct Seen {
    stamp: (u64, Option<SystemTime>),
    names: Vec<String>,
    shown: String,
}

#[derive(Default)]
struct Sheets {
    chosen: HashMap<PathBuf, Choice>,
    seen: HashMap<PathBuf, Seen>,
    marks: u64,
}

/// Sheets chosen and seen this session, by workbook.
static SHEETS: LazyLock<Mutex<Sheets>> = LazyLock::new(Mutex::default);

fn sheets() -> std::sync::MutexGuard<'static, Sheets> {
    SHEETS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The name a workbook's choice is kept by: its full path as the engine keeps the file open, so that
/// a comparison or check opening it by another spelling of its path finds the sheet shown.
fn key(path: &Path) -> PathBuf {
    crate::engine::named(path)
}

fn stamp_of(path: &Path) -> Option<(u64, Option<SystemTime>)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.len(), m.modified().ok()))
}

/// Show `sheet` of a workbook from its next opening on. Returns whether the choice changed.
pub fn choose(path: &Path, sheet: &str) -> bool {
    let path = &key(path);
    let mut s = sheets();
    if s.chosen.get(path).is_some_and(|c| c.sheet == sheet) {
        return false;
    }
    s.marks += 1;
    let mark = s.marks;
    s.chosen.insert(path.to_path_buf(), Choice { sheet: sheet.to_string(), mark });
    true
}

/// A number that changes whenever another sheet of the workbook is chosen; 0 for files never chosen for.
pub fn mark(path: &Path) -> u64 {
    // Asked of every file whose statistics are kept: nothing is looked up until a sheet was chosen.
    if sheets().chosen.is_empty() {
        return 0;
    }
    let path = key(path);
    sheets().chosen.get(&path).map_or(0, |c| c.mark)
}

/// A workbook's sheet names and the one its rows are shown from, if it has been opened.
/// Reading them again only when the workbook was not opened as it is now: the names come
/// from its opening, and opening an .xls or .ods reads every sheet's cells.
pub fn sheet_names(path: &Path) -> Result<(Vec<String>, Option<String>)> {
    if let Some(stamp) = stamp_of(path) {
        if let Some(seen) = sheets().seen.get(&key(path)).filter(|s| s.stamp == stamp) {
            return Ok((seen.names.clone(), Some(seen.shown.clone())));
        }
    }
    let book = open_workbook_auto(path).map_err(|e| Error::Other(t!("error.workbook", error = e)))?;
    Ok((book.sheet_names().to_owned(), None))
}

/// Keep what a reading for the choice with `mark` saw, unless another sheet was chosen while it
/// read: a slow reading of the sheet shown before would otherwise be taken for the one shown now.
fn see(path: &Path, mark: u64, seen: Seen) {
    let path = key(path);
    let mut s = sheets();
    if s.chosen.get(&path).map_or(0, |c| c.mark) == mark {
        s.seen.insert(path, seen);
    }
}

/// Read the rows of the sheet shown: the chosen sheet, or else the first sheet that
/// has any, taking its first row as the column names. A chosen sheet that is gone
/// or empty gives the first sheet's rows instead.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    // The choice and its mark are taken together, so that what is read is known to be for this choice.
    let (chosen, mark) = {
        let path = key(path);
        let s = sheets();
        let c = s.chosen.get(&path);
        (c.map(|c| c.sheet.clone()), c.map_or(0, |c| c.mark))
    };
    rows_of(path, chosen, Some(mark), sink)
}

/// Read the rows of the first sheet that has any, whatever sheet is shown: what a
/// mark keeps of the workbook, and what an agent or a match reads of it, do not
/// change with a click on a sheet's tab.
pub fn first_rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    rows_of(path, None, None, sink)
}

/// The rows of `chosen` or of the first sheet with rows. `shown`: the sheet read is the one shown,
/// read for the choice with that mark. The sheet read is told to `sink` either way.
fn rows_of(path: &Path, chosen: Option<String>, shown: Option<u64>, sink: &mut dyn Sink) -> Result<()> {
    let stamp = shown.and_then(|mark| Some((stamp_of(path)?, mark)));
    let mut book = open_workbook_auto(path).map_err(|e| Error::Other(t!("error.workbook", error = e)))?;
    let names = book.sheet_names().to_owned();
    let chosen = chosen.filter(|c| names.contains(c));
    // Only the chosen sheet is read, unless it has no rows.
    let order = chosen.iter().chain(names.iter().filter(|n| Some(*n) != chosen.as_ref()));
    for sheet in order {
        let Ok(range) = book.worksheet_range(sheet) else { continue };
        let mut it = range.rows();
        let Some(header) = it.next() else { continue };
        if let Some((stamp, mark)) = stamp {
            see(path, mark, Seen { stamp, names: names.clone(), shown: sheet.clone() });
        }
        sink.sheet(sheet.clone())?;
        let names: Vec<String> = header.iter().map(|c| c.to_string()).collect();
        let width = names.len();
        // The types from the cells where they lie, then each row made and handed on in turn: no copy of the
        // whole sheet is held beside the one the reader keeps.
        const EMPTY: Data = Data::Empty;
        let types: Vec<ColType> = (0..width).map(|i| column_type(range.rows().skip(1).map(|r| r.get(i).unwrap_or(&EMPTY)))).collect();
        sink.columns(&names.into_iter().zip(types.iter().copied()).collect::<Vec<_>>())?;
        let mut row = Vec::with_capacity(width);
        for r in it {
            row.clear();
            row.extend((0..width).map(|i| r.get(i).map(|c| as_column(value_of(c), types[i])).unwrap_or(Value::Null)));
            sink.row(&row)?;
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
    fn a_cell_is_handed_on_as_its_columns_type() {
        assert_eq!(as_column(Value::Float(10001.0), ColType::Int), Value::Int(10001));
        assert_eq!(as_column(Value::Int(3), ColType::Float), Value::Float(3.0));
        // A whole day in a column that also holds times of day: midnight of that day.
        assert_eq!(as_column(Value::Date(1), ColType::Timestamp), Value::Timestamp(86_400_000_000));
        assert_eq!(as_column(Value::Float(0.5), ColType::Float), Value::Float(0.5));
        assert_eq!(as_column(Value::Float(2.0), ColType::Text), Value::Float(2.0));
    }

    #[test]
    fn reads_rows_of_the_first_sheet() {
        let mut c = crate::rows::Collect::default();
        rows(&fixture("crsp.xlsx"), &mut c).unwrap();
        let kinds: Vec<_> = c.columns.iter().map(|c| c.1).collect();
        assert_eq!(kinds, [ColType::Int, ColType::Text, ColType::Float]);
        assert_eq!(c.rows.len(), 4);
        assert_eq!(c.rows[1], [Value::Int(10001), Value::Text("T1".into()), Value::Float(0.01)]);
    }

    /// A copy of the two-sheet workbook of its own: a sheet chosen is chosen for the path,
    /// and other tests read the fixture itself.
    fn copy() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("crsp.xlsx");
        std::fs::copy(fixture("crsp.xlsx"), &path).unwrap();
        (dir, path)
    }

    fn names(path: &Path) -> Vec<String> {
        let mut c = crate::rows::Collect::default();
        rows(path, &mut c).unwrap();
        c.columns.into_iter().map(|c| c.0).collect()
    }

    #[test]
    fn lists_sheets_and_reads_the_one_chosen() {
        let (_dir, path) = copy();
        // Before the workbook is opened its names are read, and no sheet is shown yet.
        assert_eq!(sheet_names(&path).unwrap(), (vec!["firms".to_string(), "notes".to_string()], None));
        assert_eq!(names(&path), ["permno", "ticker", "ret"], "the first sheet with rows, as before");
        assert_eq!(sheet_names(&path).unwrap().1.as_deref(), Some("firms"));
        let before = mark(&path);

        assert!(choose(&path, "notes"));
        assert!(!choose(&path, "notes"), "choosing the same sheet again changes nothing");
        assert_ne!(mark(&path), before);
        let mut c = crate::rows::Collect::default();
        rows(&path, &mut c).unwrap();
        assert_eq!(c.columns, [("note".to_string(), ColType::Text)]);
        assert_eq!(c.rows, [[Value::Text("hello".into())]]);
        assert_eq!(c.sheet.as_deref(), Some("notes"), "the reader says which sheet it read");
        assert_eq!(sheet_names(&path).unwrap().1.as_deref(), Some("notes"));
        // What marks and agents read stays the first sheet, and says nothing of what is shown.
        let mut c = crate::rows::Collect::default();
        first_rows(&path, &mut c).unwrap();
        assert_eq!(c.columns.len(), 3);
        assert_eq!(c.sheet.as_deref(), Some("firms"));
        assert_eq!(sheet_names(&path).unwrap().1.as_deref(), Some("notes"));

        assert!(choose(&path, "firms"));
        assert_eq!(names(&path), ["permno", "ticker", "ret"]);
        // A sheet that is not there gives the first sheet's rows, not an error.
        choose(&path, "gone");
        assert_eq!(names(&path), ["permno", "ticker", "ret"]);
        // The index still reads every sheet's headers, whatever is shown.
        assert_eq!(read(&path).unwrap().variables.len(), 4);
    }

    /// A reading begun before another sheet was chosen, and ending after the sheet chosen was read,
    /// leaves the sheet shown as it is: the tabs mark the sheet whose rows are shown.
    #[test]
    fn a_reading_for_an_earlier_choice_does_not_mark_its_sheet() {
        let (_dir, path) = copy();
        assert!(choose(&path, "firms"));
        let stale = mark(&path);
        assert!(choose(&path, "notes"));
        assert_eq!(names(&path), ["note"]);
        assert_eq!(sheet_names(&path).unwrap().1.as_deref(), Some("notes"));

        // What the slow reading of the sheet chosen before gives is its own, and is not kept as shown.
        let mut c = crate::rows::Collect::default();
        rows_of(&path, Some("firms".into()), Some(stale), &mut c).unwrap();
        assert_eq!((c.columns.len(), c.sheet.as_deref()), (3, Some("firms")));
        assert_eq!(sheet_names(&path).unwrap().1.as_deref(), Some("notes"));
        // A reading for the choice that holds is kept.
        assert!(choose(&path, "firms"));
        assert_eq!(names(&path), ["permno", "ticker", "ret"]);
        assert_eq!(sheet_names(&path).unwrap().1.as_deref(), Some("firms"));
    }
}

