//! Column headers from Excel and OpenDocument workbooks.
//!
//! The first row of each sheet is taken as its variable names. Each variable's
//! label is the name of the sheet it comes from.

use std::path::Path;

use calamine::{open_workbook_auto, Reader};

use super::{DataMeta, Variable};
use crate::error::{Error, Result};

pub fn read(path: &Path) -> Result<DataMeta> {
    let mut book = open_workbook_auto(path).map_err(|e| Error::Other(format!("not a readable workbook: {e}")))?;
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
}
