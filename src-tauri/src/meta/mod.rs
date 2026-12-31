//! Dataset metadata: variable names, labels and types, read from file headers
//! without loading the data.

pub(crate) mod excel;
pub(crate) mod feather;
pub(crate) mod rds;
pub(crate) mod sas;
pub(crate) mod spss;
pub(crate) mod stata;
#[cfg(test)]
mod damaged;

use std::path::Path;

use duckdb::Connection;
use serde::Serialize;

use crate::engine::{self, Format};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Serialize)]
pub struct Variable {
    pub name: String,
    pub label: Option<String>,
    pub dtype: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DataMeta {
    pub format: String,
    /// Row count, when the header records it.
    pub rows: Option<u64>,
    pub label: Option<String>,
    pub variables: Vec<Variable>,
}

/// The value labels of a file's variables that have them: each variable's name, with its values as
/// frds shows them and the label of each.
pub type ValueLabels = Vec<(String, Vec<(String, String)>)>;

/// A set of more labels than this is not read: it is no longer a legend.
pub(crate) const MOST_VALUE_LABELS: usize = 5_000;

/// A labelled number as the key its label is found by: whole numbers without a fraction.
/// The next `n` bytes of a file. A length a damaged file claims and does not have is an error, never room
/// made for it first: memory that cannot be had ends frds, which no reader's care for panics can stop.
pub(crate) fn read_n(r: &mut impl std::io::Read, n: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    if n <= 1 << 16 {
        let mut buf = vec![0; n];
        r.read_exact(&mut buf)?;
        return Ok(buf);
    }
    let mut buf = Vec::new();
    r.take(n as u64).read_to_end(&mut buf)?;
    if buf.len() != n {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(buf)
}

pub(crate) fn value_key(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 {
        (n as i64).to_string()
    } else {
        n.to_string()
    }
}

/// The value labels a Stata or SPSS file carries; none for other files. Read from the file's
/// dictionary, not its rows.
pub fn value_labels(path: &Path) -> Result<ValueLabels> {
    match reader_for(path) {
        Some(Reader::Stata) => stata::value_labels(path),
        Some(Reader::Spss) => spss::value_labels(path),
        _ => Ok(Vec::new()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reader {
    DuckDb(Format),
    Stata,
    Spss,
    Excel,
    Feather,
    Sas,
    R,
}

fn reader_for(path: &Path) -> Option<Reader> {
    // A .json file is a document, shown as text; JSON Lines (a record a line) are rows. A query can still
    // read a .json file by name.
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        return None;
    }
    if let Some(f) = Format::from_path(path) {
        return Some(Reader::DuckDb(f));
    }
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "dta" => Some(Reader::Stata),
        "sav" | "zsav" => Some(Reader::Spss),
        "xlsx" | "xlsm" | "xls" | "xlsb" | "ods" => Some(Reader::Excel),
        "feather" | "arrow" | "arrows" | "ipc" => Some(Reader::Feather),
        "sas7bdat" | "xpt" | "xport" => Some(Reader::Sas),
        "rds" | "rdata" | "rda" => Some(Reader::R),
        _ => None,
    }
}

/// Whether listing the variables of this file means reading all of it:
/// R files are compressed as a whole and keep their names at the end, and
/// Excel sheets are read whole.
pub fn reads_whole(path: &Path) -> bool {
    matches!(reader_for(path), Some(Reader::R | Reader::Excel))
}

/// Whether frds can read the variables of this file.
pub fn is_dataset(path: &Path) -> bool {
    reader_for(path).is_some()
}

/// Read a dataset's variables. `duck` is used for formats DuckDB reads.
pub fn read(path: &Path, duck: &Connection) -> Result<DataMeta> {
    match reader_for(path).ok_or_else(|| Error::Unsupported(path.display().to_string()))? {
        Reader::DuckDb(format) => read_with_duckdb(path, format, duck),
        Reader::Stata => stata::read(path),
        Reader::Spss => spss::read(path),
        Reader::Excel => excel::read(path),
        Reader::Feather => feather::read(path),
        Reader::Sas => sas::read(path),
        Reader::R => rds::read(path),
    }
}

fn read_with_duckdb(path: &Path, format: Format, duck: &Connection) -> Result<DataMeta> {
    let source = engine::source_sql(path, format);
    let mut stmt = duck.prepare(&format!("DESCRIBE SELECT * FROM {source}"))?;
    let variables = stmt
        .query_map([], |r| Ok(Variable { name: r.get(0)?, dtype: r.get(1)?, label: None }))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    // Parquet records its row count in the footer; text formats would need a full scan.
    let rows = if format == Format::Parquet {
        let n: i64 = duck.query_row(&format!("SELECT count(*) FROM {source}"), [], |r| r.get(0))?;
        Some(n as u64)
    } else {
        None
    };
    let name = match format {
        Format::Csv => "CSV",
        Format::Tsv => "TSV",
        Format::Parquet => "Parquet",
        Format::Json => "JSON",
        Format::Query | Format::Stata | Format::Spss | Format::Excel | Format::Feather | Format::Sas | Format::R => "Other",
    };
    Ok(DataMeta { format: name.into(), rows, label: None, variables })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A length the file does not have is an error, with no room made for it first.
    #[test]
    fn a_claimed_length_is_not_room_asked_for() {
        let ten = [7u8; 10];
        assert_eq!(read_n(&mut &ten[..], 10).unwrap(), ten);
        assert!(read_n(&mut &ten[..], 11).is_err());
        assert!(read_n(&mut &ten[..], 1 << 46).is_err());
        let big = vec![1u8; (1 << 16) + 5];
        assert_eq!(read_n(&mut &big[..], big.len()).unwrap().len(), big.len());
    }

    pub fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("fixtures").join(name)
    }

    #[test]
    fn describes_text_formats_without_loading() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.csv");
        std::fs::write(&path, "permno,ret\n1,0.5\n2,0.25\n").unwrap();
        let duck = Connection::open_in_memory().unwrap();
        let m = read(&path, &duck).unwrap();
        assert_eq!(m.variables.len(), 2);
        assert_eq!(m.variables[0].name, "permno");
        assert_eq!(m.rows, None);
    }

    #[test]
    fn recognises_dataset_extensions() {
        for f in ["a.csv", "a.PARQUET", "a.dta", "a.sav", "a.xlsx", "a.sas7bdat", "a.xpt", "a.feather", "a.arrows"] {
            assert!(is_dataset(Path::new(f)), "{f}");
        }
        for f in ["a.do", "a.py", "a.txt", "a.sas"] {
            assert!(!is_dataset(Path::new(f)), "{f}");
        }
    }
}
