//! Variable names, labels and types from SPSS `.sav` and `.zsav` files.
//!
//! Reads the dictionary records at the start of the file and stops at the
//! first data byte.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use super::{DataMeta, Variable};
use crate::error::{Error, Result};

fn bad(msg: impl Into<String>) -> Error {
    Error::Other(format!("not a readable SPSS file: {}", msg.into()))
}

struct Reader<R> {
    inner: R,
    little: bool,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0; n];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn i32(&mut self) -> Result<i32> {
        let b: [u8; 4] = self.bytes(4)?.try_into().unwrap();
        Ok(if self.little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) })
    }

    fn count(&mut self, what: &str) -> Result<usize> {
        let n = self.i32()?;
        usize::try_from(n).map_err(|_| bad(format!("negative {what}")))
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).trim_end_matches([' ', '\0']).to_string()
}

struct RawVar {
    short_name: String,
    width: i32,
    label: Option<String>,
}

pub fn read(path: &Path) -> Result<DataMeta> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let magic = r.bytes(4)?;
    let compressed_z = match &magic[..] {
        b"$FL2" => false,
        b"$FL3" => true,
        _ => return Err(bad("missing $FL2 header")),
    };
    r.bytes(60)?; // product name
    let layout = r.bytes(4)?;
    r.little = match (layout[0], layout[3]) {
        (2 | 3, 0) => true,
        (0, 2 | 3) => false,
        _ => return Err(bad("unknown byte order")),
    };
    r.bytes(8)?; // nominal case size, compression
    r.i32()?; // weight index
    let ncases = r.i32()?;
    r.bytes(8 + 9 + 8)?; // bias, creation date and time
    let file_label = text(&r.bytes(64)?);
    r.bytes(3)?;

    let mut vars: Vec<RawVar> = Vec::new();
    let mut long_names: HashMap<String, String> = HashMap::new();
    let mut long_widths: HashMap<String, i32> = HashMap::new();

    loop {
        match r.i32()? {
            2 => {
                let width = r.i32()?;
                let has_label = r.i32()?;
                let n_missing = r.i32()?;
                r.bytes(8)?; // print and write formats
                let short_name = text(&r.bytes(8)?);
                let label = if has_label == 1 {
                    let len = r.count("label length")?;
                    let padded = len.div_ceil(4) * 4;
                    let b = r.bytes(padded)?;
                    Some(text(&b[..len])).filter(|l| !l.is_empty())
                } else {
                    None
                };
                r.bytes(n_missing.unsigned_abs() as usize * 8)?;
                // Width -1 marks the continuation of a long string variable.
                if width >= 0 {
                    vars.push(RawVar { short_name, width, label });
                }
            }
            3 => {
                let n = r.count("value label count")?;
                for _ in 0..n {
                    r.bytes(8)?;
                    let len = r.bytes(1)?[0] as usize;
                    r.bytes((len + 1).div_ceil(8) * 8 - 1)?;
                }
            }
            4 => {
                let n = r.count("value label variables")?;
                r.bytes(n * 4)?;
            }
            6 => {
                let n = r.count("document lines")?;
                r.bytes(n * 80)?;
            }
            7 => {
                let subtype = r.i32()?;
                let size = r.count("record size")?;
                let count = r.count("record count")?;
                let data = r.bytes(size * count)?;
                match subtype {
                    13 => {
                        for pair in text(&data).split('\t') {
                            if let Some((short, long)) = pair.split_once('=') {
                                long_names.insert(short.to_string(), long.to_string());
                            }
                        }
                    }
                    14 => {
                        for pair in text(&data).split('\t') {
                            if let Some((short, w)) = pair.split_once('=') {
                                if let Ok(w) = w.trim_end_matches('\0').parse() {
                                    long_widths.insert(short.to_string(), w);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            999 => break,
            other => return Err(bad(format!("unexpected record type {other}"))),
        }
    }

    // Very long strings are stored as several segment variables; the first
    // keeps the real name and width, and the rest are dropped here.
    let mut variables = Vec::with_capacity(vars.len());
    let mut skip = 0usize;
    for v in vars {
        if skip > 0 {
            skip -= 1;
            continue;
        }
        let width = long_widths.get(&v.short_name).copied().unwrap_or(v.width);
        if width > 255 {
            skip = (width as usize).div_ceil(252) - 1;
        }
        variables.push(Variable {
            name: long_names.get(&v.short_name).cloned().unwrap_or(v.short_name),
            dtype: if width == 0 { "numeric".into() } else { format!("string({width})") },
            label: v.label,
        });
    }

    Ok(DataMeta {
        format: if compressed_z { "SPSS (zsav)".into() } else { "SPSS".into() },
        rows: u64::try_from(ncases).ok(),
        label: Some(file_label).filter(|l| !l.is_empty()),
        variables,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;

    #[test]
    fn reads_names_labels_and_types() {
        let m = read(&fixture("funda.sav")).unwrap();
        assert_eq!(m.rows, Some(5));
        assert_eq!(m.label.as_deref(), Some("Compustat annual sample"));
        let names: Vec<_> = m.variables.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["gvkey", "fyear", "at", "lt", "sic", "flag", "conm"]);
        assert_eq!(m.variables[0].dtype, "string(6)");
        assert_eq!(m.variables[1].dtype, "numeric");
        assert_eq!(m.variables[2].label.as_deref(), Some("Total assets (€m)"));
        assert_eq!(m.variables[5].label, None);
    }

    #[test]
    fn reads_long_names_and_zsav() {
        for f in ["funda_long.sav", "funda_compressed.zsav"] {
            let m = read(&fixture(f)).unwrap();
            assert_eq!(m.variables[2].name, "total_assets_long_name", "{f}");
            assert_eq!(m.variables.len(), 7, "{f}");
        }
        let m = read(&fixture("funda_long.sav")).unwrap();
        assert_eq!(m.variables[2].label.as_deref(), Some("Total assets"));
    }
}
