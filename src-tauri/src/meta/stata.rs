//! Variable names, labels and types from Stata `.dta` files.
//!
//! Supports format 113 to 115 (Stata 8 to 12) and 117 to 119 (Stata 13 and
//! later). Only the header and variable descriptors are read, never the data.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use super::{DataMeta, Variable};
use crate::error::{Error, Result};

fn bad(msg: impl Into<String>) -> Error {
    Error::Other(format!("not a readable Stata file: {}", msg.into()))
}

struct Reader<R> {
    inner: R,
    little: bool,
}

impl<R: Read + Seek> Reader<R> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0; n];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn expect(&mut self, tag: &str) -> Result<()> {
        if self.bytes(tag.len())? != tag.as_bytes() {
            return Err(bad(format!("expected {tag}")));
        }
        Ok(())
    }

    fn uint(&mut self, n: usize) -> Result<u64> {
        let b = self.bytes(n)?;
        let mut v = 0u64;
        if self.little {
            for &x in b.iter().rev() {
                v = (v << 8) | x as u64;
            }
        } else {
            for &x in &b {
                v = (v << 8) | x as u64;
            }
        }
        Ok(v)
    }

    fn seek(&mut self, pos: u64) -> Result<()> {
        self.inner.seek(SeekFrom::Start(pos))?;
        Ok(())
    }

    /// `count` fixed-width, nul-terminated strings.
    fn strings(&mut self, count: usize, width: usize, utf8: bool) -> Result<Vec<String>> {
        let buf = self.bytes(count * width)?;
        Ok(buf.chunks(width).map(|c| cstr(c, utf8)).collect())
    }
}

/// Text up to the first nul byte. Formats before 118 use Latin-1.
fn cstr(b: &[u8], utf8: bool) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    let b = &b[..end];
    if utf8 {
        String::from_utf8_lossy(b).into_owned()
    } else {
        b.iter().map(|&c| c as char).collect()
    }
}

fn type_name_old(t: u8) -> String {
    match t {
        251 => "byte".into(),
        252 => "int".into(),
        253 => "long".into(),
        254 => "float".into(),
        255 => "double".into(),
        n => format!("str{n}"),
    }
}

fn type_name_new(t: u64) -> String {
    match t {
        32768 => "strL".into(),
        65526 => "double".into(),
        65527 => "float".into(),
        65528 => "long".into(),
        65529 => "int".into(),
        65530 => "byte".into(),
        n => format!("str{n}"),
    }
}

pub fn read(path: &Path) -> Result<DataMeta> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let first = r.bytes(1)?[0];
    if first == b'<' {
        read_xml(&mut r)
    } else {
        read_old(&mut r, first)
    }
}

fn read_old<R: Read + Seek>(r: &mut Reader<R>, release: u8) -> Result<DataMeta> {
    if !(113..=115).contains(&release) {
        return Err(bad(format!("format {release} is not supported")));
    }
    let head = r.bytes(3)?;
    r.little = match head[0] {
        1 => false,
        2 => true,
        _ => return Err(bad("unknown byte order")),
    };
    let k = r.uint(2)? as usize;
    let n = r.uint(4)?;
    let label = cstr(&r.bytes(81)?, false);
    r.bytes(18)?; // timestamp
    let types = r.bytes(k)?;
    let names = r.strings(k, 33, false)?;
    r.bytes(2 * (k + 1))?; // sort order
    r.bytes(k * if release == 113 { 12 } else { 49 })?; // display formats
    r.bytes(k * 33)?; // value label names
    let labels = r.strings(k, 81, false)?;
    Ok(meta(release as u32, n, label, names, types.iter().map(|&t| type_name_old(t)), labels))
}

fn read_xml<R: Read + Seek>(r: &mut Reader<R>) -> Result<DataMeta> {
    r.expect("stata_dta><header><release>")?;
    let release: u32 = String::from_utf8_lossy(&r.bytes(3)?)
        .parse()
        .map_err(|_| bad("unreadable release"))?;
    if !(117..=119).contains(&release) {
        return Err(bad(format!("format {release} is not supported")));
    }
    r.expect("</release><byteorder>")?;
    r.little = match &r.bytes(3)?[..] {
        b"LSF" => true,
        b"MSF" => false,
        _ => return Err(bad("unknown byte order")),
    };
    r.expect("</byteorder><K>")?;
    let k = r.uint(if release == 119 { 4 } else { 2 })? as usize;
    r.expect("</K><N>")?;
    let n = r.uint(if release == 117 { 4 } else { 8 })?;
    r.expect("</N><label>")?;
    let len = r.uint(if release == 117 { 1 } else { 2 })? as usize;
    let utf8 = release >= 118;
    let label = cstr(&r.bytes(len)?, utf8);
    r.expect("</label><timestamp>")?;
    let len = r.uint(1)? as usize;
    r.bytes(len)?;
    r.expect("</timestamp></header><map>")?;
    let mut map = [0u64; 14];
    for m in map.iter_mut() {
        *m = r.uint(8)?;
    }

    let name_width = if utf8 { 129 } else { 33 };
    let label_width = if utf8 { 321 } else { 81 };

    r.seek(map[2])?;
    r.expect("<variable_types>")?;
    let mut types = Vec::with_capacity(k);
    for _ in 0..k {
        types.push(type_name_new(r.uint(2)?));
    }
    r.seek(map[3])?;
    r.expect("<varnames>")?;
    let names = r.strings(k, name_width, utf8)?;
    r.seek(map[7])?;
    r.expect("<variable_labels>")?;
    let labels = r.strings(k, label_width, utf8)?;
    Ok(meta(release, n, label, names, types.into_iter(), labels))
}

fn meta(
    release: u32,
    rows: u64,
    label: String,
    names: Vec<String>,
    types: impl Iterator<Item = String>,
    labels: Vec<String>,
) -> DataMeta {
    let variables = names
        .into_iter()
        .zip(types)
        .zip(labels)
        .map(|((name, dtype), label)| Variable {
            name,
            dtype,
            label: Some(label).filter(|l| !l.is_empty()),
        })
        .collect();
    DataMeta {
        format: format!("Stata (format {release})"),
        rows: Some(rows),
        label: Some(label).filter(|l| !l.is_empty()),
        variables,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;

    #[test]
    fn reads_every_supported_format() {
        for v in [114, 117, 118, 119] {
            let m = read(&fixture(&format!("funda_v{v}.dta"))).unwrap();
            assert_eq!(m.rows, Some(5), "v{v}");
            assert_eq!(m.label.as_deref(), Some("Compustat annual sample"), "v{v}");
            let names: Vec<_> = m.variables.iter().map(|v| v.name.as_str()).collect();
            assert_eq!(names, ["gvkey", "fyear", "at", "lt", "sic", "flag", "conm"], "v{v}");
            let types: Vec<_> = m.variables.iter().map(|v| v.dtype.as_str()).collect();
            assert_eq!(types, ["str6", "long", "double", "float", "int", "byte", "str18"], "v{v}");
            assert_eq!(m.variables[1].label.as_deref(), Some("Fiscal year"));
            assert_eq!(m.variables[5].label, None);
        }
    }

    #[test]
    fn decodes_utf8_labels() {
        let m = read(&fixture("funda_v118.dta")).unwrap();
        assert_eq!(m.variables[2].label.as_deref(), Some("Total assets (€m)"));
    }

    #[test]
    fn rejects_other_files() {
        assert!(read(&fixture("crsp.xlsx")).is_err());
    }
}
