//! Stata `.dta` files: variable names, labels and types, and the rows.
//!
//! Supports format 113 to 115 (Stata 8 to 12) and 117 to 119 (Stata 13 and
//! later), including strL values, Stata's missing values and `%td`/`%tc`
//! dates.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::t;
use crate::rows::{ColType, Sink, Value};
use crate::window::{bytes_at, Page, Paged, Texts, Window};

fn bad(msg: impl Into<String>) -> Error {
    Error::Other(t!("error.unreadableFormat", format = "Stata", error = msg.into()))
}

struct Reader<R> {
    inner: R,
    little: bool,
}

impl<R: Read + Seek> Reader<R> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        Ok(super::read_n(&mut self.inner, n)?)
    }

    fn expect(&mut self, tag: &str) -> Result<()> {
        if self.bytes(tag.len())? != tag.as_bytes() {
            return Err(bad(format!("expected {tag}")));
        }
        Ok(())
    }

    fn uint(&mut self, n: usize) -> Result<u64> {
        let b = self.bytes(n)?;
        Ok(uint_of(&b, self.little))
    }

    fn seek(&mut self, pos: u64) -> Result<()> {
        self.inner.seek(SeekFrom::Start(pos))?;
        Ok(())
    }

    fn pos(&mut self) -> Result<u64> {
        Ok(self.inner.stream_position()?)
    }

    /// `count` fixed-width, nul-terminated strings.
    fn strings(&mut self, count: usize, width: usize, utf8: bool) -> Result<Vec<String>> {
        let buf = self.bytes(count * width)?;
        Ok(buf.chunks(width).map(|c| cstr(c, utf8)).collect())
    }
}

fn uint_of(b: &[u8], little: bool) -> u64 {
    let mut v = 0u64;
    if little {
        for &x in b.iter().rev() {
            v = (v << 8) | x as u64;
        }
    } else {
        for &x in b {
            v = (v << 8) | x as u64;
        }
    }
    v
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

/// A storage type, the same in old and new formats.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Ty {
    Str(usize),
    StrL,
    Byte,
    Int,
    Long,
    Float,
    Double,
}

impl Ty {
    fn old(t: u8) -> Ty {
        match t {
            251 => Ty::Byte,
            252 => Ty::Int,
            253 => Ty::Long,
            254 => Ty::Float,
            255 => Ty::Double,
            n => Ty::Str(n as usize),
        }
    }

    fn new(t: u64) -> Ty {
        match t {
            32768 => Ty::StrL,
            65526 => Ty::Double,
            65527 => Ty::Float,
            65528 => Ty::Long,
            65529 => Ty::Int,
            65530 => Ty::Byte,
            n => Ty::Str(n as usize),
        }
    }

    fn name(self) -> String {
        match self {
            Ty::Str(n) => format!("str{n}"),
            Ty::StrL => "strL".into(),
            Ty::Byte => "byte".into(),
            Ty::Int => "int".into(),
            Ty::Long => "long".into(),
            Ty::Float => "float".into(),
            Ty::Double => "double".into(),
        }
    }

    fn width(self) -> usize {
        match self {
            Ty::Str(n) => n,
            Ty::StrL => 8,
            Ty::Byte => 1,
            Ty::Int => 2,
            Ty::Long | Ty::Float => 4,
            Ty::Double => 8,
        }
    }
}

struct Header {
    release: u32,
    little: bool,
    rows: u64,
    label: String,
    names: Vec<String>,
    types: Vec<Ty>,
    formats: Vec<String>,
    labels: Vec<String>,
    utf8: bool,
    /// Where the first record starts.
    data: u64,
    /// Where strL values are stored (format 117 and later).
    strls: Option<u64>,
    /// Each variable's set of value labels, by name; empty for none.
    value_names: Vec<String>,
    /// Where the sets of value labels are written.
    value_labels: u64,
}

fn header<R: Read + Seek>(r: &mut Reader<R>) -> Result<Header> {
    let first = r.bytes(1)?[0];
    if first == b'<' {
        header_xml(r)
    } else {
        header_old(r, first)
    }
}

fn header_old<R: Read + Seek>(r: &mut Reader<R>, release: u8) -> Result<Header> {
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
    let types: Vec<Ty> = r.bytes(k)?.into_iter().map(Ty::old).collect();
    let names = r.strings(k, 33, false)?;
    r.bytes(2 * (k + 1))?; // sort order
    let formats = r.strings(k, if release == 113 { 12 } else { 49 }, false)?;
    let value_names = r.strings(k, 33, false)?;
    let labels = r.strings(k, 81, false)?;
    // Expansion fields end with a zero type and length.
    loop {
        let ty = r.bytes(1)?[0];
        let len = r.uint(4)?;
        if ty == 0 && len == 0 {
            break;
        }
        r.bytes(len as usize)?;
    }
    let data = r.pos()?;
    // The sets of value labels follow the last record.
    let value_labels = data + n * types.iter().map(|t| t.width() as u64).sum::<u64>();
    Ok(Header { release: release as u32, little: r.little, rows: n, label, names, types, formats, labels, utf8: false, data, strls: None, value_names, value_labels })
}

fn header_xml<R: Read + Seek>(r: &mut Reader<R>) -> Result<Header> {
    r.expect("stata_dta><header><release>")?;
    let release: u32 = String::from_utf8_lossy(&r.bytes(3)?).parse().map_err(|_| bad("unreadable release"))?;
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

    r.seek(map[2])?;
    r.expect("<variable_types>")?;
    // Room as the types are read: the count is the file's claim.
    let mut types = Vec::with_capacity(k.min(1 << 16));
    for _ in 0..k {
        types.push(Ty::new(r.uint(2)?));
    }
    r.seek(map[3])?;
    r.expect("<varnames>")?;
    let names = r.strings(k, if utf8 { 129 } else { 33 }, utf8)?;
    r.seek(map[5])?;
    r.expect("<formats>")?;
    let formats = r.strings(k, if utf8 { 57 } else { 49 }, utf8)?;
    r.seek(map[6])?;
    r.expect("<value_label_names>")?;
    let value_names = r.strings(k, if utf8 { 129 } else { 33 }, utf8)?;
    r.seek(map[7])?;
    r.expect("<variable_labels>")?;
    let labels = r.strings(k, if utf8 { 321 } else { 81 }, utf8)?;
    Ok(Header {
        release,
        little: r.little,
        rows: n,
        label,
        names,
        types,
        formats,
        labels,
        utf8,
        data: map[9] + "<data>".len() as u64,
        strls: Some(map[10]),
        value_names,
        value_labels: map[11] + "<value_labels>".len() as u64,
    })
}

/// One set of value labels as written: how many, the length of their text, where each label starts in
/// it, each value, and the text. Values above Stata's largest are its missing values, and are left out.
fn label_table(b: &[u8], little: bool, utf8: bool) -> Vec<(String, String)> {
    let int = |at: usize| b.get(at..at + 4).map(|x| uint_of(x, little) as u32);
    let (Some(n), Some(len)) = (int(0), int(4)) else { return Vec::new() };
    let (n, len) = (n as usize, len as usize);
    let text = 8 + 8 * n;
    if n > super::MOST_VALUE_LABELS || b.len() < text + len {
        return Vec::new();
    }
    (0..n)
        .filter_map(|i| {
            let (off, value) = (int(8 + 4 * i)? as usize, int(8 + 4 * n + 4 * i)? as i32);
            (value <= 2_147_483_620 && off < len).then(|| (value.to_string(), cstr(&b[text + off..text + len], utf8)))
        })
        .collect()
}

/// The value labels of the variables that have them: each variable's name with its values and their
/// labels. Read from the end of the file, apart from the rows.
pub fn value_labels(path: &Path) -> Result<super::ValueLabels> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    if h.value_names.iter().all(|n| n.is_empty()) {
        return Ok(Vec::new());
    }
    r.seek(h.value_labels)?;
    let name_width = if h.utf8 { 129 } else { 33 };
    let mut sets: HashMap<String, Vec<(String, String)>> = HashMap::new();
    // A file cut short, or a set too large to be labels, ends the reading with what was read.
    loop {
        if h.release >= 117 && r.bytes(5).map_or(true, |tag| tag != b"<lbl>") {
            break;
        }
        let Ok(len) = r.uint(4) else { break };
        if len > 64 << 20 {
            break;
        }
        let Ok(name) = r.bytes(name_width + 3) else { break };
        let Ok(table) = r.bytes(len as usize) else { break };
        sets.insert(cstr(&name[..name_width], h.utf8), label_table(&table, h.little, h.utf8));
        if h.release >= 117 && r.expect("</lbl>").is_err() {
            break;
        }
    }
    Ok(h.names
        .into_iter()
        .zip(h.value_names)
        .filter_map(|(name, set)| sets.get(&set).filter(|s| !s.is_empty()).map(|s| (name, s.clone())))
        .collect())
}

pub fn read(path: &Path) -> Result<DataMeta> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    let variables = h
        .names
        .into_iter()
        .zip(h.types)
        .zip(h.labels)
        .map(|((name, ty), label)| Variable { name, dtype: ty.name(), label: Some(label).filter(|l| !l.is_empty()) })
        .collect();
    Ok(DataMeta {
        format: format!("Stata (format {})", h.release),
        rows: Some(h.rows),
        label: Some(h.label).filter(|l| !l.is_empty()),
        variables,
    })
}

/// Days from 1960-01-01, Stata's origin, to 1970-01-01.
const DAYS_1960_TO_1970: i64 = 3653;

/// How a numeric column is shown, from its display format.
fn kind_of(ty: Ty, format: &str) -> ColType {
    let f = format.trim_start_matches('%').trim_start_matches('-');
    match ty {
        Ty::Str(_) | Ty::StrL => ColType::Text,
        _ if f.starts_with("td") || f.starts_with('d') => ColType::Date,
        _ if f.starts_with("tc") || f.starts_with("tC") => ColType::Timestamp,
        Ty::Byte | Ty::Int | Ty::Long => ColType::Int,
        Ty::Float | Ty::Double => ColType::Float,
    }
}

/// strL values by their (variable, observation) key.
fn read_strls<R: Read + Seek>(r: &mut Reader<R>, at: u64, release: u32, utf8: bool) -> Result<HashMap<(u64, u64), String>> {
    let mut out = HashMap::new();
    r.seek(at)?;
    r.expect("<strls>")?;
    loop {
        let tag = r.bytes(3)?;
        if tag != b"GSO" {
            break; // "</s" of </strls>
        }
        let v = r.uint(4)?;
        let o = r.uint(if release == 117 { 4 } else { 8 })?;
        let t = r.bytes(1)?[0];
        let len = r.uint(4)? as usize;
        let data = r.bytes(len)?;
        // Type 130 is text ending in a nul; 129 is binary.
        let text = if t == 130 { cstr(&data, utf8) } else { String::from_utf8_lossy(&data).into_owned() };
        out.insert((v, o), text);
    }
    Ok(out)
}

/// One record's values.
fn decode(h: &Header, kinds: &[ColType], record: &[u8], strls: &HashMap<(u64, u64), String>, values: &mut Vec<Value>) {
    let little = h.little;
    values.clear();
    let mut at = 0;
    for (ty, kind) in h.types.iter().zip(kinds) {
        let b = &record[at..at + ty.width()];
        at += ty.width();
        let number = match ty {
            Ty::Str(_) => {
                values.push(Value::Text(cstr(b, h.utf8)));
                continue;
            }
            Ty::StrL => {
                let (v, o) = match h.release {
                    117 => (uint_of(&b[..4], little), uint_of(&b[4..], little)),
                    118 => (uint_of(&b[..2], little), uint_of(&b[2..], little)),
                    _ => (uint_of(&b[..3], little), uint_of(&b[3..], little)),
                };
                values.push(if v == 0 && o == 0 {
                    Value::Text(String::new())
                } else {
                    strls.get(&(v, o)).map(|s| Value::Text(s.clone())).unwrap_or(Value::Null)
                });
                continue;
            }
            // Values above these limits are Stata's missing values . and .a to .z
            Ty::Byte => Some(b[0] as i8 as f64).filter(|v| *v <= 100.0),
            Ty::Int => Some(uint_of(b, little) as u16 as i16 as f64).filter(|v| *v <= 32740.0),
            Ty::Long => Some(uint_of(b, little) as u32 as i32 as f64).filter(|v| *v <= 2147483620.0),
            Ty::Float => Some(f32::from_bits(uint_of(b, little) as u32) as f64).filter(|v| *v <= 1.701e38),
            Ty::Double => Some(f64::from_bits(uint_of(b, little))).filter(|v| *v <= 8.988e307),
        };
        values.push(match (number, kind) {
            (None, _) => Value::Null,
            (Some(v), ColType::Date) => Value::Date((v as i64 - DAYS_1960_TO_1970) as i32),
            (Some(v), ColType::Timestamp) => Value::Timestamp((v as i64 - DAYS_1960_TO_1970 * 86_400_000) * 1000),
            (Some(v), ColType::Int) => Value::Int(v as i64),
            (Some(v), _) => Value::Float(v),
        });
    }
}

fn kinds_of(h: &Header) -> Vec<ColType> {
    h.types.iter().zip(&h.formats).map(|(t, f)| kind_of(*t, f)).collect()
}

fn strls_of<R: Read + Seek>(r: &mut Reader<R>, h: &Header) -> Result<HashMap<(u64, u64), String>> {
    match (h.strls, h.types.contains(&Ty::StrL)) {
        (Some(at), true) => read_strls(r, at, h.release, h.utf8),
        _ => Ok(HashMap::new()),
    }
}

/// Read every row into `sink`.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    let kinds = kinds_of(&h);
    let columns: Vec<(String, ColType)> = h.names.iter().cloned().zip(kinds.iter().copied()).collect();
    sink.columns(&columns)?;

    let strls = strls_of(&mut r, &h)?;
    r.seek(h.data)?;
    let width: usize = h.types.iter().map(|t| t.width()).sum();
    // Rows that take no bytes would be read for ever, the file never ending them.
    if width == 0 {
        return Ok(());
    }
    let mut record = vec![0u8; width];
    let mut values = Vec::with_capacity(h.types.len());
    for _ in 0..h.rows {
        r.inner.read_exact(&mut record)?;
        decode(&h, &kinds, &record, &strls, &mut values);
        sink.row(&values)?;
    }
    Ok(())
}

/// Below this many rows a file is read as one part: splitting gains
/// nothing, and a part could not tell where the file's rows end.
const ONE_PART_ROWS: u64 = 100_000;

/// The file read front to back in blocks of whole records; `None` for a
/// small file, read in one go.
pub fn blocks(path: &Path) -> Result<Option<crate::profile::Blocks>> {
    use crate::profile::{Blocks, BLOCK_BYTES};
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    let width: usize = h.types.iter().map(|t| t.width()).sum();
    if h.rows < ONE_PART_ROWS || width == 0 {
        return Ok(None);
    }
    let kinds = kinds_of(&h);
    let columns: Vec<(String, ColType)> = h.names.iter().cloned().zip(kinds.iter().copied()).collect();
    let strls = strls_of(&mut r, &h)?;
    let f = std::sync::Arc::new(File::open(path)?);
    let (data, rows) = (h.data, h.rows);
    let per_block = (BLOCK_BYTES / width).max(1) as u64;
    // Block `k`: rows `k * per_block` on, where they lie in the file.
    let at: crate::profile::ReadAt = std::sync::Arc::new(move |k: usize| -> Result<Option<Vec<u8>>> {
        let start = k as u64 * per_block;
        if start >= rows {
            return Ok(None);
        }
        let n = per_block.min(rows - start);
        Ok(Some(bytes_at(&f, data + start * width as u64, n as usize * width)?))
    });
    let mut next = 0usize;
    let sequential = at.clone();
    let read = Box::new(move || -> Result<Option<Vec<u8>>> {
        let b = sequential(next)?;
        next += 1;
        Ok(b)
    });
    let decode = Box::new(move |block: &[u8], sink: &mut dyn Sink| -> Result<()> {
        let mut values = Vec::with_capacity(h.types.len());
        for record in block.chunks_exact(width) {
            decode(&h, &kinds, record, &strls, &mut values);
            sink.row(&values)?;
        }
        Ok(())
    });
    Ok(Some(Blocks { columns, read, decode, read_at: Some(at) }))
}

/// Records are all the same width, so row `i` is found by arithmetic.
pub struct StataWindow {
    path: PathBuf,
    h: Header,
    kinds: Vec<ColType>,
    width: usize,
    /// strL values, read when first needed.
    strls: OnceLock<HashMap<(u64, u64), String>>,
}

/// The columns and rows of a file, to read a page at a time.
pub fn window(path: &Path) -> Result<Paged> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    let kinds = kinds_of(&h);
    let columns = h.names.iter().cloned().zip(kinds.iter().copied()).collect();
    let width = h.types.iter().map(|t| t.width()).sum();
    let rows = h.rows;
    let window = Box::new(StataWindow { path: path.to_path_buf(), h, kinds, width, strls: OnceLock::new() });
    Ok(Paged { columns, rows: Some(rows), window })
}

impl Window for StataWindow {
    fn rows(&self, offset: u64, limit: u64) -> Result<Page> {
        let n = limit.min(self.h.rows.saturating_sub(offset)) as usize;
        if n == 0 || self.width == 0 {
            return Ok(Vec::new());
        }
        let strls = match self.strls.get() {
            Some(s) => s,
            None => {
                let mut r = Reader { inner: BufReader::new(File::open(&self.path)?), little: self.h.little };
                let _ = self.strls.set(strls_of(&mut r, &self.h)?);
                self.strls.get().unwrap()
            }
        };
        let f = File::open(&self.path)?;
        let buf = bytes_at(&f, self.h.data + offset * self.width as u64, n * self.width)?;
        let mut out = Texts::default();
        let mut values = Vec::with_capacity(self.h.types.len());
        for record in buf.chunks_exact(self.width) {
            decode(&self.h, &self.kinds, record, strls, &mut values);
            out.row(&values)?;
        }
        Ok(out.0)
    }

    fn count(&self) -> Option<u64> {
        Some(self.h.rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::rows::Collect;

    /// Value labels are read in every format, each for the variable that names its set, and a file
    /// with none has none; the rows are read as before.
    #[test]
    fn value_labels_are_read_in_every_format() {
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        for v in [114, 117, 118, 119] {
            let path = fixture(&format!("labels_v{v}.dta"));
            assert_eq!(
                value_labels(&path).unwrap(),
                vec![
                    ("sector".to_string(), vec![pair("0", "Banks"), pair("1", "Mining"), pair("2", "Retail")]),
                    ("size".to_string(), vec![pair("0", "Small"), pair("1", "Large")]),
                    // A set for a column of fractions, one of its values below zero and one with no label.
                    ("grade".to_string(), vec![pair("-1", "Unknown"), pair("1", "Low"), pair("2", "High")]),
                ],
                "v{v}"
            );
            let mut c = Collect::default();
            rows(&path, &mut c).unwrap();
            assert_eq!(c.rows.len(), 4, "v{v}");
            assert!(value_labels(&fixture(&format!("funda_v{v}.dta"))).unwrap().is_empty(), "v{v}");
        }
    }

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

    #[test]
    fn reads_rows_of_every_format() {
        for v in [114, 117, 118, 119] {
            let mut c = Collect::default();
            rows(&fixture(&format!("funda_v{v}.dta")), &mut c).unwrap();
            assert_eq!(c.rows.len(), 5, "v{v}");
            assert_eq!(
                c.rows[1],
                [
                    Value::Text("001045".into()),
                    Value::Int(2019),
                    Value::Float(200.25),
                    Value::Float(80.0),
                    Value::Int(2834),
                    Value::Int(1),
                    Value::Text("AMERICAN AIRLINES".into()),
                ],
                "v{v}"
            );
        }
    }

    #[test]
    fn reads_strls_dates_and_missing_values() {
        for v in [117, 118, 119] {
            let mut c = Collect::default();
            rows(&fixture(&format!("dates_strl_v{v}.dta")), &mut c).unwrap();
            let kinds: Vec<_> = c.columns.iter().map(|c| c.1).collect();
            assert_eq!(kinds, [ColType::Int, ColType::Date, ColType::Timestamp, ColType::Text, ColType::Float], "v{v}");
            // 2020-01-31 is 18292 days after 1970-01-01.
            assert_eq!(c.rows[0][1], Value::Date(18292), "v{v}");
            assert_eq!(c.rows[0][2], Value::Timestamp(1_580_473_800_000_000), "v{v}");
            assert_eq!(c.rows[0][3], Value::Text("A long note that is stored as a strL value".into()), "v{v}");
            assert_eq!(c.rows[1][4], Value::Null, "v{v}: missing");
            assert_eq!(c.rows[1][3], Value::Text("short".into()), "v{v}");
        }
    }
}
