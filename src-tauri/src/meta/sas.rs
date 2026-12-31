//! SAS data files: `.sas7bdat` and SAS transport (`.xpt`, versions 5 and 8).
//!
//! The `.sas7bdat` layout follows the published reverse-engineered
//! description used by ReadStat and pandas, including RLE ("SASYZCRL") and
//! RDC ("SASYZCR2") compressed rows.
//!
//! Files are read a page at a time, so a file of any size takes little
//! memory, and its description comes from its first pages only.

use std::borrow::Cow;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::rows::{ColType, Sink, Value};
use crate::t;
use crate::window::{bytes_at, read_at, Marks, Page, Paged, Texts, Window};

fn bad(msg: impl Into<String>) -> Error {
    Error::Other(t!("error.unreadableFormat", format = "SAS", error = msg.into()))
}

/// Days from 1960-01-01, SAS's origin, to 1970-01-01.
const DAYS_1960_TO_1970: f64 = 3653.0;

const DATE_FORMATS: &[&str] = &[
    "DATE", "DAY", "DDMMYY", "DOWNAME", "JULDAY", "JULIAN", "MMDDYY", "MMYY", "MMYYC", "MMYYD", "MMYYP", "MMYYS",
    "MMYYN", "MONNAME", "MONTH", "MONYY", "QTR", "QTRR", "NENGO", "WEEKDATE", "WEEKDATX", "WEEKDAY", "WEEKV",
    "WORDDATE", "WORDDATX", "YEAR", "YYMM", "YYMMC", "YYMMD", "YYMMP", "YYMMS", "YYMMN", "YYMON", "YYMMDD", "YYQ",
    "YYQC", "YYQD", "YYQP", "YYQS", "YYQN", "YYQR", "YYQRC", "YYQRD", "YYQRP", "YYQRS", "YYQRN", "YYMMDDP",
    "YYMMDDC", "E8601DA", "YYMMDDN", "MMDDYYC", "MMDDYYS", "MMDDYYD", "YYMMDDS", "B8601DA", "DDMMYYN", "YYMMDDD",
    "DDMMYYB", "DDMMYYP", "MMDDYYP", "YYMMDDB", "MMDDYYN", "DDMMYYC", "DDMMYYD", "DDMMYYS", "MINGUO", "NLDATE",
];
const DATETIME_FORMATS: &[&str] = &["DATETIME", "DTWKDATX", "B8601DN", "B8601DT", "B8601DX", "B8601DZ", "B8601LX", "E8601DN", "E8601DT", "E8601DX", "E8601DZ", "E8601LX", "DATEAMPM", "DTDATE", "DTMONYY", "DTYEAR", "TOD", "MDYAMPM"];

fn kind_of(numeric: bool, format: &str) -> ColType {
    let f = format.trim().trim_end_matches(|c: char| c.is_ascii_digit() || c == '.').to_ascii_uppercase();
    if !numeric {
        ColType::Text
    } else if DATE_FORMATS.contains(&f.as_str()) {
        ColType::Date
    } else if DATETIME_FORMATS.contains(&f.as_str()) {
        ColType::Timestamp
    } else {
        ColType::Float
    }
}

fn number_value(v: f64, kind: ColType) -> Value {
    if v.is_nan() {
        return Value::Null;
    }
    match kind {
        ColType::Date => Value::Date((v - DAYS_1960_TO_1970).floor() as i32),
        ColType::Timestamp => Value::Timestamp(((v - DAYS_1960_TO_1970 * 86_400.0) * 1_000_000.0).round() as i64),
        _ => Value::Float(v),
    }
}

fn text_value(b: &[u8]) -> Value {
    let end = b.iter().rposition(|&c| c != b' ' && c != 0).map(|i| i + 1).unwrap_or(0);
    let b = &b[..end];
    Value::Text(match std::str::from_utf8(b) {
        Ok(s) => s.to_string(),
        Err(_) => b.iter().map(|&c| c as char).collect(), // Latin-1
    })
}

struct Column {
    name: String,
    label: Option<String>,
    format: String,
    numeric: bool,
    offset: usize,
    length: usize,
}

struct Dataset {
    label: Option<String>,
    rows: u64,
    columns: Vec<Column>,
}

fn columns_of(d: &Dataset) -> Vec<(String, ColType)> {
    d.columns.iter().map(|c| (c.name.clone(), kind_of(c.numeric, &c.format))).collect()
}

fn meta_of(d: Dataset, format: &str) -> DataMeta {
    DataMeta {
        format: format.into(),
        rows: Some(d.rows),
        label: d.label,
        variables: d
            .columns
            .into_iter()
            .map(|c| Variable {
                dtype: if c.numeric { "numeric".into() } else { format!("char({})", c.length) },
                name: c.name,
                label: c.label,
            })
            .collect(),
    }
}

fn is_xport(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("xpt") || e.eq_ignore_ascii_case("xport"))
}

pub fn read(path: &Path) -> Result<DataMeta> {
    let f = File::open(path)?;
    if is_xport(path) {
        Ok(meta_of(xport::parse(&f)?.0, "SAS transport"))
    } else {
        Ok(meta_of(sas7bdat::parse(&f)?.0, "SAS"))
    }
}

/// Read every row into `sink`.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let f = File::open(path)?;
    if is_xport(path) {
        let (d, data) = xport::parse(&f)?;
        let kinds: Vec<ColType> = columns_of(&d).iter().map(|c| c.1).collect();
        sink.columns(&columns_of(&d))?;
        xport::rows(&f, &d, &data, &kinds, 0, d.rows, sink)
    } else {
        let (d, layout) = sas7bdat::parse(&f)?;
        let kinds: Vec<ColType> = columns_of(&d).iter().map(|c| c.1).collect();
        sink.columns(&columns_of(&d))?;
        sas7bdat::rows(&f, &d, &layout, &kinds, sink)
    }
}

/// Below this many rows a file is read as one part: splitting gains
/// nothing, and a part could not tell where the file's rows end.
const ONE_PART_ROWS: u64 = 100_000;

/// The file read front to back in blocks of whole pages, or of transport
/// records; `None` for a small file, read in one go.
pub fn blocks(path: &Path) -> Result<Option<crate::profile::Blocks>> {
    use crate::profile::{Blocks, BLOCK_BYTES};
    let f = File::open(path)?;
    if is_xport(path) {
        let (d, data) = xport::parse(&f)?;
        if d.rows < ONE_PART_ROWS {
            return Ok(None);
        }
        let columns = columns_of(&d);
        let kinds: Vec<ColType> = columns.iter().map(|c| c.1).collect();
        let (at, row_len, rows) = (data.at(), data.row_len().max(1), d.rows);
        let per_block = (BLOCK_BYTES / row_len).max(1) as u64;
        let mut next = 0u64;
        let read = Box::new(move || -> Result<Option<Vec<u8>>> {
            if next >= rows {
                return Ok(None);
            }
            let n = per_block.min(rows - next);
            let block = bytes_at(&f, at + next * row_len as u64, n as usize * row_len)?;
            next += n;
            Ok(Some(block))
        });
        let decode = Box::new(move |block: &[u8], sink: &mut dyn Sink| -> Result<()> {
            let mut values = Vec::with_capacity(d.columns.len());
            for row in block.chunks_exact(row_len) {
                xport::decode(&d, &kinds, row, &mut values)?;
                sink.row(&values)?;
            }
            Ok(())
        });
        return Ok(Some(Blocks { columns, read, decode, read_at: None }));
    }
    let (d, l) = sas7bdat::parse(&f)?;
    if d.rows < ONE_PART_ROWS {
        return Ok(None);
    }
    let columns = columns_of(&d);
    let kinds: Vec<ColType> = columns.iter().map(|c| c.1).collect();
    let page = l.page_length();
    let (first, count) = (l.header_length(), l.page_count());
    let per_block = (BLOCK_BYTES / page.max(1)).max(1);
    // Block `k`: pages `k * per_block` on, where they lie in the file.
    let f = std::sync::Arc::new(f);
    let at = {
        let f = f.clone();
        std::sync::Arc::new(move |k: usize| -> Result<Option<Vec<u8>>> {
            let start = k * per_block;
            if start >= count {
                return Ok(None);
            }
            let n = per_block.min(count - start);
            let mut block = vec![0u8; n * page];
            let got = read_at(&f, (first + start * page) as u64, &mut block)?;
            block.truncate(got - got % page);
            Ok((!block.is_empty()).then_some(block))
        })
    };
    let mut next = 0usize;
    let sequential = at.clone();
    let read = Box::new(move || -> Result<Option<Vec<u8>>> {
        let b = sequential(next)?;
        next += 1;
        Ok(b)
    });
    let decode = Box::new(move |block: &[u8], sink: &mut dyn Sink| sas7bdat::pages_in(block, &d, &l, &kinds, sink));
    Ok(Some(Blocks { columns, read, decode, read_at: Some(at) }))
}

/// The columns and rows of a file, to read a page at a time.
pub fn window(path: &Path) -> Result<Paged> {
    let f = File::open(path)?;
    if is_xport(path) {
        let (d, data) = xport::parse(&f)?;
        let columns = columns_of(&d);
        let kinds = columns.iter().map(|c| c.1).collect();
        let rows = d.rows;
        Ok(Paged { columns, rows: Some(rows), window: Box::new(xport::XportWindow { path: path.to_path_buf(), d, data, kinds }) })
    } else {
        let (d, l) = sas7bdat::parse(&f)?;
        let columns = columns_of(&d);
        let rows = d.rows;
        Ok(Paged { columns, rows: Some(rows), window: Box::new(sas7bdat::SasWindow::new(path, f, d, l)?) })
    }
}

mod sas7bdat {
    use super::*;

    #[derive(Clone)]
    pub struct Layout {
        little: bool,
        u64: bool,
        header_length: usize,
        page_length: usize,
        page_count: usize,
        row_length: usize,
        mix_page_rows: usize,
        compression: Option<Compression>,
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Compression {
        Rle,
        Rdc,
    }

    const MAGIC: [u8; 32] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xc2, 0xea, 0x81, 0x60, 0xb3, 0x14, 0x11, 0xcf, 0xbd, 0x92, 0x08, 0x00, 0x09,
        0xc7, 0x31, 0x8c, 0x18, 0x1f, 0x10, 0x11,
    ];

    /// Part of the file: its header or one page.
    pub struct Bytes {
        b: Vec<u8>,
        /// Where in the file `b` starts.
        base: usize,
        little: bool,
    }

    impl Bytes {
        fn get(&self, at: usize, n: usize) -> Result<&[u8]> {
            at.checked_sub(self.base).and_then(|i| self.b.get(i..i + n)).ok_or_else(|| bad("truncated"))
        }

        fn uint(&self, at: usize, n: usize) -> Result<u64> {
            let s = self.get(at, n)?;
            let mut v = 0u64;
            if self.little {
                for &x in s.iter().rev() {
                    v = (v << 8) | x as u64;
                }
            } else {
                for &x in s {
                    v = (v << 8) | x as u64;
                }
            }
            Ok(v)
        }

        fn slice(&self, at: usize, n: usize) -> Result<&[u8]> {
            self.get(at, n)
        }
    }

    /// Page `p`, or `None` past the end of the file.
    fn page(f: &File, l: &Layout, p: usize) -> Result<Option<Bytes>> {
        let at = l.header_length + p * l.page_length;
        let mut b = vec![0u8; l.page_length];
        if read_at(f, at as u64, &mut b)? < l.page_length {
            return Ok(None);
        }
        Ok(Some(Bytes { b, base: at, little: l.little }))
    }

    // Subheader signatures, as 32-bit values in the file's byte order.
    const ROW_SIZE: u32 = 0xF7F7_F7F7;
    const COLUMN_SIZE: u32 = 0xF6F6_F6F6;
    const COUNTS: u32 = 0xFFFF_FC00;
    const COLUMN_TEXT: u32 = 0xFFFF_FFFD;
    const COLUMN_NAME: u32 = 0xFFFF_FFFF;
    const COLUMN_ATTRS: u32 = 0xFFFF_FFFC;
    const FORMAT_LABEL: u32 = 0xFFFF_FBFE;
    const COLUMN_LIST: u32 = 0xFFFF_FFFE;

    struct Pointer {
        offset: usize,
        length: usize,
        compression: u8,
        kind: u8,
    }

    fn pointers(r: &Bytes, page: usize, l: &Layout) -> Result<(u16, Vec<Pointer>)> {
        let bit = if l.u64 { 32 } else { 16 };
        let int = if l.u64 { 8 } else { 4 };
        let ptype = r.uint(page + bit, 2)? as u16;
        let count = r.uint(page + bit + 4, 2)? as usize;
        let len = if l.u64 { 24 } else { 12 };
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let p = page + bit + 8 + i * len;
            out.push(Pointer {
                offset: r.uint(p, int)? as usize,
                length: r.uint(p + int, int)? as usize,
                compression: r.uint(p + 2 * int, 1)? as u8,
                kind: r.uint(p + 2 * int + 1, 1)? as u8,
            });
        }
        Ok((ptype, out))
    }

    fn signature(r: &Bytes, at: usize, u64: bool) -> Result<u32> {
        // In 64-bit files the 32-bit signature sits in the half that is read
        // first in the file's byte order.
        let raw = r.slice(at, if u64 { 8 } else { 4 })?;
        // The row and column size subheaders may sit in either half, next
        // to zeros or to FE FB FF FF, as pandas also allows.
        if u64 {
            for half in [&raw[..4], &raw[4..]] {
                if half == [0xF7; 4] {
                    return Ok(ROW_SIZE);
                }
                if half == [0xF6; 4] {
                    return Ok(COLUMN_SIZE);
                }
            }
        }
        let four: [u8; 4] = if !u64 || r.little { raw[..4].try_into().unwrap() } else { raw[4..8].try_into().unwrap() };
        let v = if r.little { u32::from_le_bytes(four) } else { u32::from_be_bytes(four) };
        // Some 64-bit files repeat the signature as -1 in the other half.
        Ok(if v == 0 && u64 { if r.little { u32::from_le_bytes(raw[4..8].try_into().unwrap()) } else { u32::from_be_bytes(raw[..4].try_into().unwrap()) } } else { v })
    }

    /// A page of subheaders (0x0000, 0x4000). Pages with a bit of 0x9000 set (0x8000, 0x9000) are
    /// skipped, as ReadStat does: what pointers they hold are left over, and read as rows they are garbage.
    pub(super) fn is_meta(t: u16) -> bool {
        t & 0x0F00 == 0 && t & 0x9000 == 0
    }

    fn is_mix(t: u16) -> bool {
        t & 0x0F00 == 0x0200
    }

    fn is_data(t: u16) -> bool {
        t & 0x0F00 == 0x0100
    }

    /// The dataset's description and layout, from the file's header and the
    /// pages up to the first that holds rows, as pandas reads them.
    pub fn parse(f: &File) -> Result<(Dataset, Layout)> {
        let mut b = vec![0u8; 1024];
        let n = read_at(f, 0, &mut b)?;
        b.truncate(n);
        if b.len() < 288 || b[..32] != MAGIC {
            return Err(bad("missing SAS header"));
        }
        let u64 = b[32] == 0x33;
        let align1 = if b[35] == 0x33 { 4 } else { 0 };
        let little = b[37] == 0x01;
        let r = Bytes { b, base: 0, little };
        let label_raw = r.slice(92, 64)?.to_vec();
        let header_length = r.uint(196 + align1, 4)? as usize;
        let page_length = r.uint(200 + align1, 4)? as usize;
        let page_count = r.uint(204 + align1, if u64 { 8 } else { 4 })? as usize;
        let mut l = Layout { little, u64, header_length, page_length, page_count, row_length: 0, mix_page_rows: 0, compression: None };

        let int = if u64 { 8 } else { 4 };
        let mut rows = 0u64;
        let mut texts: Vec<Vec<u8>> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut attrs: Vec<(usize, usize, bool)> = Vec::new();
        let mut formats: Vec<(String, Option<String>)> = Vec::new();
        let text_at = |texts: &Vec<Vec<u8>>, idx: u64, off: u64, len: u64| -> String {
            texts
                .get(idx as usize)
                .and_then(|t| t.get(off as usize..(off + len) as usize))
                .map(|s| String::from_utf8_lossy(s).trim_end_matches([' ', '\0']).to_string())
                .unwrap_or_default()
        };

        for p in 0..page_count {
            let Some(r) = page(f, &l, p)? else { break };
            let page = r.base;
            let (ptype, ptrs) = pointers(&r, page, &l)?;
            // The description is complete once rows begin.
            let mut rows_here = is_data(ptype) || is_mix(ptype);
            if !(is_meta(ptype) || is_mix(ptype)) {
                if rows_here && l.row_length > 0 {
                    break;
                }
                continue;
            }
            for ptr in ptrs {
                if ptr.length == 0 || ptr.compression == 1 {
                    continue; // empty or truncated
                }
                let at = page + ptr.offset;
                if ptr.compression == 4 {
                    rows_here = true;
                    continue; // compressed row data, read later
                }
                if at + int > page + page_length {
                    continue;
                }
                match signature(&r, at, u64)? {
                    ROW_SIZE => {
                        l.row_length = r.uint(at + 5 * int, int)? as usize;
                        rows = r.uint(at + 6 * int, int)?;
                        l.mix_page_rows = r.uint(at + 15 * int, int)? as usize;
                    }
                    COLUMN_TEXT => {
                        let size = r.uint(at + int, 2)? as usize;
                        let block = r.slice(at + int, size)?.to_vec();
                        if texts.is_empty() {
                            if block.windows(8).any(|w| w == b"SASYZCRL") {
                                l.compression = Some(Compression::Rle);
                            } else if block.windows(8).any(|w| w == b"SASYZCR2") {
                                l.compression = Some(Compression::Rdc);
                            }
                        }
                        texts.push(block);
                    }
                    COLUMN_NAME => {
                        let n = (ptr.length - 2 * int - 12) / 8;
                        for i in 0..n {
                            let q = at + int + 8 * (i + 1);
                            let (idx, off, len) = (r.uint(q, 2)?, r.uint(q + 2, 2)?, r.uint(q + 4, 2)?);
                            names.push(text_at(&texts, idx, off, len));
                        }
                    }
                    COLUMN_ATTRS => {
                        let n = (ptr.length - 2 * int - 12) / (int + 8);
                        for i in 0..n {
                            let q = at + i * (int + 8);
                            let offset = r.uint(q + int + 8, int)? as usize;
                            let length = r.uint(q + 2 * int + 8, 4)? as usize;
                            let numeric = r.uint(q + 2 * int + 14, 1)? == 1;
                            attrs.push((offset, length, numeric));
                        }
                    }
                    FORMAT_LABEL => {
                        let q = at + 3 * int;
                        let (fi, fo, fl) = (r.uint(q + 22, 2)?, r.uint(q + 24, 2)?, r.uint(q + 26, 2)?);
                        let (li, lo, ll) = (r.uint(q + 28, 2)?, r.uint(q + 30, 2)?, r.uint(q + 32, 2)?);
                        let last = texts.len().saturating_sub(1) as u64;
                        let format = text_at(&texts, fi.min(last), fo, fl);
                        let label = text_at(&texts, li.min(last), lo, ll);
                        formats.push((format, Some(label).filter(|l| !l.is_empty())));
                    }
                    COLUMN_SIZE | COUNTS | COLUMN_LIST => {}
                    _ => rows_here |= ptr.kind == 1 && ptr.compression == 0,
                }
            }
            if rows_here && l.row_length > 0 {
                break;
            }
        }
        if l.row_length == 0 {
            return Err(bad("no row size information"));
        }
        let columns = attrs
            .into_iter()
            .enumerate()
            .map(|(i, (offset, length, numeric))| {
                let (format, label) = formats.get(i).cloned().unwrap_or_default();
                Column { name: names.get(i).cloned().unwrap_or_else(|| format!("column{}", i + 1)), label, format, numeric, offset, length }
            })
            .collect();
        let label = String::from_utf8_lossy(&label_raw).trim_end_matches([' ', '\0']).to_string();
        Ok((Dataset { label: Some(label).filter(|l| !l.is_empty()), rows, columns }, l))
    }

    /// The records on a page, at most `left` of them.
    fn records<'a>(r: &'a Bytes, l: &Layout, left: u64) -> Result<Vec<Cow<'a, [u8]>>> {
        let page = r.base;
        let bit = if l.u64 { 32 } else { 16 };
        let ptr_len = if l.u64 { 24 } else { 12 };
        let left = usize::try_from(left).unwrap_or(usize::MAX);
        let (ptype, ptrs) = pointers(r, page, l)?;
        let mut out = Vec::new();
        if is_data(ptype) {
            let count = r.uint(page + bit + 2, 2)? as usize;
            let start = page + bit + 8;
            for i in 0..count.min(left) {
                out.push(Cow::Borrowed(r.slice(start + i * l.row_length, l.row_length)?));
            }
        } else if is_mix(ptype) {
            let base = bit + 8 + ptrs.len() * ptr_len;
            let start = page + base + base % 8;
            for i in 0..l.mix_page_rows.min(left) {
                out.push(Cow::Borrowed(r.slice(start + i * l.row_length, l.row_length)?));
            }
        } else if is_meta(ptype) {
            // Compressed files keep each row in its own subheader.
            for ptr in ptrs.iter().filter(|p| p.kind == 1 && (p.compression == 4 || p.compression == 0) && p.length > 0) {
                if out.len() >= left {
                    break;
                }
                let raw = r.slice(page + ptr.offset, ptr.length)?;
                if ptr.compression == 0 && signature(r, page + ptr.offset, l.u64).is_ok_and(is_known) {
                    continue;
                }
                out.push(match (l.compression, ptr.length < l.row_length) {
                    (Some(Compression::Rle), true) => Cow::Owned(rle(raw, l.row_length)?),
                    (Some(Compression::Rdc), true) => Cow::Owned(rdc(raw, l.row_length)?),
                    _ => Cow::Borrowed(raw),
                });
            }
        }
        Ok(out)
    }

    fn decode(row: &[u8], d: &Dataset, little: bool, kinds: &[ColType], values: &mut Vec<Value>) -> Result<()> {
        values.clear();
        for (c, k) in d.columns.iter().zip(kinds) {
            let cell = row.get(c.offset..c.offset + c.length).ok_or_else(|| bad("row too short"))?;
            values.push(if c.numeric {
                // Short numbers keep their most significant bytes.
                let mut full = [0u8; 8];
                if little {
                    full[8 - cell.len()..].copy_from_slice(cell);
                } else {
                    full[..cell.len()].copy_from_slice(cell);
                }
                let v = if little { f64::from_le_bytes(full) } else { f64::from_be_bytes(full) };
                number_value(v, *k)
            } else {
                text_value(cell)
            });
        }
        Ok(())
    }

    pub fn rows(f: &File, d: &Dataset, l: &Layout, kinds: &[ColType], sink: &mut dyn Sink) -> Result<()> {
        let mut emitted = 0u64;
        let mut values = Vec::with_capacity(d.columns.len());
        for p in 0..l.page_count {
            if emitted >= d.rows {
                break;
            }
            let Some(r) = page(f, l, p)? else { break };
            for rec in records(&r, l, d.rows - emitted)? {
                decode(&rec, d, l.little, kinds, &mut values)?;
                sink.row(&values)?;
                emitted += 1;
            }
        }
        Ok(())
    }

    impl Layout {
        pub fn page_count(&self) -> usize {
            self.page_count
        }

        pub fn page_length(&self) -> usize {
            self.page_length
        }

        pub fn header_length(&self) -> usize {
            self.header_length
        }
    }

    /// The rows of the whole pages in `block` into `sink`.
    pub fn pages_in(block: &[u8], d: &Dataset, l: &Layout, kinds: &[ColType], sink: &mut dyn Sink) -> Result<()> {
        let mut values = Vec::with_capacity(d.columns.len());
        for p in block.chunks_exact(l.page_length) {
            // Offsets within a page are relative to its start.
            let r = Bytes { b: p.to_vec(), base: 0, little: l.little };
            for rec in records(&r, l, d.rows)? {
                decode(&rec, d, l.little, kinds, &mut values)?;
                sink.row(&values)?;
            }
        }
        Ok(())
    }

    /// Pages of rows, found through the first row of each page, which a
    /// scan in the background reads from the page headers.
    pub struct SasWindow {
        path: PathBuf,
        d: Dataset,
        l: Layout,
        kinds: Vec<ColType>,
        /// (first row, page) for each page with rows.
        marks: Arc<Marks<(u64, usize)>>,
    }

    impl SasWindow {
        pub fn new(path: &Path, f: File, d: Dataset, l: Layout) -> Result<SasWindow> {
            let kinds = columns_of(&d).iter().map(|c| c.1).collect();
            let marks = Marks::new();
            if let Some(full) = full_pages(&f, &d, &l)? {
                marks.push(full);
                marks.finish(Ok(d.rows));
                return Ok(SasWindow { path: path.to_path_buf(), d, l, kinds, marks });
            }
            let (m, layout, total) = (marks.clone(), l.clone(), d.rows);
            std::thread::spawn(move || {
                let mut first = 0u64;
                let mut pending = Vec::new();
                let mut result = Ok(());
                for p in 0..layout.page_count {
                    if first >= total || m.stopped() {
                        break;
                    }
                    match page_rows(&f, &layout, p, total - first) {
                        Ok(Some(0)) => {}
                        Ok(Some(n)) => {
                            pending.push((first, p));
                            first += n;
                            if pending.len() == 256 {
                                m.push(pending.drain(..));
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            result = Err(e);
                            break;
                        }
                    }
                }
                m.push(pending);
                m.finish(result.map(|()| first));
            });
            Ok(SasWindow { path: path.to_path_buf(), d, l, kinds, marks })
        }
    }

    /// The first row of every page with rows, worked out without reading
    /// them all, when the file is laid out as SAS writes it uncompressed:
    /// description pages, then data pages that are all full but the last,
    /// then perhaps pages without rows.
    /// The rows before the first data page, a full page's rows and the last
    /// page's must add up to the row count in the header; if they do not,
    /// `None`, and the pages are read.
    fn full_pages(f: &File, d: &Dataset, l: &Layout) -> Result<Option<Vec<(u64, usize)>>> {
        if l.compression.is_some() || l.page_count < 2 {
            return Ok(None);
        }
        let bit = if l.u64 { 32 } else { 16 };
        let data_page = |p: usize| -> Result<bool> {
            let at = l.header_length + p * l.page_length;
            let mut head = vec![0u8; bit + 2];
            if read_at(f, at as u64, &mut head)? < head.len() {
                return Ok(false);
            }
            let r = Bytes { b: head, base: at, little: l.little };
            Ok(is_data(r.uint(at + bit, 2)? as u16))
        };
        // The description pages, and any mixed ones, before the data.
        let mut marks = Vec::new();
        let mut row = 0u64;
        let mut p = 0;
        while p < l.page_count && !data_page(p)? {
            if p > 64 {
                return Ok(None);
            }
            match page_rows(f, l, p, d.rows - row)? {
                Some(0) => {}
                Some(n) => {
                    marks.push((row, p));
                    row += n;
                }
                None => return Ok(None),
            }
            p += 1;
        }
        // Pages without rows may follow the data, as one at the end of files
        // SAS 9.4 writes.
        let mut last = l.page_count - 1;
        while last > p && !data_page(last)? {
            if l.page_count - last > 64 {
                return Ok(None);
            }
            last -= 1;
        }
        if p >= last {
            return Ok(None);
        }
        let (Some(per_page), Some(on_last)) = (page_rows(f, l, p, u64::MAX)?, page_rows(f, l, last, u64::MAX)?) else {
            return Ok(None);
        };
        if per_page == 0 || on_last > per_page || row + (last - p) as u64 * per_page + on_last != d.rows {
            return Ok(None);
        }
        for q in p..=last {
            marks.push((row, q));
            row += per_page;
        }
        Ok(Some(marks))
    }

    /// The number of rows on page `p`, reading only its header when that is
    /// enough.
    fn page_rows(f: &File, l: &Layout, p: usize, left: u64) -> Result<Option<u64>> {
        let at = l.header_length + p * l.page_length;
        let bit = if l.u64 { 32 } else { 16 };
        let mut head = vec![0u8; l.page_length.min(4096)];
        if read_at(f, at as u64, &mut head)? < head.len() {
            return Ok(None);
        }
        let r = Bytes { b: head, base: at, little: l.little };
        let ptype = r.uint(at + bit, 2)? as u16;
        if is_data(ptype) {
            return Ok(Some((r.uint(at + bit + 2, 2)?).min(left)));
        }
        if is_mix(ptype) {
            return Ok(Some((l.mix_page_rows as u64).min(left)));
        }
        if !is_meta(ptype) {
            return Ok(Some(0));
        }
        let Some(r) = page(f, l, p)? else { return Ok(None) };
        Ok(Some(records(&r, l, left)?.len() as u64))
    }

    impl SasWindow {
        /// Rows `offset..offset+limit` into `sink`, from page `p` whose first row is `first`.
        fn send(&self, (first, mut p): (u64, usize), offset: u64, limit: u64, sink: &mut dyn Sink) -> Result<()> {
            let f = File::open(&self.path)?;
            let mut values = Vec::with_capacity(self.d.columns.len());
            let mut row = first;
            let mut sent = 0u64;
            while sent < limit && row < self.d.rows && p < self.l.page_count {
                let Some(r) = page(&f, &self.l, p)? else { break };
                for rec in records(&r, &self.l, self.d.rows - row)? {
                    row += 1;
                    if row <= offset {
                        continue;
                    }
                    decode(&rec, &self.d, self.l.little, &self.kinds, &mut values)?;
                    sink.row(&values)?;
                    sent += 1;
                    if sent >= limit {
                        break;
                    }
                }
                p += 1;
            }
            Ok(())
        }
    }

    impl Window for SasWindow {
        fn rows(&self, offset: u64, limit: u64) -> Result<Page> {
            let Some(at) = self.marks.last_where(|&(first, _)| first <= offset)? else {
                return Ok(Vec::new());
            };
            let mut out = Texts::default();
            self.send(at, offset, limit, &mut out)?;
            Ok(out.0)
        }

        fn count(&self) -> Option<u64> {
            Some(self.d.rows)
        }

        fn values(&self, offset: u64, limit: u64, sink: &mut dyn Sink) -> Result<bool> {
            // Only where the page is known now: a compressed file's pages are
            // found by a scan that may still be far from `offset`.
            let Some(Some(at)) = self.marks.found_where(|&(first, _)| first <= offset) else { return Ok(false) };
            sink.columns(&columns_of(&self.d))?;
            self.send(at, offset, limit, sink)?;
            Ok(true)
        }
    }

    impl Drop for SasWindow {
        fn drop(&mut self) {
            self.marks.stop();
        }
    }

    fn is_known(s: u32) -> bool {
        matches!(s, ROW_SIZE | COLUMN_SIZE | COUNTS | COLUMN_TEXT | COLUMN_NAME | COLUMN_ATTRS | FORMAT_LABEL | COLUMN_LIST)
    }

    /// SAS's run-length encoding ("SASYZCRL").
    pub fn rle(input: &[u8], length: usize) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(length);
        let mut i = 0;
        let byte = |i: usize| input.get(i).copied().ok_or_else(|| bad("bad RLE data"));
        while i < input.len() {
            let control = input[i] & 0xF0;
            let low = (input[i] & 0x0F) as usize;
            i += 1;
            match control {
                0x00 => {
                    let n = byte(i)? as usize + 64 + low * 256;
                    i += 1;
                    out.extend_from_slice(input.get(i..i + n).ok_or_else(|| bad("bad RLE data"))?);
                    i += n;
                }
                0x40 => {
                    let n = low * 16 + byte(i)? as usize + 18;
                    let v = byte(i + 1)?;
                    i += 2;
                    out.extend(std::iter::repeat_n(v, n));
                }
                0x60 => {
                    let n = low * 256 + byte(i)? as usize + 17;
                    i += 1;
                    out.extend(std::iter::repeat_n(b' ', n));
                }
                0x70 => {
                    let n = low * 256 + byte(i)? as usize + 17;
                    i += 1;
                    out.extend(std::iter::repeat_n(0u8, n));
                }
                0x80 | 0x90 | 0xA0 | 0xB0 => {
                    let n = low + 1 + 16 * ((control - 0x80) >> 4) as usize;
                    out.extend_from_slice(input.get(i..i + n).ok_or_else(|| bad("bad RLE data"))?);
                    i += n;
                }
                0xC0 => {
                    let n = low + 3;
                    let v = byte(i)?;
                    i += 1;
                    out.extend(std::iter::repeat_n(v, n));
                }
                0xD0 => out.extend(std::iter::repeat_n(b'@', low + 2)),
                0xE0 => out.extend(std::iter::repeat_n(b' ', low + 2)),
                0xF0 => out.extend(std::iter::repeat_n(0u8, low + 2)),
                _ => return Err(bad("unknown RLE control byte")),
            }
        }
        if out.len() != length {
            return Err(bad(format!("RLE row is {} bytes, expected {length}", out.len())));
        }
        Ok(out)
    }

    /// Ross Data Compression ("SASYZCR2").
    pub fn rdc(input: &[u8], length: usize) -> Result<Vec<u8>> {
        let mut out: Vec<u8> = Vec::with_capacity(length);
        let mut i = 0;
        let mut bits: u16 = 0;
        let mut mask: u16 = 0;
        let byte = |i: usize| input.get(i).copied().ok_or_else(|| bad("bad RDC data"));
        let back = |out: &mut Vec<u8>, ofs: usize, n: usize| -> Result<()> {
            let from = out.len().checked_sub(ofs).ok_or_else(|| bad("bad RDC data"))?;
            for k in 0..n {
                let v = out[from + k];
                out.push(v);
            }
            Ok(())
        };
        while i < input.len() {
            mask >>= 1;
            if mask == 0 {
                bits = (byte(i)? as u16) << 8 | byte(i + 1)? as u16;
                i += 2;
                mask = 0x8000;
            }
            if bits & mask == 0 {
                out.push(byte(i)?);
                i += 1;
                continue;
            }
            let cmd = (byte(i)? >> 4) & 0x0F;
            let cnt = (byte(i)? & 0x0F) as usize;
            i += 1;
            match cmd {
                0 => {
                    let v = byte(i)?;
                    i += 1;
                    out.extend(std::iter::repeat_n(v, cnt + 3));
                }
                1 => {
                    let n = cnt + ((byte(i)? as usize) << 4) + 19;
                    let v = byte(i + 1)?;
                    i += 2;
                    out.extend(std::iter::repeat_n(v, n));
                }
                2 => {
                    let ofs = cnt + 3 + ((byte(i)? as usize) << 4);
                    let n = byte(i + 1)? as usize + 16;
                    i += 2;
                    back(&mut out, ofs, n)?;
                }
                n => {
                    let ofs = cnt + 3 + ((byte(i)? as usize) << 4);
                    i += 1;
                    back(&mut out, ofs, n as usize)?;
                }
            }
        }
        if out.len() != length {
            return Err(bad(format!("RDC row is {} bytes, expected {length}", out.len())));
        }
        Ok(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// For FRDS_SAS_FILE: the first rows of pages worked out from the
        /// layout are those found by reading every page's header.
        #[test]
        #[ignore]
        fn full_pages_agree_with_a_scan() {
            let Ok(f) = std::env::var("FRDS_SAS_FILE") else { return };
            let file = File::open(&f).unwrap();
            let (d, l) = parse(&file).unwrap();
            let quick = full_pages(&file, &d, &l).unwrap().expect("laid out as SAS writes it");
            let mut scanned = Vec::new();
            let mut row = 0u64;
            for p in 0..l.page_count {
                match page_rows(&file, &l, p, d.rows - row).unwrap() {
                    Some(0) => {}
                    Some(n) => {
                        scanned.push((row, p));
                        row += n;
                    }
                    None => break,
                }
            }
            assert_eq!(row, d.rows);
            assert_eq!(quick, scanned);
            println!("{} pages agree", quick.len());
        }

        #[test]
        fn finds_size_subheaders_in_either_half() {
            for (raw, little, want) in [
                ([0xF7, 0xF7, 0xF7, 0xF7, 0, 0, 0, 0], true, ROW_SIZE),
                ([0, 0, 0, 0, 0xF7, 0xF7, 0xF7, 0xF7], false, ROW_SIZE),
                ([0xF7, 0xF7, 0xF7, 0xF7, 0xFF, 0xFF, 0xFB, 0xFE], false, ROW_SIZE),
                ([0xFE, 0xFB, 0xFF, 0xFF, 0xF6, 0xF6, 0xF6, 0xF6], true, COLUMN_SIZE),
                ([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFB, 0xFE], false, FORMAT_LABEL),
            ] {
                let r = Bytes { b: raw.to_vec(), base: 0, little };
                assert_eq!(signature(&r, 0, true).unwrap(), want, "{raw:x?}");
            }
        }
    }
}

mod xport {
    use super::*;

    fn record(b: &[u8], at: usize) -> Result<&[u8]> {
        b.get(at..at + 80).ok_or_else(|| bad("truncated transport file"))
    }

    fn text(b: &[u8]) -> String {
        String::from_utf8_lossy(b).trim_end_matches([' ', '\0']).to_string()
    }

    fn be16(b: &[u8]) -> usize {
        u16::from_be_bytes([b[0], b[1]]) as usize
    }

    fn header(r: &[u8], kinds: &[&[u8]]) -> bool {
        r.starts_with(b"HEADER RECORD*******") && kinds.iter().any(|k| r[20..].starts_with(k))
    }

    /// Where the observations are.
    pub struct Data {
        at: u64,
        row_len: usize,
    }

    /// The dataset and where its observations are. Handles transport
    /// versions 5 (LIBRARY, MEMBER, ...) and 8 (LIBV8, MEMBV8, ...).
    pub fn parse(f: &File) -> Result<(Dataset, Data)> {
        let size = f.metadata()?.len();
        let mut b = Vec::new();
        // The header is read as far as it is needed.
        let need = |b: &mut Vec<u8>, len: usize| -> Result<()> {
            if b.len() < len {
                let from = b.len();
                b.resize(len.max(from * 2).min(size as usize).max(from), 0);
                let n = read_at(f, from as u64, &mut b[from..])?;
                b.truncate(from + n);
            }
            Ok(())
        };
        need(&mut b, 720)?;
        if !header(record(&b, 0)?, &[b"LIBRARY", b"LIBV8"]) {
            return Err(bad("missing library header"));
        }
        let member = record(&b, 240)?;
        if !header(member, &[b"MEMBER", b"MEMBV8"]) {
            return Err(bad("missing member header"));
        }
        let namestr_len: usize = text(&member[74..78]).parse().unwrap_or(140);
        // A variable's record holds its place in the row at bytes 84 to 87.
        if namestr_len < 88 {
            return Err(bad("unreadable variable records"));
        }
        // Records: member header, descriptor header, dataset name, label.
        let label = text(&record(&b, 480)?[32..72]);
        let names_hdr = record(&b, 560)?;
        if !header(names_hdr, &[b"NAMESTR", b"NAMSTV8"]) {
            return Err(bad("missing variable header"));
        }
        let count: usize = text(&names_hdr[48..58]).parse().map_err(|_| bad("unreadable variable count"))?;
        let start = 640;
        need(&mut b, start + count * namestr_len + 80)?;
        // A count the file is too short for (a damaged header) is refused before room is made for it.
        if b.len() < start + count * namestr_len {
            return Err(bad("truncated"));
        }
        let mut columns = Vec::with_capacity(count);
        for i in 0..count {
            let n = b.get(start + i * namestr_len..start + (i + 1) * namestr_len).ok_or_else(|| bad("truncated"))?;
            // Version 8 keeps names longer than 8 characters after the position.
            let long_name = if n.len() >= 120 { text(&n[88..120]) } else { String::new() };
            columns.push(Column {
                numeric: be16(&n[0..2]) == 1,
                length: be16(&n[4..6]),
                name: if long_name.is_empty() { text(&n[8..16]) } else { long_name },
                label: Some(text(&n[16..56])).filter(|l| !l.is_empty()),
                format: text(&n[56..64]),
                offset: u32::from_be_bytes([n[84], n[85], n[86], n[87]]) as usize,
            });
        }
        // Long-label records may come before the observations.
        let mut at = (start + count * namestr_len).div_ceil(80) * 80;
        loop {
            need(&mut b, at + 80)?;
            if header(record(&b, at)?, &[b"OBS     ", b"OBSV8"]) {
                break;
            }
            at += 80;
        }
        let data = Data { at: (at + 80) as u64, row_len: columns.iter().map(|c| c.length).sum() };
        // Trailing spaces pad the last record; a row of only spaces is padding.
        let mut rows = (size - data.at).checked_div(data.row_len as u64).unwrap_or(0);
        while rows > 0 && bytes_at(f, data.at + (rows - 1) * data.row_len as u64, data.row_len)?.iter().all(|&c| c == b' ') {
            rows -= 1;
        }
        Ok((Dataset { label: Some(label).filter(|l| !l.is_empty()), rows, columns }, data))
    }

    /// An IBM System/370 floating point number; `None` for SAS missing values.
    fn ibm(b: &[u8]) -> Option<f64> {
        let mut full = [0u8; 8];
        // A number is 2 to 8 bytes; a damaged header may claim more.
        let b = &b[..b.len().min(8)];
        full[..b.len()].copy_from_slice(b);
        if full[1..].iter().all(|&x| x == 0) && (full[0] == b'.' || full[0] == b'_' || full[0].is_ascii_uppercase()) {
            return None;
        }
        let sign = if full[0] & 0x80 != 0 { -1.0 } else { 1.0 };
        let exp = (full[0] & 0x7F) as i32 - 64;
        let mantissa = full[1..].iter().fold(0u64, |m, &x| (m << 8) | x as u64) as f64 / (1u64 << 56) as f64;
        Some(sign * mantissa * 16f64.powi(exp))
    }

    impl Data {
        pub fn at(&self) -> u64 {
            self.at
        }

        pub fn row_len(&self) -> usize {
            self.row_len
        }
    }

    /// One record's values.
    pub fn decode(d: &Dataset, kinds: &[ColType], row: &[u8], values: &mut Vec<Value>) -> Result<()> {
        values.clear();
        for (c, k) in d.columns.iter().zip(kinds) {
            let cell = row.get(c.offset..c.offset + c.length).ok_or_else(|| bad("row too short"))?;
            values.push(if c.numeric { ibm(cell).map(|v| number_value(v, *k)).unwrap_or(Value::Null) } else { text_value(cell) });
        }
        Ok(())
    }

    /// Rows `from..from+count` into `sink`, read a block at a time.
    pub fn rows(f: &File, d: &Dataset, data: &Data, kinds: &[ColType], from: u64, count: u64, sink: &mut dyn Sink) -> Result<()> {
        let end = (from + count).min(d.rows);
        let row_len = data.row_len.max(1);
        let block = (1 << 20) / row_len + 1;
        let mut values = Vec::with_capacity(d.columns.len());
        let mut r = from;
        while r < end {
            let n = (block as u64).min(end - r);
            let buf = bytes_at(f, data.at + r * data.row_len as u64, n as usize * data.row_len)?;
            for row in buf.chunks_exact(row_len) {
                values.clear();
                for (c, k) in d.columns.iter().zip(kinds) {
                    let cell = row.get(c.offset..c.offset + c.length).ok_or_else(|| bad("row too short"))?;
                    values.push(if c.numeric { ibm(cell).map(|v| number_value(v, *k)).unwrap_or(Value::Null) } else { text_value(cell) });
                }
                sink.row(&values)?;
            }
            r += n;
        }
        Ok(())
    }

    /// Fixed-width rows, found by arithmetic.
    pub struct XportWindow {
        pub path: PathBuf,
        pub d: Dataset,
        pub data: Data,
        pub kinds: Vec<ColType>,
    }

    impl Window for XportWindow {
        fn rows(&self, offset: u64, limit: u64) -> Result<Page> {
            let mut out = Texts::default();
            rows(&File::open(&self.path)?, &self.d, &self.data, &self.kinds, offset, limit, &mut out)?;
            Ok(out.0)
        }

        fn count(&self) -> Option<u64> {
            Some(self.d.rows)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::rows::Collect;

    #[test]
    fn reads_both_formats() {
        for f in ["funda.sas7bdat", "funda.xpt", "funda_v5.xpt"] {
            let m = read(&fixture(f)).unwrap();
            assert_eq!(m.rows, Some(3), "{f}");
            let names: Vec<_> = m.variables.iter().map(|v| v.name.to_lowercase()).collect();
            assert_eq!(names, ["gvkey", "fyear", "at", "datadate", "conm"], "{f}");
            assert_eq!(m.variables[1].label.as_deref(), Some("Fiscal year"), "{f}");

            let mut c = Collect::default();
            rows(&fixture(f), &mut c).unwrap();
            let kinds: Vec<_> = c.columns.iter().map(|c| c.1).collect();
            assert_eq!(kinds, [ColType::Text, ColType::Float, ColType::Float, ColType::Date, ColType::Text], "{f}");
            assert_eq!(
                c.rows[1],
                [
                    Value::Text("001045".into()),
                    Value::Float(2019.0),
                    Value::Null,
                    Value::Date(18261), // 2019-12-31
                    Value::Text("AMERICAN AIRLINES".into()),
                ],
                "{f}"
            );
            assert_eq!(c.rows.len(), 3, "{f}");
        }
    }

    /// A transport file whose header claims what the file cannot hold is refused, not a crash.
    #[test]
    fn a_damaged_transport_header_is_refused() {
        let good = std::fs::read(fixture("funda_v5.xpt")).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let with = |name: &str, at: usize, bytes: &[u8]| {
            let mut b = good.clone();
            b[at..at + bytes.len()].copy_from_slice(bytes);
            let p = dir.path().join(name);
            std::fs::write(&p, b).unwrap();
            p
        };
        // Variable records too short to hold a variable.
        assert!(read(&with("short.xpt", 240 + 74, b"0010")).is_err());
        // More variables than the file has room for.
        assert!(read(&with("many.xpt", 560 + 48, b"9999999999")).is_err());
        // A number said to be 12 bytes long (the second variable's length): read or refused, without a panic.
        let long = with("long.xpt", 640 + 140 + 4, &12u16.to_be_bytes());
        let _ = read(&long);
        let _ = rows(&long, &mut Collect::default());
    }

    /// Every file in FRDS_SAS_DIR: write its rows to `<file>.frds.csv` to
    /// compare with another reader, and check that pages read anywhere match.
    #[test]
    #[ignore]
    fn dump_dir() {
        let Ok(dir) = std::env::var("FRDS_SAS_DIR") else { return };
        for e in std::fs::read_dir(dir).unwrap() {
            let path = e.unwrap().path();
            if !path.extension().is_some_and(|x| x == "sas7bdat" || x == "xpt") {
                continue;
            }
            let mut all = Texts::default();
            let mut c = Collect::default();
            rows(&path, &mut c).unwrap();
            for r in &c.rows {
                all.row(r).unwrap();
            }
            let Paged { columns: cols, rows, window: w } = window(&path).unwrap();
            let n = rows.unwrap();
            assert_eq!(n, all.0.len() as u64, "{path:?}");
            for at in [0, 1, n / 3, n / 2, n.saturating_sub(3)] {
                let page = w.rows(at, 7).unwrap();
                let end = (at as usize + 7).min(all.0.len());
                assert_eq!(page, all.0[at as usize..end], "{path:?} at {at}");
            }
            let mut out = cols.iter().map(|c| c.0.clone()).collect::<Vec<_>>().join("\t") + "\n";
            for r in &all.0 {
                out += &(r.iter().map(|v| v.clone().unwrap_or_default()).collect::<Vec<_>>().join("\t") + "\n");
            }
            std::fs::write(path.with_extension("frds.tsv"), out).unwrap();
            println!("{path:?}: {n} rows");
        }
    }

    #[test]
    fn pages_flagged_0x8000_or_0x9000_are_not_subheaders() {
        for (t, meta) in [(0x0000, true), (0x4000, true), (0x8000, false), (0x9000, false), (0x0100, false), (0x0200, false)] {
            assert_eq!(sas7bdat::is_meta(t), meta, "{t:#06x}");
        }
    }

    #[test]
    fn decompresses_rle() {
        // 3 literal bytes "abc", then 5 spaces (0xE3 = spaces, 3 + 2), then
        // 4 copies of 'x' (0xC1 = 1 + 3).
        let input = [0x82, b'a', b'b', b'c', 0xE3, 0xC1, b'x'];
        assert_eq!(sas7bdat::rle(&input, 12).unwrap(), b"abc     xxxx");
    }

    #[test]
    fn decompresses_rdc() {
        // Control bits: literal, literal, short run, back-reference.
        // 0b0011 << 12 = 0x3000.
        let input = [0x30, 0x00, b'a', b'b', 0x01, b'z', 0x32, 0x00];
        // a, b, then "zzzz" (run of 1 + 3), then copy 3 bytes from 5 back: "bzz".
        assert_eq!(sas7bdat::rdc(&input, 9).unwrap(), b"abzzzzbzz");
    }
}
