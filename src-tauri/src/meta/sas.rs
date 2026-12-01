//! SAS data files: `.sas7bdat` and SAS transport (`.xpt`, versions 5 and 8).
//!
//! The `.sas7bdat` layout follows the published reverse-engineered
//! description used by ReadStat and pandas, including RLE ("SASYZCRL") and
//! RDC ("SASYZCR2") compressed rows.

use std::path::Path;

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::t;
use crate::rows::{ColType, Sink, Value};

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
    let bytes = std::fs::read(path)?;
    if is_xport(path) {
        Ok(meta_of(xport::parse(&bytes)?.0, "SAS transport"))
    } else {
        Ok(meta_of(sas7bdat::parse(&bytes)?.0, "SAS"))
    }
}

/// Read every row into `sink`.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let bytes = std::fs::read(path)?;
    if is_xport(path) {
        let (d, data) = xport::parse(&bytes)?;
        let kinds: Vec<ColType> = columns_of(&d).iter().map(|c| c.1).collect();
        sink.columns(&columns_of(&d))?;
        xport::rows(&d, data, &kinds, sink)
    } else {
        let (d, layout) = sas7bdat::parse(&bytes)?;
        let kinds: Vec<ColType> = columns_of(&d).iter().map(|c| c.1).collect();
        sink.columns(&columns_of(&d))?;
        sas7bdat::rows(&bytes, &d, &layout, &kinds, sink)
    }
}

mod sas7bdat {
    use super::*;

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

    struct Bytes<'a> {
        b: &'a [u8],
        little: bool,
    }

    impl Bytes<'_> {
        fn uint(&self, at: usize, n: usize) -> Result<u64> {
            let s = self.b.get(at..at + n).ok_or_else(|| bad("truncated"))?;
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
            self.b.get(at..at + n).ok_or_else(|| bad("truncated"))
        }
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
                compression: r.b[p + 2 * int],
                kind: r.b[p + 2 * int + 1],
            });
        }
        Ok((ptype, out))
    }

    fn signature(r: &Bytes, at: usize, u64: bool) -> Result<u32> {
        // In 64-bit files the 32-bit signature sits in the half that is read
        // first in the file's byte order.
        let raw = r.slice(at, if u64 { 8 } else { 4 })?;
        let four: [u8; 4] = if !u64 || r.little { raw[..4].try_into().unwrap() } else { raw[4..8].try_into().unwrap() };
        let v = if r.little { u32::from_le_bytes(four) } else { u32::from_be_bytes(four) };
        // Some 64-bit files repeat the signature as -1 in the other half.
        Ok(if v == 0 && u64 { if r.little { u32::from_le_bytes(raw[4..8].try_into().unwrap()) } else { u32::from_be_bytes(raw[..4].try_into().unwrap()) } } else { v })
    }

    fn is_meta(t: u16) -> bool {
        matches!(t & 0x0F00, 0x0000) && t != 0x9000_u16 || t == 0x4000
    }

    fn is_mix(t: u16) -> bool {
        t & 0x0F00 == 0x0200
    }

    fn is_data(t: u16) -> bool {
        t & 0x0F00 == 0x0100
    }

    pub fn parse(b: &[u8]) -> Result<(Dataset, Layout)> {
        if b.len() < 288 || b[..32] != MAGIC {
            return Err(bad("missing SAS header"));
        }
        let u64 = b[32] == 0x33;
        let align1 = if b[35] == 0x33 { 4 } else { 0 };
        let little = b[37] == 0x01;
        let r = Bytes { b, little };
        let label_raw = r.slice(92, 64)?;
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
            let page = header_length + p * page_length;
            if page + page_length > b.len() {
                break;
            }
            let (ptype, ptrs) = pointers(&r, page, &l)?;
            if !(is_meta(ptype) || is_mix(ptype)) {
                continue;
            }
            for ptr in ptrs {
                if ptr.length == 0 || ptr.compression == 1 {
                    continue; // empty or truncated
                }
                let at = page + ptr.offset;
                if ptr.compression == 4 || at + int > b.len() {
                    continue; // compressed row data, read later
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
                    _ => {}
                }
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
        let label = String::from_utf8_lossy(label_raw).trim_end_matches([' ', '\0']).to_string();
        Ok((Dataset { label: Some(label).filter(|l| !l.is_empty()), rows, columns }, l))
    }

    pub fn rows(b: &[u8], d: &Dataset, l: &Layout, kinds: &[ColType], sink: &mut dyn Sink) -> Result<()> {
        let r = Bytes { b, little: l.little };
        let emitted = std::cell::Cell::new(0u64);
        let mut values = Vec::with_capacity(d.columns.len());
        let mut emit = |row: &[u8], sink: &mut dyn Sink| -> Result<bool> {
            if emitted.get() >= d.rows {
                return Ok(false);
            }
            values.clear();
            for (c, k) in d.columns.iter().zip(kinds) {
                let cell = row.get(c.offset..c.offset + c.length).ok_or_else(|| bad("row too short"))?;
                values.push(if c.numeric {
                    // Short numbers keep their most significant bytes.
                    let mut full = [0u8; 8];
                    if l.little {
                        full[8 - cell.len()..].copy_from_slice(cell);
                    } else {
                        full[..cell.len()].copy_from_slice(cell);
                    }
                    let v = if l.little { f64::from_le_bytes(full) } else { f64::from_be_bytes(full) };
                    number_value(v, *k)
                } else {
                    text_value(cell)
                });
            }
            sink.row(&values)?;
            emitted.set(emitted.get() + 1);
            Ok(true)
        };

        let bit = if l.u64 { 32 } else { 16 };
        let ptr_len = if l.u64 { 24 } else { 12 };
        for p in 0..l.page_count {
            let page = l.header_length + p * l.page_length;
            if page + l.page_length > b.len() {
                break;
            }
            let (ptype, ptrs) = pointers(&r, page, l)?;
            if is_data(ptype) {
                let count = r.uint(page + bit + 2, 2)? as usize;
                let start = page + bit + 8;
                for i in 0..count {
                    if !emit(r.slice(start + i * l.row_length, l.row_length)?, sink)? {
                        return Ok(());
                    }
                }
            } else if is_mix(ptype) {
                let base = bit + 8 + ptrs.len() * ptr_len;
                let start = page + base + base % 8;
                let count = l.mix_page_rows.min((d.rows - emitted.get()) as usize);
                for i in 0..count {
                    if !emit(r.slice(start + i * l.row_length, l.row_length)?, sink)? {
                        return Ok(());
                    }
                }
            } else if is_meta(ptype) {
                // Compressed files keep each row in its own subheader.
                for ptr in ptrs.iter().filter(|p| p.kind == 1 && (p.compression == 4 || p.compression == 0) && p.length > 0) {
                    let raw = r.slice(page + ptr.offset, ptr.length)?;
                    if ptr.compression == 0 && signature(&r, page + ptr.offset, l.u64).is_ok_and(is_known) {
                        continue;
                    }
                    let row = match (l.compression, ptr.length < l.row_length) {
                        (Some(Compression::Rle), true) => rle(raw, l.row_length)?,
                        (Some(Compression::Rdc), true) => rdc(raw, l.row_length)?,
                        _ => raw.to_vec(),
                    };
                    if !emit(&row, sink)? {
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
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

    /// The dataset and the bytes of its observations. Handles transport
    /// versions 5 (LIBRARY, MEMBER, ...) and 8 (LIBV8, MEMBV8, ...).
    pub fn parse(b: &[u8]) -> Result<(Dataset, &[u8])> {
        if !header(record(b, 0)?, &[b"LIBRARY", b"LIBV8"]) {
            return Err(bad("missing library header"));
        }
        let member = record(b, 240)?;
        if !header(member, &[b"MEMBER", b"MEMBV8"]) {
            return Err(bad("missing member header"));
        }
        let namestr_len: usize = text(&member[74..78]).parse().unwrap_or(140);
        // Records: member header, descriptor header, dataset name, label.
        let label = text(&record(b, 480)?[32..72]);
        let names_hdr = record(b, 560)?;
        if !header(names_hdr, &[b"NAMESTR", b"NAMSTV8"]) {
            return Err(bad("missing variable header"));
        }
        let count: usize = text(&names_hdr[48..58]).parse().map_err(|_| bad("unreadable variable count"))?;
        let start = 640;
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
        while !header(record(b, at)?, &[b"OBS     ", b"OBSV8"]) {
            at += 80;
        }
        let data = &b[at + 80..];
        let row_len: usize = columns.iter().map(|c| c.length).sum();
        // Trailing spaces pad the last record; a row of only spaces is padding.
        let mut rows = data.len().checked_div(row_len).unwrap_or(0);
        while rows > 0 && data[(rows - 1) * row_len..rows * row_len].iter().all(|&c| c == b' ') {
            rows -= 1;
        }
        Ok((Dataset { label: Some(label).filter(|l| !l.is_empty()), rows: rows as u64, columns }, data))
    }

    /// An IBM System/370 floating point number; `None` for SAS missing values.
    fn ibm(b: &[u8]) -> Option<f64> {
        let mut full = [0u8; 8];
        full[..b.len()].copy_from_slice(b);
        if full[1..].iter().all(|&x| x == 0) && (full[0] == b'.' || full[0] == b'_' || full[0].is_ascii_uppercase()) {
            return None;
        }
        let sign = if full[0] & 0x80 != 0 { -1.0 } else { 1.0 };
        let exp = (full[0] & 0x7F) as i32 - 64;
        let mantissa = full[1..].iter().fold(0u64, |m, &x| (m << 8) | x as u64) as f64 / (1u64 << 56) as f64;
        Some(sign * mantissa * 16f64.powi(exp))
    }

    pub fn rows(d: &Dataset, data: &[u8], kinds: &[ColType], sink: &mut dyn Sink) -> Result<()> {
        let row_len: usize = d.columns.iter().map(|c| c.length).sum();
        let mut values = Vec::with_capacity(d.columns.len());
        for r in 0..d.rows as usize {
            let row = &data[r * row_len..(r + 1) * row_len];
            values.clear();
            for (c, k) in d.columns.iter().zip(kinds) {
                let cell = &row[c.offset..c.offset + c.length];
                values.push(if c.numeric { ibm(cell).map(|v| number_value(v, *k)).unwrap_or(Value::Null) } else { text_value(cell) });
            }
            sink.row(&values)?;
        }
        Ok(())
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
