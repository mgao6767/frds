//! SPSS `.sav` and `.zsav` files: variable names, labels and types, and the
//! rows of `.sav` files (uncompressed or bytecode-compressed).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::t;
use crate::rows::{ColType, Sink, Value};
use crate::window::{Marks, OnCounted, Page, Paged, Texts, Window};

fn bad(msg: impl Into<String>) -> Error {
    Error::Other(t!("error.unreadableFormat", format = "SPSS", error = msg.into()))
}

struct Reader<R> {
    inner: R,
    little: bool,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        Ok(super::read_n(&mut self.inner, n)?)
    }

    fn i32(&mut self) -> Result<i32> {
        let b: [u8; 4] = self.bytes(4)?.try_into().unwrap();
        Ok(if self.little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) })
    }

    fn f64(&mut self) -> Result<f64> {
        let b: [u8; 8] = self.bytes(8)?.try_into().unwrap();
        Ok(if self.little { f64::from_le_bytes(b) } else { f64::from_be_bytes(b) })
    }

    fn count(&mut self, what: &str) -> Result<usize> {
        let n = self.i32()?;
        usize::try_from(n).map_err(|_| bad(format!("negative {what}")))
    }
}

/// How a file's text is written: UTF-8 (the default, and what SPSS writes
/// in Unicode mode), or one byte a character in Windows-1252 or Latin-1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Encoding {
    Utf8,
    Single,
}

/// The encoding a file names in record 7 subtype 20, if frds reads it as one
/// byte a character.
fn encoding_named(name: &str) -> Option<Encoding> {
    let n = name.trim().to_ascii_lowercase().replace(['-', '_'], "");
    match n.as_str() {
        "utf8" => Some(Encoding::Utf8),
        "windows1252" | "cp1252" | "iso88591" | "latin1" | "iso885915" | "latin9" => Some(Encoding::Single),
        _ => None,
    }
}

/// Characters 0x80 to 0x9F in Windows-1252; the rest are as in Latin-1.
const CP1252_HIGH: [char; 32] = [
    '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}', '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™',
    'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
];

fn text(b: &[u8], enc: Encoding) -> String {
    // Trailing spaces and NULs are padding; trimmed before converting, once.
    let end = b.iter().rposition(|&c| c != b' ' && c != 0).map_or(0, |i| i + 1);
    let b = &b[..end];
    if enc == Encoding::Utf8 || b.is_ascii() {
        if let Ok(s) = std::str::from_utf8(b) {
            return s.to_owned();
        }
    }
    // A file in Windows-1252 or Latin-1, or one whose text is not UTF-8
    // after all, as SAS files are read.
    b.iter().map(|&c| if (0x80..0xa0).contains(&c) { CP1252_HIGH[(c - 0x80) as usize] } else { c as char }).collect()
}

/// A variable's user-defined missing values, which are read as missing, as
/// haven and pyreadstat do.
#[derive(Clone, Default)]
struct Missing {
    values: Vec<f64>,
    /// Every number from the first to the second, both included.
    range: Option<(f64, f64)>,
    texts: Vec<String>,
}

impl Missing {
    fn number(&self, n: f64) -> bool {
        self.values.contains(&n) || self.range.is_some_and(|(lo, hi)| n >= lo && n <= hi)
    }
}

/// One variable record, before long names and very long strings are applied.
struct RawVar {
    short_name: Vec<u8>,
    width: i32,
    label: Option<Vec<u8>>,
    missing: Missing,
    /// String missing values, decoded once the encoding is known.
    missing_texts: Vec<Vec<u8>>,
    /// The display format type (5 is F, 20 DATE, 22 DATETIME and so on).
    format: u8,
    /// How many 8-byte slots the variable takes in a row.
    slots: usize,
}

/// A variable as people see it, made of one or more raw variables.
#[derive(Clone)]
struct Var {
    name: String,
    width: i32,
    label: Option<String>,
    format: u8,
    /// Raw variables (segments) it spans, each with its slot count.
    segments: Vec<usize>,
    missing: Missing,
}

#[derive(Clone)]
struct Header {
    compressed_z: bool,
    compression: i32,
    bias: f64,
    rows: Option<u64>,
    label: String,
    vars: Vec<Var>,
    enc: Encoding,
    /// Value labels as written, kept as bytes until asked for: the sets, and which set is for which
    /// variable (its place in `vars`).
    label_sets: Vec<Vec<(Vec<u8>, Vec<u8>)>>,
    label_uses: Vec<(usize, usize)>,
    little: bool,
}

fn header<R: Read>(r: &mut Reader<R>) -> Result<Header> {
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
    r.i32()?; // nominal case size
    let compression = r.i32()?;
    r.i32()?; // weight index
    let ncases = r.i32()?;
    let bias = r.f64()?;
    r.bytes(9 + 8)?; // creation date and time
    // Text is kept as bytes until the records that say how it is written
    // (record 7, after the variables) have been read.
    let label = r.bytes(64)?;
    r.bytes(3)?;

    let mut raw: Vec<RawVar> = Vec::new();
    let (mut long_names, mut long_widths) = (Vec::new(), Vec::new());
    let (mut named, mut code) = (None, None);
    // Value labels: the raw variable each variable record belongs to (a record of width -1 goes on
    // with the one before), the set of labels last read, and the sets by the raw variable they are for.
    let mut owner: Vec<usize> = Vec::new();
    let mut label_sets: Vec<Vec<(Vec<u8>, Vec<u8>)>> = Vec::new();
    let mut labelled: Vec<(usize, usize)> = Vec::new();

    loop {
        match r.i32()? {
            2 => {
                let width = r.i32()?;
                let has_label = r.i32()?;
                let n_missing = r.i32()?;
                let print = r.i32()?;
                r.i32()?; // write format
                let short_name = r.bytes(8)?;
                let label = if has_label == 1 {
                    let len = r.count("label length")?;
                    let mut b = r.bytes(len.div_ceil(4) * 4)?;
                    b.truncate(len);
                    Some(b)
                } else {
                    None
                };
                // Up to three values; -2 is a range, -3 a range and a value.
                // A string variable has values only, compared as text.
                let (mut missing, mut missing_texts) = (Missing::default(), Vec::new());
                match (width, n_missing) {
                    (0, -3 | -2) => {
                        let (lo, hi) = (r.f64()?, r.f64()?);
                        missing.range = Some((lo, hi));
                        if n_missing == -3 {
                            missing.values.push(r.f64()?);
                        }
                    }
                    (0, 1..=3) => {
                        for _ in 0..n_missing {
                            missing.values.push(r.f64()?);
                        }
                    }
                    (w, 1..=3) if w > 0 => {
                        for _ in 0..n_missing {
                            missing_texts.push(r.bytes(8)?);
                        }
                    }
                    _ => {
                        r.bytes(n_missing.unsigned_abs() as usize * 8)?;
                    }
                }
                // Width -1 continues the previous string variable by one slot.
                if width >= 0 {
                    raw.push(RawVar { short_name, width, label, missing, missing_texts, format: ((print >> 16) & 0xff) as u8, slots: 1 });
                } else if let Some(last) = raw.last_mut() {
                    last.slots += 1;
                }
                owner.push(raw.len().saturating_sub(1));
            }
            3 => {
                let n = r.count("value label count")?;
                let mut set = Vec::new();
                for _ in 0..n {
                    let value = r.bytes(8)?;
                    let len = r.bytes(1)?[0] as usize;
                    let mut label = r.bytes((len + 1).div_ceil(8) * 8 - 1)?;
                    label.truncate(len);
                    if set.len() < super::MOST_VALUE_LABELS {
                        set.push((value, label));
                    }
                }
                label_sets.push(set);
            }
            4 => {
                // The variables the set just read is for, counted from one over the variable records.
                let n = r.count("value label variables")?;
                for _ in 0..n {
                    let at = r.i32()?;
                    let raw = at.checked_sub(1).and_then(|i| usize::try_from(i).ok()).and_then(|i| owner.get(i));
                    if let (Some(&raw), Some(set)) = (raw, label_sets.len().checked_sub(1)) {
                        labelled.push((raw, set));
                    }
                }
            }
            6 => {
                let n = r.count("document lines")?;
                r.bytes(n * 80)?;
            }
            7 => {
                let subtype = r.i32()?;
                let size = r.count("record size")?;
                let count = r.count("record count")?;
                let data = r.bytes(size.checked_mul(count).ok_or_else(|| bad("record size"))?)?;
                match subtype {
                    // Machine integer info, whose last field is the character code.
                    3 if data.len() >= 32 => {
                        let b: [u8; 4] = data[28..32].try_into().unwrap();
                        code = Some(if r.little { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) });
                    }
                    13 => long_names = data,
                    14 => long_widths = data,
                    20 => named = encoding_named(&String::from_utf8_lossy(&data)),
                    _ => {}
                }
            }
            999 => {
                r.i32()?; // filler before the data
                break;
            }
            other => return Err(bad(format!("unexpected record type {other}"))),
        }
    }

    // The encoding's name wins over the older character code.
    let enc = named.unwrap_or(match code {
        Some(1252 | 28591 | 28605) => Encoding::Single,
        _ => Encoding::Utf8,
    });
    let pairs = |data: &[u8]| -> Vec<(String, String)> {
        text(data, enc)
            .split(['\t', '\0'])
            .filter_map(|p| p.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())))
            .collect()
    };
    let long_names: HashMap<String, String> = pairs(&long_names).into_iter().collect();
    let long_widths: HashMap<String, i32> =
        pairs(&long_widths).into_iter().filter_map(|(short, w)| w.trim_end_matches('\0').parse().ok().map(|w| (short, w))).collect();

    // Very long strings are stored as several segment variables; the first
    // keeps the real name and width.
    let mut vars: Vec<Var> = Vec::new();
    let mut pending = 0usize;
    // Where each raw variable is among the variables people see; a later segment has no place.
    let mut place: Vec<Option<usize>> = Vec::new();
    for v in raw {
        place.push((pending == 0).then_some(vars.len()));
        if pending > 0 {
            pending -= 1;
            vars.last_mut().unwrap().segments.push(v.slots);
            continue;
        }
        let short_name = text(&v.short_name, enc);
        let width = long_widths.get(&short_name).copied().unwrap_or(v.width);
        if width > 255 {
            pending = (width as usize).div_ceil(252) - 1;
        }
        let mut missing = v.missing;
        missing.texts = v.missing_texts.iter().map(|b| text(b, enc)).collect();
        vars.push(Var {
            name: long_names.get(&short_name).cloned().unwrap_or(short_name),
            width,
            label: v.label.map(|l| text(&l, enc)).filter(|l| !l.is_empty()),
            format: v.format,
            segments: vec![v.slots],
            missing,
        });
    }

    let label_uses = labelled.into_iter().filter_map(|(raw, set)| place.get(raw).copied().flatten().map(|var| (var, set))).collect();
    Ok(Header { compressed_z, compression, bias, rows: u64::try_from(ncases).ok(), label: text(&label, enc), vars, enc, label_sets, label_uses, little: r.little })
}

/// The value labels of the variables that have them, from the file's dictionary.
pub fn value_labels(path: &Path) -> Result<super::ValueLabels> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    let mut out: super::ValueLabels = Vec::new();
    let mut at: HashMap<usize, usize> = HashMap::new();
    for &(var, set) in &h.label_uses {
        let v = &h.vars[var];
        // A number's value is written as the number, a short string's as its text.
        let pairs = h.label_sets[set].iter().map(|(value, label)| {
            let key = if v.width == 0 {
                let b: [u8; 8] = value[..].try_into().unwrap_or([0; 8]);
                super::value_key(if h.little { f64::from_le_bytes(b) } else { f64::from_be_bytes(b) })
            } else {
                text(value, h.enc)
            };
            (key, text(label, h.enc))
        });
        let i = *at.entry(var).or_insert_with(|| {
            out.push((v.name.clone(), Vec::new()));
            out.len() - 1
        });
        out[i].1.extend(pairs);
    }
    out.retain(|(_, pairs)| !pairs.is_empty());
    Ok(out)
}

pub fn read(path: &Path) -> Result<DataMeta> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    Ok(DataMeta {
        format: if h.compressed_z { "SPSS (zsav)".into() } else { "SPSS".into() },
        rows: h.rows,
        label: Some(h.label).filter(|l| !l.is_empty()),
        variables: h
            .vars
            .into_iter()
            .map(|v| Variable {
                name: v.name,
                dtype: if v.width == 0 { "numeric".into() } else { format!("string({})", v.width) },
                label: v.label,
            })
            .collect(),
    })
}

/// Days from 1582-10-14, SPSS's origin, to 1970-01-01.
const DAYS_1582_TO_1970: i64 = 141_428;

fn kind_of(v: &Var) -> ColType {
    match (v.width, v.format) {
        (w, _) if w > 0 => ColType::Text,
        (_, 20 | 23 | 24 | 28 | 29 | 30 | 38 | 39) => ColType::Date,
        (_, 22 | 41) => ColType::Timestamp,
        _ => ColType::Float,
    }
}

/// The 8-byte slots of the data, decompressing bytecode when needed.
struct Slots<R> {
    r: Reader<R>,
    compressed: bool,
    bias: f64,
    /// The current block of 8 command bytes, and how many are used.
    commands: [u8; 8],
    used: usize,
}

enum Slot {
    Bytes([u8; 8]),
    Number(f64),
    Missing,
    End,
}

impl<R: Read> Slots<R> {
    fn next(&mut self) -> Result<Slot> {
        if !self.compressed {
            let mut b = [0u8; 8];
            return match self.r.inner.read_exact(&mut b) {
                Ok(()) => Ok(Slot::Bytes(b)),
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(Slot::End),
                Err(e) => Err(e.into()),
            };
        }
        loop {
            if self.used == 8 {
                match self.r.inner.read_exact(&mut self.commands) {
                    Ok(()) => self.used = 0,
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(Slot::End),
                    Err(e) => return Err(e.into()),
                }
            }
            let command = self.commands[self.used];
            self.used += 1;
            match command {
                0 => continue,
                252 => return Ok(Slot::End),
                253 => {
                    let mut b = [0u8; 8];
                    self.r.inner.read_exact(&mut b)?;
                    return Ok(Slot::Bytes(b));
                }
                254 => return Ok(Slot::Bytes(*b"        ")),
                255 => return Ok(Slot::Missing),
                code => return Ok(Slot::Number(code as f64 - self.bias)),
            }
        }
    }
}

/// The bytecode of a `.zsav` file: zlib blocks listed in a trailer.
fn zsav_bytecode<R: Read>(r: &mut Reader<R>) -> Result<Vec<u8>> {
    let i64_ = |r: &mut Reader<R>| -> Result<i64> {
        let b: [u8; 8] = r.bytes(8)?.try_into().unwrap();
        Ok(if r.little { i64::from_le_bytes(b) } else { i64::from_be_bytes(b) })
    };
    let zheader = i64_(r)? as u64;
    let ztrailer = i64_(r)? as u64;
    let _trailer_len = i64_(r)?;
    // The blocks follow the 24-byte header; read up to the trailer.
    let mut rest = Vec::new();
    r.inner.read_to_end(&mut rest)?;
    let start = zheader.checked_add(24).ok_or_else(|| bad("bad zsav trailer"))?;
    let trailer = ztrailer.checked_sub(start).and_then(|at| rest.get(at as usize..)).ok_or_else(|| bad("bad zsav trailer"))?;
    let get = |at: usize, n: usize| -> Result<&[u8]> { at.checked_add(n).and_then(|end| trailer.get(at..end)).ok_or_else(|| bad("bad zsav trailer")) };
    let le = r.little;
    let int = |b: &[u8]| -> i64 {
        let mut v = 0i64;
        if le {
            for &x in b.iter().rev() {
                v = (v << 8) | x as i64;
            }
        } else {
            for &x in b {
                v = (v << 8) | x as i64;
            }
        }
        v
    };
    let blocks = int(get(20, 4)?) as usize;
    let mut out = Vec::new();
    // Each block follows the one before, so none is listed twice, and unpacks to no more than its entry says:
    // a small file cannot ask for more memory than its blocks hold.
    let mut after = 0usize;
    for k in 0..blocks {
        let e = k.checked_mul(24).and_then(|x| x.checked_add(24)).ok_or_else(|| bad("bad zsav trailer"))?;
        let offset = int(get(e + 8, 8)?) as u64;
        let unpacked = int(get(e + 16, 4)?) as u32 as u64;
        let size = int(get(e + 20, 4)?) as u32 as usize;
        let from = offset.checked_sub(start).map(|x| x as usize).filter(|&x| x >= after).ok_or_else(|| bad("bad zsav block"))?;
        let end = from.checked_add(size).ok_or_else(|| bad("bad zsav block"))?;
        let data = rest.get(from..end).ok_or_else(|| bad("bad zsav block"))?;
        after = end;
        flate2::read::ZlibDecoder::new(data).take(unpacked).read_to_end(&mut out)?;
    }
    Ok(out)
}

/// Counts the bytes read through it, so a place in the data can be noted.
struct Counting<R> {
    inner: R,
    pos: u64,
}

impl<R: Read> Read for Counting<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

/// Read every row of a `.sav` or `.zsav` file into `sink`.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    if h.compressed_z || h.compression == 2 {
        let code = zsav_bytecode(&mut r)?;
        let little = r.little;
        let slots = Slots { r: Reader { inner: std::io::Cursor::new(code), little }, compressed: true, bias: h.bias, commands: [0; 8], used: 8 };
        return read_rows(&h, slots, little, sink);
    }
    let little = r.little;
    let slots = Slots { r, compressed: h.compression == 1, bias: h.bias, commands: [0; 8], used: 8 };
    read_rows(&h, slots, little, sink)
}

fn read_rows<R: Read>(h: &Header, mut slots: Slots<R>, little: bool, sink: &mut dyn Sink) -> Result<()> {
    let kinds: Vec<ColType> = h.vars.iter().map(kind_of).collect();
    let columns: Vec<(String, ColType)> = h.vars.iter().map(|v| v.name.clone()).zip(kinds.iter().copied()).collect();
    sink.columns(&columns)?;
    // Rows of no variables take nothing from the file, which would never end them.
    if h.vars.is_empty() {
        return Ok(());
    }
    let mut row = RowReader::new(h, little);
    while row.next(&mut slots)? {
        sink.row(&row.values)?;
    }
    Ok(())
}

/// Turns slots into the values of one row at a time.
struct RowReader<'h> {
    h: &'h Header,
    kinds: Vec<ColType>,
    little: bool,
    values: Vec<Value>,
    // Reused for every string, so a row allocates only the strings it keeps.
    bytes: Vec<u8>,
    seg: Vec<u8>,
}

impl<'h> RowReader<'h> {
    fn new(h: &'h Header, little: bool) -> RowReader<'h> {
        RowReader { h, kinds: h.vars.iter().map(kind_of).collect(), little, values: Vec::with_capacity(h.vars.len()), bytes: Vec::new(), seg: Vec::new() }
    }

    /// Read the next row into `values`; false at the end of the data.
    fn next<R: Read>(&mut self, slots: &mut Slots<R>) -> Result<bool> {
        let little = self.little;
        self.values.clear();
        for (v, kind) in self.h.vars.iter().zip(&self.kinds) {
            if v.width == 0 {
                let value = match slots.next()? {
                    Slot::End => return Ok(false),
                    Slot::Missing => None,
                    Slot::Number(n) => Some(n),
                    Slot::Bytes(b) => Some(if little { f64::from_le_bytes(b) } else { f64::from_be_bytes(b) })
                        .filter(|n| *n != -f64::MAX),
                }
                .filter(|n| !v.missing.number(*n));
                self.values.push(match (value, kind) {
                    (None, _) => Value::Null,
                    (Some(s), ColType::Date) => Value::Date(((s / 86_400.0).floor() as i64 - DAYS_1582_TO_1970) as i32),
                    (Some(s), ColType::Timestamp) => {
                        Value::Timestamp(((s - DAYS_1582_TO_1970 as f64 * 86_400.0) * 1_000_000.0) as i64)
                    }
                    (Some(n), _) => Value::Float(n),
                });
            } else {
                // Very long strings are split over several segments.
                let last = v.segments.len() - 1;
                self.bytes.clear();
                for (i, &n) in v.segments.iter().enumerate() {
                    self.seg.clear();
                    for _ in 0..n {
                        match slots.next()? {
                            Slot::End => return Ok(false),
                            Slot::Bytes(b) => self.seg.extend_from_slice(&b),
                            _ => self.seg.extend_from_slice(b"        "),
                        }
                    }
                    if i < last {
                        // SPSS puts 252 bytes in each segment and pads it to
                        // 255 with spaces; ReadStat fills all 255.
                        self.seg.truncate(255);
                        if self.seg.len() == 255 && self.seg[252..].iter().all(|&b| b == b' ') {
                            self.seg.truncate(252);
                        }
                    }
                    self.bytes.extend_from_slice(&self.seg);
                }
                let s = text(&self.bytes, self.h.enc);
                self.values.push(if v.missing.texts.contains(&s) { Value::Null } else { Value::Text(s) });
            }
        }
        Ok(true)
    }
}

/// Slots per row.
fn row_slots(h: &Header) -> u64 {
    h.vars.iter().map(|v| if v.width == 0 { 1 } else { v.segments.iter().sum::<usize>() as u64 }).sum()
}

/// Where to start decoding at a row: the file position of the next data
/// word, and the block of commands being used, with how many are used.
#[derive(Clone)]
struct Resume {
    row: u64,
    pos: u64,
    commands: [u8; 8],
    used: usize,
}

const STEP: u64 = 1024;

/// Rows of a `.sav` file. Uncompressed rows are found by arithmetic;
/// compressed ones from places a scan in the background notes every 1024
/// rows.
pub struct SpssWindow {
    path: PathBuf,
    h: Header,
    marks: Arc<Marks<Resume>>,
}

/// The columns and rows of a file, to read a page at a time; `None` for a
/// `.zsav` file, which is compressed as a whole.
pub fn window(path: &Path, on_counted: OnCounted) -> Result<Option<Paged>> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    if h.compressed_z || h.compression == 2 {
        return Ok(None);
    }
    let data = r.inner.stream_position()?;
    let columns = h.vars.iter().map(|v| (v.name.clone(), kind_of(v))).collect();
    let marks = Marks::new();
    let start = Resume { row: 0, pos: data, commands: [0; 8], used: 8 };
    if h.compression == 0 {
        let width = row_slots(&h) * 8;
        let size = r.inner.get_ref().metadata()?.len();
        let rows = h.rows.unwrap_or_else(|| (size - data).checked_div(width).unwrap_or(0));
        marks.push([start]);
        marks.finish(Ok(rows));
    } else {
        let (m, header, path) = (marks.clone(), h.clone(), path.to_path_buf());
        std::thread::spawn(move || {
            let r = scan(&path, &header, start, &m);
            // Counted before saying so, so whoever is told finds the count.
            let counted = r.as_ref().ok().copied();
            m.finish(r);
            if let Some(n) = counted {
                on_counted(n);
            }
        });
    }
    let total = marks.total();
    let rows = total.or(h.rows);
    Ok(Some(Paged { columns, rows, window: Box::new(SpssWindow { path: path.to_path_buf(), h, marks }) }))
}

/// An uncompressed file read front to back in blocks of whole rows; `None`
/// for a compressed or small one, read in one go.
pub fn blocks(path: &Path) -> Result<Option<crate::profile::Blocks>> {
    use crate::profile::{Blocks, BLOCK_BYTES};
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    let h = header(&mut r)?;
    if h.compressed_z || h.compression != 0 {
        return Ok(None);
    }
    let data = r.inner.stream_position()?;
    let width = row_slots(&h) * 8;
    let size = r.inner.get_ref().metadata()?.len();
    let rows = h.rows.unwrap_or_else(|| (size - data).checked_div(width).unwrap_or(0));
    if rows < 100_000 || width == 0 {
        return Ok(None);
    }
    let little = r.little;
    let columns: Vec<(String, ColType)> = h.vars.iter().map(|v| (v.name.clone(), kind_of(v))).collect();
    let f = File::open(path)?;
    let per_block = (BLOCK_BYTES as u64 / width).max(1);
    let mut next = 0u64;
    let read = Box::new(move || -> Result<Option<Vec<u8>>> {
        if next >= rows {
            return Ok(None);
        }
        let n = per_block.min(rows - next);
        let mut block = vec![0u8; (n * width) as usize];
        let got = crate::window::read_at(&f, data + next * width, &mut block)?;
        block.truncate(got - got % width as usize);
        next += n;
        Ok((!block.is_empty()).then_some(block))
    });
    let decode = Box::new(move |block: &[u8], sink: &mut dyn Sink| -> Result<()> {
        let mut slots = Slots { r: Reader { inner: block, little }, compressed: false, bias: h.bias, commands: [0; 8], used: 8 };
        let mut row = RowReader::new(&h, little);
        while row.next(&mut slots)? {
            sink.row(&row.values)?;
        }
        Ok(())
    });
    Ok(Some(Blocks { columns, read, decode, read_at: None }))
}

fn slots_at(path: &Path, h: &Header, at: &Resume) -> Result<Slots<Counting<BufReader<File>>>> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
    f.seek(SeekFrom::Start(at.pos))?;
    let r = Reader { inner: Counting { inner: f, pos: at.pos }, little: little_of(path)? };
    Ok(Slots { r, compressed: h.compression == 1, bias: h.bias, commands: at.commands, used: at.used })
}

fn little_of(path: &Path) -> Result<bool> {
    let mut r = Reader { inner: BufReader::new(File::open(path)?), little: true };
    r.bytes(64)?;
    let layout = r.bytes(4)?;
    Ok(layout[0] != 0)
}

/// Note where every 1024th row starts, by stepping over slots.
fn scan(path: &Path, h: &Header, start: Resume, m: &Marks<Resume>) -> Result<u64> {
    let mut slots = slots_at(path, h, &start)?;
    let per_row = row_slots(h);
    if per_row == 0 {
        return Ok(0);
    }
    let mut pending = vec![start];
    let mut row = 0u64;
    'rows: loop {
        if m.stopped() {
            return Err(Error::Other("stopped".into()));
        }
        for _ in 0..per_row {
            if let Slot::End = slots.next()? {
                break 'rows;
            }
        }
        row += 1;
        if row.is_multiple_of(STEP) {
            pending.push(Resume { row, pos: slots.r.inner.pos, commands: slots.commands, used: slots.used });
            if pending.len() == 256 {
                m.push(pending.drain(..));
            }
        }
    }
    m.push(pending);
    Ok(row)
}

impl Window for SpssWindow {
    fn rows(&self, offset: u64, limit: u64) -> Result<Page> {
        let at = if self.h.compression == 0 {
            let width = row_slots(&self.h) * 8;
            let Some(first) = self.marks.get(0)? else { return Ok(Vec::new()) };
            Resume { row: offset, pos: first.pos + offset * width, ..first }
        } else {
            match self.marks.last_where(|m| m.row <= offset)? {
                Some(m) => m,
                None => return Ok(Vec::new()),
            }
        };
        let total = self.marks.total();
        let mut slots = slots_at(&self.path, &self.h, &at)?;
        let per_row = row_slots(&self.h);
        for _ in at.row..offset {
            for _ in 0..per_row {
                if let Slot::End = slots.next()? {
                    return Ok(Vec::new());
                }
            }
        }
        let mut row = RowReader::new(&self.h, slots.r.little);
        let mut out = Texts::default();
        let mut n = 0;
        while n < limit && total.is_none_or(|t| offset + n < t) && row.next(&mut slots)? {
            out.row(&row.values)?;
            n += 1;
        }
        Ok(out.0)
    }

    fn count(&self) -> Option<u64> {
        self.marks.total()
    }
}

impl Drop for SpssWindow {
    fn drop(&mut self) {
        self.marks.stop();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::rows::Collect;

    /// A variable of a test file: its name, width (0 for numbers), print
    /// format type and label as bytes, and its missing values as SPSS
    /// writes them (the count, then 8-byte words).
    pub(crate) struct TestVar {
        pub name: Vec<u8>,
        pub width: i32,
        pub format: u8,
        pub label: Option<Vec<u8>>,
        pub missing: (i32, Vec<[u8; 8]>),
        /// Value labels: each value as its 8-byte word, with its label.
        pub values: Vec<([u8; 8], Vec<u8>)>,
    }

    impl TestVar {
        pub fn number(name: &str) -> TestVar {
            TestVar { name: name.into(), width: 0, format: 5, label: None, missing: (0, Vec::new()), values: Vec::new() }
        }
        pub fn string(name: &str, width: i32) -> TestVar {
            TestVar { name: name.into(), width, format: 1, label: None, missing: (0, Vec::new()), values: Vec::new() }
        }
    }

    /// A value in a test file's row.
    pub(crate) enum Cell {
        N(f64),
        S(Vec<u8>),
    }

    pub(crate) fn word(v: f64) -> [u8; 8] {
        v.to_le_bytes()
    }

    pub(crate) fn text_word(s: &[u8]) -> [u8; 8] {
        let mut w = *b"        ";
        w[..s.len()].copy_from_slice(s);
        w
    }

    /// Write an uncompressed little-endian `.sav` file, naming `encoding` in
    /// record 7 subtype 20 when given.
    pub(crate) fn write_sav(path: &Path, file_label: &[u8], vars: &[TestVar], rows: &[Vec<Cell>], encoding: Option<&str>) {
        let i = |o: &mut Vec<u8>, v: i32| o.extend_from_slice(&v.to_le_bytes());
        let padded = |o: &mut Vec<u8>, b: &[u8], n: usize| {
            o.extend_from_slice(b);
            o.resize(o.len() + n - b.len(), b' ');
        };
        let slots = |v: &TestVar| if v.width == 0 { 1 } else { (v.width as usize).div_ceil(8) };
        let mut o = b"$FL2".to_vec();
        padded(&mut o, b"@(#) SPSS DATA FILE frds test", 60);
        i(&mut o, 2);
        i(&mut o, vars.iter().map(slots).sum::<usize>() as i32);
        i(&mut o, 0);
        i(&mut o, 0);
        i(&mut o, rows.len() as i32);
        o.extend_from_slice(&100f64.to_le_bytes());
        padded(&mut o, b"01 Jan 20", 9);
        padded(&mut o, b"00:00:00", 8);
        padded(&mut o, file_label, 64);
        o.extend_from_slice(&[0; 3]);
        for v in vars {
            let format = (v.format as i32) << 16 | (if v.width == 0 { 8 } else { v.width }) << 8 | if v.width == 0 { 2 } else { 0 };
            i(&mut o, 2);
            i(&mut o, v.width);
            i(&mut o, v.label.is_some() as i32);
            i(&mut o, v.missing.0);
            i(&mut o, format);
            i(&mut o, format);
            padded(&mut o, &v.name, 8);
            if let Some(l) = &v.label {
                i(&mut o, l.len() as i32);
                padded(&mut o, l, l.len().div_ceil(4) * 4);
            }
            for w in &v.missing.1 {
                o.extend_from_slice(w);
            }
            for _ in 1..slots(v) {
                for x in [2, -1, 0, 0, 0, 0] {
                    i(&mut o, x);
                }
                padded(&mut o, b"", 8);
            }
        }
        // Each variable's value labels, and the variable record they are for, counted from one.
        let mut at = 1;
        for v in vars {
            if !v.values.is_empty() {
                i(&mut o, 3);
                i(&mut o, v.values.len() as i32);
                for (value, label) in &v.values {
                    o.extend_from_slice(value);
                    o.push(label.len() as u8);
                    padded(&mut o, label, (label.len() + 1).div_ceil(8) * 8 - 1);
                }
                for x in [4, 1, at] {
                    i(&mut o, x);
                }
            }
            at += slots(v) as i32;
        }
        if let Some(e) = encoding {
            for x in [7, 20, 1, e.len() as i32] {
                i(&mut o, x);
            }
            o.extend_from_slice(e.as_bytes());
        }
        i(&mut o, 999);
        i(&mut o, 0);
        for row in rows {
            for (v, c) in vars.iter().zip(row) {
                match c {
                    Cell::N(n) => o.extend_from_slice(&n.to_le_bytes()),
                    Cell::S(b) => padded(&mut o, b, slots(v) * 8),
                }
            }
        }
        std::fs::write(path, o).unwrap();
    }

    fn collect(path: &Path) -> Collect {
        let mut c = Collect::default();
        rows(path, &mut c).unwrap();
        c
    }

    /// Writes the fixture `labels.sav` again: `cargo test --lib write_labels_fixture -- --ignored`.
    #[test]
    #[ignore]
    fn write_labels_fixture() {
        let mut sex = TestVar::number("sex");
        sex.values = vec![(word(1.0), b"Male".to_vec()), (word(2.0), b"Female".to_vec()), (word(-9.0), b"Refused".to_vec())];
        let mut dose = TestVar::number("dose");
        dose.values = vec![(word(0.5), b"Half".to_vec()), (word(1.0), b"Full".to_vec())];
        let mut state = TestVar::string("state", 3);
        state.values = vec![(text_word(b"NSW"), b"New South Wales".to_vec()), (text_word(b"VIC"), b"Victoria".to_vec())];
        let vars = [TestVar::number("id"), TestVar::string("note", 20), sex, dose, state, TestVar::number("income")];
        let row = |id: f64, sex: f64, dose: f64, state: &[u8], income: f64| {
            vec![Cell::N(id), Cell::S(format!("person {id}").into_bytes()), Cell::N(sex), Cell::N(dose), Cell::S(state.to_vec()), Cell::N(income)]
        };
        let rows = vec![row(1.0, 1.0, 0.5, b"NSW", 52.5), row(2.0, 2.0, 1.0, b"VIC", 61.0), row(3.0, -9.0, 2.0, b"QLD", 48.25), row(4.0, 2.0, 0.5, b"NSW", 70.0)];
        write_sav(&crate::meta::tests::fixture("labels.sav"), b"Value labels", &vars, &rows, None);
    }

    /// The fixture's labels: numbers below zero and with a fraction, and text, each found by the value as frds shows it.
    #[test]
    fn value_labels_of_the_fixture() {
        let labels = value_labels(&crate::meta::tests::fixture("labels.sav")).unwrap();
        let names: Vec<_> = labels.iter().map(|(n, v)| (n.as_str(), v.len())).collect();
        assert_eq!(names, vec![("sex", 3), ("dose", 2), ("state", 2)]);
        assert_eq!(labels[0].1[2], ("-9".to_string(), "Refused".to_string()));
        assert_eq!(labels[1].1[0], ("0.5".to_string(), "Half".to_string()));
        assert_eq!(collect(&crate::meta::tests::fixture("labels.sav")).rows.len(), 4);
    }

    /// Value labels are read for numbers and short strings, each for its own variable though a long
    /// string before it takes several records, and in the file's encoding.
    #[test]
    fn value_labels_are_read_for_their_variables() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("labels.sav");
        let mut sex = TestVar::number("sex");
        sex.values = vec![(word(1.0), b"Male".to_vec()), (word(2.0), b"Female".to_vec()), (word(1.5), b"Half".to_vec())];
        let mut state = TestVar::string("state", 3);
        state.values = vec![(text_word(b"NSW"), b"New South Wales".to_vec()), (text_word(b"VIC"), vec![b'V', b'i', b'c', 0xe9])];
        let vars = [TestVar::number("id"), TestVar::string("note", 20), sex, state];
        let rows = vec![vec![Cell::N(1.0), Cell::S(b"a".to_vec()), Cell::N(2.0), Cell::S(b"NSW".to_vec())]];
        write_sav(&path, b"", &vars, &rows, Some("windows-1252"));
        let labels = value_labels(&path).unwrap();
        let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
        assert_eq!(
            labels,
            vec![
                ("sex".to_string(), vec![pair("1", "Male"), pair("2", "Female"), pair("1.5", "Half")]),
                ("state".to_string(), vec![pair("NSW", "New South Wales"), pair("VIC", "Vicé")]),
            ]
        );
        // The rows are read as before.
        let c = collect(&path);
        assert_eq!(c.rows.len(), 1);
        assert!(value_labels(&crate::meta::tests::fixture("funda.sav")).unwrap().is_empty(), "a file with none has none");
    }

    /// User-defined missing values (up to three, a range, or a range and one
    /// value; strings only values) are read as missing, as haven does.
    #[test]
    fn user_missing_values_are_read_as_missing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.sav");
        let mut a = TestVar::number("a");
        a.missing = (2, vec![word(-9.0), word(-8.0)]);
        let mut b = TestVar::number("b");
        b.missing = (-2, vec![word(97.0), word(99.0)]);
        let mut c = TestVar::number("c");
        c.missing = (-3, vec![word(90.0), word(99.0), word(-1.0)]);
        let mut s = TestVar::string("s", 4);
        s.missing = (1, vec![text_word(b"NA")]);
        let n = Cell::N;
        let st = |x: &str| Cell::S(x.into());
        let rows_in = vec![
            vec![n(-9.0), n(97.0), n(90.0), st("NA")],
            vec![n(-8.0), n(98.5), n(-1.0), st("ok")],
            vec![n(1.0), n(99.0), n(89.0), st("NAB")],
            vec![n(-7.0), n(100.0), n(-2.0), st("")],
        ];
        write_sav(&path, b"", &[a, b, c, s], &rows_in, Some("UTF-8"));
        let got = collect(&path).rows;
        let f = Value::Float;
        let t = |x: &str| Value::Text(x.into());
        assert_eq!(got[0], [Value::Null, Value::Null, Value::Null, Value::Null]);
        assert_eq!(got[1], [Value::Null, Value::Null, Value::Null, t("ok")]);
        assert_eq!(got[2], [f(1.0), Value::Null, f(89.0), t("NAB")]);
        assert_eq!(got[3], [f(-7.0), f(100.0), f(-2.0), t("")]);
    }

    /// Text is read in the encoding the file names, and as Windows-1252 when
    /// it names none and is not UTF-8.
    #[test]
    fn reads_text_in_the_encoding_the_file_names() {
        let dir = tempfile::tempdir().unwrap();
        // "café €" in Windows-1252.
        let cafe: &[u8] = b"caf\xe9 \x80";
        let make = |name: &str, encoding: Option<&str>, value: &[u8]| {
            let path = dir.path().join(name);
            let mut v = TestVar::string("s", 8);
            v.label = Some(cafe.to_vec());
            write_sav(&path, cafe, &[v], &[vec![Cell::S(value.to_vec())]], encoding);
            path
        };
        for (name, encoding) in [("named.sav", Some("windows-1252")), ("unnamed.sav", None)] {
            let path = make(name, encoding, cafe);
            let m = read(&path).unwrap();
            assert_eq!(m.label.as_deref(), Some("café €"), "{name}");
            assert_eq!(m.variables[0].label.as_deref(), Some("café €"), "{name}");
            assert_eq!(collect(&path).rows[0][0], Value::Text("café €".into()), "{name}");
        }
        // Bytes that happen to be UTF-8 are still single characters in a
        // file that says it is in Windows-1252.
        let path = make("latin.sav", Some("windows-1252"), b"\xc3\xa9");
        assert_eq!(collect(&path).rows[0][0], Value::Text("Ã©".into()));
        let path = make("utf8.sav", Some("UTF-8"), "é".as_bytes());
        assert_eq!(collect(&path).rows[0][0], Value::Text("é".into()));
    }

    /// YMDHMS (format 41) holds a date and time, like DATETIME.
    #[test]
    fn ymdhms_is_a_timestamp() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.sav");
        let mut v = TestVar::number("t");
        v.format = 41;
        // 2020-01-01 12:30:00, in seconds from 1582-10-14.
        let secs = (18_262.0 + DAYS_1582_TO_1970 as f64) * 86_400.0 + 45_000.0;
        write_sav(&path, b"", &[v], &[vec![Cell::N(secs)]], None);
        let c = collect(&path);
        assert_eq!(c.columns[0].1, ColType::Timestamp);
        assert_eq!(c.rows[0][0], Value::Timestamp((18_262 * 86_400 + 45_000) * 1_000_000));
    }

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

    #[test]
    fn reads_rows_plain_and_compressed() {
        for f in ["funda.sav", "funda_long.sav", "funda_compressed.zsav"] {
            let mut c = Collect::default();
            rows(&fixture(f), &mut c).unwrap();
            assert_eq!(c.rows.len(), 5, "{f}");
            assert_eq!(
                c.rows[1],
                [
                    Value::Text("001045".into()),
                    Value::Float(2019.0),
                    Value::Float(200.25),
                    Value::Float(80.0),
                    Value::Float(2834.0),
                    Value::Float(1.0),
                    Value::Text("AMERICAN AIRLINES".into()),
                ],
                "{f}"
            );
        }
    }

    #[test]
    fn reads_dates_missing_and_long_strings() {
        let mut c = Collect::default();
        rows(&fixture("dates_long.sav"), &mut c).unwrap();
        let kinds: Vec<_> = c.columns.iter().map(|c| c.1).collect();
        assert_eq!(kinds, [ColType::Float, ColType::Date, ColType::Timestamp, ColType::Text, ColType::Float]);
        assert_eq!(c.rows[0][1], Value::Date(18292));
        assert_eq!(c.rows[0][2], Value::Timestamp(1_580_473_800_000_000));
        assert_eq!(c.rows[0][3], Value::Text("x".repeat(300)));
        assert_eq!(c.rows[1][4], Value::Null);
        assert_eq!(c.rows[1][3], Value::Text("short".into()));
    }
}
