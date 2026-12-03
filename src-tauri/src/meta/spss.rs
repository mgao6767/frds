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
        let mut buf = vec![0; n];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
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

fn text(b: &[u8]) -> String {
    // Trailing spaces and NULs are padding; trimmed before converting, once.
    let end = b.iter().rposition(|&c| c != b' ' && c != 0).map_or(0, |i| i + 1);
    match std::str::from_utf8(&b[..end]) {
        Ok(s) => s.to_owned(),
        Err(_) => String::from_utf8_lossy(&b[..end]).into_owned(),
    }
}

/// One variable record, before long names and very long strings are applied.
struct RawVar {
    short_name: String,
    width: i32,
    label: Option<String>,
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
}

#[derive(Clone)]
struct Header {
    compressed_z: bool,
    compression: i32,
    bias: f64,
    rows: Option<u64>,
    label: String,
    vars: Vec<Var>,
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
    let label = text(&r.bytes(64)?);
    r.bytes(3)?;

    let mut raw: Vec<RawVar> = Vec::new();
    let mut long_names: HashMap<String, String> = HashMap::new();
    let mut long_widths: HashMap<String, i32> = HashMap::new();

    loop {
        match r.i32()? {
            2 => {
                let width = r.i32()?;
                let has_label = r.i32()?;
                let n_missing = r.i32()?;
                let print = r.i32()?;
                r.i32()?; // write format
                let short_name = text(&r.bytes(8)?);
                let label = if has_label == 1 {
                    let len = r.count("label length")?;
                    let b = r.bytes(len.div_ceil(4) * 4)?;
                    Some(text(&b[..len])).filter(|l| !l.is_empty())
                } else {
                    None
                };
                r.bytes(n_missing.unsigned_abs() as usize * 8)?;
                // Width -1 continues the previous string variable by one slot.
                if width >= 0 {
                    raw.push(RawVar { short_name, width, label, format: ((print >> 16) & 0xff) as u8, slots: 1 });
                } else if let Some(last) = raw.last_mut() {
                    last.slots += 1;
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
                let pairs = |data: &[u8]| -> Vec<(String, String)> {
                    text(data)
                        .split(['\t', '\0'])
                        .filter_map(|p| p.split_once('=').map(|(a, b)| (a.to_string(), b.to_string())))
                        .collect()
                };
                match subtype {
                    13 => long_names.extend(pairs(&data)),
                    14 => {
                        for (short, w) in pairs(&data) {
                            if let Ok(w) = w.trim_end_matches('\0').parse() {
                                long_widths.insert(short, w);
                            }
                        }
                    }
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

    // Very long strings are stored as several segment variables; the first
    // keeps the real name and width.
    let mut vars: Vec<Var> = Vec::new();
    let mut pending = 0usize;
    for v in raw {
        if pending > 0 {
            pending -= 1;
            vars.last_mut().unwrap().segments.push(v.slots);
            continue;
        }
        let width = long_widths.get(&v.short_name).copied().unwrap_or(v.width);
        if width > 255 {
            pending = (width as usize).div_ceil(252) - 1;
        }
        vars.push(Var {
            name: long_names.get(&v.short_name).cloned().unwrap_or(v.short_name),
            width,
            label: v.label,
            format: v.format,
            segments: vec![v.slots],
        });
    }

    Ok(Header { compressed_z, compression, bias, rows: u64::try_from(ncases).ok(), label, vars })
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
        (_, 22) => ColType::Timestamp,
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
    let start = zheader + 24;
    let trailer = rest.get((ztrailer - start) as usize..).ok_or_else(|| bad("bad zsav trailer"))?;
    let get = |at: usize, n: usize| -> Result<&[u8]> { trailer.get(at..at + n).ok_or_else(|| bad("bad zsav trailer")) };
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
    for k in 0..blocks {
        let e = 24 + k * 24;
        let offset = int(get(e + 8, 8)?) as u64;
        let size = int(get(e + 20, 4)?) as usize;
        let from = (offset - start) as usize;
        let data = rest.get(from..from + size).ok_or_else(|| bad("bad zsav block"))?;
        flate2::read::ZlibDecoder::new(data).read_to_end(&mut out)?;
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
                };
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
                self.values.push(Value::Text(text(&self.bytes)));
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
mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::rows::Collect;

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
