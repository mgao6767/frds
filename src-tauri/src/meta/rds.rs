//! R's own files: `.rds` (one object, written by `saveRDS`) and `.RData` or
//! `.rda` (named objects, written by `save`).
//!
//! Both are R's serialization format, version 2 or 3, binary (XDR or
//! native), compressed with gzip, bzip2, xz or zstd, or not at all. A data
//! frame (tibbles and data.tables are data frames too) becomes a table; so
//! do a matrix and a plain vector. Factors become their labels, and Date,
//! POSIXct, integer64 and logical columns keep their meaning. R's compact
//! sequences and wrapped vectors (ALTREP) are expanded.
//!
//! The file is only read: nothing in it is run, and R is not needed. Unlike
//! other formats, a data frame's column names come after its data, so
//! listing the variables reads the whole file, skipping over the values.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Float64Array, Int64Array, StringArray, TimestampMicrosecondArray,
};

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::rows::{ColType, Sink};
use crate::t;

fn bad(msg: impl Into<String>) -> Error {
    Error::Other(t!("error.unreadableFormat", format = "R", error = msg.into()))
}

const NA_INT: i32 = i32::MIN;
/// How deep objects may nest; real data is a few levels deep.
const MAX_DEPTH: u32 = 256;
/// Rows sent to the table at a time.
const BATCH: usize = 122_880;

/// R's NA for doubles is a NaN with 1954 in its low word; other NaNs are NaN.
fn is_na_real(v: f64) -> bool {
    v.is_nan() && (v.to_bits() & 0xFFFF_FFFF) == 1954
}

// --- Reading the stream -------------------------------------------------------

/// The decompressed contents, and whether the file is an `.RData` workspace.
fn open(path: &Path) -> Result<(Box<dyn Read>, bool)> {
    let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
    let head = file.fill_buf()?.to_vec();
    let inner: Box<dyn Read> = if head.starts_with(&[0x1f, 0x8b]) {
        Box::new(flate2::bufread::MultiGzDecoder::new(file))
    } else if head.starts_with(b"BZh") {
        Box::new(bzip2::bufread::MultiBzDecoder::new(file))
    } else if head.starts_with(&[0xFD, b'7', b'z', b'X', b'Z', 0]) {
        Box::new(lzma_rust2::XzReader::new(file, true))
    } else if head.starts_with(&[0x28, 0xB5, 0x2F, 0xFD]) {
        Box::new(zstd::stream::read::Decoder::with_buffer(file)?)
    } else {
        Box::new(file)
    };
    let mut r = BufReader::with_capacity(1 << 20, inner);
    // A workspace starts with its own line, then the serialization.
    let mut magic = [0u8; 5];
    let peek = r.fill_buf()?;
    let n = peek.len().min(5);
    magic[..n].copy_from_slice(&peek[..n]);
    let rdata = matches!(&magic, b"RDX2\n" | b"RDX3\n" | b"RDB2\n" | b"RDB3\n" | b"RDA2\n" | b"RDA3\n");
    if rdata {
        r.consume(5);
    }
    Ok((Box::new(r), rdata))
}

/// An R object, as much of it as frds uses.
#[derive(Clone, Debug)]
enum RObj {
    Null,
    Sym(String),
    /// A pairlist (or call): tagged values.
    Pairs(Vec<(Option<String>, RObj)>),
    List(Vec<RObj>, Attrs),
    Int(Vec<i32>, Attrs),
    Lgl(Vec<i32>, Attrs),
    Real(Vec<f64>, Attrs),
    Str(Arc<StringArray>, Attrs),
    Cplx(Vec<(f64, f64)>, Attrs),
    Raw(Vec<u8>, Attrs),
    /// A vector whose values were skipped: its R type and length.
    Skipped(u8, usize, Attrs),
    /// Environments, functions and other things that are not data.
    Other(&'static str),
}

type Attrs = Vec<(String, RObj)>;

impl RObj {
    fn attrs(&self) -> &[(String, RObj)] {
        match self {
            RObj::List(_, a)
            | RObj::Int(_, a)
            | RObj::Lgl(_, a)
            | RObj::Real(_, a)
            | RObj::Str(_, a)
            | RObj::Cplx(_, a)
            | RObj::Raw(_, a)
            | RObj::Skipped(_, _, a) => a,
            _ => &[],
        }
    }

    fn attr(&self, name: &str) -> Option<&RObj> {
        self.attrs().iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    fn set_attrs(&mut self, new: Attrs) {
        match self {
            RObj::List(_, a)
            | RObj::Int(_, a)
            | RObj::Lgl(_, a)
            | RObj::Real(_, a)
            | RObj::Str(_, a)
            | RObj::Cplx(_, a)
            | RObj::Raw(_, a)
            | RObj::Skipped(_, _, a) => *a = new,
            _ => {}
        }
    }

    /// The strings of a character vector, such as names or a class.
    fn strings(&self) -> Vec<Option<String>> {
        match self {
            RObj::Str(s, _) => (0..s.len()).map(|i| (!s.is_null(i)).then(|| s.value(i).to_string())).collect(),
            _ => Vec::new(),
        }
    }

    fn class(&self) -> Vec<String> {
        self.attr("class").map(|c| c.strings().into_iter().flatten().collect()).unwrap_or_default()
    }

    fn inherits(&self, class: &str) -> bool {
        self.class().iter().any(|c| c == class)
    }

    fn len(&self) -> usize {
        match self {
            RObj::List(v, _) => v.len(),
            RObj::Int(v, _) | RObj::Lgl(v, _) => v.len(),
            RObj::Real(v, _) => v.len(),
            RObj::Str(v, _) => v.len(),
            RObj::Cplx(v, _) => v.len(),
            RObj::Raw(v, _) => v.len(),
            RObj::Skipped(_, n, _) => *n,
            RObj::Pairs(v) => v.len(),
            _ => 0,
        }
    }

    fn is_atomic(&self) -> bool {
        matches!(self, RObj::Int(..) | RObj::Lgl(..) | RObj::Real(..) | RObj::Str(..) | RObj::Cplx(..) | RObj::Raw(..))
            || matches!(self, RObj::Skipped(t, _, _) if *t != VECSXP)
    }
}

const NILSXP: u8 = 0;
const SYMSXP: u8 = 1;
const LISTSXP: u8 = 2;
const CLOSXP: u8 = 3;
const ENVSXP: u8 = 4;
const PROMSXP: u8 = 5;
const LANGSXP: u8 = 6;
const SPECIALSXP: u8 = 7;
const BUILTINSXP: u8 = 8;
const CHARSXP: u8 = 9;
const LGLSXP: u8 = 10;
const INTSXP: u8 = 13;
const REALSXP: u8 = 14;
const CPLXSXP: u8 = 15;
const STRSXP: u8 = 16;
const DOTSXP: u8 = 17;
const VECSXP: u8 = 19;
const EXPRSXP: u8 = 20;
const BCODESXP: u8 = 21;
const EXTPTRSXP: u8 = 22;
const WEAKREFSXP: u8 = 23;
const RAWSXP: u8 = 24;
const OBJSXP: u8 = 25;
const ALTREP_SXP: u8 = 238;
const ATTRLISTSXP: u8 = 239;
const ATTRLANGSXP: u8 = 240;
const BASEENV_SXP: u8 = 241;
const EMPTYENV_SXP: u8 = 242;
const PERSISTSXP: u8 = 247;
const PACKAGESXP: u8 = 248;
const NAMESPACESXP: u8 = 249;
const BASENAMESPACE_SXP: u8 = 250;
const MISSINGARG_SXP: u8 = 251;
const UNBOUNDVALUE_SXP: u8 = 252;
const GLOBALENV_SXP: u8 = 253;
const NILVALUE_SXP: u8 = 254;
const REFSXP: u8 = 255;

struct Parser<R> {
    r: R,
    /// XDR (big-endian) or native binary (little-endian on every platform R runs on now).
    big: bool,
    /// Strings without an encoding mark are in this one, when it is not UTF-8.
    native_latin1: bool,
    refs: Vec<RObj>,
    /// Keep the values of vectors, or only their type and length.
    keep: bool,
    depth: u32,
    buf: Vec<u8>,
}

impl<R: Read> Parser<R> {
    fn new(mut r: R) -> Result<Parser<R>> {
        let mut fmt = [0u8; 2];
        r.read_exact(&mut fmt)?;
        let big = match &fmt {
            b"X\n" => true,
            b"B\n" => false,
            b"A\n" => return Err(bad("saved as text (ascii = TRUE), which frds does not read")),
            _ => return Err(bad("not an R file")),
        };
        let mut p = Parser { r, big, native_latin1: false, refs: Vec::new(), keep: true, depth: 0, buf: Vec::new() };
        let version = p.int()?;
        let _writer = p.int()?;
        let _min_reader = p.int()?;
        match version {
            2 => {}
            3 => {
                let n = p.int()?.max(0) as usize;
                let enc = p.bytes(n)?;
                let enc = String::from_utf8_lossy(&enc).to_ascii_lowercase();
                p.native_latin1 = !(enc.contains("utf-8") || enc.contains("utf8"));
            }
            v => return Err(bad(format!("serialization version {v}"))),
        }
        Ok(p)
    }

    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        Ok(super::read_n(&mut self.r, n)?)
    }

    /// `n` values of `size` bytes each into `buf`. A long length is the file's claim: room is made as the bytes arrive.
    fn fill(&mut self, n: usize, size: usize) -> Result<()> {
        let n = n.checked_mul(size).ok_or_else(|| bad("the file ends early"))?;
        if n <= 1 << 16 {
            self.buf.resize(n, 0);
            self.r.read_exact(&mut self.buf)?;
            return Ok(());
        }
        self.buf.clear();
        (&mut self.r).take(n as u64).read_to_end(&mut self.buf)?;
        if self.buf.len() != n {
            return Err(bad("the file ends early"));
        }
        Ok(())
    }

    fn skip(&mut self, n: u64) -> Result<()> {
        let copied = std::io::copy(&mut (&mut self.r).take(n), &mut std::io::sink())?;
        if copied < n {
            return Err(bad("the file ends early"));
        }
        Ok(())
    }

    fn int(&mut self) -> Result<i32> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(if self.big { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) })
    }

    fn length(&mut self) -> Result<usize> {
        let n = self.int()?;
        if n >= 0 {
            return Ok(n as usize);
        }
        // A long vector: the length follows in two halves.
        let hi = self.int()? as u32 as u64;
        let lo = self.int()? as u32 as u64;
        Ok(((hi << 32) | lo) as usize)
    }

    fn ints(&mut self, n: usize) -> Result<Vec<i32>> {
        self.fill(n, 4)?;
        let big = self.big;
        Ok(self
            .buf
            .as_chunks::<4>().0.iter()
            .map(|c| {
                let b = [c[0], c[1], c[2], c[3]];
                if big { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) }
            })
            .collect())
    }

    fn reals(&mut self, n: usize) -> Result<Vec<f64>> {
        self.fill(n, 8)?;
        let big = self.big;
        Ok(self
            .buf
            .as_chunks::<8>().0.iter()
            .map(|c| {
                let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                if big { f64::from_be_bytes(b) } else { f64::from_le_bytes(b) }
            })
            .collect())
    }

    /// One string (CHARSXP) after its flags: None for NA.
    fn charsxp(&mut self, flags: i32) -> Result<Option<String>> {
        let n = self.int()?;
        if n == -1 {
            return Ok(None);
        }
        self.fill(n.max(0) as usize, 1)?;
        let levels = flags >> 12;
        let latin1 = levels & 4 != 0;
        let utf8_or_ascii = levels & (8 | 64) != 0;
        Ok(Some(if latin1 || (!utf8_or_ascii && self.native_latin1) {
            self.buf.iter().map(|&c| c as char).collect()
        } else {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => s.to_owned(),
                Err(_) => self.buf.iter().map(|&c| c as char).collect(),
            }
        }))
    }

    fn string_vec(&mut self, n: usize) -> Result<RObj> {
        if !self.keep {
            for _ in 0..n {
                let flags = self.int()?;
                let len = self.int()?;
                if (flags & 0xFF) as u8 != CHARSXP {
                    return Err(bad("a string vector holds something else"));
                }
                if len > 0 {
                    self.skip(len as u64)?;
                }
            }
            return Ok(RObj::Skipped(STRSXP, n, Vec::new()));
        }
        let mut b = StringBuilder::with_capacity(n.min(1 << 16), n.min(1 << 16) * 8);
        for _ in 0..n {
            let flags = self.int()?;
            if (flags & 0xFF) as u8 != CHARSXP {
                return Err(bad("a string vector holds something else"));
            }
            match self.charsxp(flags)? {
                Some(s) => b.append_value(s),
                None => b.append_null(),
            }
        }
        Ok(RObj::Str(Arc::new(b.finish()), Vec::new()))
    }

    fn item(&mut self) -> Result<RObj> {
        let flags = self.int()?;
        self.item_with(flags)
    }

    /// Attributes, kept even when values are skipped: they hold the names,
    /// classes and factor levels.
    fn attributes(&mut self) -> Result<Attrs> {
        let keep = std::mem::replace(&mut self.keep, true);
        let a = self.item();
        self.keep = keep;
        Ok(match a? {
            RObj::Pairs(p) => p.into_iter().filter_map(|(t, v)| t.map(|t| (t, v))).collect(),
            _ => Vec::new(),
        })
    }

    fn item_with(&mut self, flags: i32) -> Result<RObj> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(bad("objects nest too deeply"));
        }
        let r = self.item_inner(flags);
        self.depth -= 1;
        r
    }

    fn item_inner(&mut self, flags: i32) -> Result<RObj> {
        let ty = (flags & 0xFF) as u8;
        let has_attr = flags & (1 << 9) != 0;
        let has_tag = flags & (1 << 10) != 0;
        let obj = match ty {
            NILVALUE_SXP | MISSINGARG_SXP | UNBOUNDVALUE_SXP => return Ok(RObj::Null),
            GLOBALENV_SXP | EMPTYENV_SXP | BASEENV_SXP | BASENAMESPACE_SXP => return Ok(RObj::Other("environment")),
            REFSXP => {
                let mut i = (flags >> 8) as usize;
                if i == 0 {
                    i = self.int()? as usize;
                }
                return self.refs.get(i.wrapping_sub(1)).cloned().ok_or_else(|| bad("a reference to nothing"));
            }
            PERSISTSXP | PACKAGESXP | NAMESPACESXP => {
                // A name, as a string vector with a leading 0.
                let _ = self.int()?;
                let n = self.length()?;
                let keep = std::mem::replace(&mut self.keep, true);
                let s = self.string_vec(n);
                self.keep = keep;
                s?;
                self.refs.push(RObj::Other("environment"));
                return Ok(RObj::Other("environment"));
            }
            SYMSXP => {
                let flags = self.int()?;
                let name = self.charsxp(flags)?.unwrap_or_default();
                self.refs.push(RObj::Sym(name.clone()));
                return Ok(RObj::Sym(name));
            }
            LISTSXP | LANGSXP | CLOSXP | PROMSXP | DOTSXP | ATTRLANGSXP | ATTRLISTSXP => return self.pairlist(flags),
            ENVSXP => {
                self.refs.push(RObj::Other("environment"));
                let _locked = self.int()?;
                for _ in 0..4 {
                    // Enclosure, frame, hash table and attributes.
                    self.item()?;
                }
                return Ok(RObj::Other("environment"));
            }
            SPECIALSXP | BUILTINSXP => {
                let n = self.int()?.max(0) as u64;
                self.skip(n)?;
                RObj::Other("function")
            }
            CHARSXP => {
                // Only inside other objects; on its own, it is a string.
                let s = self.charsxp(flags)?;
                let mut b = StringBuilder::new();
                b.append_option(s);
                return Ok(RObj::Str(Arc::new(b.finish()), Vec::new()));
            }
            LGLSXP | INTSXP => {
                let n = self.length()?;
                if self.keep {
                    let v = self.ints(n)?;
                    if ty == LGLSXP { RObj::Lgl(v, Vec::new()) } else { RObj::Int(v, Vec::new()) }
                } else {
                    self.skip(n as u64 * 4)?;
                    RObj::Skipped(ty, n, Vec::new())
                }
            }
            REALSXP => {
                let n = self.length()?;
                if self.keep {
                    RObj::Real(self.reals(n)?, Vec::new())
                } else {
                    self.skip(n as u64 * 8)?;
                    RObj::Skipped(ty, n, Vec::new())
                }
            }
            CPLXSXP => {
                let n = self.length()?;
                if self.keep {
                    let v = self.reals(n.checked_mul(2).ok_or_else(|| bad("the file ends early"))?)?;
                    RObj::Cplx(v.as_chunks::<2>().0.iter().map(|c| (c[0], c[1])).collect(), Vec::new())
                } else {
                    self.skip(n as u64 * 16)?;
                    RObj::Skipped(ty, n, Vec::new())
                }
            }
            STRSXP => {
                let n = self.length()?;
                self.string_vec(n)?
            }
            RAWSXP => {
                let n = self.length()?;
                if self.keep {
                    RObj::Raw(self.bytes(n)?, Vec::new())
                } else {
                    self.skip(n as u64)?;
                    RObj::Skipped(ty, n, Vec::new())
                }
            }
            VECSXP | EXPRSXP => {
                let n = self.length()?;
                let mut items = Vec::with_capacity(n.min(1 << 16));
                for _ in 0..n {
                    items.push(self.item()?);
                }
                RObj::List(items, Vec::new())
            }
            EXTPTRSXP => {
                self.refs.push(RObj::Other("pointer"));
                self.item()?; // protected value
                self.item()?; // tag
                RObj::Other("pointer")
            }
            WEAKREFSXP => {
                self.refs.push(RObj::Other("pointer"));
                RObj::Other("pointer")
            }
            OBJSXP => RObj::Other("S4 object"),
            ALTREP_SXP => return self.altrep(),
            BCODESXP => return Err(bad("it holds compiled R code, which frds does not read")),
            NILSXP => RObj::Null,
            t => return Err(bad(format!("unknown object type {t}"))),
        };
        let mut obj = obj;
        if has_attr {
            let a = self.attributes()?;
            obj.set_attrs(a);
        }
        let _ = has_tag;
        Ok(obj)
    }

    /// A pairlist, read in a loop so long ones do not nest deeply.
    fn pairlist(&mut self, mut flags: i32) -> Result<RObj> {
        let mut items = Vec::new();
        loop {
            let ty = (flags & 0xFF) as u8;
            if !matches!(ty, LISTSXP | LANGSXP | CLOSXP | PROMSXP | DOTSXP | ATTRLANGSXP | ATTRLISTSXP) {
                // The end of the list (normally NILVALUE).
                let _ = self.item_with(flags)?;
                break;
            }
            if flags & (1 << 9) != 0 {
                self.attributes()?;
            }
            let tag = if flags & (1 << 10) != 0 {
                match self.item()? {
                    RObj::Sym(s) => Some(s),
                    _ => None,
                }
            } else {
                None
            };
            let value = self.item()?;
            items.push((tag, value));
            flags = self.int()?;
        }
        Ok(RObj::Pairs(items))
    }

    /// A compact or wrapped vector, made into an ordinary one.
    fn altrep(&mut self) -> Result<RObj> {
        let info = self.item()?;
        let keep = std::mem::replace(&mut self.keep, true);
        let state = self.item();
        self.keep = keep;
        let state = state?;
        let attrs = match self.item()? {
            RObj::Pairs(p) => p.into_iter().filter_map(|(t, v)| t.map(|t| (t, v))).collect(),
            _ => Vec::new(),
        };
        let class = match &info {
            RObj::Pairs(p) => match p.first() {
                Some((_, RObj::Sym(s))) => s.clone(),
                _ => String::new(),
            },
            _ => String::new(),
        };
        let first = |s: &RObj| -> RObj {
            match s {
                RObj::Pairs(p) => p.first().map(|(_, v)| v.clone()).unwrap_or(RObj::Null),
                RObj::List(v, _) => v.first().cloned().unwrap_or(RObj::Null),
                other => other.clone(),
            }
        };
        let mut obj = match class.as_str() {
            "compact_intseq" | "compact_realseq" => {
                // The state is (length, first, step).
                let v = match &state {
                    RObj::Real(v, _) => v.clone(),
                    RObj::Int(v, _) => v.iter().map(|&x| x as f64).collect(),
                    _ => return Err(bad("a compact sequence without its length")),
                };
                let (n, first, step) = (v.first().copied().unwrap_or(0.0) as usize, v.get(1).copied().unwrap_or(1.0), v.get(2).copied().unwrap_or(1.0));
                // The length is a few bytes' claim: a sequence there is no room for is refused, not asked for.
                if class == "compact_intseq" {
                    let mut out: Vec<i32> = Vec::new();
                    out.try_reserve_exact(n).map_err(|_| bad("a sequence too long to read"))?;
                    out.extend((0..n).map(|i| (first + step * i as f64) as i32));
                    RObj::Int(out, Vec::new())
                } else {
                    let mut out: Vec<f64> = Vec::new();
                    out.try_reserve_exact(n).map_err(|_| bad("a sequence too long to read"))?;
                    out.extend((0..n).map(|i| first + step * i as f64));
                    RObj::Real(out, Vec::new())
                }
            }
            // Numbers waiting to be turned into strings by as.character.
            "deferred_string" => match first(&state) {
                RObj::Int(v, _) => {
                    let mut b = StringBuilder::with_capacity(v.len(), v.len() * 6);
                    for x in v {
                        if x == NA_INT { b.append_null() } else { b.append_value(x.to_string()) }
                    }
                    RObj::Str(Arc::new(b.finish()), Vec::new())
                }
                RObj::Real(v, _) => {
                    let mut b = StringBuilder::with_capacity(v.len(), v.len() * 8);
                    for x in v {
                        if is_na_real(x) { b.append_null() } else { b.append_value(format_real(x)) }
                    }
                    RObj::Str(Arc::new(b.finish()), Vec::new())
                }
                other => other,
            },
            // wrap_integer, wrap_real, wrap_string and the like: the vector and some metadata.
            _ => first(&state),
        };
        if !attrs.is_empty() {
            obj.set_attrs(attrs);
        }
        if !self.keep {
            let (ty, n, a) = match &obj {
                RObj::Int(v, a) => (INTSXP, v.len(), a.clone()),
                RObj::Lgl(v, a) => (LGLSXP, v.len(), a.clone()),
                RObj::Real(v, a) => (REALSXP, v.len(), a.clone()),
                RObj::Str(v, a) => (STRSXP, v.len(), a.clone()),
                _ => return Ok(obj),
            };
            return Ok(RObj::Skipped(ty, n, a));
        }
        Ok(obj)
    }
}

/// A number as R's as.character would write it, near enough.
fn format_real(x: f64) -> String {
    if x.is_infinite() {
        return if x > 0.0 { "Inf".into() } else { "-Inf".into() };
    }
    if x.is_nan() {
        return "NaN".into();
    }
    let s = format!("{}", x);
    if s.len() <= 15 { s } else { format!("{:.15}", x).trim_end_matches('0').trim_end_matches('.').to_string() }
}

// --- From objects to tables ----------------------------------------------------

/// What a file holds, as a table.
struct Table {
    columns: Vec<(String, RObj)>,
    rows: usize,
    /// Said above the table, e.g. which of several objects is shown.
    note: Option<String>,
}

/// The objects in a file: one for `.rds`, the named ones for `.RData`.
fn objects(path: &Path, keep: bool) -> Result<Vec<(String, RObj)>> {
    let (r, rdata) = open(path)?;
    let mut p = Parser::new(r)?;
    p.keep = keep;
    let top = p.item()?;
    if rdata {
        return match top {
            RObj::Pairs(items) => Ok(items.into_iter().map(|(t, v)| (t.unwrap_or_default(), v)).collect()),
            _ => Err(bad("a workspace without objects")),
        };
    }
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "value".into());
    Ok(vec![(name, top)])
}

fn is_table(o: &RObj) -> bool {
    matches!(o, RObj::List(..)) && o.inherits("data.frame")
}

/// A data frame, matrix or vector as columns.
fn as_table(name: &str, o: RObj) -> Option<Table> {
    if let RObj::List(cols, attrs) = &o {
        if !o.inherits("data.frame") {
            // A named list of vectors of one length reads as a table too.
            let n = cols.first().map(RObj::len)?;
            if !cols.iter().all(|c| c.is_atomic() && c.len() == n) {
                return None;
            }
        }
        let names = o.attr("names").map(RObj::strings).unwrap_or_default();
        let rows = cols.first().map(RObj::len).unwrap_or_else(|| row_count(attrs));
        let columns = cols
            .iter()
            .enumerate()
            .map(|(i, c)| (names.get(i).cloned().flatten().unwrap_or_else(|| format!("V{}", i + 1)), c.clone()))
            .collect();
        return Some(Table { columns, rows, note: None });
    }
    if !o.is_atomic() {
        return None;
    }
    // A matrix: its columns, named from its dimnames.
    if let Some(RObj::Int(dim, _)) = o.attr("dim") {
        let (nr, nc) = (dim.first().copied().unwrap_or(0).max(0) as usize, dim.get(1).copied().unwrap_or(0).max(0) as usize);
        // Dimensions that are not the values' own (a damaged file) are not a matrix: one column, as any vector.
        if dim.len() == 2 && nr.checked_mul(nc) == Some(o.len()) && (nr > 0 || nc <= 1 << 16) {
            let colnames = match o.attr("dimnames") {
                Some(RObj::List(d, _)) => d.get(1).map(RObj::strings).unwrap_or_default(),
                _ => Vec::new(),
            };
            let columns = (0..nc)
                .map(|j| (colnames.get(j).cloned().flatten().unwrap_or_else(|| format!("V{}", j + 1)), slice(&o, j * nr, nr)))
                .collect();
            return Some(Table { columns, rows: nr, note: None });
        }
    }
    let rows = o.len();
    Some(Table { columns: vec![(name.to_string(), o)], rows, note: None })
}

/// Rows of a data frame with no columns: row.names is c(NA, -n) or the names.
fn row_count(attrs: &[(String, RObj)]) -> usize {
    match attrs.iter().find(|(n, _)| n == "row.names").map(|(_, v)| v) {
        Some(RObj::Int(v, _)) if v.len() == 2 && v[0] == NA_INT => v[1].unsigned_abs() as usize,
        Some(o) => o.len(),
        None => 0,
    }
}

/// Part of a matrix's values, keeping its type.
fn slice(o: &RObj, from: usize, n: usize) -> RObj {
    let to = from + n;
    match o {
        RObj::Int(v, _) => RObj::Int(v.get(from..to).unwrap_or_default().to_vec(), Vec::new()),
        RObj::Lgl(v, _) => RObj::Lgl(v.get(from..to).unwrap_or_default().to_vec(), Vec::new()),
        RObj::Real(v, _) => RObj::Real(v.get(from..to).unwrap_or_default().to_vec(), Vec::new()),
        RObj::Str(v, _) => RObj::Str(Arc::new(v.slice(from, n.min(v.len().saturating_sub(from)))), Vec::new()),
        RObj::Cplx(v, _) => RObj::Cplx(v.get(from..to).unwrap_or_default().to_vec(), Vec::new()),
        RObj::Raw(v, _) => RObj::Raw(v.get(from..to).unwrap_or_default().to_vec(), Vec::new()),
        RObj::Skipped(t, _, _) => RObj::Skipped(*t, n, Vec::new()),
        other => other.clone(),
    }
}

/// The table in a file. In a workspace with several, the largest data
/// frame, with a note naming the rest.
fn table(path: &Path, keep: bool) -> Result<Table> {
    let objects = objects(path, keep)?;
    let names: Vec<String> = objects.iter().map(|(n, _)| n.clone()).collect();
    let pick = objects
        .iter()
        .enumerate()
        .filter(|(_, (_, o))| is_table(o))
        .max_by_key(|(_, (_, o))| {
            let rows = match o {
                RObj::List(c, a) => c.first().map(RObj::len).unwrap_or_else(|| row_count(a)),
                _ => 0,
            };
            rows * o.len().max(1)
        })
        .map(|(i, _)| i);
    let several = objects.len() > 1;
    let mut found = None;
    for (i, (name, o)) in objects.into_iter().enumerate() {
        if pick.is_none_or(|p| p == i) {
            if let Some(t) = as_table(&name, o) {
                found = Some((name, t));
                break;
            }
        }
    }
    let Some((shown, mut table)) = found else {
        return Err(Error::Other(t!("error.rNoTable", names = names.join(", "))));
    };
    if several {
        let others: Vec<&str> = names.iter().map(String::as_str).filter(|n| *n != shown).collect();
        table.note = Some(t!("data.rObjects", shown = shown, others = others.join(", ")));
    }
    Ok(table)
}

/// The column type a vector becomes, from its R type and class.
fn kind_of(o: &RObj) -> ColType {
    let class = o.class();
    let has = |c: &str| class.iter().any(|x| x == c);
    let ty = match o {
        RObj::Int(..) => INTSXP,
        RObj::Lgl(..) => LGLSXP,
        RObj::Real(..) => REALSXP,
        RObj::Str(..) => STRSXP,
        RObj::Raw(..) => RAWSXP,
        RObj::Skipped(t, _, _) => *t,
        _ => STRSXP,
    };
    match ty {
        INTSXP if has("factor") => ColType::Text,
        INTSXP | REALSXP if has("Date") => ColType::Date,
        REALSXP if has("POSIXct") => ColType::Timestamp,
        REALSXP if has("integer64") => ColType::Int,
        INTSXP | RAWSXP => ColType::Int,
        REALSXP => ColType::Float,
        LGLSXP => ColType::Bool,
        _ => ColType::Text,
    }
}

/// How R describes a column: its class, or its type.
fn dtype_of(o: &RObj) -> String {
    if let RObj::Other(what) = o {
        return (*what).into();
    }
    if let Some(c) = o.class().first() {
        return c.clone();
    }
    let ty = match o {
        RObj::Int(..) => INTSXP,
        RObj::Lgl(..) => LGLSXP,
        RObj::Real(..) => REALSXP,
        RObj::Str(..) => STRSXP,
        RObj::Cplx(..) => CPLXSXP,
        RObj::Raw(..) => RAWSXP,
        RObj::List(..) => VECSXP,
        RObj::Skipped(t, _, _) => *t,
        _ => NILSXP,
    };
    match ty {
        INTSXP => "integer",
        LGLSXP => "logical",
        REALSXP => "double",
        STRSXP => "character",
        CPLXSXP => "complex",
        RAWSXP => "raw",
        VECSXP => "list",
        _ => "NULL",
    }
    .into()
}

fn label_of(o: &RObj) -> Option<String> {
    o.attr("label").and_then(|l| l.strings().into_iter().next().flatten())
}

/// Rows `from..from + n` of a column, as an Arrow array of its column type.
fn column(o: &RObj, kind: ColType, from: usize, n: usize) -> ArrayRef {
    let to = from + n;
    match (o, kind) {
        (RObj::Int(v, _), ColType::Text) => {
            // A factor: codes into its levels, from 1.
            let levels = o.attr("levels").map(RObj::strings).unwrap_or_default();
            let mut b = StringBuilder::with_capacity(n, n * 8);
            for &c in &v[from..to] {
                match levels.get((c as usize).wrapping_sub(1)).filter(|_| c != NA_INT) {
                    Some(Some(s)) => b.append_value(s),
                    _ => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
        (RObj::Int(v, _), ColType::Date) => {
            Arc::new(Date32Array::from_iter(v[from..to].iter().map(|&x| (x != NA_INT).then_some(x))))
        }
        (RObj::Real(v, _), ColType::Date) => {
            Arc::new(Date32Array::from_iter(v[from..to].iter().map(|&x| x.is_finite().then(|| x.floor() as i32))))
        }
        (RObj::Real(v, _), ColType::Timestamp) => Arc::new(TimestampMicrosecondArray::from_iter(
            v[from..to].iter().map(|&x| x.is_finite().then(|| (x * 1e6).round() as i64)),
        )),
        // bit64's integer64 keeps 64-bit integers in a double's bits; NA is the smallest.
        (RObj::Real(v, _), ColType::Int) => Arc::new(Int64Array::from_iter(v[from..to].iter().map(|&x| {
            let i = x.to_bits() as i64;
            (i != i64::MIN).then_some(i)
        }))),
        (RObj::Int(v, _), _) => Arc::new(Int64Array::from_iter(v[from..to].iter().map(|&x| (x != NA_INT).then_some(x as i64)))),
        (RObj::Raw(v, _), _) => Arc::new(Int64Array::from_iter_values(v[from..to].iter().map(|&x| x as i64))),
        (RObj::Real(v, _), _) => Arc::new(Float64Array::from_iter(v[from..to].iter().map(|&x| (!is_na_real(x)).then_some(x)))),
        (RObj::Lgl(v, _), _) => Arc::new(BooleanArray::from_iter(v[from..to].iter().map(|&x| (x != NA_INT).then_some(x != 0)))),
        (RObj::Str(s, _), _) => Arc::new(s.slice(from, n)),
        (RObj::Cplx(v, _), _) => {
            let mut b = StringBuilder::with_capacity(n, n * 12);
            for &(re, im) in &v[from..to] {
                if is_na_real(re) {
                    b.append_null();
                } else {
                    b.append_value(format!("{}{}{}i", format_real(re), if im < 0.0 { "-" } else { "+" }, format_real(im.abs())));
                }
            }
            Arc::new(b.finish())
        }
        // A list column: each cell says what it holds.
        (RObj::List(items, _), _) => {
            let mut b = StringBuilder::with_capacity(n, n * 8);
            for item in &items[from..to] {
                b.append_value(format!("{}[{}]", dtype_of(item), item.len()));
            }
            Arc::new(b.finish())
        }
        _ => Arc::new(StringArray::from(vec![None::<&str>; n])),
    }
}

// --- What other modules use -----------------------------------------------------

pub fn read(path: &Path) -> Result<DataMeta> {
    let t = table(path, false)?;
    let variables = t
        .columns
        .iter()
        .map(|(name, o)| Variable { name: name.clone(), label: label_of(o), dtype: dtype_of(o) })
        .collect();
    Ok(DataMeta { format: "R".into(), rows: Some(t.rows as u64), label: t.note, variables })
}

/// Read every row into `sink`.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let t = table(path, true)?;
    let kinds: Vec<ColType> = t.columns.iter().map(|(_, o)| kind_of(o)).collect();
    let columns: Vec<(String, ColType)> = t.columns.iter().map(|(n, _)| n.clone()).zip(kinds.iter().copied()).collect();
    sink.columns(&columns)?;
    // Labels come with the rows: reading them apart would read the file twice.
    sink.labels(t.columns.iter().map(|(_, o)| label_of(o)).collect())?;
    if let Some(note) = t.note {
        sink.note(note)?;
    }
    let mut from = 0;
    while from < t.rows {
        let n = BATCH.min(t.rows - from);
        let batch = t
            .columns
            .iter()
            .zip(&kinds)
            .map(|((_, o), k)| {
                // A column shorter than the rest (which R does not allow) is padded.
                if o.len() >= from + n {
                    column(o, *k, from, n)
                } else {
                    arrow_array::new_null_array(&crate::rows::data_type(*k), n)
                }
            })
            .collect();
        sink.batch(batch)?;
        from += n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::{Collect, Value};

    /// A small data frame written by R 4.5 in each compression and version.
    fn sample(name: &str) -> std::path::PathBuf {
        crate::meta::tests::fixture(name)
    }

    #[test]
    fn reads_every_kind_of_column() {
        for f in ["kinds.rds", "kinds_v2.rds", "kinds_xz.rds", "kinds_bz.rds", "kinds_raw.rds", "kinds_tibble.rds", "kinds_dt.rds"] {
            let mut c = Collect::default();
            rows(&sample(f), &mut c).unwrap_or_else(|e| panic!("{f}: {e}"));
            let kinds: Vec<_> = c.columns.iter().map(|c| c.1).collect();
            assert_eq!(
                kinds,
                [ColType::Int, ColType::Float, ColType::Text, ColType::Bool, ColType::Text, ColType::Date, ColType::Timestamp, ColType::Int],
                "{f}"
            );
            assert_eq!(c.rows.len(), 3, "{f}");
            assert_eq!(
                c.rows[0],
                [
                    Value::Int(1),
                    Value::Float(1.5),
                    Value::Text("a".into()),
                    Value::Bool(true),
                    Value::Text("x".into()),
                    Value::Date(18262),
                    Value::Timestamp(1_577_881_800_000_000),
                    Value::Int(9_007_199_254_740_993),
                ],
                "{f}"
            );
            assert!(c.rows[1].iter().all(|v| *v == Value::Null), "{f}: {:?}", c.rows[1]);
            assert_eq!(c.rows[2][2], Value::Text("é".into()), "{f}");
            assert_eq!(c.rows[2][5], Value::Date(-1), "{f}");
        }
    }

    #[test]
    fn lists_variables_with_labels() {
        let m = read(&sample("kinds.rds")).unwrap();
        assert_eq!(m.rows, Some(3));
        let names: Vec<_> = m.variables.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["i", "d", "s", "b", "f", "dt", "tm", "big"]);
        assert_eq!(m.variables[1].label.as_deref(), Some("a labelled double"));
        assert_eq!(m.variables[4].dtype, "factor");
    }

    #[test]
    fn reads_vectors_matrices_and_workspaces() {
        let mut c = Collect::default();
        rows(&sample("vector.rds"), &mut c).unwrap();
        assert_eq!(c.columns, [("vector".to_string(), ColType::Int)]);
        assert_eq!(c.rows.len(), 10);
        assert_eq!(c.rows[9][0], Value::Int(10));

        let mut c = Collect::default();
        rows(&sample("matrix.rds"), &mut c).unwrap();
        let names: Vec<_> = c.columns.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(c.rows[1], [Value::Float(2.0), Value::Float(4.0)]);

        let m = read(&sample("two.RData")).unwrap();
        assert_eq!(m.variables.len(), 3, "the larger data frame, crsp");
        assert!(m.label.as_deref().is_some_and(|n| n.contains("other")), "{:?}", m.label);

        assert!(read(&sample("list.rds")).is_err(), "a list that is not a table");
    }
}

#[cfg(test)]
mod timing {
    /// `cargo test --release rds_parts -- --ignored --nocapture` with FRDS_BENCH_DIR set.
    #[test]
    #[ignore]
    fn rds_parts() {
        let Ok(dir) = std::env::var("FRDS_BENCH_DIR") else { return };
        let path = std::path::Path::new(&dir).join("big.rds");
        let t = std::time::Instant::now();
        let (mut r, _) = super::open(&path).unwrap();
        let n = std::io::copy(&mut r, &mut std::io::sink()).unwrap();
        println!("decompress {} MB: {} ms", n / 1_000_000, t.elapsed().as_millis());
        let t = std::time::Instant::now();
        let o = super::objects(&path, true).unwrap();
        println!("parse: {} ms ({} objects)", t.elapsed().as_millis(), o.len());
        let t = std::time::Instant::now();
        let o = super::objects(&path, false).unwrap();
        println!("skim: {} ms ({} objects)", t.elapsed().as_millis(), o.len());
    }
}
