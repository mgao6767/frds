//! Large delimited files. A scan in the background notes where every
//! 1024th row starts, so a page anywhere is found with one short read, and
//! counts the rows as it goes. Values are shown as they are written in the
//! file.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memchr::{memchr, memchr2};

use super::{read_at, Marks, OnCounted, Page, Window};
use crate::error::Result;

/// How a file is delimited, as DuckDB's sniffer found.
#[derive(Clone, Debug)]
pub struct Dialect {
    pub delim: u8,
    pub quote: Option<u8>,
    /// An escape character other than the quote; a doubled quote always
    /// stands for one quote when there is none.
    pub escape: Option<u8>,
    /// Lines before the header, or before the first row.
    pub skip: u64,
    pub header: bool,
    pub latin1: bool,
}

/// Rows between marks.
const STEP: u64 = 1024;
const CHUNK: usize = 8 << 20;

#[derive(Clone, Copy, PartialEq, Debug)]
enum St {
    Unquoted,
    Quoted,
    /// A quote inside a quoted field: the field ends unless another follows.
    QuoteSeen,
    EscapeSeen,
}

/// Finds where each record starts, following quotes so that a line break
/// inside a quoted value does not end a row. Blank lines are not rows, as
/// in DuckDB.
struct Scanner {
    d: Dialect,
    st: St,
    start: u64,
    /// The byte before the current buffer.
    prev: u8,
}

impl Scanner {
    fn new(d: &Dialect, at: u64) -> Scanner {
        let escape = d.escape.filter(|&e| Some(e) != d.quote);
        Scanner { d: Dialect { escape, ..d.clone() }, st: St::Unquoted, start: at, prev: b'\n' }
    }

    /// Scan `buf`, which starts at `base` in the file, calling `record` with
    /// the start of every record that ends in it.
    fn feed(&mut self, buf: &[u8], base: u64, record: &mut impl FnMut(u64)) {
        let before = |p: usize, prev: u8| if p > 0 { buf[p - 1] } else { prev };
        let mut i = 0;
        while i < buf.len() {
            match self.st {
                St::Unquoted => {
                    let hit = match self.d.quote {
                        Some(q) => memchr2(b'\n', q, &buf[i..]),
                        None => memchr(b'\n', &buf[i..]),
                    };
                    let Some(j) = hit else { break };
                    let p = i + j;
                    let at = base + p as u64;
                    if buf[p] == b'\n' {
                        let len = at - self.start;
                        if !(len == 0 || len == 1 && before(p, self.prev) == b'\r') {
                            record(self.start);
                        }
                        self.start = at + 1;
                    } else if at == self.start || before(p, self.prev) == self.d.delim {
                        self.st = St::Quoted;
                    }
                    i = p + 1;
                }
                St::Quoted => {
                    let q = self.d.quote.unwrap_or(b'"');
                    let hit = match self.d.escape {
                        Some(e) => memchr2(q, e, &buf[i..]),
                        None => memchr(q, &buf[i..]),
                    };
                    let Some(j) = hit else { break };
                    let p = i + j;
                    self.st = match (buf[p] == q, self.d.escape) {
                        (true, None) => St::QuoteSeen,
                        (true, Some(_)) => St::Unquoted,
                        (false, _) => St::EscapeSeen,
                    };
                    i = p + 1;
                }
                St::QuoteSeen => {
                    if Some(buf[i]) == self.d.quote {
                        self.st = St::Quoted;
                        i += 1;
                    } else {
                        self.st = St::Unquoted;
                    }
                }
                St::EscapeSeen => {
                    self.st = St::Quoted;
                    i += 1;
                }
            }
        }
        if let Some(&last) = buf.last() {
            self.prev = last;
        }
    }

    /// The file ended at `end`: a last line without a line break is a row too.
    fn finish(&mut self, end: u64, record: &mut impl FnMut(u64)) {
        let len = end - self.start;
        if !(len == 0 || len == 1 && self.prev == b'\r') {
            record(self.start);
        }
    }
}

/// Where the first record (the header, if there is one) starts.
fn data_start(f: &File, skip: u64) -> Result<u64> {
    let mut at = 0u64;
    let mut left = skip;
    let mut buf = vec![0u8; 1 << 16];
    while left > 0 {
        let n = read_at(f, at, &mut buf)?;
        if n == 0 {
            break;
        }
        let mut i = 0;
        while left > 0 {
            match memchr(b'\n', &buf[i..n]) {
                Some(j) => {
                    i += j + 1;
                    left -= 1;
                }
                None => {
                    i = n;
                    break;
                }
            }
        }
        at += i as u64;
    }
    Ok(at)
}

/// Calls `row` with the start of each data row, from the start of the file
/// or until it returns false.
fn scan(f: &File, d: &Dialect, mut row: impl FnMut(u64, u64) -> bool, limit: Option<u64>) -> Result<()> {
    let start = data_start(f, d.skip)?;
    let mut s = Scanner::new(d, start);
    let mut header = d.header;
    let mut n = 0u64;
    let more = std::cell::Cell::new(true);
    let mut on_record = |at: u64| {
        if std::mem::take(&mut header) {
            return;
        }
        if more.get() {
            more.set(row(n, at));
        }
        n += 1;
    };
    let mut buf = vec![0u8; CHUNK];
    let mut at = start;
    loop {
        let len = read_at(f, at, &mut buf)?;
        s.feed(&buf[..len], at, &mut on_record);
        at += len as u64;
        if len < buf.len() {
            s.finish(at, &mut on_record);
            return Ok(());
        }
        if !more.get() || limit.is_some_and(|l| at - start >= l) {
            return Ok(());
        }
    }
}

pub struct CsvWindow {
    path: PathBuf,
    d: Dialect,
    ncol: usize,
    marks: Arc<Marks<u64>>,
}

impl CsvWindow {
    pub fn new(path: &Path, d: Dialect, ncol: usize, on_counted: OnCounted) -> Result<CsvWindow> {
        let f = File::open(path)?;
        let marks = Marks::new();
        let (m, dialect) = (marks.clone(), d.clone());
        std::thread::spawn(move || {
            let mut pending = Vec::new();
            let mut rows = 0u64;
            let result = scan(
                &f,
                &dialect,
                |i, at| {
                    rows = i + 1;
                    if i % STEP == 0 {
                        pending.push(at);
                        if pending.len() == 256 {
                            m.push(pending.drain(..));
                        }
                    }
                    !m.stopped()
                },
                None,
            );
            m.push(pending);
            // Counted before saying so, so whoever is told finds the count.
            let counted = result.is_ok() && !m.stopped();
            m.finish(result.map(|()| rows));
            if counted {
                on_counted(rows);
            }
        });
        Ok(CsvWindow { path: path.to_path_buf(), d, ncol, marks })
    }

    /// A guess at the number of rows from the first few megabytes, to show
    /// until the scan has counted them.
    pub fn estimate(path: &Path, d: &Dialect) -> Result<u64> {
        let f = File::open(path)?;
        let size = f.metadata()?.len();
        let (mut rows, mut last) = (0u64, 0u64);
        let mut first = None;
        scan(
            &f,
            d,
            |_, at| {
                first.get_or_insert(at);
                rows += 1;
                last = at;
                true
            },
            Some(4 << 20),
        )?;
        let Some(first) = first else { return Ok(0) };
        if rows < 2 {
            return Ok(rows);
        }
        let per_row = (last - first) as f64 / (rows - 1) as f64;
        Ok(((size - first) as f64 / per_row.max(1.0)) as u64)
    }
}

impl Window for CsvWindow {
    fn rows(&self, offset: u64, limit: u64) -> Result<Page> {
        let Some(at) = self.marks.get((offset / STEP) as usize)? else {
            return Ok(Vec::new());
        };
        let f = File::open(&self.path)?;
        let mut size = 1usize << 20;
        loop {
            let mut buf = vec![0u8; size];
            let n = read_at(&f, at, &mut buf)?;
            buf.truncate(n);
            let eof = n < size;
            if let Some(page) = parse(&buf, &self.d, self.ncol, offset % STEP, limit, eof) {
                return Ok(page);
            }
            size *= 2;
        }
    }

    fn count(&self) -> Option<u64> {
        self.marks.total()
    }
}

impl Drop for CsvWindow {
    fn drop(&mut self) {
        self.marks.stop();
    }
}

fn decode(b: &[u8], latin1: bool) -> String {
    match (latin1, std::str::from_utf8(b)) {
        (false, Ok(s)) => s.to_string(),
        _ => b.iter().map(|&c| c as char).collect(),
    }
}

/// Records `skip..skip+take` of `buf`, split into values; `None` when the
/// buffer ends first and more of the file is needed.
fn parse(buf: &[u8], d: &Dialect, ncol: usize, skip: u64, take: u64, eof: bool) -> Option<Page> {
    let q = d.quote;
    let escape = d.escape.filter(|&e| Some(e) != q);
    let mut out = Vec::new();
    let mut seen = 0u64;
    let mut fields: Vec<Option<String>> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut raw = 0usize; // bytes taken by the current field
    let mut st = St::Unquoted;
    let end_field = |cur: &mut Vec<u8>, fields: &mut Vec<Option<String>>, last: bool| {
        if last && cur.last() == Some(&b'\r') {
            cur.pop();
        }
        fields.push(if cur.is_empty() { None } else { Some(decode(cur, d.latin1)) });
        cur.clear();
    };
    let mut i = 0;
    while i < buf.len() {
        let c = buf[i];
        i += 1;
        match st {
            St::Unquoted => {
                if c == b'\n' {
                    let blank = fields.is_empty() && (raw == 0 || raw == 1 && cur == b"\r");
                    if !blank {
                        end_field(&mut cur, &mut fields, true);
                        if seen >= skip {
                            fields.resize(ncol, None);
                            out.push(std::mem::take(&mut fields));
                            if out.len() as u64 >= take {
                                return Some(out);
                            }
                        }
                        seen += 1;
                    }
                    fields.clear();
                    cur.clear();
                    raw = 0;
                } else if c == d.delim {
                    end_field(&mut cur, &mut fields, false);
                    raw = 0;
                } else if Some(c) == q && raw == 0 {
                    st = St::Quoted;
                    raw += 1;
                } else {
                    cur.push(c);
                    raw += 1;
                }
            }
            St::Quoted => {
                raw += 1;
                if Some(c) == escape {
                    st = St::EscapeSeen;
                } else if Some(c) == q {
                    st = if escape.is_some() { St::Unquoted } else { St::QuoteSeen };
                } else {
                    cur.push(c);
                }
            }
            St::QuoteSeen => {
                if Some(c) == q {
                    cur.push(c);
                    raw += 1;
                    st = St::Quoted;
                } else {
                    st = St::Unquoted;
                    i -= 1;
                }
            }
            St::EscapeSeen => {
                cur.push(c);
                raw += 1;
                st = St::Quoted;
            }
        }
    }
    if !eof {
        return None;
    }
    let blank = fields.is_empty() && (raw == 0 || raw == 1 && cur == b"\r");
    if !blank && seen >= skip && (out.len() as u64) < take {
        end_field(&mut cur, &mut fields, true);
        fields.resize(ncol, None);
        out.push(fields);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dialect() -> Dialect {
        Dialect { delim: b',', quote: Some(b'"'), escape: None, skip: 0, header: true, latin1: false }
    }

    fn starts(text: &str, d: &Dialect) -> Vec<u64> {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("x.csv");
        std::fs::write(&p, text).unwrap();
        let mut out = Vec::new();
        scan(&File::open(&p).unwrap(), d, |_, at| {
            out.push(at);
            true
        }, None)
        .unwrap();
        out
    }

    #[test]
    fn finds_rows_as_duckdb_does() {
        // Blank lines are skipped, quoted line breaks stay in their value,
        // a quote inside a value is just a character.
        let text = "a,b\n1,x\n\n2,\"y\nz\"\n\r\n3,\n4,\"\"\n5,a\"b\n6,\"q\"\"\nr\"\r\n7,end";
        let at = starts(text, &dialect());
        let rows: Vec<&str> = at.iter().map(|&a| text[a as usize..].lines().next().unwrap()).collect();
        assert_eq!(rows, ["1,x", "2,\"y", "3,", "4,\"\"", "5,a\"b", "6,\"q\"\"", "7,end"]);
        let page = parse(&text.as_bytes()[at[0] as usize..], &dialect(), 2, 1, 10, true).unwrap();
        let s = |v: &str| Some(v.to_string());
        assert_eq!(
            page,
            [
                vec![s("2"), s("y\nz")],
                vec![s("3"), None],
                vec![s("4"), None],
                vec![s("5"), s("a\"b")],
                vec![s("6"), s("q\"\nr")],
                vec![s("7"), s("end")],
            ]
        );
        // A page cut short by the buffer asks for more.
        assert!(parse(&text.as_bytes()[at[0] as usize..20], &dialect(), 2, 0, 10, false).is_none());
    }

    #[test]
    fn skips_lines_before_the_header_and_reads_escapes() {
        let d = Dialect { delim: b';', quote: Some(b'"'), escape: Some(b'\\'), skip: 2, header: true, latin1: false };
        let text = "junk \"line\nmore\na;b\n1;\"x\\\"y\"\n2;z";
        let at = starts(text, &d);
        assert_eq!(at.len(), 2);
        let page = parse(&text.as_bytes()[at[0] as usize..], &d, 2, 0, 5, true).unwrap();
        assert_eq!(page[0], [Some("1".to_string()), Some("x\"y".to_string())]);
        assert_eq!(page[1], [Some("2".to_string()), Some("z".to_string())]);
    }

    #[test]
    fn pages_anywhere_in_a_large_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("big.csv");
        let mut text = String::from("i,s\n");
        for i in 0..50_000 {
            text.push_str(&format!("{i},\"v\n{i}\"\n"));
        }
        std::fs::write(&p, &text).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let w = CsvWindow::new(&p, dialect(), 2, Box::new(move |n| tx.send(n).unwrap())).unwrap();
        let page = w.rows(40_000, 3).unwrap();
        assert_eq!(page[0][0].as_deref(), Some("40000"));
        assert_eq!(page[2][1].as_deref(), Some("v\n40002"));
        assert_eq!(rx.recv().unwrap(), 50_000);
        assert_eq!(w.count(), Some(50_000));
        assert_eq!(w.rows(49_999, 10).unwrap().len(), 1);
        assert!(w.rows(50_000, 10).unwrap().is_empty());
        let guess = CsvWindow::estimate(&p, &dialect()).unwrap();
        assert!((45_000..55_000).contains(&guess), "{guess}");
    }
}
