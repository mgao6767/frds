//! Large files, shown a page of rows at a time from where they lie on disk
//! instead of being loaded first.
//!
//! Each format finds the rows of a page by position: fixed-width records by
//! arithmetic, the others through marks that a scan in the background
//! records as it goes. Only the bytes of the rows asked for are read, with
//! positioned reads rather than a memory map, so that a failing disk or
//! network share gives an error instead of stopping the app, and the file
//! stays free for other programs to replace.

pub mod csv;
pub mod sql;

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::error::{Error, Result};
use crate::rows::{ColType, Sink, Value};

/// Rows rendered as text, as the grid shows them.
pub type Page = Vec<Vec<Option<String>>>;

/// Called once with the number of rows when a scan has counted them.
pub type OnCounted = Box<dyn FnOnce(u64) + Send>;

/// A file opened to be read a page at a time.
pub struct Paged {
    pub columns: Vec<(String, ColType)>,
    /// The number of rows, when the file's header gives it.
    pub rows: Option<u64>,
    pub window: Box<dyn Window>,
}

/// Rows of a file that is not loaded.
pub trait Window: Send + Sync {
    /// Rows `offset..offset+limit`, fewer at the end of the file.
    fn rows(&self, offset: u64, limit: u64) -> Result<Page>;
    /// The number of rows, once known.
    fn count(&self) -> Option<u64>;
    /// Rows `offset..offset+limit` as values, into `sink` (`columns` first),
    /// if the file can find them now without reading what comes before:
    /// false when it cannot, and nothing was sent.
    fn values(&self, _offset: u64, _limit: u64, _sink: &mut dyn Sink) -> Result<bool> {
        Ok(false)
    }
}

/// Fill `buf` from `offset`, returning how much was read: less than asked
/// only at the end of the file.
pub fn read_at(f: &File, mut offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(f, &mut buf[done..], offset);
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::read_at(f, &mut buf[done..], offset);
        match r {
            Ok(0) => break,
            Ok(n) => {
                done += n;
                offset += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// `len` bytes from `offset`, which must all be there. A length read from a
/// damaged file can be anything: it is checked against the file before any
/// memory is set aside for it.
pub fn bytes_at(f: &File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let size = f.metadata()?.len();
    if offset.checked_add(len as u64).is_none_or(|end| end > size) {
        return Err(Error::Other("the file ended early".into()));
    }
    let mut buf = vec![0; len];
    if read_at(f, offset, &mut buf)? < len {
        return Err(Error::Other("the file ended early".into()));
    }
    Ok(buf)
}

/// A value as DuckDB shows it when cast to text, so a page read here looks
/// the same as one of a loaded file.
pub fn text(v: &Value) -> Option<String> {
    Some(match v {
        Value::Null => return None,
        Value::Int(i) => i.to_string(),
        Value::Float(f) => double(*f),
        Value::Text(s) => s.clone(),
        Value::Date(d) => date(*d as i64),
        Value::Timestamp(t) => timestamp(*t),
        Value::Bool(b) => b.to_string(),
    })
}

/// The shortest text that reads back as `v`, with DuckDB's exponents
/// (`1e+16`, `1e-07`).
pub fn double(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.into();
    }
    let s = format!("{v:?}");
    match s.split_once('e') {
        None => s,
        Some((m, e)) => {
            let (sign, digits) = e.strip_prefix('-').map_or(("+", e), |d| ("-", d));
            format!("{m}e{sign}{digits:0>2}")
        }
    }
}

/// Year, month and day of a count of days since 1970-01-01 (Howard Hinnant's civil_from_days): the one place
/// frds works a date out of a day count.
pub(crate) fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

pub fn date(days: i64) -> String {
    let (y, m, d) = civil(days);
    if y <= 0 {
        format!("{:04}-{m:02}-{d:02} (BC)", 1 - y)
    } else {
        format!("{y:04}-{m:02}-{d:02}")
    }
}

pub fn timestamp(micros: i64) -> String {
    let secs = micros.div_euclid(1_000_000);
    let frac = micros.rem_euclid(1_000_000);
    let tod = secs.rem_euclid(86_400);
    let mut s = format!("{} {:02}:{:02}:{:02}", date(secs.div_euclid(86_400)), tod / 3600, tod / 60 % 60, tod % 60);
    if frac > 0 {
        s.push_str(format!(".{frac:06}").trim_end_matches('0'));
    }
    s
}

/// Keeps the rows a reader gives as text.
#[derive(Default)]
pub struct Texts(pub Page);

impl Sink for Texts {
    fn columns(&mut self, _: &[(String, ColType)]) -> Result<()> {
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        self.0.push(values.iter().map(text).collect());
        Ok(())
    }
}

/// Positions a background scan records as it goes through a file, so that
/// a page can be found without reading what comes before it.
pub struct Marks<T> {
    state: Mutex<MarkState<T>>,
    grew: Condvar,
    stop: AtomicBool,
}

struct MarkState<T> {
    marks: Vec<T>,
    /// The number of rows, once the scan has reached the end.
    total: Option<u64>,
    error: Option<String>,
}

impl<T: Clone> Marks<T> {
    pub fn new() -> Arc<Marks<T>> {
        Arc::new(Marks { state: Mutex::new(MarkState { marks: Vec::new(), total: None, error: None }), grew: Condvar::new(), stop: AtomicBool::new(false) })
    }

    pub fn push(&self, new: impl IntoIterator<Item = T>) {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).marks.extend(new);
        self.grew.notify_all();
    }

    pub fn finish(&self, total: Result<u64>) {
        let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match total {
            Ok(n) => s.total = Some(n),
            Err(e) => s.error = Some(e.to_string()),
        }
        drop(s);
        self.grew.notify_all();
    }

    /// Whether whoever reads the marks has gone, so the scan can end.
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        self.grew.notify_all();
    }

    pub fn total(&self) -> Option<u64> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).total
    }

    /// Mark `i`, waiting for the scan to reach it; `None` past the end.
    pub fn get(&self, i: usize) -> Result<Option<T>> {
        let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(m) = s.marks.get(i) {
                return Ok(Some(m.clone()));
            }
            if let Some(e) = &s.error {
                return Err(Error::Other(e.clone()));
            }
            if s.total.is_some() || self.stopped() {
                return Ok(None);
            }
            s = self.grew.wait(s).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// The last mark for which `before` holds, waiting until the scan has
    /// passed it.
    /// As `last_where`, but without waiting: None while the scan has not
    /// yet gone past.
    pub fn found_where(&self, before: impl Fn(&T) -> bool) -> Option<Option<T>> {
        let s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = s.marks.partition_point(&before);
        (n < s.marks.len() || s.total.is_some()).then(|| n.checked_sub(1).map(|i| s.marks[i].clone()))
    }

    pub fn last_where(&self, before: impl Fn(&T) -> bool) -> Result<Option<T>> {
        let mut s = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            let n = s.marks.partition_point(&before);
            if n < s.marks.len() || s.total.is_some() || self.stopped() {
                return Ok(n.checked_sub(1).map(|i| s.marks[i].clone()));
            }
            if let Some(e) = &s.error {
                return Err(Error::Other(e.clone()));
            }
            s = self.grew.wait(s).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::meta::{feather, sas, spss, stata};
    use std::path::Path;

    type Rows = fn(&Path, &mut dyn Sink) -> Result<()>;
    type Open = fn(&Path) -> Result<Paged>;

    fn spss_window(p: &Path) -> Result<Paged> {
        Ok(spss::window(p, Box::new(|_| {}))?.unwrap())
    }

    /// Keeps the rows of some ranges of a full read.
    struct Pick(Vec<(u64, u64)>, u64, Vec<Page>);

    impl Sink for Pick {
        fn columns(&mut self, _: &[(String, ColType)]) -> Result<()> {
            Ok(())
        }
        fn row(&mut self, values: &[Value]) -> Result<()> {
            for (k, &(from, n)) in self.0.iter().enumerate() {
                if (from..from + n).contains(&self.1) {
                    self.2[k].push(values.iter().map(text).collect());
                }
            }
            self.1 += 1;
            Ok(())
        }
    }

    /// For the large files in FRDS_BENCH_DIR: time opening a window and
    /// reading pages, and check the pages against a full read.
    #[test]
    #[ignore]
    fn bench_windows() {
        let Ok(dir) = std::env::var("FRDS_BENCH_DIR") else { return };
        for e in std::fs::read_dir(dir).unwrap() {
            let path = e.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let ext = path.extension().map(|x| x.to_string_lossy().to_lowercase()).unwrap_or_default();
            let (rows, open): (Rows, Open) = match ext.as_str() {
                "dta" => (stata::rows, stata::window),
                "sas7bdat" | "xpt" => (sas::rows, sas::window),
                "sav" => (spss::rows, spss_window),
                "feather" => (feather::rows, feather::window),
                _ => continue,
            };
            let t = std::time::Instant::now();
            let Paged { rows: guess, window: w, .. } = open(&path).unwrap();
            let opened = t.elapsed();
            let t = std::time::Instant::now();
            let first = w.rows(0, 200).unwrap();
            let first_ms = t.elapsed();
            let n = loop {
                if let Some(n) = w.count() {
                    break n;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            };
            let counted = t.elapsed();
            let ranges = vec![(0, 200), (n / 2 + 7, 200), (n - 150, 200)];
            let mut times = Vec::new();
            let mut pages = Vec::new();
            for &(at, k) in &ranges {
                let t = std::time::Instant::now();
                pages.push(w.rows(at, k).unwrap());
                times.push(t.elapsed().as_micros());
            }
            let mut pick = Pick(ranges.clone(), 0, vec![Vec::new(); ranges.len()]);
            rows(&path, &mut pick).unwrap();
            assert_eq!(pages, pick.2, "{name}");
            assert_eq!(first, pick.2[0], "{name}");
            println!(
                "{name:<16} open {:>5} ms  first page {:>4} ms  counted {n} (header said {guess:?}) by {:>5} ms  pages {:?} us",
                opened.as_millis(),
                first_ms.as_millis(),
                counted.as_millis(),
                times
            );
        }
    }

    #[test]
    fn pages_match_a_full_read() {
        let cases: &[(&str, Rows, Open)] = &[
            ("funda_v114.dta", stata::rows, stata::window),
            ("funda_v117.dta", stata::rows, stata::window),
            ("funda_v119.dta", stata::rows, stata::window),
            ("dates_strl_v117.dta", stata::rows, stata::window),
            ("dates_strl_v119.dta", stata::rows, stata::window),
            ("funda.sas7bdat", sas::rows, sas::window),
            ("funda.xpt", sas::rows, sas::window),
            ("funda_v5.xpt", sas::rows, sas::window),
            ("funda.sav", spss::rows, spss_window),
            ("funda_long.sav", spss::rows, spss_window),
            ("dates_long.sav", spss::rows, spss_window),
            ("prices.feather", feather::rows, feather::window),
            ("prices_plain.feather", feather::rows, feather::window),
            ("prices_zstd.feather", feather::rows, feather::window),
        ];
        for (name, rows, open) in cases {
            let path = fixture(name);
            let mut c = crate::rows::Collect::default();
            rows(&path, &mut c).unwrap();
            let mut all = Texts::default();
            for r in &c.rows {
                all.row(r).unwrap();
            }
            let Paged { columns, window: w, .. } = open(&path).unwrap();
            assert_eq!(columns, c.columns, "{name}");
            let n = all.0.len() as u64;
            for at in 0..=n {
                for limit in [1, 2, 100] {
                    let end = (at + limit).min(n) as usize;
                    assert_eq!(w.rows(at, limit).unwrap(), all.0[at as usize..end], "{name} at {at}, {limit}");
                }
            }
            assert_eq!(w.count(), Some(n), "{name}");
            // Values from a row, where the format can find it directly, are the rows' own.
            for (at, limit) in [(0, 3), (n / 2, 5), (n.saturating_sub(2), 10)] {
                let mut got = crate::rows::Collect::default();
                let sent = w.values(at, limit, &mut got).unwrap();
                if *name == "funda.sas7bdat" {
                    assert!(sent, "an uncompressed SAS file finds any row at once");
                }
                if sent {
                    let end = (at + limit).min(n) as usize;
                    assert_eq!(got.columns, c.columns, "{name}");
                    assert_eq!(got.rows, c.rows[at as usize..end], "{name} values at {at}");
                }
            }
        }
    }

    #[test]
    fn renders_values_as_duckdb_does() {
        let cases = [
            (2.0, "2.0"),
            (0.1, "0.1"),
            (1e20, "1e+20"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-7, "1e-07"),
            (0.0001, "0.0001"),
            (123456789012.5, "123456789012.5"),
            (1.5e300, "1.5e+300"),
            (0.1f32 as f64, "0.10000000149011612"),
            (12345678901234567890.0, "1.2345678901234567e+19"),
        ];
        for (v, s) in cases {
            assert_eq!(double(v), s);
        }
        assert_eq!(date(0), "1970-01-01");
        assert_eq!(date(-1), "1969-12-31");
        assert_eq!(date(18262), "2020-01-01");
        assert_eq!(date(-719_162), "0001-01-01");
        assert_eq!(timestamp(1_577_881_800_500_000), "2020-01-01 12:30:00.5");
        assert_eq!(timestamp(1_577_836_800_000_123), "2020-01-01 00:00:00.000123");
        assert_eq!(timestamp(-1), "1969-12-31 23:59:59.999999");
    }
}
