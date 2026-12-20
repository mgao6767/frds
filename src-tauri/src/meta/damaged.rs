//! Damaged files: each reader is given every fixture cut short and with bytes
//! overwritten, and must answer with an error or with what it could read,
//! never stop with a panic. A file half-copied from a server, or still being
//! written by a script, is an everyday thing in a project folder.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use duckdb::Connection;

use super::tests::fixture;

const FIXTURES: &[&str] = &[
    "funda_v114.dta",
    "funda_v117.dta",
    "funda_v118.dta",
    "labels_v114.dta",
    "labels_v118.dta",
    "labels.sav",
    "funda_v119.dta",
    "dates_strl_v117.dta",
    "dates_strl_v119.dta",
    "funda.sas7bdat",
    "funda.sav",
    "funda_long.sav",
    "dates_long.sav",
    "funda_compressed.zsav",
    "kinds.rds",
    "kinds_dt.rds",
    "kinds_tibble.rds",
    "list.rds",
    "matrix.rds",
    "two.RData",
    "prices.feather",
    "prices_plain.feather",
    "crsp.xlsx",
];

/// Read the file's description, and a few pages of rows where the format is read a page at a time.
fn read_all(path: &Path, duck: &Connection) {
    let _ = super::read(path, duck);
    let _ = super::value_labels(path);
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let paged = match ext.as_str() {
        "dta" => super::stata::window(path).ok(),
        "sas7bdat" => super::sas::window(path).ok(),
        "sav" | "zsav" => super::spss::window(path, Box::new(|_| {})).ok().flatten(),
        "feather" | "arrows" => super::feather::window(path).ok(),
        _ => None,
    };
    if let Some(p) = paged {
        for offset in [0, 1, 7, 100, 10_000] {
            let _ = p.window.rows(offset, 50);
        }
    }
}

#[test]
fn damaged_files_give_errors_not_panics() {
    let dir = tempfile::tempdir().unwrap();
    let duck = Connection::open_in_memory().unwrap();
    let mut panics = Vec::new();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let quiet = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    // Arrow streams are made here rather than kept as a fixture.
    let mut files: Vec<(&str, Vec<u8>)> = FIXTURES.iter().map(|&name| (name, std::fs::read(fixture(name)).unwrap())).collect();
    files.push(("made.arrows", super::feather::tests::sample_stream()));
    for (name, whole) in files {
        let path = dir.path().join(name);
        let mut tries: Vec<(String, Vec<u8>)> = Vec::new();
        // Cut short: at the start, through the header, and through the data.
        for cut in (0..whole.len().min(4096)).step_by(127).chain((4096..whole.len()).step_by((whole.len() / 24).max(1))) {
            tries.push((format!("cut at {cut}"), whole[..cut].to_vec()));
        }
        // Bytes overwritten, a few at a time.
        for t in 0..60 {
            let mut b = whole.clone();
            for _ in 0..(1 + t % 4) {
                let at = (next() as usize) % b.len();
                b[at] = (next() & 0xFF) as u8;
            }
            tries.push((format!("bytes changed ({t})"), b));
        }
        for (what, bytes) in tries {
            std::fs::write(&path, &bytes).unwrap();
            if catch_unwind(AssertUnwindSafe(|| read_all(&path, &duck))).is_err() {
                panics.push(format!("{name}: {what}"));
            }
        }
    }
    std::panic::set_hook(quiet);
    assert!(panics.is_empty(), "{} panics:\n{}", panics.len(), panics.join("\n"));
}
