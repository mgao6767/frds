//! One round of review: runs a task with the answers so far and writes the
//! links most in doubt for someone to answer.
//!
//! cargo run --release --example review -- DIR ANSWERS.csv K OUT_DIR
//!
//! DIR holds a.csv, b.csv and, if any, helpers/*.csv. ANSWERS.csv (a_row,
//! b_row, answer as yes or no, drawn as 1 or 0) may be missing. Writes
//! OUT_DIR/review.csv (a_row, b_row, drawn, then A's columns as a.*, B's as
//! b.*) with K links: half drawn at random (drawn = 1: the engine learns
//! from these) and half most in doubt; and OUT_DIR/links.csv (a_row, b_row,
//! bits, probability).

use frds_match::{auto, feedback, Recipe, Table, Values};
use std::path::{Path, PathBuf};

fn read(path: &Path) -> Table {
    let mut r = csv::Reader::from_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let headers: Vec<String> = r.headers().unwrap().iter().map(String::from).collect();
    let mut cols: Vec<Vec<Option<String>>> = vec![Vec::new(); headers.len()];
    for rec in r.records() {
        let rec = rec.unwrap();
        for (k, c) in cols.iter_mut().enumerate() {
            c.push(rec.get(k).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()));
        }
    }
    let label = path.file_stem().unwrap().to_string_lossy().to_string();
    Table { label, columns: headers.into_iter().zip(cols).map(|(h, c)| (h, Values::Text(c))).collect() }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, answers, k, out) = (PathBuf::from(&args[1]), PathBuf::from(&args[2]), args[3].parse::<usize>().expect("K"), PathBuf::from(&args[4]));
    let (mut a, mut b) = (read(&dir.join("a.csv")), read(&dir.join("b.csv")));
    a.label = "A".into();
    b.label = "B".into();
    let mut helpers = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("helpers")) {
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "csv")).collect();
        paths.sort();
        helpers.extend(paths.iter().map(|p| read(p)));
    }
    let mut recipe = Recipe::default();
    if let Ok(mut r) = csv::Reader::from_path(&answers) {
        for rec in r.records().flatten() {
            let (x, y) = (rec[0].trim().parse::<usize>().unwrap(), rec[1].trim().parse::<usize>().unwrap());
            if rec[2].trim().eq_ignore_ascii_case("yes") {
                recipe.confirmed.push((x, y));
            } else {
                recipe.rejected.push((x, y));
            }
            if rec.get(3).is_some_and(|d| d.trim() == "1") {
                recipe.sampled.push((x, y));
            }
        }
    }
    let (o, _, _, _) = auto(&a, &b, &helpers, &recipe).unwrap_or_else(|e| panic!("{e}"));
    std::fs::create_dir_all(&out).unwrap();
    let mut w = csv::Writer::from_path(out.join("links.csv")).unwrap();
    w.write_record(["a_row", "b_row", "bits", "probability"]).unwrap();
    for l in &o.links {
        w.write_record([l.a.to_string(), l.b.to_string(), format!("{:.4}", l.bits), format!("{:.6}", l.probability)]).unwrap();
    }
    w.flush().unwrap();
    let mut w = csv::Writer::from_path(out.join("review.csv")).unwrap();
    let mut head = vec!["a_row".to_string(), "b_row".to_string(), "drawn".to_string()];
    head.extend(a.columns.iter().map(|c| format!("a.{}", c.0)));
    head.extend(b.columns.iter().map(|c| format!("b.{}", c.0)));
    w.write_record(&head).unwrap();
    let round = (recipe.confirmed.len() + recipe.rejected.len()) as u64 / k.max(1) as u64 + 1;
    let mut doubt: Vec<((usize, usize), bool)> = feedback::random(&o.links, &recipe.confirmed, &recipe.rejected, k / 2, round).into_iter().map(|p| (p, true)).collect();
    for p in feedback::doubtful(&o.links, &recipe.confirmed, &recipe.rejected, k) {
        if doubt.len() >= k {
            break;
        }
        if !doubt.iter().any(|q| q.0 .0 == p.0) {
            doubt.push((p, false));
        }
    }
    for &((x, y), drawn) in &doubt {
        let mut row = vec![x.to_string(), y.to_string(), (drawn as u8).to_string()];
        row.extend(a.columns.iter().map(|c| c.1.text(x).unwrap_or_default()));
        row.extend(b.columns.iter().map(|c| c.1.text(y).unwrap_or_default()));
        w.write_record(&row).unwrap();
    }
    w.flush().unwrap();
    println!("{} links; {} to review; {} answers so far", o.links.len(), doubt.len(), recipe.confirmed.len() + recipe.rejected.len());
}
