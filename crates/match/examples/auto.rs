//! Matches two CSV files using any helper tables beside them, with nothing
//! said about any column: what corresponds and what each helper is are found.
//!
//! cargo run --release --example auto -- dir out.csv [recipe.json]
//!
//! `dir` holds a.csv, b.csv and, if any, helpers/*.csv. The recipe, if given,
//! may turn rules off (`{"rules": {"routes": false}}`). Prints the report,
//! writes one row per link: a's row, b's row, bits, probability, margin.

use frds_match::{auto, Recipe, Table, Values};
use std::path::Path;
use std::time::Instant;

fn read(path: &Path) -> Table {
    let mut r = csv::Reader::from_path(path).expect("read the CSV");
    let headers: Vec<String> = r.headers().unwrap().iter().map(String::from).collect();
    let mut cols: Vec<Vec<Option<String>>> = vec![Vec::new(); headers.len()];
    for rec in r.records() {
        let rec = rec.unwrap();
        for (k, c) in cols.iter_mut().enumerate() {
            let v = rec.get(k).unwrap_or("").trim();
            c.push(if v.is_empty() { None } else { Some(v.to_string()) });
        }
    }
    let label = path.file_stem().unwrap().to_string_lossy().to_string();
    Table { label, columns: headers.into_iter().zip(cols).map(|(h, c)| (h, Values::Text(c))).collect() }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // Knowledge packs in $MATCH_PACKS (a user's legal forms, headers,
    // industries) go over the base pack before the first match.
    if let Ok(dir) = std::env::var("MATCH_PACKS") {
        match frds_match::knowledge::install(Path::new(&dir)) {
            Ok(lines) => lines.iter().for_each(|l| eprintln!("{l}")),
            Err(e) => eprintln!("knowledge packs not used: {e}"),
        }
    }
    let dir = Path::new(&args[1]);
    let mut recipe: Recipe = match args.get(3) {
        Some(p) => serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap(),
        None => Recipe::default(),
    };
    let t = Instant::now();
    let (mut a, mut b) = (read(&dir.join("a.csv")), read(&dir.join("b.csv")));
    a.label = "A".into();
    b.label = "B".into();
    let mut helpers = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("helpers")) {
        let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "csv")).collect();
        paths.sort();
        helpers.extend(paths.iter().map(|p| read(p)));
    }
    // Packs installed in $MATCH_PACKS that apply (a CRSP pack when a table has PERMNOs).
    let mut trusted = Vec::new();
    if let Ok(dir) = std::env::var("MATCH_PACKS") {
        let (lines, memories) = frds_match::knowledge::packs::attach(Path::new(&dir), &a, &b, &mut helpers, &|p| Ok(read(p)));
        for line in lines {
            eprintln!("{line}");
        }
        trusted = memories;
    }
    eprintln!("read in {:.1}s", t.elapsed().as_secs_f64());
    recipe.trusted.extend(trusted);
    let (out, _, _, report) = auto(&a, &b, &helpers, &recipe).unwrap();
    for line in &report {
        eprintln!("{line}");
    }
    eprintln!("{} candidates, {} links in {:.1}s", out.candidates, out.links.len(), t.elapsed().as_secs_f64());
    for c in &out.comparisons {
        let w: Vec<String> = c.levels.iter().map(|l| format!("{:+.1}", l.bits)).collect();
        eprintln!("{:>14}: {}", c.label, w.join(" "));
    }
    let mut w = csv::Writer::from_path(&args[2]).unwrap();
    w.write_record(["a", "b", "bits", "probability", "margin"]).unwrap();
    for l in &out.links {
        w.write_record([l.a.to_string(), l.b.to_string(), format!("{:.4}", l.bits), format!("{:.6}", l.probability), l.margin.map_or(String::new(), |m| format!("{m:.3}"))]).unwrap();
    }
}
