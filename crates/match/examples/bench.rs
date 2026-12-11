//! Runs a match from two CSV files, for the bench.
//!
//! cargo run --release --example bench -- a.csv b.csv recipe.json out.csv
//!
//! Each CSV has a `name` column and may have `aliases` (other names, split
//! by "|"); the recipe's fields name the others. Writes
//! one row per link: a's row, b's row, bits, probability, margin.

use frds_match::{run, Recipe, Side, Values};
use std::time::Instant;

fn read(path: &str) -> Side {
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
    let name = headers.iter().position(|h| h == "name").expect("a name column");
    let names = cols[name].iter().map(|v| v.clone().unwrap_or_default()).collect();
    // Other names, if any, in an `aliases` column split by "|".
    let aliases = match headers.iter().position(|h| h == "aliases") {
        Some(k) => cols[k].iter().map(|v| v.as_deref().unwrap_or("").split('|').map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()).collect(),
        None => Vec::new(),
    };
    let columns = headers.into_iter().zip(cols).map(|(h, c)| (h, Values::Text(c))).collect();
    Side { names, aliases, columns }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (a, b) = (read(&args[1]), read(&args[2]));
    let recipe: Recipe = serde_json::from_str(&std::fs::read_to_string(&args[3]).unwrap()).unwrap();
    let t = Instant::now();
    let out = run(&a, &b, &recipe).unwrap();
    eprintln!("{} × {}: {} candidates, {} links in {:.2}s", a.names.len(), b.names.len(), out.candidates, out.links.len(), t.elapsed().as_secs_f64());
    for (f, o, n) in &out.offsets {
        eprintln!("units {f}: 10^{o:.2} from {n} exact names");
    }
    for c in &out.comparisons {
        let w: Vec<String> = c.levels.iter().map(|l| format!("{:+.1}", l.bits)).collect();
        eprintln!("{:>14}: {}", c.label, w.join(" "));
    }
    let mut w = csv::Writer::from_path(&args[4]).unwrap();
    let mut head = vec!["a".to_string(), "b".into(), "bits".into(), "probability".into(), "margin".into()];
    head.extend(out.comparisons.iter().map(|c| c.label.clone()));
    w.write_record(&head).unwrap();
    for l in &out.links {
        let mut row = vec![l.a.to_string(), l.b.to_string(), format!("{:.4}", l.bits), format!("{:.6}", l.probability), l.margin.map_or(String::new(), |m| format!("{m:.3}"))];
        row.extend(l.levels.iter().map(|v| v.map_or(String::new(), |v| v.to_string())));
        w.write_record(&row).unwrap();
    }
}
