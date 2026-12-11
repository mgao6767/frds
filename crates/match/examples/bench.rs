//! Runs a match from two CSV files, for the bench.
//!
//! cargo run --release --example bench -- a.csv b.csv recipe.json out.csv
//!
//! Each CSV has a `name` column and may have `aliases` (other names, split
//! by "|", each perhaps dated as "name@1995/2003"); the recipe's fields name
//! the others. Writes one row per link: a's row, b's row, bits, probability,
//! margin.
//!
//! Helpers, if any, sit beside a.csv: `links.csv` (a, b, sure: rows given as
//! the same firm), and a route in `route/` (h.csv, recipe.json, parents.csv
//! with from, to, share, period; to_b.csv with from, to, period; when.txt
//! naming A's column of years).

use frds_match::{route, run_with, Alias, Edge, Given, Links, Recipe, Route, Side, Values};
use std::path::Path;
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
    let names: Vec<String> = cols[name].iter().map(|v| v.clone().unwrap_or_default()).collect();
    let names_len = names.len();
    // Other names, if any, in an `aliases` column split by "|"; a group's
    // names (a parent's) in `group`.
    let list = |col: &str, group: bool| -> Vec<Vec<Alias>> {
        match headers.iter().position(|h| h == col) {
        Some(k) => cols[k]
            .iter()
            .map(|v| {
                v.as_deref()
                    .unwrap_or("")
                    .split('|')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| match s.rsplit_once('@') {
                        Some((n, p)) if p.chars().next().is_some_and(|c| c.is_ascii_digit()) => Alias { name: n.trim().to_string(), period: Some(p.to_string()), group },
                        _ => Alias { group, ..Alias::from(s) },
                    })
                    .collect()
            })
            .collect(),
        None => vec![Vec::new(); names_len],
        }
    };
    let mut aliases = list("aliases", false);
    for (v, g) in aliases.iter_mut().zip(list("group", true)) {
        v.extend(g);
    }
    let columns = headers.into_iter().zip(cols).map(|(h, c)| (h, Values::Text(c))).collect();
    Side { names, aliases, columns }
}

fn rows(path: &Path) -> Vec<csv::StringRecord> {
    csv::Reader::from_path(path).expect("read the CSV").records().map(|r| r.unwrap()).collect()
}

fn edges(path: &Path, dated: usize) -> Vec<Edge> {
    rows(path)
        .iter()
        .map(|r| Edge {
            from: r[0].parse().unwrap(),
            to: r[1].parse().unwrap(),
            share: if dated == 3 { r[2].parse().unwrap_or(0.0) } else { 0.0 },
            period: Some(r[dated].to_string()).filter(|s| !s.is_empty()),
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (a, b) = (read(&args[1]), read(&args[2]));
    let recipe: Recipe = serde_json::from_str(&std::fs::read_to_string(&args[3]).unwrap()).unwrap();
    let dir = Path::new(&args[1]).parent().unwrap();
    let t = Instant::now();
    let mut given = Vec::new();
    if dir.join("links.csv").exists() {
        let pairs = rows(&dir.join("links.csv")).iter().map(|r| Given { a: r[0].parse().unwrap(), b: r[1].parse().unwrap(), sure: &r[2] == "1" }).collect();
        given.push(Links { label: "link table".into(), pairs });
    }
    let rd = dir.join("route");
    if rd.exists() && std::env::var("NO_ROUTE").is_err() {
        let r = Route {
            label: "route".into(),
            entities: read(rd.join("h.csv").to_str().unwrap()),
            recipe: serde_json::from_str(&std::fs::read_to_string(rd.join("recipe.json")).unwrap()).unwrap(),
            parents: edges(&rd.join("parents.csv"), 3),
            to_b: edges(&rd.join("to_b.csv"), 2),
            when: std::fs::read_to_string(rd.join("when.txt")).unwrap().trim().to_string(),
        };
        let (links, reached) = route(&a, &r).unwrap();
        eprintln!("route: {} matched, {} reached B, {} surely; {} pairs in {:.1}s", reached.matched, reached.reached, reached.sure, links.pairs.len(), t.elapsed().as_secs_f64());
        if let Ok(p) = std::env::var("ROUTE_H") {
            let o = frds_match::run(&a, &r.entities, &r.recipe).unwrap();
            let mut w = csv::Writer::from_path(p).unwrap();
            w.write_record(["a", "h", "probability"]).unwrap();
            for l in &o.links {
                w.write_record([l.a.to_string(), l.b.to_string(), format!("{:.4}", l.probability)]).unwrap();
            }
        }
        if let Ok(p) = std::env::var("ROUTE_OUT") {
            let mut w = csv::Writer::from_path(p).unwrap();
            w.write_record(["a", "b", "sure"]).unwrap();
            for g in &links.pairs {
                w.write_record([g.a.to_string(), g.b.to_string(), (g.sure as u8).to_string()]).unwrap();
            }
        }
        given.push(links);
    }
    let out = run_with(&a, &b, &recipe, &given).unwrap();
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
