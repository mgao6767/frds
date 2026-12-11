//! Mines proposals for the lexicon from tasks' confirmed links: words that
//! stand for each other in linked names ("mfg" in one source, "manufacturing"
//! in the other). Writes a knowledge pack of proposals; the bench gate decides
//! which are admitted.
//!
//! cargo run --release --example mine -- out_dir min_links min_tasks task_dir...
//!
//! Each task_dir holds a.csv, b.csv and truth.csv (a_row, b_row).

use frds_match::{name, Table, Values};
use std::collections::{HashMap, HashSet};
use std::path::Path;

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
    Table { label: path.file_stem().unwrap().to_string_lossy().to_string(), columns: headers.into_iter().zip(cols).map(|(h, c)| (h, Values::Text(c))).collect() }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (out, min_links, min_tasks) = (Path::new(&args[1]), args[2].parse::<usize>().unwrap(), args[3].parse::<usize>().unwrap());
    // (short, long) -> (links, tasks)
    let mut found: HashMap<(String, String), (usize, HashSet<usize>)> = HashMap::new();
    let mut word_count: HashMap<String, usize> = HashMap::new();
    for (t, dir) in args[4..].iter().enumerate() {
        let dir = Path::new(dir);
        let (a, b) = (read(&dir.join("a.csv")), read(&dir.join("b.csv")));
        let (Some(na), Some(nb)) = (frds_match::auto::name_column(&a), frds_match::auto::name_column(&b)) else { continue };
        let mut r = csv::Reader::from_path(dir.join("truth.csv")).unwrap();
        for rec in r.records() {
            let rec = rec.unwrap();
            let (i, j) = (rec[0].parse::<f64>().unwrap() as usize, rec[1].parse::<f64>().unwrap() as usize);
            let (Some(x), Some(y)) = (a.columns[na].1.text(i), b.columns[nb].1.text(j)) else { continue };
            let (wx, wy) = (name::read(&x).words, name::read(&y).words);
            for w in wx.iter().chain(&wy) {
                *word_count.entry(w.clone()).or_default() += 1;
            }
            let (sx, sy): (HashSet<&String>, HashSet<&String>) = (wx.iter().collect(), wy.iter().collect());
            let (dx, dy): (Vec<&&String>, Vec<&&String>) = (sx.difference(&sy).collect(), sy.difference(&sx).collect());
            // One word each side differs, and the rest agree: the two stand
            // for each other. The shorter must spell the longer's start, or
            // its letters in order (an abbreviation).
            if dx.len() == 1 && dy.len() == 1 && sx.len() >= 2 {
                let (p, q) = (dx[0].as_str(), dy[0].as_str());
                let (short, long) = if p.len() <= q.len() { (p, q) } else { (q, p) };
                let in_order = {
                    let mut it = long.chars();
                    short.chars().all(|c| it.any(|d| d == c))
                };
                if short.len() >= 2 && short.len() < long.len() && long.starts_with(&short[..1]) && in_order {
                    let e = found.entry((short.to_string(), long.to_string())).or_default();
                    e.0 += 1;
                    e.1.insert(t);
                }
            }
        }
    }
    // A short word kept for one long word only: the one seen most.
    let mut best: HashMap<String, (String, usize, usize)> = HashMap::new();
    for ((s, l), (n, tasks)) in found {
        if n < min_links || tasks.len() < min_tasks {
            continue;
        }
        // Plurals the comparison already meets, and short forms that are
        // words in their own right ("bank", "banco") are left out.
        if l == format!("{s}s") || l == format!("{s}es") || word_count.get(&s).copied().unwrap_or(0) > 3 * n {
            continue;
        }
        let e = best.entry(s).or_insert((l.clone(), 0, 0));
        if n > e.1 {
            *e = (l, n, tasks.len());
        }
    }
    let mut rows: Vec<(String, String, usize, usize)> = best.into_iter().map(|(s, (l, n, t))| (s, l, n, t)).collect();
    rows.sort_by(|x, y| y.2.cmp(&x.2).then(x.0.cmp(&y.0)));
    let dir = out.join("mined");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("manifest.toml"), "id = \"mined\"\nversion = \"1\"\nschema = 1\nkind = \"knowledge\"\nlicence = \"proposals mined from confirmed links\"\ndescription = \"abbreviations proposed by the miner\"\nfiles = [\"lexicon.toml\"]\n").unwrap();
    let entries: Vec<String> = rows.iter().map(|(s, l, n, t)| format!("  [\"{s}\", \"{l}\"], # {n} links, {t} tasks")).collect();
    std::fs::write(dir.join("lexicon.toml"), format!("[abbreviations]\nsource = \"mined from {} tasks' confirmed links\"\nentries = [\n{}\n]\n", args.len() - 4, entries.join("\n"))).unwrap();
    for (s, l, n, t) in rows.iter().take(40) {
        eprintln!("{s} -> {l}: {n} links, {t} tasks");
    }
    eprintln!("{} proposals", rows.len());
}
