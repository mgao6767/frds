//! Runs the bench suite and, given a saved run, says whether anything fell.
//!
//! cargo run --release --example suite -- [--save NAME] [--against NAME] [--only a,b]
//!
//! Tasks are listed in `bench/suite.toml` (public) and, if present, in
//! `$MATCH_BENCH_DIR/suite.local.toml` (tasks on data that cannot be shared).
//! Each task is a folder under `$MATCH_BENCH_DIR` holding a.csv, b.csv,
//! truth.csv (a_row, b_row) and, if any, helpers/*.csv. Saved runs go to
//! `$MATCH_BENCH_DIR/results/NAME.json`. Packs in `$MATCH_PACKS`, if set, are
//! attached where they apply.
//!
//! Scores: for `rank` tasks (each record of A has its firm in B), the share
//! whose best link is right, average precision, and the share linked at 90%
//! and 95% precision; for `pairs` tasks, F1 of the links at probability 0.5
//! and the best F1 over cut-offs.

use frds_match::{auto, Link, Recipe, Table, Values};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Deserialize)]
struct Suite {
    #[serde(default)]
    task: Vec<Task>,
}

#[derive(Deserialize, Clone)]
struct Task {
    name: String,
    dir: String,
    /// "rank" or "pairs".
    metric: String,
    /// A recipe as JSON, if the task needs one.
    #[serde(default)]
    recipe: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Default)]
struct Score {
    n: usize,
    /// rank: the share right; pairs: best F1.
    main: f64,
    ap: f64,
    r90: f64,
    r95: f64,
    f1: f64,
    seconds: f64,
}

fn read(path: &Path) -> Table {
    let mut r = csv::Reader::from_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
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

fn truth(path: &Path) -> HashMap<usize, HashSet<usize>> {
    let mut r = csv::Reader::from_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut t: HashMap<usize, HashSet<usize>> = HashMap::new();
    for rec in r.records() {
        let rec = rec.unwrap();
        let (a, b) = (rec[0].trim().parse::<f64>().unwrap() as usize, rec[1].trim().parse::<f64>().unwrap() as usize);
        t.entry(a).or_default().insert(b);
    }
    t
}

/// Each record's best link, ranked, scored against the truth.
fn rank(links: &[Link], t: &HashMap<usize, HashSet<usize>>) -> Score {
    let mut best: HashMap<usize, &Link> = HashMap::new();
    for l in links.iter().filter(|l| t.contains_key(&l.a)) {
        let e = best.entry(l.a).or_insert(l);
        if l.bits > e.bits || (l.bits == e.bits && l.b < e.b) {
            *e = l;
        }
    }
    let mut v: Vec<&&Link> = best.values().collect();
    v.sort_by(|x, y| y.bits.total_cmp(&x.bits).then(x.a.cmp(&y.a)));
    let n = t.len();
    let (mut right, mut ap) = (0usize, 0.0);
    let (mut r90, mut r95) = (0usize, 0usize);
    for (k, l) in v.iter().enumerate() {
        if t[&l.a].contains(&l.b) {
            right += 1;
            ap += right as f64 / (k + 1) as f64;
        }
        let p = right as f64 / (k + 1) as f64;
        if p >= 0.9 {
            r90 = r90.max(right);
        }
        if p >= 0.95 {
            r95 = r95.max(right);
        }
    }
    let nf = n.max(1) as f64;
    Score { n, main: right as f64 / nf, ap: ap / nf, r90: r90 as f64 / nf, r95: r95 as f64 / nf, ..Default::default() }
}

/// Every link as a pair, scored against the truth.
fn pairs(links: &[Link], t: &HashMap<usize, HashSet<usize>>) -> Score {
    let n: usize = t.values().map(HashSet::len).sum();
    let mut v: Vec<&Link> = links.iter().collect();
    v.sort_by(|x, y| y.probability.total_cmp(&x.probability).then(x.a.cmp(&y.a)).then(x.b.cmp(&y.b)));
    let (mut tp, mut best, mut at_half) = (0usize, 0.0f64, 0.0);
    for (k, l) in v.iter().enumerate() {
        tp += t.get(&l.a).is_some_and(|s| s.contains(&l.b)) as usize;
        let f = 2.0 * tp as f64 / (k + 1 + n) as f64;
        best = best.max(f);
        if l.probability >= 0.5 {
            at_half = f;
        }
    }
    Score { n, main: best, ap: at_half, f1: at_half, ..Default::default() }
}

fn run(root: &Path, task: &Task) -> Score {
    let dir = root.join(&task.dir);
    let t0 = Instant::now();
    let (mut a, mut b) = (read(&dir.join("a.csv")), read(&dir.join("b.csv")));
    a.label = "A".into();
    b.label = "B".into();
    let mut helpers = Vec::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("helpers")) {
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "csv")).collect();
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
    let mut recipe: Recipe = task.recipe.as_deref().map(|r| serde_json::from_str(r).expect("the task's recipe reads")).unwrap_or_default();
    recipe.trusted.extend(trusted);
    let (out, _, _, _) = auto(&a, &b, &helpers, &recipe).unwrap_or_else(|e| panic!("{}: {e}", task.name));
    let t = truth(&dir.join("truth.csv"));
    let mut s = if task.metric == "pairs" { pairs(&out.links, &t) } else { rank(&out.links, &t) };
    s.seconds = t0.elapsed().as_secs_f64();
    s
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
    let flag = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let root = PathBuf::from(std::env::var("MATCH_BENCH_DIR").expect("set MATCH_BENCH_DIR to the folder of bench tasks"));
    let mut tasks: Vec<Task> = Vec::new();
    for file in [Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/suite.toml"), root.join("suite.local.toml")] {
        if let Ok(text) = std::fs::read_to_string(&file) {
            let s: Suite = toml::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            tasks.extend(s.task);
        }
    }
    if let Some(only) = flag("--only") {
        let keep: HashSet<&str> = only.split(',').collect();
        tasks.retain(|t| keep.contains(t.name.as_str()));
    }
    let against: Option<BTreeMap<String, Score>> = flag("--against").map(|n| serde_json::from_str(&std::fs::read_to_string(root.join("results").join(format!("{n}.json"))).expect("the saved run reads")).unwrap());
    let mut now: BTreeMap<String, Score> = BTreeMap::new();
    let mut fell = Vec::new();
    // main: share right (rank) or best F1 (pairs); AP/F1: average precision
    // (rank) or F1 at probability 0.5 (pairs).
    println!("{:<16} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}   change", "task", "n", "main", "AP/F1", "R@90", "R@95", "secs");
    for task in &tasks {
        if !root.join(&task.dir).join("truth.csv").exists() {
            println!("{:<16} (not on this machine)", task.name);
            continue;
        }
        let s = run(&root, task);
        let mut change = String::new();
        if let Some(old) = against.as_ref().and_then(|m| m.get(&task.name)) {
            // A fall counts when it is beyond two standard errors of a share.
            let se = |p: f64| (p * (1.0 - p) / s.n.max(1) as f64).sqrt();
            let mut parts = Vec::new();
            for (what, x, y) in [("main", s.main, old.main), ("AP/F1", s.ap, old.ap), ("R@90", s.r90, old.r90), ("R@95", s.r95, old.r95)] {
                if (x - y).abs() >= 0.0005 {
                    let mark = if y - x > 2.0 * se(y).max(0.002) { "  FELL" } else { "" };
                    if !mark.is_empty() {
                        fell.push(format!("{} {what}", task.name));
                    }
                    parts.push(format!("{what} {:+.3}{mark}", x - y));
                }
            }
            change = if parts.is_empty() { "same".into() } else { parts.join(", ") };
        }
        println!("{:<16} {:>7} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.1}   {}", task.name, s.n, s.main, s.ap, s.r90, s.r95, s.seconds, change);
        now.insert(task.name.clone(), s);
    }
    if let Some(n) = flag("--save") {
        std::fs::create_dir_all(root.join("results")).unwrap();
        std::fs::write(root.join("results").join(format!("{n}.json")), serde_json::to_string_pretty(&now).unwrap()).unwrap();
    }
    if against.is_some() {
        if fell.is_empty() {
            println!("gate: nothing fell");
        } else {
            println!("gate: FELL on {}", fell.join("; "));
            std::process::exit(1);
        }
    }
}
