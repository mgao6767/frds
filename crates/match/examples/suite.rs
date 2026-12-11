//! Runs the bench suite and, given a saved run, says whether anything fell.
//!
//! cargo run --release --example suite -- [--save NAME] [--against NAME] [--only a,b]
//!     [--rounds R --ask K [--mixed]]   (a user who knows the truth answers K doubtful
//!     links a round; with --mixed, half of them drawn at random to learn from;
//!     with --choose, records are shown their shortlist to pick from, with a reason)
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
    /// "rank", "pairs" or "labelled" (only labelled pairs count).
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
    /// rank: each record of A, by row, as (its best link's bits, right or
    /// not), so two runs can be compared record by record.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    per: Vec<(usize, f64, bool)>,
}

/// main, AP, R@90 and R@95 of records given as (bits, right).
fn scores(per: &[(f64, bool)]) -> [f64; 4] {
    let mut v: Vec<&(f64, bool)> = per.iter().collect();
    v.sort_by(|x, y| y.0.total_cmp(&x.0));
    let (mut right, mut ap, mut r90, mut r95) = (0usize, 0.0, 0usize, 0usize);
    for (k, l) in v.iter().enumerate() {
        if l.1 {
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
    let n = per.len().max(1) as f64;
    [right as f64 / n, ap / n, r90 as f64 / n, r95 as f64 / n]
}

/// The standard error of each score's change between two runs, by a paired
/// bootstrap over records: a run's R@90 and R@95 move with a handful of
/// records near the cut, more than a share's binomial error says.
fn paired_se(new: &[(usize, f64, bool)], old: &[(usize, f64, bool)]) -> Option<[f64; 4]> {
    let old: HashMap<usize, (f64, bool)> = old.iter().map(|&(a, b, r)| (a, (b, r))).collect();
    let both: Vec<((f64, bool), (f64, bool))> = new.iter().filter_map(|&(a, b, r)| old.get(&a).map(|&o| ((b, r), o))).collect();
    if both.len() < 20 || both.len() * 10 < new.len() * 9 {
        return None;
    }
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut d: Vec<[f64; 4]> = Vec::new();
    for _ in 0..200 {
        let (mut x, mut y) = (Vec::with_capacity(both.len()), Vec::with_capacity(both.len()));
        for _ in 0..both.len() {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let k = ((seed >> 33) as usize) % both.len();
            x.push(both[k].0);
            y.push(both[k].1);
        }
        let (sx, sy) = (scores(&x), scores(&y));
        d.push([sx[0] - sy[0], sx[1] - sy[1], sx[2] - sy[2], sx[3] - sy[3]]);
    }
    let mut se = [0.0; 4];
    for (i, e) in se.iter_mut().enumerate() {
        let m = d.iter().map(|v| v[i]).sum::<f64>() / d.len() as f64;
        *e = (d.iter().map(|v| (v[i] - m).powi(2)).sum::<f64>() / (d.len() - 1) as f64).sqrt();
    }
    Some(se)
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
    let mut rows: Vec<usize> = t.keys().copied().collect();
    rows.sort_unstable();
    // A record with no link counts, never right.
    let per: Vec<(usize, f64, bool)> = rows.iter().map(|a| best.get(a).map_or((*a, -1e9, false), |l| (*a, l.bits, t[a].contains(&l.b)))).collect();
    let [main, ap, r90, r95] = scores(&per.iter().map(|&(_, b, r)| (b, r)).collect::<Vec<_>>());
    Score { n: t.len(), main, ap, r90, r95, per, ..Default::default() }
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

/// Runs a task; with `rounds`, a user who knows the truth then answers the
/// `ask` links most in doubt each round, and the task runs again. One score
/// per round, the first before any answer.
/// Only the labelled pairs (a_row, b_row, label 1 or 0), scored by the
/// links: best F1 over cut-offs, and F1 at probability 0.5. A labelled pair
/// not among the links counts as no.
fn labelled(links: &[Link], path: &Path) -> Score {
    let mut r = csv::Reader::from_path(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let lab: Vec<(usize, usize, bool)> = r.records().map(|x| x.unwrap()).map(|x| (x[0].parse().unwrap(), x[1].parse().unwrap(), x[2].trim() == "1")).collect();
    let bits: HashMap<(usize, usize), (f64, f64)> = links.iter().map(|l| ((l.a, l.b), (l.bits, l.probability))).collect();
    let n = lab.iter().filter(|x| x.2).count();
    let mut v: Vec<(f64, f64, bool)> = lab.iter().map(|&(a, b, y)| bits.get(&(a, b)).map_or((f64::NEG_INFINITY, 0.0, y), |&(s, p)| (s, p, y))).collect();
    v.sort_by(|x, y| y.0.total_cmp(&x.0));
    let (mut tp, mut best, mut at_half) = (0usize, 0.0f64, 0.0);
    for (k, &(s, p, y)) in v.iter().enumerate() {
        if s == f64::NEG_INFINITY {
            break;
        }
        tp += y as usize;
        let f = 2.0 * tp as f64 / (k + 1 + n) as f64;
        best = best.max(f);
        if p >= 0.5 {
            at_half = f;
        }
    }
    Score { n, main: best, ap: at_half, f1: at_half, ..Default::default() }
}

fn run(root: &Path, task: &Task, rounds: usize, ask: usize, mixed: bool, choose: bool) -> Vec<Score> {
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
    let t = truth(&dir.join("truth.csv"));
    let mut out = Vec::new();
    for round in 0..=rounds {
        let t1 = Instant::now();
        let (o, _, _, _) = auto(&a, &b, &helpers, &recipe).unwrap_or_else(|e| panic!("{}: {e}", task.name));
        let mut s = match task.metric.as_str() {
            "pairs" => pairs(&o.links, &t),
            "labelled" => labelled(&o.links, &dir.join("labels.csv")),
            _ => rank(&o.links, &t),
        };
        s.seconds = if round == 0 { t0.elapsed() } else { t1.elapsed() }.as_secs_f64();
        out.push(s);
        if round < rounds {
            // Half drawn at random (to learn from) and half in doubt, or all
            // in doubt.
            let k_random = if mixed || choose { ask / 2 } else { 0 };
            let drawn = frds_match::feedback::random(&o.links, &recipe.confirmed, &recipe.rejected, k_random, round as u64 + 1);
            recipe.sampled.extend(&drawn);
            let mut picked = drawn;
            for p in frds_match::feedback::doubtful(&o.links, &recipe.confirmed, &recipe.rejected, ask) {
                if picked.len() >= ask {
                    break;
                }
                if !picked.iter().any(|q| q.0 == p.0) {
                    picked.push(p);
                }
            }
            if choose {
                // Each record asked about is shown its shortlist; the truth
                // picks, and says which comparison most set the pick apart
                // from the best wrong candidate.
                let random: HashSet<usize> = recipe.sampled.iter().map(|p| p.0).collect();
                for (x, _) in picked {
                    let shown: Vec<&Link> = o.shortlist.iter().filter(|l| l.a == x).collect();
                    let pick = shown.iter().find(|l| t.get(&x).is_some_and(|v| v.contains(&l.b))).map(|l| l.b);
                    let part = |l: &Link, k: usize| l.levels[k].map_or(0.0, |v| o.comparisons[k].levels[v as usize].bits);
                    let reason = pick.and_then(|p| {
                        let right = shown.iter().find(|l| l.b == p)?;
                        let wrong = shown.iter().find(|l| l.b != p)?;
                        (0..o.comparisons.len()).max_by(|&i, &j| (part(right, i) - part(wrong, i)).total_cmp(&(part(right, j) - part(wrong, j)))).map(|k| o.comparisons[k].label.clone())
                    });
                    for l in &shown {
                        if Some(l.b) == pick {
                            recipe.confirmed.push((x, l.b));
                        } else {
                            recipe.rejected.push((x, l.b));
                        }
                    }
                    // A record drawn at random keeps its place in the sample
                    // only through its pick.
                    recipe.sampled.retain(|q| q.0 != x);
                    if let (Some(p), true) = (pick, random.contains(&x)) {
                        recipe.sampled.push((x, p));
                    }
                    recipe.choices.push(frds_match::feedback::Choice { a: x, shown: shown.iter().map(|l| l.b).collect(), picked: pick, reason });
                }
            } else {
                for (x, y) in picked {
                    if t.get(&x).is_some_and(|v| v.contains(&y)) {
                        recipe.confirmed.push((x, y));
                    } else {
                        recipe.rejected.push((x, y));
                    }
                }
            }
        }
    }
    out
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
    let rounds: usize = flag("--rounds").map_or(0, |v| v.parse().expect("--rounds N"));
    let ask: usize = flag("--ask").map_or(20, |v| v.parse().expect("--ask K"));
    // --mixed: half the answers on links drawn at random, to learn from.
    let mixed = args.iter().any(|a| a == "--mixed");
    // --choose: each record asked about is shown its shortlist to pick from,
    // with a reason (half drawn at random, half in doubt).
    let choose = args.iter().any(|a| a == "--choose");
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
        let all = run(&root, task, rounds, ask, mixed, choose);
        if rounds > 0 {
            let r: Vec<String> = all.iter().map(|s| format!("{:.3}/{:.3}/{:.3}", s.main, s.ap, s.r90)).collect();
            println!("{:<16} {:>7}   rounds of {ask} answers, main/AP/R@90: {}", task.name, all[0].n, r.join("  "));
            continue;
        }
        let s = all.into_iter().next().unwrap();
        let mut change = String::new();
        if let Some(old) = against.as_ref().and_then(|m| m.get(&task.name)) {
            // A fall counts when it is beyond two standard errors of the
            // change, by a paired bootstrap where both runs kept their
            // records, else of a share.
            let boot = paired_se(&s.per, &old.per);
            let se = |k: usize, p: f64| boot.map_or((p * (1.0 - p) / s.n.max(1) as f64).sqrt(), |b| b[k]);
            let mut parts = Vec::new();
            for (k, (what, x, y)) in [("main", s.main, old.main), ("AP/F1", s.ap, old.ap), ("R@90", s.r90, old.r90), ("R@95", s.r95, old.r95)].into_iter().enumerate() {
                if (x - y).abs() >= 0.0005 {
                    let mark = if y - x > 2.0 * se(k, y).max(0.002) { "  FELL" } else { "" };
                    if !mark.is_empty() {
                        fell.push(format!("{} {what}", task.name));
                    }
                    // A drop shows the fall the gate allows.
                    let allow = if x < y { format!(" (of {:.3})", 2.0 * se(k, y).max(0.002)) } else { String::new() };
                    parts.push(format!("{what} {:+.3}{allow}{mark}", x - y));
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
