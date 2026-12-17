//! Compare checked over folders of real files: a measurement, not a test of
//! right and wrong, run by hand (`cargo test --release --lib compare_audit --
//! --ignored --nocapture`).
//!
//! `FRDS_COMPARE_AUDIT=<folder>[;<folder>…]` walks each folder, reading only:
//! cloud-only files are left alone, as nothing is downloaded. It reports counts
//! and timings, and names files only where something is wrong.
//!
//! - **Word against pandoc.** Where `x.docx` has pandoc's reading beside it
//!   (`x.native`, as in pandoc's `test/docx`), the words frds reads are set
//!   against pandoc's.
//! - **Versions.** Files of one kind and one stem in a folder (with its backup
//!   folders), and the same path in sibling folders that differ only in a
//!   version (`paper_v1/`, `paper_v2/`, arXiv's `1706.03762v1/`), are compared
//!   each way and each with itself, and every comparison is checked: every
//!   block in exactly one row, in order; the marked parts of a changed block
//!   rebuild its text exactly; the view's rows and folds cover every row once;
//!   a file against itself has no changes; the two ways agree on what changed.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use frds_pro_compare::{view, Change, Compared, Item, Options, Span, SpanKind};

use crate::compare::{family_of, run};

const BACKUP: &[&str] = &["backup", "backups", "old", "archive", "archives", "versions", "bak", "previous", "drafts", "_old", "_backup", "_archive", "old versions"];

fn walk(dir: &Path, out: &mut Vec<PathBuf>, skipped: &mut usize) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || name == "node_modules" || name == "__pycache__" {
            continue;
        }
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() {
            walk(&p, out, skipped);
        } else if ft.is_file() && family_of(&p).is_some_and(|f| f != frds_pro_compare::Family::Data) {
            if crate::cloud::is_online_only(&p) {
                *skipped += 1;
            } else {
                out.push(p);
            }
        }
    }
}

/// Haskell's `show` of a string, read back.
fn unshow(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('&') => {}
            Some(d) if d.is_ascii_digit() => {
                let mut n = d.to_digit(10).unwrap();
                while let Some(x) = it.peek().and_then(|x| x.to_digit(10)) {
                    n = n * 10 + x;
                    it.next();
                }
                out.extend(char::from_u32(n));
            }
            Some(o) => out.push(o),
            None => {}
        }
    }
    out
}

/// The words of pandoc's reading of a document.
fn pandoc_words(native: &str) -> Vec<String> {
    let re = regex::Regex::new(r#"Str "((?:[^"\\]|\\.)*)""#).unwrap();
    let joined: Vec<String> = re.captures_iter(native).map(|c| unshow(&c[1])).collect();
    // A word broken over Str pieces with no Space between is one word: rebuild the text, then split.
    let mut text = String::new();
    let mut last = 0;
    for (m, w) in re.find_iter(native).zip(&joined) {
        let between = &native[last..m.start()];
        if between.contains("Space") || between.contains("SoftBreak") || between.contains("LineBreak") || between.contains('[') || between.contains(']') {
            text.push(' ');
        }
        text.push_str(w);
        last = m.end();
    }
    text.split_whitespace().map(str::to_string).collect()
}

fn our_words(c: &Compared) -> Vec<String> {
    let marker = regex::Regex::new(r"\[\^e?-?\d+\]").unwrap();
    c.left.iter().flat_map(|b| marker.replace_all(&b.text, " ").split_whitespace().map(str::to_string).collect::<Vec<_>>()).collect()
}

/// How much two bags of words share, 0 to 1.
fn overlap(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut bag: HashMap<&str, i64> = HashMap::new();
    for w in a {
        *bag.entry(w).or_default() += 1;
    }
    let mut common = 0;
    for w in b {
        if let Some(n) = bag.get_mut(w.as_str()) {
            if *n > 0 {
                *n -= 1;
                common += 1;
            }
        }
    }
    2.0 * common as f64 / (a.len() + b.len()) as f64
}

/// What is wrong with a comparison, if anything.
fn faults(c: &Compared) -> Vec<String> {
    let mut out = Vec::new();
    let (mut next_l, mut next_r) = (0, 0);
    for r in &c.rows {
        if let Some(i) = r.left {
            if i != next_l {
                out.push(format!("left block {i} out of order (expected {next_l})"));
            }
            next_l = i + 1;
        }
        if let Some(j) = r.right {
            if j != next_r {
                out.push(format!("right block {j} out of order (expected {next_r})"));
            }
            next_r = j + 1;
        }
    }
    if next_l != c.left.len() || next_r != c.right.len() {
        out.push(format!("rows cover {next_l}/{} left and {next_r}/{} right blocks", c.left.len(), c.right.len()));
    }
    let covers = |spans: &[Span], text: &str, other: SpanKind| {
        let mut at = 0;
        for s in spans {
            if s.start != at || s.end < s.start || s.end > text.len() || !text.is_char_boundary(s.start) || !text.is_char_boundary(s.end) || s.kind == other {
                return false;
            }
            at = s.end;
        }
        spans.is_empty() || at == text.len()
    };
    for r in &c.rows {
        if let Some(i) = r.left {
            if !covers(&r.spans_left, &c.left[i].text, SpanKind::Added) {
                out.push(format!("left spans of block {i} do not rebuild it"));
            }
        }
        if let Some(j) = r.right {
            if !covers(&r.spans_right, &c.right[j].text, SpanKind::Deleted) {
                out.push(format!("right spans of block {j} do not rebuild it"));
            }
        }
        if let Some(m) = r.moved {
            if c.rows.get(m).and_then(|o| o.moved) != Some(c.rows.iter().position(|x| std::ptr::eq(x, r)).unwrap()) {
                out.push("a moved block's other end does not point back".into());
            }
        }
    }
    let v = view(c, 3);
    let mut at = 0;
    for it in &v.items {
        match it {
            Item::Row { i, .. } => {
                if *i != at {
                    out.push(format!("view skips to row {i} from {at}"));
                }
                at = i + 1;
            }
            Item::Fold { fold: [a, b] } => {
                if *a != at || b <= a {
                    out.push(format!("view folds {a}..{b} from {at}"));
                }
                at = *b;
            }
        }
    }
    if at != c.rows.len() {
        out.push(format!("view covers {at} of {} rows", c.rows.len()));
    }
    out.truncate(3);
    out
}

fn changes(c: &Compared) -> usize {
    c.rows.iter().filter(|r| !matches!(r.change, Change::Same | Change::Format)).count()
}

/// Pairs of versions: one stem in a folder and its backup folders; one path in sibling version folders.
fn pairs(files: &[PathBuf]) -> Vec<(PathBuf, PathBuf)> {
    let version_dir = regex::Regex::new(r"(?i)^(.*?)[_\- ]?v(?:er(?:sion)?)?[_\- ]?\d+(?:\.\d+)?$").unwrap();
    let mut groups: HashMap<String, Vec<&PathBuf>> = HashMap::new();
    for f in files {
        let mut dir = f.parent().unwrap_or(Path::new("")).to_path_buf();
        while dir.file_name().is_some_and(|n| BACKUP.contains(&n.to_string_lossy().to_lowercase().as_str())) {
            dir.pop();
        }
        let stem = frds_pro_compare::versions::stem(&f.file_name().unwrap().to_string_lossy());
        let fam = f.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        groups.entry(format!("{}|{fam}|{stem}", dir.to_string_lossy().to_lowercase())).or_default().push(f);
        // The same path under sibling version folders.
        let comps: Vec<String> = f.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect();
        for (k, c) in comps.iter().enumerate() {
            if let Some(m) = version_dir.captures(c) {
                let mut key = comps.clone();
                key[k] = format!("{}*", &m[1]);
                groups.entry(format!("V|{}", key.join("/").to_lowercase())).or_default().push(f);
            }
        }
    }
    let mut out = Vec::new();
    let mut keys: Vec<&String> = groups.keys().collect();
    keys.sort();
    for k in keys {
        let mut g = groups[k].clone();
        g.sort();
        g.dedup();
        // Versions as the app finds them: a stem's files whose tags do not differ (not Week 1 and Week 10).
        let named = |p: &Path| p.file_name().unwrap().to_string_lossy().to_string();
        let mut n = 0;
        for w in g.windows(2) {
            if n == 5 {
                break;
            }
            if k.starts_with("V|") || frds_pro_compare::versions::relation(&named(w[0]), &named(w[1])) == Some(frds_pro_compare::versions::Relation::Version) {
                out.push((w[0].clone(), w[1].clone()));
                n += 1;
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

#[test]
#[ignore]
fn compare_audit() {
    let Ok(dirs) = std::env::var("FRDS_COMPARE_AUDIT") else { return };
    let o = Options::default();
    for dir in dirs.split(';').filter(|d| !d.is_empty()) {
        let root = PathBuf::from(dir);
        let mut files = Vec::new();
        let mut cloud = 0;
        walk(&root, &mut files, &mut cloud);
        let by_fam = |f: frds_pro_compare::Family| files.iter().filter(|p| family_of(p) == Some(f)).count();
        println!("\n== {dir}");
        println!("{} files to compare: {} code, {} LaTeX, {} Word; {cloud} only in the cloud, left alone", files.len(), by_fam(frds_pro_compare::Family::Code), by_fam(frds_pro_compare::Family::Tex), by_fam(frds_pro_compare::Family::Docx));
        let rel = |p: &Path| p.strip_prefix(&root).unwrap_or(p).to_string_lossy().replace('\\', "/");

        // Every file read, and Word against pandoc where pandoc's reading is there.
        let (mut unread, mut slowest_self, mut self_changes) = (Vec::new(), (0.0f64, String::new()), Vec::new());
        let mut agree: Vec<(f64, String)> = Vec::new();
        for f in &files {
            let t = Instant::now();
            let got = std::panic::catch_unwind(|| run(f, f, &o));
            let took = t.elapsed().as_secs_f64();
            match got {
                Err(_) => unread.push(format!("{} (panicked)", rel(f))),
                Ok(Err(e)) => unread.push(format!("{}: {e}", rel(f))),
                Ok(Ok((c, _))) => {
                    if took > slowest_self.0 {
                        slowest_self = (took, rel(f));
                    }
                    if changes(&c) > 0 {
                        self_changes.push(rel(f));
                    }
                    let native = f.with_extension("native");
                    if family_of(f) == Some(frds_pro_compare::Family::Docx) && native.exists() {
                        let theirs = pandoc_words(&std::fs::read_to_string(&native).unwrap_or_default());
                        let ours = our_words(&c);
                        // Both readings of one public test file, to see where they part.
                        if std::env::var("FRDS_COMPARE_SHOW").is_ok_and(|n| rel(f).contains(&n)) {
                            println!("ours:   {}\npandoc: {}", ours.join(" "), theirs.join(" "));
                        }
                        agree.push((overlap(&ours, &theirs), rel(f)));
                    }
                }
            }
        }
        println!("read: {} of {}; {} could not be read", files.len() - unread.len(), files.len(), unread.len());
        for u in unread.iter().take(15) {
            println!("  unread: {u}");
        }
        println!("each file against itself: {} with changes (should be none); slowest {:.2} s ({})", self_changes.len(), slowest_self.0, slowest_self.1);
        for s in self_changes.iter().take(5) {
            println!("  changes against itself: {s}");
        }
        if !agree.is_empty() {
            agree.sort_by(|a, b| a.0.total_cmp(&b.0));
            let n = agree.len();
            let exact = agree.iter().filter(|a| a.0 >= 0.999).count();
            let close = agree.iter().filter(|a| a.0 >= 0.95).count();
            println!("Word against pandoc: {n} documents; words the same in {exact}, within 5% in {close}");
            for (r, f) in agree.iter().take(12).filter(|a| a.0 < 0.95) {
                println!("  {:.2} {f}", r);
            }
        }

        // Versions compared.
        let ps = pairs(&files);
        let (mut done, mut faulty, mut asym, mut failed) = (0, Vec::new(), 0, 0);
        let mut slowest = (0.0f64, String::new());
        let mut times = Vec::new();
        let mut tally = [0usize; 4];
        for (a, b) in ps.iter().take(3000) {
            let t = Instant::now();
            let ab = std::panic::catch_unwind(|| run(a, b, &o));
            let took = t.elapsed().as_secs_f64();
            let ba = std::panic::catch_unwind(|| run(b, a, &o));
            match (ab, ba) {
                (Ok(Ok((x, _))), Ok(Ok((y, _)))) => {
                    done += 1;
                    times.push(took);
                    if took > slowest.0 {
                        slowest = (took, format!("{} ↔ {}", rel(a), rel(b)));
                    }
                    for (n, c) in [&x, &y].into_iter().enumerate() {
                        let f = faults(c);
                        if !f.is_empty() {
                            faulty.push(format!("{} ↔ {} ({}): {}", rel(a), rel(b), if n == 0 { "a→b" } else { "b→a" }, f.join("; ")));
                        }
                    }
                    let (cx, cy) = (x.counts, y.counts);
                    if cx.changed != cy.changed || cx.added != cy.deleted || cx.deleted != cy.added || cx.moved != cy.moved {
                        asym += 1;
                        if std::env::var("FRDS_COMPARE_ASYM").is_ok() && asym <= 8 {
                            println!("  asym: {} ↔ {}: {:?} / {:?} ({} and {} blocks)", rel(a), rel(b), cx, cy, x.left.len(), x.right.len());
                        }
                    }
                    tally[0] += cx.changed;
                    tally[1] += cx.added;
                    tally[2] += cx.deleted;
                    tally[3] += cx.moved;
                }
                (Err(_), _) | (_, Err(_)) => {
                    failed += 1;
                    faulty.push(format!("{} ↔ {}: panicked", rel(a), rel(b)));
                }
                _ => failed += 1,
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| times.get(((times.len() as f64 - 1.0) * p) as usize).copied().unwrap_or(0.0);
        println!(
            "versions: {} pairs found, {done} compared each way ({failed} could not be); {} changed, {} added, {} deleted, {} moved blocks in all",
            ps.len(),
            tally[0],
            tally[1],
            tally[2],
            tally[3]
        );
        println!("  time: median {:.3} s, 95th {:.3} s, slowest {:.2} s ({})", pct(0.5), pct(0.95), slowest.0, slowest.1);
        println!("  faults: {} comparisons; the two ways disagree on counts in {asym} pairs", faulty.len());
        for f in faulty.iter().take(15) {
            println!("  fault: {f}");
        }
    }
}

/// Where one file's time goes: reading it, and comparing it with itself (`FRDS_COMPARE_ONE=<file>`). Timings and counts only.
#[test]
#[ignore]
fn compare_one() {
    let Ok(f) = std::env::var("FRDS_COMPARE_ONE") else { return };
    let bytes = std::fs::read(&f).unwrap();
    let t = Instant::now();
    let d = frds_pro_compare::read_docx(&bytes).unwrap();
    let read = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let c = frds_pro_compare::compare(&d, &d, frds_pro_compare::Family::Docx, &Options::default());
    let cmp = t.elapsed().as_secs_f64();
    let longest = d.blocks.iter().map(|b| b.text.len()).max().unwrap_or(0);
    println!("{} blocks, longest {longest} bytes; read {read:.3} s, compared {cmp:.3} s, {} rows", d.blocks.len(), c.rows.len());
}
