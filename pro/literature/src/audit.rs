//! Literature measured on real papers: ignored tests, run by hand.
//!
//! `FRDS_LIT_AUDIT=<folder of PDFs>`: `dump` writes each paper's data
//! section (or body) and every sentence naming a known database to
//! `FRDS_LIT_DUMP=<folder>`, for labelling by hand; `audit` sets the databases
//! found against `FRDS_LIT_LABELS=<labels.tsv>` (file, databases used, tab
//! separated) and prints scores only; `excerpts` writes what a model is shown
//! of each paper, for a model's bake-off.

use crate::structure::{structure, Region};

fn papers() -> Vec<std::path::PathBuf> {
    crate::structure::real::papers(std::env::var("FRDS_LIT_N").ok().and_then(|x| x.parse().ok()).unwrap_or(200))
}

#[test]
#[ignore]
fn dump() {
    let Ok(out) = std::env::var("FRDS_LIT_DUMP") else { return };
    std::fs::create_dir_all(&out).unwrap();
    for p in papers() {
        let Ok(pages) = crate::text::read_pdf(&std::fs::read(&p).unwrap(), crate::MOST_PAGES) else { continue };
        let paper = structure(&pages);
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let mut text = format!("# {name}\nscanned: {}\ndata section: {:?}\n\n## Front (first sentences)\n", pages.scanned, paper.data_title);
        for s in paper.sentences.iter().filter(|s| s.region == Region::Front).take(12) {
            text.push_str(&format!("{}\n", s.text));
        }
        let main = if paper.data_found { Region::Data } else { Region::Body };
        text.push_str(&format!("\n## {:?} (up to 2,500 words)\n", main));
        let mut words = 0;
        for s in paper.sentences.iter().filter(|s| s.region == main) {
            text.push_str(&format!("[p{}] {}\n", s.page, s.text));
            words += s.text.split_whitespace().count();
            if words > 2500 {
                break;
            }
        }
        text.push_str("\n## Sentences naming a known database (outside the references)\n");
        for s in paper.sentences.iter().filter(|s| s.region != Region::References) {
            if crate::catalogue::databases().iter().any(|d| !d.mentions(&s.text).is_empty()) {
                text.push_str(&format!("[p{} {:?}] {}\n", s.page, s.region, s.text.chars().take(400).collect::<String>()));
            }
        }
        std::fs::write(std::path::Path::new(&out).join(format!("{name}.txt")), text).unwrap();
    }
}

#[test]
#[ignore]
fn audit() {
    let Ok(labels) = std::env::var("FRDS_LIT_LABELS") else { return };
    let labels = std::fs::read_to_string(labels).unwrap();
    let mut truth = std::collections::HashMap::new();
    for line in labels.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        let dbs: std::collections::BTreeSet<String> = f.get(1).unwrap_or(&"").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        truth.insert(f[0].trim().to_string(), dbs);
    }
    let (mut tp, mut fp, mut fneg, mut papers_n) = (0, 0, 0, 0);
    let mut misses: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut times = Vec::new();
    for p in papers() {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let Some(want) = truth.get(&name) else { continue };
        papers_n += 1;
        let t = std::time::Instant::now();
        let a = crate::analyse(&std::fs::read(&p).unwrap()).unwrap_or(crate::Analysis { scanned: false, pages: 0, findings: None, card: None });
        times.push(t.elapsed().as_secs_f64());
        let got: std::collections::BTreeSet<String> = a.findings.as_ref().map(|f| f.databases.iter().filter(|d| d.use_ == crate::Use::Used).map(|d| d.id.clone()).collect()).unwrap_or_default();
        // What the rules found, a line a paper, for comparing them with a model (FRDS_LIT_RULES_OUT).
        if let Ok(out) = std::env::var("FRDS_LIT_RULES_OUT") {
            use std::io::Write;
            let line = format!("{{\"paper\": {:?}, \"used\": {:?}}}\n", name, got.iter().collect::<Vec<_>>());
            std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap().write_all(line.as_bytes()).unwrap();
        }
        tp += got.intersection(want).count();
        for d in got.difference(want) {
            fp += 1;
            misses.entry(format!("+{d}")).or_default().0 += 1;
            if std::env::var("SHOW").is_ok() {
                println!("  extra {d} in {name}");
            }
        }
        for d in want.difference(&got) {
            fneg += 1;
            misses.entry(format!("-{d}")).or_default().1 += 1;
            if std::env::var("SHOW").is_ok() {
                println!("  missed {d} in {name}");
            }
        }
    }
    let precision = tp as f64 / (tp + fp).max(1) as f64;
    let recall = tp as f64 / (tp + fneg).max(1) as f64;
    times.sort_by(|a, b| a.total_cmp(b));
    println!("{papers_n} papers labelled: databases used precision {precision:.2}, recall {recall:.2} ({tp} right, {fp} extra, {fneg} missed)");
    println!("time a paper: median {:.2} s, slowest {:.2} s", times.get(times.len() / 2).unwrap_or(&0.0), times.last().unwrap_or(&0.0));
    println!("by database (+extra, -missed): {misses:?}");
}

/// What a model is shown of each paper (`model::excerpts`), into `FRDS_LIT_EXCERPTS/short`, for a model's
/// bake-off. Writes the papers' text to the scratch folder given; prints counts only.
#[test]
#[ignore]
fn excerpts() {
    let Ok(out) = std::env::var("FRDS_LIT_EXCERPTS") else { return };
    let out = std::path::Path::new(&out).join("short");
    std::fs::create_dir_all(&out).unwrap();
    let mut n = 0;
    for p in papers() {
        let Ok(pages) = crate::text::read_pdf(&std::fs::read(&p).unwrap(), crate::MOST_PAGES) else { continue };
        let ex = crate::model::excerpts(&structure(&pages));
        std::fs::write(out.join(format!("{}.txt", p.file_name().unwrap().to_string_lossy())), ex.short).unwrap();
        n += 1;
    }
    println!("{n} papers' excerpts written");
}

/// One row a paper into `FRDS_LIT_ROWS` (a file): what was found and how long reading took, for
/// setting one version of the reader against another. Prints counts only.
#[test]
#[ignore]
fn rows() {
    let Ok(out) = std::env::var("FRDS_LIT_ROWS") else { return };
    let mut tsv = String::new();
    for (i, p) in papers().iter().enumerate() {
        let bytes = std::fs::read(p).unwrap();
        let t = std::time::Instant::now();
        let Ok(pages) = crate::text::read_pdf(&bytes, crate::MOST_PAGES) else { continue };
        let paper = structure(&pages);
        let secs = t.elapsed().as_secs_f64();
        let f = crate::findings::findings(&paper);
        let mut used: Vec<String> = f.databases.iter().filter(|d| d.use_ == crate::findings::Use::Used).map(|d| d.name.clone()).collect();
        used.sort();
        let long = paper.sentences.iter().filter(|s| s.text.split_whitespace().count() > 80).count();
        let data_words: usize = paper.sentences.iter().filter(|s| s.region == Region::Data).map(|s| s.text.split_whitespace().count()).sum();
        tsv.push_str(&format!(
            "{i}\t{}\t{}\t{}\t{}\t{}\t{long}\t{data_words}\t{secs:.3}\n",
            used.join(";"),
            paper.data_found,
            paper.data_title.as_deref().unwrap_or(""),
            paper.headings.len(),
            paper.sentences.len()
        ));
    }
    std::fs::write(&out, tsv).unwrap();
    println!("{} papers", papers().len());
}
