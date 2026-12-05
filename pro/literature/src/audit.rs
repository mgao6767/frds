//! Literature measured on real papers: an ignored test, run by hand.
//!
//! `FRDS_LIT_AUDIT=<folder of PDFs>`: `dump` writes each paper's data
//! section (or body) and every sentence naming a known database to
//! `FRDS_LIT_DUMP=<folder>`, for labelling by hand; `audit` sets what is found
//! against `FRDS_LIT_LABELS=<labels.tsv>` (file, databases used, first year,
//! last year) and prints scores only.

use crate::structure::{structure, Region};

#[test]
#[ignore]
fn dump() {
    let (Some(lib), Ok(out)) = (crate::text::tests::pdfium(), std::env::var("FRDS_LIT_DUMP")) else { return };
    std::fs::create_dir_all(&out).unwrap();
    for p in crate::structure::real::papers(std::env::var("FRDS_LIT_N").ok().and_then(|x| x.parse().ok()).unwrap_or(40)) {
        let Ok(pages) = crate::text::read_pdf(&lib, &std::fs::read(&p).unwrap(), crate::MOST_PAGES) else { continue };
        let paper = structure(&pages);
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let mut text = format!("# {name}\nscanned: {}\ndata section: {:?}\n\n", pages.scanned, paper.data_title);
        let main = if paper.data_found { Region::Data } else { Region::Body };
        if std::env::var("FRDS_LIT_DUMP_FULL").is_ok() {
            // For a model: the paper from its start (title, abstract, introduction, what comes before the data
            // section) up to 5,000 words, then the data section up to 3,000.
            text.push_str("## Opening (title, abstract, introduction; up to 5,000 words)\n");
            let mut words = 0;
            for s in paper.sentences.iter().take_while(|s| s.region != Region::Data && s.region != Region::References) {
                text.push_str(&format!("[p{}] {}\n", s.page, s.text));
                words += s.text.split_whitespace().count();
                if words > 5000 {
                    break;
                }
            }
            if paper.data_found {
                text.push_str("\n## Data (up to 3,000 words)\n");
                let mut words = 0;
                for s in paper.sentences.iter().filter(|s| s.region == Region::Data) {
                    text.push_str(&format!("[p{}] {}\n", s.page, s.text));
                    words += s.text.split_whitespace().count();
                    if words > 3000 {
                        break;
                    }
                }
            }
        } else {
            text.push_str("## Front (first sentences)\n");
            for s in paper.sentences.iter().filter(|s| s.region == Region::Front).take(12) {
                text.push_str(&format!("{}\n", s.text));
            }
            text.push_str(&format!("\n## {:?} (up to 2,500 words)\n", main));
            let mut words = 0;
            for s in paper.sentences.iter().filter(|s| s.region == main) {
                text.push_str(&format!("[p{}] {}\n", s.page, s.text));
                words += s.text.split_whitespace().count();
                if words > 2500 {
                    break;
                }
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
    let (Some(lib), Ok(labels)) = (crate::text::tests::pdfium(), std::env::var("FRDS_LIT_LABELS")) else { return };
    let labels = std::fs::read_to_string(labels).unwrap();
    let mut truth = std::collections::HashMap::new();
    for line in labels.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = line.split('\t').collect();
        let dbs: std::collections::BTreeSet<String> = f.get(1).unwrap_or(&"").split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        let period = match (f.get(2).and_then(|x| x.trim().parse::<i32>().ok()), f.get(3).and_then(|x| x.trim().parse::<i32>().ok())) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        };
        truth.insert(f[0].trim().to_string(), (dbs, period));
    }
    let (mut tp, mut fp, mut fneg, mut periods, mut periods_right, mut papers) = (0, 0, 0, 0, 0, 0);
    let mut misses: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut times = Vec::new();
    for p in crate::structure::real::papers(200) {
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        let Some((want, period)) = truth.get(&name) else { continue };
        papers += 1;
        let t = std::time::Instant::now();
        let a = crate::analyse(&lib, &std::fs::read(&p).unwrap()).unwrap();
        times.push(t.elapsed().as_secs_f64());
        let got: std::collections::BTreeSet<String> = a.findings.as_ref().map(|f| f.databases.iter().filter(|d| d.use_ == crate::Use::Used).map(|d| d.id.clone()).collect()).unwrap_or_default();
        // What the rules found, a line a paper, for comparing them with a model (FRDS_LIT_RULES_OUT).
        if let Ok(out) = std::env::var("FRDS_LIT_RULES_OUT") {
            use std::io::Write;
            let period = a.findings.as_ref().and_then(|f| f.period.as_ref()).map(|p| (p.from, p.to));
            let line = format!("{{\"paper\": {:?}, \"used\": {:?}, \"period\": {}}}\n", name, got.iter().collect::<Vec<_>>(), period.map(|p| format!("[{}, {}]", p.0, p.1)).unwrap_or("null".into()));
            std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap().write_all(line.as_bytes()).unwrap();
        }
        for d in got.intersection(want) {
            let _ = d;
            tp += 1;
        }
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
        if let Some(want) = period {
            periods += 1;
            let got = a.findings.as_ref().and_then(|f| f.period.as_ref()).map(|p| (p.from, p.to));
            if got == Some(*want) {
                periods_right += 1;
            } else if std::env::var("SHOW").is_ok() {
                println!("  period {got:?} for {want:?} in {name}");
                if std::env::var("SHOW_PERIODS").is_ok() {
                    let pages = crate::text::read_pdf(&lib, &std::fs::read(&p).unwrap(), crate::MOST_PAGES).unwrap();
                    let paper = structure(&pages);
                    for (score, c) in crate::findings::periods(&paper).into_iter().take(4) {
                        let region = paper.sentences.iter().find(|s| s.text == c.evidence.sentence).map(|s| s.region);
                        println!("      {score:>6.1} {}-{} {:?} {}", c.from, c.to, region, c.evidence.sentence.chars().take(150).collect::<String>());
                    }
                }
            }
        }
    }
    let precision = tp as f64 / (tp + fp).max(1) as f64;
    let recall = tp as f64 / (tp + fneg).max(1) as f64;
    times.sort_by(|a, b| a.total_cmp(b));
    println!("{papers} papers labelled: databases used precision {precision:.2}, recall {recall:.2} ({tp} right, {fp} extra, {fneg} missed); period right in {periods_right} of {periods}");
    println!("time a paper: median {:.2} s, slowest {:.2} s", times.get(times.len() / 2).unwrap_or(&0.0), times.last().unwrap_or(&0.0));
    println!("by database (+extra, -missed): {misses:?}");
}
