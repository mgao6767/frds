//! A paper's structure: its headings, its data section, its appendix and its
//! references, and its text as sentences, each knowing its page and which
//! part of the paper it is in.
//!
//! Headings are lines set apart: bold, larger than the body, or numbered
//! ("3.", "3.1", "III.", "A."), short, not ending a sentence, and not a row
//! of a table or a footnote. The data section is the first heading after the
//! introduction whose title names data, a sample or a research design, to
//! the next heading of its level or above.

use std::sync::OnceLock;

use regex::Regex;
use serde::Serialize;

use crate::text::{Kind, Line, Pages};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Region {
    /// Before the first heading: title, abstract, keywords.
    Front,
    Body,
    Data,
    Appendix,
    References,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Heading {
    pub title: String,
    /// 1 for "3." or "III.", 2 for "3.1" or "A.", 3 for "3.1.2"; 1 when unnumbered.
    pub level: u8,
    pub page: u32,
    /// Its index in the paper's lines.
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sentence {
    pub page: u32,
    pub text: String,
    pub region: Region,
    /// From a footnote: kept apart from the body's sentences, after those of its page.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub foot: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Paper {
    pub headings: Vec<Heading>,
    pub sentences: Vec<Sentence>,
    /// A data section was found by its heading (otherwise the body stands in for it).
    pub data_found: bool,
    /// The data section's heading, when found.
    pub data_title: Option<String>,
}

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).unwrap())
}

fn numbering() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"^(?:(\d{1,2}(?:\.\d{1,2}){0,2})\.?|([IVX]{1,5})\.|([A-H])\.)\s+(\S.*)$")
}

fn data_title() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(
        &R,
        r"(?i)^(?:the\s+)?(?:data\b|samples?\b|research\s+design|empirical\s+(?:setting|design|strategy|framework|methodology|approach|specification)|methodology|research\s+method|variable\s+(?:construction|definitions|measurement)|data\s+sources?|sample\s+(?:selection|construction|description|and\s+data))",
    )
}

/// A data section's title, also when a PDF reader ran its words together ("Sampleanddata", "Researchdesign").
fn is_data_title(title: &str) -> bool {
    static R: OnceLock<Regex> = OnceLock::new();
    let glued = re(
        &R,
        r"(?i)^(?:the)?(?:data(?:and|sources?|description|collection)|samples?(?:selection|construction|description|anddata|and)|researchdesign|empirical(?:setting|design|strategy|framework|methodology|approach|specification)|researchmethod|variable(?:construction|definitions|measurement))",
    );
    data_title().is_match(title) || (!title.contains(' ') && glued.is_match(title))
}

/// The paper's lines of its reference list: from its heading to the end, or to an appendix after it.
pub fn reference_lines(paper: &Paper, lines: usize) -> Option<std::ops::Range<usize>> {
    let r = paper.headings.iter().position(|h| references_title().is_match(&h.title))?;
    let end = paper.headings[r + 1..].iter().find(|h| appendix_title().is_match(&h.title)).map(|h| h.line).unwrap_or(lines);
    Some(paper.headings[r].line..end)
}

fn references_title() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)^(?:references|bibliography|works\s+cited|literature\s+cited|references\s+cited)$")
}

fn appendix_title() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)^(?:online\s+)?appendix\b|^appendices\b|^variable\s+definitions\b|^internet\s+appendix\b")
}

fn introduction_title() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)^introduction\b")
}

/// The usual size of body text: the size most of the text is set in.
fn body_size(lines: &[Line]) -> f32 {
    crate::text::body_size(lines)
}

/// A heading set with its first letter apart ("I ntroduction", "E mpirical Analysis", as small capitals
/// often come out) made whole; "A" stays a word.
fn mend_heading(text: &str) -> String {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"\b([B-HJ-Z]|I) ([a-z]{2,})").replace_all(text, "$1$2").into_owned()
}

/// A heading's title without its number, and its level.
fn parse_heading(text: &str) -> (String, u8, bool) {
    let text = &mend_heading(text);
    match numbering().captures(text) {
        Some(c) => {
            let level = if let Some(n) = c.get(1) {
                1 + n.as_str().matches('.').count() as u8
            } else if c.get(2).is_some() {
                1
            } else {
                2
            };
            (c[4].trim().to_string(), level, true)
        }
        None => (text.trim().to_string(), 1, false),
    }
}

fn is_heading(l: &Line, body: f32) -> bool {
    if l.kind != Kind::Body {
        return false;
    }
    let t = l.text.trim();
    let words = t.split_whitespace().count();
    if words == 0 || words > 14 || t.len() < 3 {
        return false;
    }
    // Rows of tables (mostly numbers) and footnotes (smaller type) are not headings.
    let digits = t.chars().filter(|c| c.is_ascii_digit()).count();
    if digits * 3 > t.chars().filter(|c| !c.is_whitespace()).count() || l.size < body * 0.93 {
        return false;
    }
    let (title, _, numbered) = parse_heading(t);
    let first = title.chars().next();
    if !first.is_some_and(|c| c.is_uppercase()) {
        return false;
    }
    let ends_sentence = t.ends_with(',') || t.ends_with(';') || (t.ends_with('.') && words > 6);
    if ends_sentence {
        return false;
    }
    let marked = l.bold || l.size >= body * 1.12;
    let known = introduction_title().is_match(&title) || references_title().is_match(&title) || appendix_title().is_match(&title) || title.eq_ignore_ascii_case("conclusion") || title.eq_ignore_ascii_case("conclusions");
    marked && (numbered || words <= 10) || numbered && words <= 10 && title.split_whitespace().count() >= 1 && !title.ends_with('.') || known && words <= 4
}

/// Lines joined into sentences: words broken at a line's end mended, and
/// sentences split where one ends (not after "et al.", "U.S.", "No." or an initial) and where a
/// paragraph ends (the line's flag: a caption or an item of a list without a full stop).
pub(crate) fn sentences(lines: &[(u32, Region, &str, bool)]) -> Vec<Sentence> {
    const ABBREVIATIONS: &[&str] = &[
        "e.g.", "i.e.", "al.", "U.S.", "U.K.", "No.", "Inc.", "Corp.", "Co.", "Ltd.", "Fig.", "Figs.", "Eq.", "Eqs.", "vs.", "cf.", "approx.", "Jan.", "Feb.", "Mar.", "Apr.",
        "Jun.", "Jul.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "St.", "Vol.", "pp.", "p.", "Sec.", "Table.", "etc.", "resp.",
    ];
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut start: Option<(u32, Region)> = None;
    let flush = |cur: &mut String, start: &mut Option<(u32, Region)>, out: &mut Vec<Sentence>| {
        let t = cur.trim();
        if t.chars().filter(|c| c.is_alphabetic()).count() >= 3 {
            if let Some((page, region)) = *start {
                out.push(Sentence { page, text: t.to_string(), region, foot: false });
            }
        }
        cur.clear();
        *start = None;
    };
    for (i, (page, region, text, ends)) in lines.iter().enumerate() {
        // A part of the paper begins: the sentence before it ends.
        if i > 0 && lines[i - 1].1 != *region {
            flush(&mut cur, &mut start, &mut out);
        }
        for word in text.split_whitespace() {
            if start.is_none() {
                start = Some((*page, *region));
            }
            if cur.ends_with('-') && word.chars().next().is_some_and(|c| c.is_lowercase()) && cur.len() > 1 && !cur.ends_with(" -") {
                // A word broken at the end of a line.
                cur.pop();
                cur.push_str(word);
            } else {
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(word);
            }
            let ends = (word.ends_with('.') || word.ends_with('?') || word.ends_with('!') || word.ends_with(".\"") || word.ends_with(".)"))
                && !ABBREVIATIONS.contains(&word)
                && !(word.len() == 2 && word.chars().next().is_some_and(|c| c.is_uppercase()));
            if ends {
                flush(&mut cur, &mut start, &mut out);
            }
        }
        if *ends && !cur.ends_with('-') {
            flush(&mut cur, &mut start, &mut out);
        }
    }
    flush(&mut cur, &mut start, &mut out);
    out
}

/// The lines a paper's sentences are made of: the body's, a heading ending the paragraph before
/// it, tables left out; or its footnotes'.
pub(crate) fn sentence_lines<'a>(lines: &'a [Line], range: std::ops::Range<usize>, skip: &std::collections::HashSet<usize>, region: impl Fn(usize) -> Region, foot: bool) -> Vec<(u32, Region, &'a str, bool)> {
    let want = if foot { Kind::Foot } else { Kind::Body };
    let mut out: Vec<(u32, Region, &str, bool)> = Vec::new();
    for i in range {
        let Some(l) = lines.get(i) else { break };
        if skip.contains(&i) {
            if let Some(last) = out.last_mut() {
                last.3 = true;
            }
            continue;
        }
        if l.kind == want {
            out.push((l.page, region(i), l.text.as_str(), l.ends));
        }
    }
    out
}

/// The body's sentences and the footnotes', each footnote's after its page's body.
pub(crate) fn all_sentences(lines: &[Line], range: std::ops::Range<usize>, skip: &std::collections::HashSet<usize>, region: impl Fn(usize) -> Region + Copy) -> Vec<Sentence> {
    let body = sentences(&sentence_lines(lines, range.clone(), skip, region, false));
    let mut feet = sentences(&sentence_lines(lines, range, skip, region, true));
    if feet.is_empty() {
        return body;
    }
    for s in feet.iter_mut() {
        s.foot = true;
    }
    // Stable: on each page the body's first (a sentence running on from the page before counts as its first page's).
    let mut all: Vec<(u32, bool, Sentence)> = body.into_iter().map(|s| (s.page, false, s)).chain(feet.into_iter().map(|s| (s.page, true, s))).collect();
    all.sort_by_key(|a| (a.0, a.1));
    all.into_iter().map(|a| a.2).collect()
}

pub fn structure(p: &Pages) -> Paper {
    let body = body_size(&p.lines);
    let mut headings: Vec<Heading> = Vec::new();
    let mut numbered = Vec::new();
    for (i, l) in p.lines.iter().enumerate() {
        if is_heading(l, body) {
            let (title, level, n) = parse_heading(&l.text);
            numbered.push(n);
            headings.push(Heading { title, level, page: l.page, line: i });
        }
    }
    // An unnumbered heading set smaller than the paper's sections' (or in plain type where theirs
    // is bold) is a subsection's, so it does not end the section it is in.
    let known = |t: &str| introduction_title().is_match(t) || references_title().is_match(t) || t.eq_ignore_ascii_case("conclusion") || t.eq_ignore_ascii_case("conclusions");
    let tops: Vec<&Line> = headings.iter().zip(&numbered).filter(|(h, n)| (**n && h.level == 1) || known(&h.title)).map(|(h, _)| &p.lines[h.line]).collect();
    if !tops.is_empty() {
        let mut sizes: Vec<f32> = tops.iter().map(|l| l.size).collect();
        sizes.sort_by(|a, b| a.total_cmp(b));
        let size = sizes[sizes.len() / 2];
        let bold = tops.iter().filter(|l| l.bold).count() * 2 > tops.len();
        for (h, n) in headings.iter_mut().zip(&numbered) {
            let l = &p.lines[h.line];
            if !n && !known(&h.title) && !appendix_title().is_match(&h.title) && (l.size < size - 0.5 || (bold && !l.bold && l.size < size + 0.5)) {
                h.level = 2;
            }
        }
    }
    // Where each part begins.
    let n = p.lines.len();
    let first_heading = headings.first().map(|h| h.line).unwrap_or(0);
    let intro = headings.iter().position(|h| introduction_title().is_match(&h.title));
    let refs = headings.iter().position(|h| references_title().is_match(&h.title));
    let data = headings
        .iter()
        .enumerate()
        .skip(intro.map(|i| i + 1).unwrap_or(0))
        // After the introduction, or past the first page when there is no heading for it (tables make
        // thousands of short lines, so a share of the lines says little of where in the paper a heading is).
        .find(|(i, h)| is_data_title(&h.title) && refs.is_none_or(|r| *i < r) && (intro.is_some() || h.page > 1))
        .map(|(i, _)| i);
    let mut region = vec![Region::Body; n];
    for r in region.iter_mut().take(first_heading) {
        *r = Region::Front;
    }
    if let Some(d) = data {
        let level = headings[d].level;
        let end = headings[d + 1..].iter().find(|h| h.level <= level).map(|h| h.line).unwrap_or(n);
        for r in region.iter_mut().take(end).skip(headings[d].line) {
            *r = Region::Data;
        }
    }
    if let Some(r) = refs {
        // To the end, or to an appendix after them.
        let start = headings[r].line;
        let appendix_after = headings[r + 1..].iter().find(|h| appendix_title().is_match(&h.title)).map(|h| h.line);
        for x in region.iter_mut().take(appendix_after.unwrap_or(n)).skip(start) {
            *x = Region::References;
        }
    }
    for (i, h) in headings.iter().enumerate() {
        if appendix_title().is_match(&h.title) {
            let end = headings[i + 1..].iter().find(|x| references_title().is_match(&x.title)).map(|x| x.line).unwrap_or(n);
            for x in region.iter_mut().take(end).skip(h.line) {
                *x = Region::Appendix;
            }
        }
    }
    let heading_lines: std::collections::HashSet<usize> = headings.iter().map(|h| h.line).collect();
    let sentences = all_sentences(&p.lines, 0..n, &heading_lines, |i| region[i]);
    Paper { data_title: data.map(|d| headings[d].title.clone()), data_found: data.is_some(), headings, sentences }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(page: u32, text: &str, size: f32, bold: bool) -> Line {
        Line { page, text: text.to_string(), size, bold, x0: 72.0, x1: 500.0, ..Line::default() }
    }

    fn body(page: u32, text: &str) -> Line {
        line(page, text, 10.0, false)
    }

    #[test]
    fn a_smaller_unnumbered_heading_is_a_subsections_and_keeps_the_data_section_open() {
        let mut lines = vec![line(1, "1. Introduction", 12.0, true)];
        lines.extend((0..20).map(|i| body(1, &format!("Sentence {i} of the introduction says what the paper does."))));
        lines.push(line(2, "2. Data", 12.0, true));
        lines.push(body(2, "We obtain returns from CRSP."));
        lines.push(line(2, "Sample selection", 10.0, true));
        lines.push(body(2, "We drop financial firms from the Compustat sample."));
        lines.push(line(3, "3. Results", 12.0, true));
        lines.push(body(3, "The results follow."));
        let p = structure(&Pages { lines, pages: 3, scanned: false, ocr: false });
        let sub = p.headings.iter().find(|h| h.title == "Sample selection").unwrap();
        assert_eq!(sub.level, 2);
        let region = |t: &str| p.sentences.iter().find(|s| s.text.starts_with(t)).map(|s| s.region);
        assert_eq!(region("We drop financial firms"), Some(Region::Data));
        assert_eq!(region("The results follow"), Some(Region::Body));
    }

    fn paper() -> Pages {
        let mut lines = vec![
            line(1, "Cash and the Cycle", 16.0, true),
            body(1, "We study how firms hold cash over the cycle."),
            line(1, "1. Introduction", 10.0, true),
            body(1, "Prior work uses CRSP (Smith, 2010) and TAQ data."),
        ];
        for i in 0..30 {
            lines.push(body(1, &format!("Filler sentence number {i} of the introduction.")));
        }
        lines.extend([
            line(2, "2. Sample selection and descriptive statistics", 10.0, true),
            body(2, "We obtain stock returns from CRSP and accounting data from Com-"),
            body(2, "pustat for 1980 to 2018, following Smith et al. (2010) and the U.S."),
            body(2, "convention. We exclude financial firms."),
            line(2, "2.1 Variables", 10.0, false),
            body(2, "Leverage is DLTT/AT."),
            line(3, "3. Results", 10.0, true),
            body(3, "Table 2 reports the results. 1 2.5 3.1 4.2"),
            line(3, "3 0.12 0.45 0.78 0.91 1.23", 10.0, false),
            line(4, "References", 10.0, true),
            body(4, "Smith, J., 2010. Using Compustat. Journal of Finance 1, 1-10."),
            line(5, "Appendix A. Variable definitions", 10.0, true),
            body(5, "Size is the log of AT from Compustat."),
        ]);
        Pages { lines, pages: 5, scanned: false, ocr: false }
    }

    #[test]
    fn headings_and_parts() {
        let p = structure(&paper());
        let titles: Vec<(&str, u8)> = p.headings.iter().map(|h| (h.title.as_str(), h.level)).collect();
        assert_eq!(
            titles,
            [("Cash and the Cycle", 1), ("Introduction", 1), ("Sample selection and descriptive statistics", 1), ("Variables", 2), ("Results", 1), ("References", 1), ("Appendix A. Variable definitions", 1)]
        );
        assert!(p.data_found);
        assert_eq!(p.data_title.as_deref(), Some("Sample selection and descriptive statistics"));
        let region_of = |needle: &str| p.sentences.iter().find(|s| s.text.contains(needle)).map(|s| s.region);
        assert_eq!(region_of("We obtain stock returns"), Some(Region::Data));
        assert_eq!(region_of("DLTT/AT"), Some(Region::Data), "a subsection belongs to its section");
        assert_eq!(region_of("Table 2 reports"), Some(Region::Body));
        assert_eq!(region_of("Using Compustat"), Some(Region::References));
        assert_eq!(region_of("log of AT"), Some(Region::Appendix));
        assert_eq!(region_of("Prior work uses CRSP"), Some(Region::Body));
    }

    #[test]
    fn headings_with_their_first_letter_apart() {
        assert_eq!(parse_heading("I ntroduction").0, "Introduction");
        assert_eq!(parse_heading("4. E mpirical Analysis of S yndicate Ownership").0, "Empirical Analysis of Syndicate Ownership");
        assert_eq!(parse_heading("A Simple Model").0, "A Simple Model");
        assert_eq!(parse_heading("A model of loans").0, "A model of loans");
    }

    #[test]
    fn sentences_mend_broken_words_and_keep_abbreviations() {
        let p = structure(&paper());
        let s = p.sentences.iter().find(|s| s.text.starts_with("We obtain")).unwrap();
        assert_eq!(s.text, "We obtain stock returns from CRSP and accounting data from Compustat for 1980 to 2018, following Smith et al. (2010) and the U.S. convention.");
        assert_eq!(s.page, 2);
    }

    #[test]
    fn oddly_named_and_missing_data_sections() {
        let mut p = paper();
        p.lines[34].text = "II. Empirical Setting".into();
        let s = structure(&p);
        assert_eq!(s.data_title.as_deref(), Some("Empirical Setting"));
        let mut q = paper();
        q.lines[34].text = "2. Main analysis".into();
        let s = structure(&q);
        assert!(!s.data_found);
        assert!(s.sentences.iter().all(|x| x.region != Region::Data));
    }
}

#[cfg(test)]
pub(crate) mod real {
    use std::path::PathBuf;

    /// The PDFs of `FRDS_LIT_AUDIT` (a folder), on this device (not only in the cloud), at most `n`.
    pub(crate) fn papers(n: usize) -> Vec<PathBuf> {
        let Ok(dir) = std::env::var("FRDS_LIT_AUDIT") else { return Vec::new() };
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdf"))).collect();
        v.sort();
        #[cfg(windows)]
        v.retain(|p| {
            use std::os::windows::fs::MetadataExt;
            std::fs::metadata(p).map(|m| m.file_attributes() & (0x0040_0000 | 0x0004_0000 | 0x1000) == 0).unwrap_or(false)
        });
        // A held-out set starts further in (FRDS_LIT_SKIP).
        let skip = std::env::var("FRDS_LIT_SKIP").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
        v.drain(..skip.min(v.len()));
        v.truncate(n);
        v
    }

    /// How often a data section is found in real papers (counts only).
    #[test]
    #[ignore]
    fn real_structure() {
        let (mut text, mut found, mut refs) = (0, 0, 0);
        let mut titles = std::collections::BTreeMap::new();
        for p in papers(40) {
            let Ok(pages) = crate::text::read_pdf(&std::fs::read(&p).unwrap(), 80) else { continue };
            if pages.scanned {
                continue;
            }
            text += 1;
            let s = super::structure(&pages);
            if s.data_found {
                found += 1;
                *titles.entry(s.data_title.clone().unwrap().to_lowercase().split_whitespace().take(3).collect::<Vec<_>>().join(" ")).or_insert(0) += 1;
            } else if std::env::var("SHOW").is_ok() {
                println!("no data section: {} ({} headings: {:?})", p.file_name().unwrap().to_string_lossy(), s.headings.len(), s.headings.iter().take(12).map(|h| h.title.chars().take(40).collect::<String>()).collect::<Vec<_>>());
            }
            if s.sentences.iter().any(|x| x.region == super::Region::References) {
                refs += 1;
            }
        }
        println!("{text} papers with text: data section found in {found}, references found in {refs}");
        println!("data titles: {titles:?}");
    }
}

#[cfg(test)]
mod debug_one {
    #[test]
    #[ignore]
    fn one_structure() {
        let Ok(f) = std::env::var("ONE") else { return };
        let pages = crate::text::read_pdf(&std::fs::read(f).unwrap(), 80).unwrap();
        let s = super::structure(&pages);
        for h in &s.headings {
            println!("{:>5} L{} p{} {}", h.line, h.level, h.page, h.title.chars().take(60).collect::<String>());
        }
        println!("lines {}", pages.lines.len());
    }
}
