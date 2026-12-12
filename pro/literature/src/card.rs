//! A paper's card, by rules: its abstract, the question it asks, its
//! research design (difference in differences, instruments, a discontinuity
//! …) and the instrument, what it finds and how it concludes. Every value is
//! a sentence of the paper with its page, never words of frds's own; a part
//! the rules do not find is left empty.

use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::findings::Evidence;
use crate::structure::{Paper, Region, Sentence};
use crate::text::Pages;

/// Sentences kept at most for each part.
const MOST: usize = 3;

/// A research design and the sentences that say the paper uses it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Design {
    /// "did", "iv", "rdd", "event", "synth", "matching", "natural", "structural", "fe".
    pub id: String,
    pub name: String,
    /// Sentences of the paper's own text that name it, outside its references.
    pub mentions: u32,
    pub evidence: Vec<Evidence>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Card {
    pub summary: Vec<Evidence>,
    pub question: Vec<Evidence>,
    pub designs: Vec<Design>,
    pub instrument: Vec<Evidence>,
    pub findings: Vec<Evidence>,
    pub conclusion: Vec<Evidence>,
}

fn re(cell: &'static OnceLock<Regex>, p: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(p).unwrap())
}

/// The designs frds knows, each by the words that name it. A design named only once in passing,
/// or only as others' ("prior studies use instruments"), is weaker than one the authors say they use.
fn designs() -> &'static [(&'static str, &'static str, Regex)] {
    static D: OnceLock<Vec<(&'static str, &'static str, Regex)>> = OnceLock::new();
    D.get_or_init(|| {
        [
            ("did", "Difference in differences", r"(?i)\bdiff(?:erence)?s?[- ]in[- ]diff(?:erence)?s?\b|\b(?-i:DiD|DID|DD)\b(?:\s+(?:estimat|design|regression|specification|framework|approach|model))|\btriple[- ]diff|\bstaggered (?:adoption|treatment|rollout|introduction)|\bparallel[- ]trends?\b"),
            ("iv", "Instrumental variables", r"(?i)\binstrumental[- ]variables?\b|\btwo[- ]stage least squares\b|\b(?-i:2SLS|IV)\b (?:estimat|regression|specification|approach|strategy)|\bexclusion restriction\b|\bas an instrument\b|\binstrument (?:for|it with)\b|\bfirst[- ]stage (?:F|regression|estimate)"),
            ("rdd", "Regression discontinuity", r"(?i)\bregression[- ]discontinuit(?:y|ies)\b|\b(?-i:RDD|RD) (?:design|estimate|approach)|\bdiscontinuity design\b|\bbandwidth around the (?:threshold|cutoff)"),
            ("event", "Event study", r"(?i)\bevent[- ]stud(?:y|ies)\b|\bcumulative abnormal returns?\b|\babnormal returns? around\b|\bevent window\b"),
            ("synth", "Synthetic control", r"(?i)\bsynthetic control\b"),
            ("matching", "Matching", r"(?i)\bpropensity[- ]score\b|\bcoarsened exact matching\b|\bnearest[- ]neighbou?r match|\bmatched (?:control )?sample\b"),
            ("natural", "Natural experiment", r"(?i)\b(?:quasi[- ])?natural experiment\b|\bexogenous (?:shock|variation)\b"),
            ("structural", "Structural model", r"(?i)\b(?:estimate|calibrate)s? (?:a|the|our) (?:dynamic )?structural model\b|\bstructural estimation\b|\bsimulated method of moments\b"),
            ("fe", "Panel with fixed effects", r"(?i)\b(?:firm|bank|fund|individual|state|county|industry[- ]by[- ]year|year)[- ]fixed[- ]effects?\b"),
        ]
        .into_iter()
        .map(|(id, name, p)| (id, name, Regex::new(p).unwrap()))
        .collect()
    })
}

/// Others' work, not the paper's: "Smith (2010) uses an instrument", "prior studies employ".
fn others() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:prior|previous|earlier|existing|related) (?:work|studies|literature|research|papers?)\b|\bet al\.|\(\d{4}[a-z]?\)|\b(?:19|20)\d{2}[a-z]?\)")
}

/// The authors saying what they do: "we", "our", "this paper".
fn ours() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:we|our|us)\b|\bthis (?:paper|study|article)\b")
}

fn question_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:this (?:paper|study|article)|we)\b[^.;]{0,40}?\b(?:stud(?:y|ies)|examines?|investigates?|asks?|explores?|analy[sz]es?|tests? (?:whether|if|how)|quantif(?:y|ies)|estimates? (?:the|how|whether))\b|\b(?:the )?(?:research )?question (?:we|of this paper)\b")
}

fn finding_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\bwe (?:also )?(?:find|show|document|demonstrate|provide (?:\w+ )?evidence|observe|establish)\b|\bour (?:main |key |central )?(?:results?|findings?|estimates?|evidence) (?:show|suggest|indicate|imply|reveal|confirm)|\b(?:results?|findings?) (?:show|suggest|indicate) that\b")
}

fn instrument_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:as an? (?:\w+ )?instrument|instrument(?:s|ed)? (?:for|it with|them with)|(?:our|the|we use|we exploit) (?:\w+ ){0,3}instruments?\b|instrumental variables?\b|exclusion restriction)")
}

/// "Instrument" that is not the econometric one: a financial instrument, a policy instrument.
fn not_instrument() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:financial|debt|equity|hybrid|derivative|monetary|policy|money[- ]market|hedging|capital|credit|survey|measurement|musical) instruments?\b")
}

fn abstract_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)^\s*abstract\b[\s.:—–-]*")
}

fn conclusion_title() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)^(?:conclusions?|concluding (?:remarks|comments|thoughts)|summary and conclusions?|discussion and conclusions?)\b")
}

fn ev(s: &Sentence) -> Evidence {
    Evidence { page: s.page, sentence: s.text.clone() }
}

/// A sentence a reader can take as one: long enough, not a table's row of numbers.
fn readable(s: &Sentence) -> bool {
    let words = s.text.split_whitespace().count();
    let digits = s.text.chars().filter(|c| c.is_ascii_digit()).count();
    (6..=90).contains(&words) && digits * 4 < s.text.len()
}

/// Others' work cited, not the authors' own words.
fn theirs(s: &Sentence) -> bool {
    others().is_match(&s.text) && !ours().is_match(&s.text) || s.text.starts_with("Prior ") || s.text.starts_with("Previous ")
}

/// The paper's own text, in order: not its references.
fn own(p: &Paper) -> impl Iterator<Item = &Sentence> {
    p.sentences.iter().filter(|s| s.region != Region::References && readable(s))
}

/// The card of a paper read into `pages` and `paper`.
pub fn card(pages: &Pages, paper: &Paper) -> Card {
    Card { summary: summary(pages, paper), question: question(paper), designs: designs_of(paper), instrument: instrument(paper), findings: findings(paper), conclusion: conclusion(pages, paper) }
}

/// Front matter that is not the abstract: affiliations, thanks, codes, a repository's stamp.
fn not_abstract() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)@|\bwe (?:thank|are grateful|acknowledge)|\backnowledg|\bcorresponding author|\bJEL\b|\bkey ?words\b|©|\bcopyright\b|\belectronic copy\b|\bavailable at\b|\bdownloaded\b|\bterms (?:of|and) (?:use|conditions)|\bthis (?:version|draft)\b|\bworking paper\b|\buniversity\b|\bschool of\b|\bdepartment of\b|\bphone\b|\bemail\b|https?://|\bjstor\b|\bwiley\b|\belsevier\b")
}

/// The abstract: from "Abstract" on the first pages to the next heading; else, the paper's opening
/// paragraph before its introduction (most journals do not label it).
fn summary(pages: &Pages, p: &Paper) -> Vec<Evidence> {
    let take = |from: usize, to: usize, strip: bool| -> Vec<Evidence> {
        let lines: Vec<(u32, Region, &str)> = pages.lines[from..to.min(pages.lines.len())].iter().map(|l| (l.page, Region::Front, l.text.as_str())).collect();
        crate::structure::sentences(&lines)
            .iter()
            .filter(|s| readable(s) && s.text.split_whitespace().count() >= 10 && !not_abstract().is_match(&s.text))
            .take(6)
            .map(|s| Evidence { page: s.page, sentence: if strip { abstract_re().replace(&s.text, "").into_owned() } else { s.text.clone() } })
            .collect()
    };
    if let Some(start) = pages.lines.iter().position(|l| l.page <= 3 && abstract_re().is_match(&l.text)) {
        let end = p.headings.iter().map(|h| h.line).find(|&h| h > start).unwrap_or(pages.lines.len()).min(start + 40);
        let out = take(start, end, true);
        if !out.is_empty() {
            return out;
        }
    }
    // Before the introduction, on its first pages (a repository's cover page may come first).
    let intro = p.headings.iter().find(|h| h.page <= 3 && h.title.to_lowercase().starts_with("introduction")).map(|h| h.line);
    let end = intro.unwrap_or_else(|| pages.lines.iter().position(|l| l.page > 2).unwrap_or(pages.lines.len()));
    let start = end.saturating_sub(60);
    take(start, end, false)
}

/// The question: the first sentences that say what the paper studies, from its front and introduction.
fn question(p: &Paper) -> Vec<Evidence> {
    own(p).filter(|s| s.page <= 6 && question_re().is_match(&s.text)).take(2).map(ev).collect()
}

fn designs_of(p: &Paper) -> Vec<Design> {
    let mut out: Vec<Design> = Vec::new();
    for (id, name, r) in designs() {
        let hits: Vec<&Sentence> = own(p).filter(|s| r.is_match(&s.text)).collect();
        if hits.is_empty() {
            continue;
        }
        let mine: Vec<&Sentence> = hits.iter().copied().filter(|s| !theirs(s)).collect();
        if mine.is_empty() {
            continue;
        }
        // The authors' own words first ("we use a difference-in-differences design").
        let mut best = mine.clone();
        best.sort_by_key(|s| (!ours().is_match(&s.text), s.region == Region::Appendix));
        out.push(Design { id: id.to_string(), name: name.to_string(), mentions: mine.len() as u32, evidence: best.into_iter().take(MOST).map(ev).collect() });
    }
    out.sort_by_key(|d| std::cmp::Reverse(d.mentions));
    // Fixed effects go last: the design is what the rest say.
    out.sort_by_key(|d| d.id == "fe");
    out
}

/// What the paper instruments with: the sentences that say so, its own first.
fn instrument(p: &Paper) -> Vec<Evidence> {
    let mut hits: Vec<&Sentence> = own(p).filter(|s| instrument_re().is_match(&s.text) && !not_instrument().is_match(&s.text) && !theirs(s)).collect();
    hits.sort_by_key(|s| !ours().is_match(&s.text));
    hits.into_iter().take(MOST).map(ev).collect()
}

/// What it finds: the authors' "we find" sentences, the abstract's and introduction's first.
fn findings(p: &Paper) -> Vec<Evidence> {
    let mut hits: Vec<&Sentence> = own(p).filter(|s| finding_re().is_match(&s.text) && !others().is_match(&s.text)).collect();
    hits.sort_by_key(|s| s.region != Region::Front);
    let mut seen = std::collections::HashSet::new();
    hits.into_iter().filter(|s| seen.insert(crate::text::normalise(&s.text))).take(MOST).map(ev).collect()
}

/// How it concludes: the first sentences under its conclusion's heading, found as a reader would
/// (a short line, numbered or not, before the references) when the heading was not marked as one.
fn conclusion(pages: &Pages, p: &Paper) -> Vec<Evidence> {
    let refs = p.headings.iter().find(|h| h.title.to_lowercase().starts_with("reference") || h.title.to_lowercase().starts_with("bibliography")).map(|h| h.line).unwrap_or(pages.lines.len());
    static NUM: OnceLock<Regex> = OnceLock::new();
    let numbered = re(&NUM, r"^(?:\d{1,2}\.?|[IVX]{1,5}\.|[A-H]\.)?\s*");
    let at = (0..refs.min(pages.lines.len())).rev().find(|&i| {
        let t = pages.lines[i].text.trim();
        let title = numbered.replace(t, "");
        t.split_whitespace().count() <= 5 && !t.ends_with('.') && title.chars().next().is_some_and(char::is_uppercase) && conclusion_title().is_match(&title)
    });
    let Some(at) = at else { return Vec::new() };
    let end = p.headings.iter().map(|h| h.line).find(|&h| h > at).unwrap_or(refs).min(at + 80).min(refs);
    let lines: Vec<(u32, Region, &str)> = pages.lines[at + 1..end.max(at + 1)].iter().map(|l| (l.page, Region::Body, l.text.as_str())).collect();
    crate::structure::sentences(&lines).iter().filter(|s| readable(s)).take(MOST).map(ev).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::Line;

    fn line(page: u32, text: &str, size: f32, bold: bool) -> Line {
        Line { page, text: text.to_string(), size, bold, x0: 72.0, x1: 500.0, y: 0.0 }
    }

    fn paper() -> Pages {
        let b = |page, t: &str| line(page, t, 10.0, false);
        let mut lines = vec![
            line(1, "Branch Closures and Small Business Credit", 16.0, true),
            b(1, "Abstract. We study how bank branch closures affect lending to small firms in rural counties."),
            b(1, "We find that a closure reduces local small business lending by eight percent for six years."),
            line(1, "1. Introduction", 10.0, true),
            b(1, "This paper asks whether the loss of a nearby branch changes who gets credit and on what terms."),
            b(1, "Prior studies use instruments for bank health (Smith, 2010) to identify supply effects."),
        ];
        for i in 0..20 {
            lines.push(b(2, &format!("Filler sentence number {i} of the introduction says little.")));
        }
        lines.extend([
            line(3, "2. Empirical strategy", 10.0, true),
            b(3, "We use a difference-in-differences design that compares counties with and without a closure."),
            b(3, "We instrument for closures with mergers of banks headquartered in other states."),
            b(3, "The exclusion restriction is that such mergers affect lending only through closures."),
            b(3, "All regressions include county fixed effects and year fixed effects, with firm fixed effects in Table 5."),
            b(3, "Our estimates rely on parallel trends before the closure, which Figure 2 supports."),
            b(3, "Banks hedge with derivatives and other financial instruments of many kinds."),
            line(4, "5. Conclusion", 10.0, true),
            b(4, "Branch closures leave lasting gaps in credit to small firms in the counties that lose them."),
            b(4, "Policies that slow closures in places with few lenders may protect small business credit."),
            line(5, "References", 10.0, true),
            b(5, "Jones, A., 2015. A regression discontinuity design in banking. Journal of Made-up Finance 1, 1-20."),
        ]);
        Pages { lines, pages: 5, scanned: false }
    }

    fn card_of(p: &Pages) -> Card {
        card(p, &crate::structure::structure(p))
    }

    #[test]
    fn a_card_is_the_paper_s_own_sentences_with_their_pages() {
        let c = card_of(&paper());
        assert!(c.summary[0].sentence.starts_with("We study how bank branch closures"), "{:?}", c.summary);
        assert_eq!(c.summary[0].page, 1);
        assert!(c.question.iter().any(|e| e.sentence.starts_with("This paper asks whether")), "{:?}", c.question);
        assert!(c.findings[0].sentence.starts_with("We find that a closure reduces"), "{:?}", c.findings);
        assert!(c.conclusion[0].sentence.starts_with("Branch closures leave lasting gaps"), "{:?}", c.conclusion);
        assert_eq!(c.conclusion[0].page, 4);
    }

    #[test]
    fn designs_are_the_authors_own_not_those_they_cite() {
        let c = card_of(&paper());
        let ids: Vec<&str> = c.designs.iter().map(|d| d.id.as_str()).collect();
        assert!(ids.contains(&"did") && ids.contains(&"iv"), "{ids:?}");
        assert!(!ids.contains(&"rdd"), "a discontinuity named only in the references is not the paper's");
        assert_eq!(ids.last(), Some(&"fe"), "fixed effects come last");
        let did = c.designs.iter().find(|d| d.id == "did").unwrap();
        assert!(did.evidence[0].sentence.starts_with("We use a difference-in-differences design"));
        assert_eq!(did.evidence[0].page, 3);
    }

    #[test]
    fn the_instrument_is_the_econometric_one() {
        let c = card_of(&paper());
        assert!(c.instrument[0].sentence.starts_with("We instrument for closures with mergers"), "{:?}", c.instrument);
        assert!(c.instrument.iter().all(|e| !e.sentence.contains("financial instruments")));
        assert!(c.instrument.iter().all(|e| !e.sentence.contains("Smith, 2010")), "others' instruments are not the paper's");
    }

    #[test]
    fn a_paper_without_these_has_an_empty_card() {
        let p = Pages { lines: vec![line(1, "A note", 16.0, true), line(1, "Some text without any of it here at all.", 10.0, false)], pages: 1, scanned: false };
        let c = card_of(&p);
        assert!(c.designs.is_empty() && c.instrument.is_empty() && c.conclusion.is_empty());
    }
}

/// How often each part of the card is found in real papers (counts only): `FRDS_LIT_AUDIT=<folder>`.
#[cfg(test)]
mod real {
    #[test]
    #[ignore]
    fn card_parts_found() {
        let papers = crate::structure::real::papers(400);
        let (mut n, mut parts) = (0, [0usize; 6]);
        let mut designs = std::collections::BTreeMap::new();
        for p in &papers {
            let Ok(pages) = crate::text::read_pdf(&std::fs::read(p).unwrap(), crate::MOST_PAGES) else { continue };
            if pages.scanned {
                continue;
            }
            n += 1;
            let c = super::card(&pages, &crate::structure::structure(&pages));
            for (i, found) in [!c.summary.is_empty(), !c.question.is_empty(), !c.designs.is_empty(), !c.instrument.is_empty(), !c.findings.is_empty(), !c.conclusion.is_empty()].into_iter().enumerate() {
                parts[i] += found as usize;
            }
            for d in &c.designs {
                *designs.entry(d.id.clone()).or_insert(0) += 1;
            }
        }
        println!("{n} papers: summary {} question {} design {} instrument {} findings {} conclusion {}; designs {designs:?}", parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]);
    }
}

