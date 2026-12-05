//! What a paper says about its data, each finding with the sentence that
//! says it and its page.
//!
//! A database is **used** when it is named in the data section or the
//! appendix, or in a sentence where the authors get data from it ("we
//! obtain … from", "data are drawn from", "the X database"); **mentioned**
//! when it is named elsewhere, or in a sentence citing others' work; never
//! counted from the references.

use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::catalogue::{databases, filters};
use crate::structure::{Paper, Region, Sentence};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub page: u32,
    pub sentence: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Use {
    Used,
    Mentioned,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatabaseFinding {
    pub id: String,
    pub name: String,
    pub family: String,
    #[serde(rename = "use")]
    pub use_: Use,
    /// The strongest first, at most three.
    pub evidence: Vec<Evidence>,
    /// A model, checking the rules, decided its use (stage 2).
    #[serde(default, rename = "byModel")]
    pub by_model: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Period {
    pub from: i32,
    pub to: i32,
    pub evidence: Evidence,
    /// Given by a model (stage 2).
    #[serde(default, rename = "byModel")]
    pub by_model: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Valued {
    /// A filter's id or a frequency.
    pub id: String,
    pub label: String,
    /// A filter's value when it has one ($5, 1%).
    pub value: Option<String>,
    pub evidence: Evidence,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Variable {
    pub mnemonic: String,
    pub database: String,
    pub evidence: Evidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Confidence {
    /// The data section was found by its heading.
    Section,
    /// No data section heading: the body stood in for it.
    Body,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Findings {
    pub databases: Vec<DatabaseFinding>,
    pub period: Option<Period>,
    pub frequency: Option<Valued>,
    pub sizes: Vec<Valued>,
    pub filters: Vec<Valued>,
    pub variables: Vec<Variable>,
    pub confidence: Confidence,
    pub data_title: Option<String>,
    /// The model that checked these findings, if one did (stage 2).
    #[serde(default)]
    pub model: Option<String>,
}

fn re(cell: &'static OnceLock<Regex>, p: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(p).unwrap())
}

/// The authors getting data from somewhere.
fn acquisition() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(
        &R,
        r"(?i)\b(?:as reported (?:on|in|by)|as per (?:the )?|based on (?:data (?:from|in) )?|according to (?:the )?)[A-Z]|(?:\b(?:we|our|my|this (?:paper|study|article))\b|(?-i:(?:^|[^/\w])I ))[^.;]{0,80}\b(?:obtain|collect|gather|download|retriev|extract|merg|match|link|use|employ|draw|rely|combin|construct|identif|start|begin|take|get|compile|supplement|augment)|\b(?:data|information|returns|prices|figures|variables|forecasts|holdings|ratings|filings|observations)\b[^.;]{0,40}\b(?:are|is|were|was|come|comes)\b[^.;]{0,20}\b(?:obtained|collected|taken|drawn|downloaded|retrieved|extracted|from|sourced|provided)|\b(?:obtained|collected|taken|drawn|downloaded|retrieved|extracted|sourced|provided by)\b[^.;]{0,30}\bfrom\b|\bfrom (?:the )?[A-Z][^.;]{0,40}\b(?:database|data ?set|files?|tapes?|sample|universe)\b|\bintersection of\b|\bmust (?:also )?have (?:data|information)\b|\b(?:readily )?available (?:in|on|from) (?:the )?[A-Z]|\bdata from\b|\bsample (?:of|consists|comprises|includes)\b",
    )
}

/// Someone else's work: "(Smith, 2010)", "Smith et al. (2010) use".
fn citation() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"\([A-Z][A-Za-z'\-]+(?: (?:et al\.|and [A-Z][A-Za-z'\-]+))?,? (?:19|20)\d\d[a-z]?(?:[;,] [^)]*)?\)|\b[A-Z][A-Za-z'\-]+(?: (?:et al\.|and [A-Z][A-Za-z'\-]+))? \((?:19|20)\d\d[a-z]?\)")
}

const BEGIN_WEIGHT: f32 = 10.0;

/// Where the authors say their sample ends up.
fn finals() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\bfinal sample\b|\bafter (?:applying|imposing|these)\b|\bresult(?:s|ing)? in (?:a|our) (?:final )?sample\b")
}

/// A sentence about what other authors did.
fn theirs() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"^(?:They|The authors|He|She|These authors)\b")
}

/// Where the authors say their sample starts.
fn begins() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:we|I) (?:begin|start) with\b|\binitial sample\b|\bstarting sample\b")
}

/// The first person: what the authors do.
fn ours() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:we|our|us|my|this (?:paper|study|article))\b|(?-i:(?:^|[^/\w])I )")
}

/// How strongly a sentence shows a named database is used: 2 used, 1 weakly, 0 mentioned.
fn strength(s: &Sentence, at: usize) -> u8 {
    let get = acquisition().is_match(&s.text);
    // A citation after the database is named ("Analyst data come from IBES, ... from Gompers et al. (2003)")
    // is about something else in the sentence.
    let cites = citation().find(&s.text).is_some_and(|m| m.start() < at);
    let mine = ours().is_match(&s.text);
    match s.region {
        Region::References => 0,
        Region::Data | Region::Appendix => {
            // In the data section, a sentence only about others' work is still only a mention.
            if cites && !mine && !get {
                1
            } else {
                2
            }
        }
        Region::Front | Region::Body => {
            if get && (mine || !cites) {
                2
            } else {
                0
            }
        }
    }
}

fn databases_of(p: &Paper) -> Vec<DatabaseFinding> {
    let mut out = Vec::new();
    for d in databases() {
        let mut best: Vec<(u8, &Sentence)> = Vec::new();
        for s in &p.sentences {
            if s.region == Region::References || d.mentions(&s.text).is_empty() {
                continue;
            }
            let at = d.mentions(&s.text)[0].0;
            best.push((strength(s, at), s));
        }
        if best.is_empty() {
            continue;
        }
        // The strongest evidence first, then in the order of the paper.
        best.sort_by_key(|b| std::cmp::Reverse(b.0));
        let top = best[0].0;
        let use_ = if top >= 2 || (top == 1 && !p.data_found) { Use::Used } else { Use::Mentioned };
        let use_ = if top == 1 && p.data_found {
            // Named in the data section only in passing: used when named there twice or more.
            if best.iter().filter(|b| b.0 >= 1).count() >= 2 {
                Use::Used
            } else {
                Use::Mentioned
            }
        } else {
            use_
        };
        out.push(DatabaseFinding {
            id: d.id.clone(),
            name: d.name.clone(),
            family: d.family.clone(),
            use_,
            evidence: best.iter().take(3).map(|(_, s)| Evidence { page: s.page, sentence: s.text.clone() }).collect(),
            by_model: false,
        });
    }
    // A paper using Markit's CDS data that also says just "Markit" means the same data, unless it is about lending shares.
    if out.iter().any(|d| d.id == "cds_markit") {
        static LENDING: OnceLock<Regex> = OnceLock::new();
        let lending = re(&LENDING, r"(?i)lend|borrow|Data ?Explorers|short");
        out.retain(|d| d.id != "markit" || d.evidence.iter().any(|e| lending.is_match(&e.sentence)));
    } else if let Some(i) = out.iter().position(|d| d.id == "markit") {
        // Markit, in a paper about credit default swaps and not lending shares, is Markit's CDS data.
        static LENDING: OnceLock<Regex> = OnceLock::new();
        let lending = re(&LENDING, r"(?i)lend|borrow|Data ?Explorers|short");
        let cds = p.sentences.iter().filter(|s| s.region != Region::References && s.text.contains("CDS")).count();
        if cds >= 5 && !out[i].evidence.iter().any(|e| lending.is_match(&e.sentence)) {
            if let Some(db) = crate::catalogue::database("cds_markit") {
                out[i].id = db.id.clone();
                out[i].name = db.name.clone();
                out[i].family = db.family.clone();
            }
        }
    }
    // Used first, then by family and name.
    out.sort_by(|a, b| (a.use_ != Use::Used).cmp(&(b.use_ != Use::Used)).then(a.name.cmp(&b.name)));
    out
}

/// Sentences of the data section (or the body when there is none), then the rest outside the references.
fn data_first(p: &Paper) -> Vec<&Sentence> {
    let main = if p.data_found { Region::Data } else { Region::Body };
    let mut v: Vec<&Sentence> = p.sentences.iter().filter(|s| s.region == main).collect();
    v.extend(p.sentences.iter().filter(|s| s.region != main && s.region != Region::References));
    v
}

fn period_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(
        &R,
        r"(?i)\b(?:from|between|over|during|for|spanning|covering|in|cover|covers|spans|of|includes?|including|with)\s+(?:the\s+)?(?:(?:sample\s+)?period\s+|years?\s+|fiscal\s+years?\s+|calendar\s+years?\s+)?(?:(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+(?:\d{1,2},?\s+)?)?((?:19|20)\d\d)\s*(?:to|through|thru|and|until|till|-|–|—)\s*(?:(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+(?:\d{1,2},?\s+)?)?((?:19|20)\d\d)\b|\b((?:19|20)\d\d)\s*[-–—]\s*((?:19|20)\d\d)\s+(?:sample\s+)?period\b",
    )
}

fn period_of(p: &Paper) -> Option<Period> {
    period_candidates(p, period_re()).into_iter().next().map(|c| c.1)
}

/// Every period a paper states with how likely it is the main sample's, likeliest first.
pub(crate) fn period_candidates(p: &Paper, r: &Regex) -> Vec<(f32, Period)> {
    static SAMPLE: OnceLock<Regex> = OnceLock::new();
    let about = re(&SAMPLE, r"(?i)\b(?:sample|period|data|observations|firm-years?|firms|years)\b");
    static MAIN: OnceLock<Regex> = OnceLock::new();
    let main = re(&MAIN, r"(?i)\bsample period\b|\bour (?:final |full |main )?sample\b|\bsample (?:covers|spans|consists|comprises|includes|contains|runs|extends|begins|starts)\b|\bthe (?:final |full )?sample (?:is|period)\b|\bour data (?:covers?|spans?|includes?|consists?|comprises?|runs?)\b|\bwe (?:examine|study|use|analy[sz]e|employ|construct|obtain|begin with|start with) (?:a|an|our) (?:final |initial |full )?sample\b|\b(?:a|our|the) (?:final |initial |full )?sample of [\d,]{3,}");
    static PART: OnceLock<Regex> = OnceLock::new();
    let part = re(&PART, r"(?i)\bsub-?(?:samples?|periods?)\b|\bpre-|\bpost-|\bestimation (?:window|period)\b|\bevent window\b|\bholdout\b|\bout-of-sample\b|\brobustness\b|\bplacebo\b|\bfor (?:example|instance)\b|\b(?:later|earlier|latter|first|second) (?:part|half)\b|\bdo not report\b|\bnot reported\b|\bunreported\b");
    let mut out: Vec<(f32, Period)> = Vec::new();
    let mut seen_in: HashMap<Region, usize> = HashMap::new();
    for s in p.sentences.iter().filter(|s| s.region != Region::References) {
        let at = {
            let n = seen_in.entry(s.region).or_default();
            *n += 1;
            *n
        };
        // PDFs run numbers into words ("1986-1991for firms", "sample of12,672"); put the space back.
        let text = spaced(&s.text);
        if !about.is_match(&text) {
            continue;
        }
        // A table's rows run together into a "sentence" of numbers; its years are not a period.
        let tokens: Vec<&str> = text.split_whitespace().collect();
        let numeric = tokens.iter().filter(|t| t.trim_matches(|c: char| !c.is_alphanumeric()).parse::<f64>().is_ok()).count();
        if tokens.len() > 15 && numeric * 10 > tokens.len() * 6 {
            continue;
        }
        let states = main.is_match(&text);
        let mut ranges: Vec<(i32, i32)> = r
            .captures_iter(&text)
            .filter_map(|c| match (c.get(1), c.get(2), c.get(3), c.get(4)) {
                (Some(a), Some(b), _, _) | (_, _, Some(a), Some(b)) => a.as_str().parse::<i32>().ok().zip(b.as_str().parse::<i32>().ok()),
                _ => None,
            })
            .filter(|(a, b)| b >= a && b - a <= 80 && *a >= 1900 && *b <= 2035)
            .collect();
        // Two periods in one sentence ("1988–1991 and 1993–1996", one data set's years and another's) are
        // one sample's; the second often has no "from" of its own. A sentence stating the sample may give
        // its years with none at all ("for any of the years, 1963–2013").
        if !ranges.is_empty() || states {
            static BARE: OnceLock<Regex> = OnceLock::new();
            let bare = re(&BARE, r"\b((?:19|20)\d\d)\s*[-–—]\s*((?:19|20)\d\d)\b");
            for c in bare.captures_iter(&text) {
                if let (Ok(a), Ok(b)) = (c[1].parse::<i32>(), c[2].parse::<i32>()) {
                    if b >= a && b - a <= 80 && !ranges.contains(&(a, b)) {
                        ranges.push((a, b));
                    }
                }
            }
        }
        // Only separate periods are joined; overlapping ones are the same period stated two ways.
        let separate = ranges.len() > 1 && ranges.iter().enumerate().all(|(i, x)| ranges.iter().skip(i + 1).all(|y| x.1 <= y.0 || y.1 <= x.0));
        if separate {
            let (a, b) = (ranges.iter().map(|r| r.0).min().unwrap(), ranges.iter().map(|r| r.1).max().unwrap());
            if b - a <= 80 {
                ranges.insert(0, (a, b));
            }
        }
        for (a, b) in ranges {
            let mut score = match s.region {
                Region::Data => 30.0,
                // The abstract and introduction's opening state the main sample.
                Region::Front => 25.0,
                Region::Body => if p.data_found { 0.0 } else { 20.0 },
                Region::Appendix => -10.0,
                Region::References => -100.0,
            };
            if let Some(at) = text.find(&a.to_string()) {
                // Another study's period: a citation just before the years ("Khan and Watts (2009), which spans 1963–2005").
                if citation().find_iter(&text[..at]).last().is_some_and(|m| at - m.end() < 60) {
                    score -= 60.0;
                }
                // Whose the years are, by what comes just before them: "Nikolaev's sample runs from 1994 through
                // 2012, whereas ours runs from 2004 through 2019".
                let mut from = at.saturating_sub(50);
                while !text.is_char_boundary(from) {
                    from -= 1;
                }
                let before = &text[from..at];
                if owner_ours().is_match(before) {
                    score += 12.0;
                } else if owner_theirs().is_match(before) {
                    score -= 12.0;
                }
            }
            // The sample is what is left after the steps: where the authors start from is wider.
            if begins().is_match(&text) {
                score -= BEGIN_WEIGHT;
            }
            if finals().is_match(&text) {
                score += 10.0;
            }
            // Others' work, as a discussion of another paper describes it.
            if theirs().is_match(&text) {
                score -= 30.0;
            }
            if states {
                score += 40.0;
            } else if text.to_lowercase().contains("sample") {
                score += 10.0;
            }
            if part.is_match(&text) {
                score -= 20.0;
            }
            // A table's or figure's caption describes what it shows, not the sample.
            if text.trim_start().starts_with("Figure") || text.trim_start().starts_with("Table") || text.trim_start().starts_with("Panel") || text.trim_start().starts_with("Fig.") {
                score -= 30.0;
            }
            if citation().is_match(&text) && !ours().is_match(&text) {
                score -= 25.0;
            }
            // A longer span is likelier the whole sample than a part of it; an earlier sentence, likelier its statement.
            score += ((b - a).min(40) as f32) * 0.5 - (at as f32) * 0.05;
            out.push((score, Period { from: a, to: b, evidence: Evidence { page: s.page, sentence: s.text.clone() }, by_model: false }));
        }
        // A sample of one year ("firms with fiscal years ending in 1985"), only where the sentence states the
        // sample and gives no range; a range elsewhere in the paper is likelier.
        if out.iter().all(|o| o.1.evidence.sentence != s.text) && (states || text.to_lowercase().contains("sample")) {
            static ONE: OnceLock<Regex> = OnceLock::new();
            let one = re(&ONE, r"(?i)\b(?:fiscal )?years? (?:ending |ended )?in ((?:19|20)\d\d)\b");
            if let Some(y) = one.captures(&text).and_then(|c| c[1].parse::<i32>().ok()) {
                let base = match s.region {
                    Region::Data => 30.0,
                    Region::Front => 25.0,
                    Region::Body => if p.data_found { 0.0 } else { 20.0 },
                    _ => -10.0,
                };
                out.push((base - 15.0, Period { from: y, to: y, evidence: Evidence { page: s.page, sentence: s.text.clone() }, by_model: false }));
            }
        }
    }
    out.sort_by(|x, y| y.0.total_cmp(&x.0));
    out
}

/// A sentence with spaces put back between numbers and words that a PDF ran together.
fn spaced(text: &str) -> String {
    static R: OnceLock<Regex> = OnceLock::new();
    let r = re(&R, r"(\d)([A-Za-z])|([A-Za-z])(\d)");
    r.replace_all(text, |c: &regex::Captures| match (c.get(1), c.get(2), c.get(3), c.get(4)) {
        (Some(d), Some(l), _, _) => format!("{} {}", d.as_str(), l.as_str()),
        (_, _, Some(l), Some(d)) => format!("{} {}", l.as_str(), d.as_str()),
        _ => c[0].to_string(),
    })
    .into_owned()
}

/// The authors' own, just before a period.
fn owner_ours() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:ours|our|we|I)\b[^,;]*$")
}

/// Someone else's, just before a period.
fn owner_theirs() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"\b[A-Z][a-z]+'s\b[^,;]*$|\b(?:their|they)\b[^,;]*$")
}

/// Every period a paper states, likeliest first (for the audit).
#[cfg(test)]
pub(crate) fn periods(p: &Paper) -> Vec<(f32, Period)> {
    period_candidates(p, period_re())
}

fn frequency_of(p: &Paper) -> Option<Valued> {
    const KINDS: &[(&str, &str, &str)] = &[
        ("daily", "Daily", r"(?i)\bdaily\b|\bfirm-days?\b|\bstock-days?\b"),
        ("weekly", "Weekly", r"(?i)\bweekly\b|\bfirm-weeks?\b"),
        ("monthly", "Monthly", r"(?i)\bmonthly\b|\bfirm-months?\b|\bstock-months?\b|\bfund-months?\b"),
        ("quarterly", "Quarterly", r"(?i)\bquarterly\b|\bfirm-quarters?\b"),
        ("annual", "Annual", r"(?i)\bannual\b|\byearly\b|\bfirm-years?\b|\bbank-years?\b"),
        ("intraday", "Intraday", r"(?i)\bintraday\b|\btick\b|\bhigh-frequency\b"),
    ];
    static C: OnceLock<Vec<Regex>> = OnceLock::new();
    let rs = C.get_or_init(|| KINDS.iter().map(|k| Regex::new(k.2).unwrap()).collect());
    let main = if p.data_found { Region::Data } else { Region::Body };
    let mut counts: HashMap<usize, (usize, Option<&Sentence>)> = HashMap::new();
    for s in p.sentences.iter().filter(|s| s.region == main) {
        for (i, r) in rs.iter().enumerate() {
            let n = r.find_iter(&s.text).count();
            if n > 0 {
                let e = counts.entry(i).or_insert((0, None));
                e.0 += n;
                e.1.get_or_insert(s);
            }
        }
    }
    // "firm-year" outweighs a passing "monthly".
    let (i, (n, s)) = counts.into_iter().max_by_key(|(i, (n, _))| (*n, std::cmp::Reverse(*i)))?;
    let s = s?;
    if n < 2 && !p.data_found {
        return None;
    }
    Some(Valued { id: KINDS[i].0.into(), label: KINDS[i].1.into(), value: None, evidence: Evidence { page: s.page, sentence: s.text.clone() } })
}

fn sizes_of(p: &Paper) -> Vec<Valued> {
    static R: OnceLock<Regex> = OnceLock::new();
    let r = re(
        &R,
        r"(?i)\b(\d{1,3}(?:,\d{3})+|\d{2,7})\s+((?:unique |distinct |individual |sample )?(?:firm|bank|fund|loan|deal|stock|bond|issue|company|IPO|merger|acquisition|analyst|CEO|director|county|country|household|individual|borrower|lender|transaction|announcement|observation)(?:-(?:year|quarter|month|day|week))?s?(?: observations)?)\b",
    );
    let mut out: Vec<Valued> = Vec::new();
    for s in data_first(p).into_iter().take(400) {
        for c in r.captures_iter(&s.text) {
            let n = &c[1];
            let unit = c[2].to_lowercase();
            // A year is not a count.
            if n.len() == 4 && (n.starts_with("19") || n.starts_with("20")) {
                continue;
            }
            let label = format!("{n} {unit}");
            if out.iter().any(|v| v.label == label) {
                continue;
            }
            out.push(Valued { id: "size".into(), label, value: Some(n.replace(',', "")), evidence: Evidence { page: s.page, sentence: s.text.clone() } });
        }
        if out.len() >= 4 {
            break;
        }
    }
    out
}

fn filters_of(p: &Paper) -> Vec<Valued> {
    let mut out = Vec::new();
    let sentences = data_first(p);
    for f in filters() {
        'filter: for s in &sentences {
            if f.verbs.as_ref().is_some_and(|v| !v.is_match(&s.text)) {
                continue;
            }
            for r in &f.patterns {
                if let Some(c) = r.captures(&s.text) {
                    let value = c.get(1).map(|m| m.as_str().to_string());
                    out.push(Valued { id: f.id.clone(), label: f.label.clone(), value, evidence: Evidence { page: s.page, sentence: s.text.clone() } });
                    break 'filter;
                }
            }
        }
    }
    out
}

/// Database fields in variable definitions: an upper-case field name, in the
/// appendix or the data section, beside an operator or in a sentence naming its database.
fn variables_of(p: &Paper) -> Vec<Variable> {
    let mut out: Vec<Variable> = Vec::new();
    static WORD: OnceLock<Regex> = OnceLock::new();
    let word = re(&WORD, r"\b[A-Z][A-Z0-9_]{1,15}\b");
    for s in p.sentences.iter().filter(|s| matches!(s.region, Region::Appendix | Region::Data)) {
        for m in word.find_iter(&s.text) {
            let token = m.as_str();
            for d in databases().iter().filter(|d| d.mnemonics.iter().any(|x| x == token)) {
                let before = s.text[..m.start()].chars().last();
                let after = s.text[m.end()..].chars().next();
                let operator = |c: Option<char>| c.is_some_and(|c| "/*+-()=×÷,".contains(c));
                let named = !d.mentions(&s.text).is_empty();
                // Two-letter fields (AT, IB, NI, RE) only beside an operator: "AT" alone is too common.
                let ok = if token.len() <= 2 { operator(before) || operator(after) } else { operator(before) || operator(after) || named };
                if ok && !out.iter().any(|v| v.mnemonic == token && v.database == d.id) {
                    out.push(Variable { mnemonic: token.to_string(), database: d.id.clone(), evidence: Evidence { page: s.page, sentence: s.text.clone() } });
                }
            }
        }
    }
    out
}

pub fn findings(p: &Paper) -> Findings {
    Findings {
        databases: databases_of(p),
        period: period_of(p),
        frequency: frequency_of(p),
        sizes: sizes_of(p),
        filters: filters_of(p),
        variables: variables_of(p),
        confidence: if p.data_found { Confidence::Section } else { Confidence::Body },
        data_title: p.data_title.clone(),
        model: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(region: Region, text: &str) -> Sentence {
        Sentence { page: 3, text: text.into(), region }
    }

    fn paper(sentences: Vec<Sentence>) -> Paper {
        let data_found = sentences.iter().any(|s| s.region == Region::Data);
        Paper { headings: vec![], sentences, data_found, data_title: data_found.then(|| "Data".into()) }
    }

    fn used(f: &Findings) -> Vec<&str> {
        f.databases.iter().filter(|d| d.use_ == Use::Used).map(|d| d.id.as_str()).collect()
    }

    fn mentioned(f: &Findings) -> Vec<&str> {
        f.databases.iter().filter(|d| d.use_ == Use::Mentioned).map(|d| d.id.as_str()).collect()
    }

    #[test]
    fn used_mentioned_cited_and_references() {
        let p = paper(vec![
            s(Region::Front, "Using a sample of 2,000 firms from Compustat, we show that firms save."),
            s(Region::Body, "Prior studies use TAQ data (Hasbrouck, 2009) and OptionMetrics (Smith and Jones, 2015)."),
            s(Region::Body, "Smith et al. (2019) obtain analyst forecasts from I/B/E/S."),
            s(Region::Data, "We obtain stock returns from CRSP and accounting data from Compustat."),
            s(Region::Data, "Loan data come from the Loan Pricing Corporation's DealScan database."),
            s(Region::References, "Jones, A., 2010. Bond trades in TRACE. Journal of Finance 1, 1-20."),
        ]);
        let f = findings(&p);
        assert_eq!(used(&f), ["crsp", "compustat", "dealscan"]);
        assert_eq!(mentioned(&f), ["ibes", "optionmetrics", "taq"]);
        assert!(!f.databases.iter().any(|d| d.id == "trace"), "references are never counted");
        let crsp = f.databases.iter().find(|d| d.id == "crsp").unwrap();
        assert_eq!(crsp.evidence[0].page, 3);
        assert!(crsp.evidence[0].sentence.starts_with("We obtain stock returns"));
    }

    #[test]
    fn without_a_data_section_the_body_stands_in() {
        let p = paper(vec![s(Region::Body, "We collect bond prices from TRACE and issue data from Mergent FISD."), s(Region::Body, "ISS data are used by Smith (2012).")]);
        let f = findings(&p);
        assert_eq!(used(&f), ["fisd", "trace"]);
        assert_eq!(f.confidence, Confidence::Body);
    }

    #[test]
    fn periods() {
        let one = |t: &str| period_of(&paper(vec![s(Region::Data, t)])).map(|p| (p.from, p.to));
        assert_eq!(one("Our sample covers the period from 1980 to 2018."), Some((1980, 2018)));
        assert_eq!(one("The sample spans 1990–2015 for all firms."), Some((1990, 2015)));
        assert_eq!(one("We use data between January 1996 and December 2012 for the sample."), Some((1996, 2012)));
        assert_eq!(one("The sample includes fiscal years 1990 through 2005."), Some((1990, 2005)));
        assert_eq!(one("The 1963-2010 sample period."), Some((1963, 2010)));
        assert_eq!(one("Smith (2010) studies returns."), None);
        // The data section's own period over one from elsewhere.
        let p = paper(vec![s(Region::Body, "Earlier work covers the sample from 1950 to 1970."), s(Region::Data, "Our sample period is from 1985 to 2019.")]);
        assert_eq!(period_of(&p).map(|p| (p.from, p.to)), Some((1985, 2019)));
    }

    #[test]
    fn frequency_size_filters_and_variables() {
        let p = paper(vec![
            s(Region::Data, "The final sample consists of 45,312 firm-year observations for 5,437 firms from 1980 to 2018."),
            s(Region::Data, "We exclude financial firms (SIC codes 6000-6999) and utilities (SIC codes 4900-4999)."),
            s(Region::Data, "We keep common shares (share codes 10 and 11) and drop stocks with prices below $5."),
            s(Region::Data, "All continuous variables are winsorized at the 1st and 99th percentiles."),
            s(Region::Appendix, "Leverage is (DLTT + DLC)/AT from Compustat."),
            s(Region::Appendix, "Size is the log of market value, PRCC_F*CSHO."),
            s(Region::Data, "Annual data come from Compustat; we use firm-year observations."),
        ]);
        let f = findings(&p);
        assert_eq!(f.frequency.as_ref().map(|v| v.id.as_str()), Some("annual"));
        assert_eq!(f.sizes.iter().map(|v| v.label.as_str()).collect::<Vec<_>>(), ["45,312 firm-year observations", "5,437 firms"]);
        let ids: Vec<&str> = f.filters.iter().map(|v| v.id.as_str()).collect();
        for id in ["no_financials", "no_utilities", "share_codes", "price", "winsorise"] {
            assert!(ids.contains(&id), "{id} in {ids:?}");
        }
        assert_eq!(f.filters.iter().find(|v| v.id == "price").unwrap().value.as_deref(), Some("5"));
        assert_eq!(f.filters.iter().find(|v| v.id == "winsorise").unwrap().value.as_deref(), Some("1"));
        let vars: Vec<&str> = f.variables.iter().map(|v| v.mnemonic.as_str()).collect();
        for m in ["DLTT", "DLC", "AT", "PRCC_F", "CSHO"] {
            assert!(vars.contains(&m), "{m} in {vars:?}");
        }
        // "financial firms" alone is not a filter.
        let q = paper(vec![s(Region::Data, "Financial firms hold more cash.")]);
        assert!(findings(&q).filters.iter().all(|v| v.id != "no_financials"));
    }
}
