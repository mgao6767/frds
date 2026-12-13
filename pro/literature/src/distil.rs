//! A paper distilled by a language model into what a researcher searches by: its kind, its
//! methods, how it identifies its effect, its sample, and what it finds. The model reads an
//! excerpt (the abstract, the introduction, the data and method sections, every sentence naming
//! a method, the conclusion) and answers small questions, quoting the paper; an answer counts
//! only when its quote is in the excerpt.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::findings::Evidence;
use crate::model::{cap, grounded, line, locate, norm, upto, Question};
use crate::structure::{Paper, Region};

/// Bumped when the questions or how answers are used change, so papers are distilled again.
pub const DISTIL_VERSION: u32 = 1;

const FRONT_WORDS: usize = 400;
const INTRO_WORDS: usize = 1_800;
const DATA_WORDS: usize = 1_800;
const NAMING_CHARS: usize = 3_000;
const END_WORDS: usize = 700;
const MOST_LINE_CHARS: usize = 600;
const MOST_CHARS: usize = 32_000;

/// What the model reads of a paper, each sentence with its page.
pub fn excerpt(p: &Paper) -> String {
    let front = upto(p.sentences.iter().filter(|s| s.region == Region::Front), FRONT_WORDS);
    let body: Vec<_> = p.sentences.iter().filter(|s| s.region == Region::Body).collect();
    let intro = upto(body.iter().copied(), INTRO_WORDS);
    let data = if p.data_found { upto(p.sentences.iter().filter(|s| s.region == Region::Data), DATA_WORDS) } else { String::new() };
    let naming: String = p
        .sentences
        .iter()
        .filter(|s| matches!(s.region, Region::Body | Region::Data) && crate::card::designs().iter().any(|(_, _, r)| r.is_match(&s.text)))
        .map(line)
        .filter(|l| !intro.contains(l.as_str()) && !data.contains(l.as_str()))
        .collect();
    // The conclusion: the body's last words.
    let mut end = Vec::new();
    let mut n = 0;
    for s in body.iter().rev() {
        if n > END_WORDS {
            break;
        }
        n += s.text.split_whitespace().count();
        end.push(*s);
    }
    end.reverse();
    let end: String = end.into_iter().map(line).filter(|l| !intro.contains(l.as_str())).collect();
    let mut out = format!("## Title and abstract\n{front}\n## Introduction\n{intro}\n");
    if !data.is_empty() {
        out.push_str(&format!("## {}\n{data}\n", p.data_title.as_deref().unwrap_or("Data")));
    }
    if !naming.is_empty() {
        out.push_str(&format!("## Other sentences naming a method\n{}\n", cap(&naming, NAMING_CHARS)));
    }
    out.push_str(&format!("## End of the paper\n{end}"));
    fit(&out)
}

/// An excerpt kept within what a model is given. A PDF whose text runs together reads as one
/// endless sentence, many times longer in tokens than in words: each line is cut short too.
pub fn fit(excerpt: &str) -> String {
    let out: String = excerpt.lines().map(|l| format!("{}\n", cap(l, MOST_LINE_CHARS))).collect();
    cap(&out, MOST_CHARS).to_string()
}

/// The methods a paper is searched by (`method:did`), each with what it covers, as the model is told.
pub const METHODS: &[(&str, &str)] = &[
    ("did", "difference in differences (incl. staggered, triple differences)"),
    ("event-study", "event study (abnormal returns around events, or dynamic leads and lags of a treatment)"),
    ("iv", "instrumental variables: an instrument for an endogenous regressor, two-stage least squares (not a Heckman selection model, not instrumented PCA, not a regression on another's residuals)"),
    ("rdd", "regression discontinuity"),
    ("synthetic-control", "synthetic control: a weighted combination of untreated units as the counterfactual"),
    ("matching", "matching / propensity scores"),
    ("selection-model", "a Heckman or other sample selection model"),
    ("natural-experiment", "natural or quasi-natural experiment: the paper exploits an exogenous change, such as a law, regulation, court ruling, disaster or policy shock"),
    ("experiment", "randomized, field or lab experiment"),
    ("structural", "structural estimation or calibration of a model"),
    ("panel-fe", "panel regressions with fixed effects as the main design"),
    ("cross-section", "cross-sectional or time-series regressions, portfolio sorts"),
    ("textual", "text analysis / NLP"),
    ("machine-learning", "machine learning prediction"),
    ("theory", "a theoretical model (no estimation)"),
    ("survey-data", "a survey or interviews by the authors"),
];

/// The kinds of paper.
pub const KINDS: &[&str] = &["empirical", "theory", "survey-of-literature", "methods", "other"];

/// The card's designs (`crate::card`) as methods, so `design:` and `method:` find the same papers.
pub fn method_of_design(id: &str) -> &str {
    match id {
        "event" => "event-study",
        "synth" => "synthetic-control",
        "natural" => "natural-experiment",
        "fe" => "panel-fe",
        other => other,
    }
}

/// A method as the library's designs name it (the reverse of [`method_of_design`]).
pub fn design_of_method(id: &str) -> &str {
    match id {
        "event-study" => "event",
        "synthetic-control" => "synth",
        "natural-experiment" => "natural",
        "panel-fe" => "fe",
        "machine-learning" => "ml",
        other => other,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Method {
    pub id: String,
    /// Its central design, or secondary.
    pub main: bool,
    pub evidence: Evidence,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub claim: String,
    /// "positive", "negative", "none" or "mixed".
    pub direction: String,
    pub size: String,
    pub evidence: Evidence,
}

/// What a model distilled from a paper; every part with a quote is the paper's own words.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Distilled {
    pub kind: Option<String>,
    pub methods: Vec<Method>,
    pub identification: Option<(String, Evidence)>,
    /// The unit of observation ("firm-year").
    pub unit: Option<String>,
    pub from_year: Option<i32>,
    pub to_year: Option<i32>,
    pub countries: Vec<String>,
    pub observations: Option<String>,
    pub sources: Vec<String>,
    pub treatment: Option<String>,
    pub outcomes: Vec<String>,
    pub sample: Option<Evidence>,
    pub question: Option<(String, Evidence)>,
    pub findings: Vec<Finding>,
    pub mechanism: Option<String>,
    pub contribution: Option<String>,
    /// The model that answered.
    pub model: String,
}

const SYSTEM: &str = "You read an academic paper in finance, accounting or economics and record facts about THIS paper \
for a researcher's search index. Use only the excerpt. Copy short exact quotes from the excerpt as evidence. \
Methods that the paper only mentions (for prior studies, or as possible) are not its methods. \
When the excerpt does not say, leave the field empty. Answer with JSON only.";

/// The excerpt first, then the question: the three questions begin alike, so a local server reads the paper once.
fn q(excerpt: &str, ask: String, schema: Value) -> Question {
    Question { system: SYSTEM.into(), user: format!("Excerpt:\n{excerpt}\n\n{ask}"), schema }
}

/// The three questions asked of a paper, in order: methods, sample, findings. `flagged` are the
/// methods the rules found, for the model to check.
pub fn questions(excerpt: &str, flagged: &[String]) -> [Question; 3] {
    let list: String = METHODS.iter().map(|(id, what)| format!("{id}: {what}\n")).collect();
    let hint = if flagged.is_empty() { String::new() } else { format!("A keyword program flagged: {}. Check them.\n", flagged.join(", ")) };
    let str_ = |n: u32| json!({ "type": "string", "maxLength": n });
    let methods = q(
        excerpt,
        format!(
            "Method ids:\n{list}\n{hint}\
1. kind: empirical (estimates on data), theory (a model, no estimation of its own), survey-of-literature (reviews others' work), \
methods (proposes an econometric or measurement method), other.\n\
2. methods: each method THIS paper applies to its own data, at most once each; main = its central design, robustness = secondary. \
A theory or survey paper has none: return []. Do not list a method only cited from other studies. Quote the sentence where the \
authors say they use it.\n\
3. identification: for an empirical paper, one sentence in your words on how it identifies its effect (the shock, instrument, \
cutoff, or treated-versus-control comparison), and a quote; empty strings when the paper is not empirical or does not say."
        ),
        json!({ "type": "object", "properties": {
            "kind": { "enum": KINDS },
            "methods": { "type": "array", "maxItems": 5, "items": { "type": "object", "properties": {
                "id": { "enum": METHODS.iter().map(|m| m.0).collect::<Vec<_>>() }, "role": { "enum": ["main", "robustness"] }, "quote": str_(300) },
                "required": ["id", "role", "quote"] } },
            "identification": str_(300), "identification_quote": str_(300) },
            "required": ["kind", "methods", "identification", "identification_quote"] }),
    );
    let sample = q(
        excerpt,
        "Describe the paper's own sample: its unit of observation (e.g. firm-year, bank-quarter, loan, county-month), the first and \
last year of the sample, the countries, the number of observations as written, the main data sources, the treatment or main \
explanatory variable, and the main outcome variables. Quote the sentence that states the sample.".into(),
        json!({ "type": "object", "properties": {
            "unit": str_(60), "from_year": { "type": ["integer", "null"] }, "to_year": { "type": ["integer", "null"] },
            "countries": { "type": "array", "maxItems": 6, "items": str_(40) },
            "observations": str_(60),
            "sources": { "type": "array", "maxItems": 8, "items": str_(60) },
            "treatment": str_(150),
            "outcomes": { "type": "array", "maxItems": 5, "items": str_(80) },
            "quote": str_(300) },
            "required": ["unit", "from_year", "to_year", "countries", "observations", "sources", "treatment", "outcomes", "quote"] }),
    );
    let findings = q(
        excerpt,
        "State the paper's research question in one sentence, its main findings (up to three; each with the direction of the effect \
and its size if given, and a quote), the mechanism it proposes, and its contribution in one sentence.".into(),
        json!({ "type": "object", "properties": {
            "question": str_(250), "question_quote": str_(300),
            "findings": { "type": "array", "maxItems": 3, "items": { "type": "object", "properties": {
                "claim": str_(250), "direction": { "enum": ["positive", "negative", "none", "mixed"] }, "size": str_(80), "quote": str_(300) },
                "required": ["claim", "direction", "size", "quote"] } },
            "mechanism": str_(250), "contribution": str_(250) },
            "required": ["question", "question_quote", "findings", "mechanism", "contribution"] }),
    );
    [methods, sample, findings]
}

fn text(v: &Value, k: &str) -> Option<String> {
    v.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty() && !matches!(s.to_lowercase().as_str(), "n/a" | "none" | "not specified" | "not stated" | "unknown")).map(str::to_string)
}

fn texts(v: &Value, k: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in v.get(k).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).map(str::trim) {
        if !s.is_empty() && !out.iter().any(|o| o.eq_ignore_ascii_case(s)) {
            out.push(s.to_string());
        }
    }
    out
}

/// A quote that is the excerpt's, as the sentence it comes from with its page.
fn evidence(quote: Option<&str>, excerpt: &str, excerpt_norm: &str) -> Option<Evidence> {
    let quote = quote?.trim();
    (!quote.is_empty() && grounded(quote, excerpt_norm)).then(|| locate(quote, excerpt)).flatten()
}

/// A country as one name, whatever the model wrote ("U.S.", "USA", "PRC").
pub fn country(name: &str) -> Option<String> {
    let n = norm(name);
    let n = n.trim_start_matches("the ");
    let out = match n {
        "" | "global" | "international" | "worldwide" | "multiple" | "various" | "cross country" => return None,
        "us" | "u s" | "usa" | "u s a" | "united states" | "united states of america" | "america" => "United States",
        "uk" | "u k" | "united kingdom" | "britain" | "great britain" | "england" => "United Kingdom",
        "prc" | "china" | "mainland china" | "people s republic of china" => "China",
        "korea" | "south korea" | "republic of korea" => "South Korea",
        _ => {
            let mut c = name.trim().chars();
            return c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str());
        }
    };
    Some(out.into())
}

/// The search words of a country (`country:us` finds the United States).
pub fn country_words(name: &str) -> String {
    match name {
        "United States" => "united states us usa america".into(),
        "United Kingdom" => "united kingdom uk britain".into(),
        other => other.to_lowercase(),
    }
}

/// A paper's answers to [`questions`] made one [`Distilled`]: a method, identification, sample,
/// question or finding counts only with a quote from the excerpt; what cannot be read is left out.
/// A method the model calls secondary counts only when the rules `flagged` it too (measured on 40
/// papers: secondary methods alone were wrong more often than right).
pub fn apply(excerpt: &str, answers: [Option<&str>; 3], flagged: &[String], model: &str) -> Distilled {
    let ex_norm = norm(excerpt);
    let parse = |a: Option<&str>| a.and_then(|a| serde_json::from_str::<Value>(a).ok()).unwrap_or(Value::Null);
    let (m, s, f) = (parse(answers[0]), parse(answers[1]), parse(answers[2]));
    let mut d = Distilled { model: model.into(), ..Distilled::default() };
    d.kind = text(&m, "kind").filter(|k| KINDS.contains(&k.as_str()));
    for x in m.get("methods").and_then(Value::as_array).into_iter().flatten() {
        let Some(id) = x.get("id").and_then(Value::as_str).filter(|id| METHODS.iter().any(|m| m.0 == *id)) else { continue };
        let main = x.get("role").and_then(Value::as_str) == Some("main");
        let Some(ev) = evidence(x.get("quote").and_then(Value::as_str), excerpt, &ex_norm) else { continue };
        match d.methods.iter_mut().find(|m| m.id == id) {
            Some(had) => had.main |= main,
            None => d.methods.push(Method { id: id.into(), main, evidence: ev }),
        }
    }
    // A theory or survey paper's empirical methods are the model's slip.
    if matches!(d.kind.as_deref(), Some("theory" | "survey-of-literature")) {
        d.methods.retain(|m| matches!(m.id.as_str(), "theory" | "structural"));
    }
    d.methods.retain(|m| m.main || flagged.contains(&m.id));
    d.methods.sort_by_key(|m| !m.main);
    if d.kind.as_deref() == Some("empirical") {
        d.identification = text(&m, "identification").zip(evidence(m.get("identification_quote").and_then(Value::as_str), excerpt, &ex_norm));
    }
    d.sample = evidence(s.get("quote").and_then(Value::as_str), excerpt, &ex_norm);
    if d.kind.as_deref() != Some("theory") && d.kind.as_deref() != Some("survey-of-literature") {
        d.unit = text(&s, "unit").map(|u| u.to_lowercase());
        let year = |k: &str| s.get(k).and_then(Value::as_i64).filter(|y| (1800..=2100).contains(y)).map(|y| y as i32);
        (d.from_year, d.to_year) = match (year("from_year"), year("to_year")) {
            (Some(a), Some(b)) if a <= b => (Some(a), Some(b)),
            (Some(a), None) => (Some(a), None),
            _ => (None, None),
        };
        for c in texts(&s, "countries").iter().filter_map(|c| country(c)) {
            if !d.countries.contains(&c) {
                d.countries.push(c);
            }
        }
        d.observations = text(&s, "observations");
        d.sources = texts(&s, "sources");
        d.treatment = text(&s, "treatment");
        d.outcomes = texts(&s, "outcomes");
    }
    d.question = text(&f, "question").zip(evidence(f.get("question_quote").and_then(Value::as_str), excerpt, &ex_norm));
    for x in f.get("findings").and_then(Value::as_array).into_iter().flatten() {
        let (Some(claim), Some(ev)) = (text(x, "claim"), evidence(x.get("quote").and_then(Value::as_str), excerpt, &ex_norm)) else { continue };
        let direction = text(x, "direction").filter(|v| matches!(v.as_str(), "positive" | "negative" | "none" | "mixed")).unwrap_or_default();
        d.findings.push(Finding { claim, direction, size: text(x, "size").unwrap_or_default(), evidence: ev });
    }
    d.mechanism = text(&f, "mechanism");
    d.contribution = text(&f, "contribution");
    d
}

impl Distilled {
    /// Its words for the search, beyond its fields: the question, identification, treatment, outcomes, findings.
    pub fn words(&self) -> String {
        let mut w: Vec<&str> = Vec::new();
        if let Some((q, _)) = &self.question {
            w.push(q);
        }
        if let Some((i, _)) = &self.identification {
            w.push(i);
        }
        w.extend(self.treatment.as_deref());
        w.extend(self.outcomes.iter().map(String::as_str));
        w.extend(self.findings.iter().map(|f| f.claim.as_str()));
        w.extend(self.mechanism.as_deref());
        w.extend(self.unit.as_deref());
        w.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXCERPT: &str = "## Title and abstract\n[p1] We study how bank branch closures affect small business lending.\n\
## Introduction\n[p2] We use a difference-in-differences design around closures caused by bank mergers.\n\
[p2] Prior studies use instrumental variables to study credit supply.\n\
[p3] Our sample covers 45,210 county-year observations in the United States from 1999 to 2012.\n\
[p4] We find that closures reduce local small business lending by 13 percent.\n";

    #[test]
    fn an_answer_counts_only_with_the_papers_own_words() {
        let methods = r#"{"kind":"empirical","methods":[
            {"id":"did","role":"main","quote":"We use a difference-in-differences design around closures"},
            {"id":"did","role":"robustness","quote":"difference-in-differences design"},
            {"id":"iv","role":"robustness","quote":"We instrument closures with distance to headquarters"},
            {"id":"made-up","role":"main","quote":"We use a difference-in-differences design"}],
            "identification":"Closures caused by mergers of other banks","identification_quote":"closures caused by bank mergers"}"#;
        let sample = r#"{"unit":"County-year","from_year":1999,"to_year":2012,"countries":["U.S."],"observations":"45,210",
            "sources":["CRA","cra"],"treatment":"branch closures","outcomes":["small business lending"],
            "quote":"Our sample covers 45,210 county-year observations"}"#;
        let findings = r#"{"question":"Do closures cut lending?","question_quote":"We study how bank branch closures affect small business lending.",
            "findings":[{"claim":"Closures cut lending","direction":"negative","size":"13%","quote":"closures reduce local small business lending by 13 percent"},
            {"claim":"Closures raise rates","direction":"positive","size":"","quote":"closures raise interest rates by a lot"}],
            "mechanism":"N/A","contribution":"Local effects of closures."}"#;
        let d = apply(EXCERPT, [Some(methods), Some(sample), Some(findings)], &[], "test");
        assert_eq!(d.methods.iter().map(|m| (m.id.as_str(), m.main)).collect::<Vec<_>>(), vec![("did", true)], "once, quoted, from the list");
        assert_eq!(d.methods[0].evidence.page, 2);
        assert_eq!(d.identification.as_ref().map(|i| i.1.page), Some(2));
        assert_eq!((d.unit.as_deref(), d.from_year, d.to_year), (Some("county-year"), Some(1999), Some(2012)));
        assert_eq!(d.countries, vec!["United States"]);
        assert_eq!(d.sources, vec!["CRA"]);
        assert_eq!(d.findings.len(), 1, "a finding not in the paper is left out");
        assert_eq!(d.mechanism, None);
        assert!(d.words().contains("small business lending"));
        let secondary = r#"{"kind":"empirical","methods":[{"id":"matching","role":"robustness","quote":"We use a difference-in-differences design"}],"identification":"","identification_quote":""}"#;
        assert!(apply(EXCERPT, [Some(secondary), None, None], &[], "test").methods.is_empty(), "a secondary method alone is left out");
        assert_eq!(apply(EXCERPT, [Some(secondary), None, None], &["matching".into()], "test").methods.len(), 1, "unless the rules found it too");
    }

    #[test]
    fn a_theory_paper_has_no_empirical_methods_or_sample_and_a_bad_answer_nothing() {
        let methods = r#"{"kind":"theory","methods":[{"id":"did","role":"main","quote":"We use a difference-in-differences design"}],
            "identification":"x","identification_quote":"We use a difference-in-differences design"}"#;
        let sample = r#"{"unit":"firm","from_year":2012,"to_year":1999,"countries":[],"observations":"","sources":[],"treatment":"","outcomes":[],"quote":""}"#;
        let d = apply(EXCERPT, [Some(methods), Some(sample), Some("not json")], &[], "test");
        assert!(d.methods.is_empty() && d.identification.is_none() && d.unit.is_none() && d.from_year.is_none());
        assert_eq!(apply(EXCERPT, [None, None, None], &[], "test"), Distilled { model: "test".into(), ..Distilled::default() });
    }

    #[test]
    fn a_text_run_together_is_cut_to_fit_a_model() {
        use crate::structure::Sentence;
        let long = "word".repeat(10_000);
        let p = Paper { sentences: vec![Sentence { page: 1, text: long, region: Region::Front }], ..Paper::default() };
        let e = excerpt(&p);
        assert!(e.lines().all(|l| l.chars().count() <= MOST_LINE_CHARS) && e.len() < 2_000, "{}", e.len());
    }

    #[test]
    fn countries_read_as_one_name_and_questions_name_every_method() {
        assert_eq!(country("the U.S."), Some("United States".into()));
        assert_eq!(country("PRC"), Some("China".into()));
        assert_eq!(country("germany"), Some("Germany".into()));
        assert_eq!(country("Global"), None);
        let qs = questions("x", &["did".into()]);
        assert!(qs[0].user.contains("synthetic-control") && qs[0].user.contains("flagged: did"));
        assert_eq!(method_of_design("synth"), "synthetic-control");
    }

    /// Excerpts of the PDFs under `FRDS_DISTIL_DUMP` written to `FRDS_DISTIL_OUT` (JSON lines:
    /// file, excerpt, the rules' designs), for trying questions on a model. Read only.
    #[test]
    #[ignore]
    fn dump_excerpts() {
        let (Some(dir), Some(out)) = (std::env::var_os("FRDS_DISTIL_DUMP"), std::env::var_os("FRDS_DISTIL_OUT")) else { return };
        use std::io::Write;
        let mut w = std::fs::File::create(out).unwrap();
        let mut files = Vec::new();
        let mut stack = vec![std::path::PathBuf::from(dir)];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("pdf")) {
                    files.push(p);
                }
            }
        }
        files.sort();
        for p in files {
            let Ok(bytes) = std::fs::read(&p) else { continue };
            let Ok(pages) = crate::text::read_pdf(&bytes, crate::MOST_PAGES) else { continue };
            let paper = crate::structure::structure(&pages);
            let card = crate::card::card(&pages, &paper);
            let designs: Vec<&str> = card.designs.iter().map(|d| d.id.as_str()).collect();
            let mut text = String::new();
            let mut page = 0;
            for l in &pages.lines {
                if l.page != page {
                    page = l.page;
                    text.push_str(&format!("\n[page {page}]\n"));
                }
                text.push_str(&l.text);
                text.push('\n');
            }
            let line = serde_json::json!({ "file": p.file_name().unwrap_or_default().to_string_lossy(), "excerpt": excerpt(&paper), "designs": designs, "text": text, "pages": pages.pages });
            writeln!(w, "{line}").unwrap();
        }
    }
}
