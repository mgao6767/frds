//! A paper's brief: one page a scholar reads instead of the paper, written by a language model
//! that reads the whole paper (or, for a small model on this computer, its excerpt). What it asks,
//! why, the theory, the data, the empirical strategy, the results with their sizes, what it adds
//! and its limits; and the values a library is grouped by (its kind, field, methods, countries,
//! data and sample years). No quotes: a brief is read, not checked line by line.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::model::{cap, line, norm, upto, Question};
use crate::structure::{Paper, Region};
use crate::text::Pages;

/// Bumped when the template or how answers are read change, so papers are briefed again.
/// (Version 1 was the earlier three-question distillation; 2 wrote maths without its dollar signs
/// and cited papers by their authors' initials.)
pub const BRIEF_VERSION: u32 = 3;

/// The longest brief, in tokens.
pub const BRIEF_TOKENS: u32 = 16_000;
/// A local model's brief: about 2,600 tokens are written; a model repeating itself is stopped here.
pub const LOCAL_BRIEF_TOKENS: u32 = 6_000;

const FRONT_WORDS: usize = 400;
const INTRO_WORDS: usize = 1_800;
const DATA_WORDS: usize = 1_800;
const NAMING_CHARS: usize = 3_000;
const END_WORDS: usize = 700;
const MOST_LINE_CHARS: usize = 600;
/// An excerpt for a model on this computer, whose context is small.
const MOST_EXCERPT_CHARS: usize = 32_000;
/// A whole paper: about 100,000 tokens, more than nearly any paper with its appendix, and within a
/// local model's context (131,072 tokens) with room for the brief.
const MOST_PAPER_CHARS: usize = 400_000;
/// A paper's text for a model on this computer, to fit its context (65,536 tokens) with the
/// instructions and the brief: about 50,000 tokens. Of 30 papers from 16 journals, the longest
/// was 167,000 characters with its references; a longer one loses its end (an appendix).
pub const MOST_LOCAL_PAPER_CHARS: usize = 190_000;
/// The most designs a brief keeps (the main results rest on two or three).
const MOST_DESIGNS: usize = 6;

/// The kinds of paper.
pub const KINDS: &[&str] = &["empirical", "theory", "structural", "experiment", "methods", "review"];

/// The designs and methods a paper's results rest on: (id, as the model names it, English name).
/// The ids the rules' designs (`crate::card`) use are the same, so both group papers alike.
pub const DESIGNS: &[(&str, &str, &str)] = &[
    ("did", "difference-in-differences", "Difference in differences"),
    ("event", "event-study", "Event study"),
    ("iv", "instrumental-variables", "Instrumental variables"),
    ("rdd", "regression-discontinuity", "Regression discontinuity"),
    ("synth", "synthetic-control", "Synthetic control"),
    ("matching", "matching", "Matching"),
    ("selection", "selection-model", "Selection model"),
    ("natural", "natural-experiment", "Natural experiment"),
    ("field-experiment", "field-experiment", "Field experiment"),
    ("lab-experiment", "lab-experiment", "Lab experiment"),
    ("survey", "survey", "Survey"),
    ("structural", "structural-estimation", "Structural estimation"),
    ("calibration", "calibration", "Calibration"),
    ("fe", "panel-regression", "Panel regression"),
    ("cross-section", "cross-sectional-regression", "Cross-sectional regression"),
    ("time-series", "time-series", "Time series"),
    ("portfolio-sorts", "portfolio-sorts", "Portfolio sorts"),
    ("fama-macbeth", "fama-macbeth", "Fama-MacBeth"),
    ("textual", "textual-analysis", "Textual analysis"),
    ("ml", "machine-learning", "Machine learning"),
    ("bunching", "bunching", "Bunching"),
    ("case-study", "case-study", "Case study"),
    ("meta-analysis", "meta-analysis", "Meta-analysis"),
    ("theory", "theory-model", "Theory model"),
    ("simulation", "simulation", "Simulation"),
];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Theory {
    pub framework: String,
    pub mechanism: String,
    pub hypotheses: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Data {
    pub sources: Vec<String>,
    pub sample: String,
    pub unit: String,
    pub observations: String,
    /// The sample's first and last years; 0 when none.
    pub period_from: i32,
    pub period_to: i32,
    pub countries: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Measure {
    pub name: String,
    pub definition: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Strategy {
    /// Ids of [`DESIGNS`].
    pub designs: Vec<String>,
    pub identification: String,
    pub specification: String,
    pub measures: Vec<Measure>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Finding {
    pub finding: String,
    pub magnitude: String,
}

/// The paper's own details as printed on it: what the library's record falls back on when its
/// title, authors or year were only guessed from the PDF's first page.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Printed {
    pub title: String,
    pub authors: Vec<String>,
    /// 0 when not printed.
    pub year: i32,
    /// Empty for a working paper.
    pub journal: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Contribution {
    pub literature: String,
    pub advance: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Brief {
    pub paper: Printed,
    pub tldr: String,
    /// One of [`KINDS`]; empty when the paper could not be read.
    pub kind: String,
    /// JEL codes, the paper's own when it prints them.
    pub jel: Vec<String>,
    pub jel_printed: bool,
    pub topics: Vec<String>,
    pub question: String,
    pub motivation: String,
    pub theory: Theory,
    pub data: Data,
    pub strategy: Strategy,
    pub results: Vec<Finding>,
    pub mechanisms: Vec<String>,
    pub robustness: Vec<String>,
    pub contribution: Vec<Contribution>,
    pub limitations: Vec<String>,
    pub implications: String,
    /// The model that wrote it, and whether it read the whole paper or an excerpt.
    pub model: String,
    pub whole: bool,
}

/// At most `chars` characters of `text`.
pub fn shorten(text: &str, chars: usize) -> &str {
    crate::model::cap(text, chars)
}

/// The instructions the model is given, unless the user wrote their own (Settings, Briefs).
pub const INSTRUCTIONS: &str = "You are a senior scholar in finance, accounting and economics writing a one-page brief of a paper for \
colleagues who have not read it. The brief should let them grasp the paper in two minutes: what it asks, why, how, what it \
finds, and what it adds.

Rules:
- Use only the paper. Never add facts from elsewhere. If the paper does not say something, leave the field empty (empty \
string, empty list, or 0) rather than guess.
- Numbers, years, sample sizes and data source names must match the paper exactly.
- Be specific: name the setting, the shock, the instrument, the dataset, the estimate. Avoid generic phrasing such as \
\"the authors use rigorous methods\" or \"this has important implications\".
- Write tersely, as a scholar writes notes: plain words, no hype, no \"the authors find that\" in every line. The whole \
brief is about 600-800 words; each list item is one or two sentences.
- Fit the fields to the kind of paper. For a theory paper, describe the model under theory and its propositions \
under results; leave data, identification, specification and measures empty, as it has no empirical strategy. For a review, summarise its organising view and conclusions.
- Designs: list only those the main results rest on, not ones mentioned in passing or only in robustness checks.
- Countries: only those the paper names as where its sample is from, in common English names (United States, South \
Korea, United Kingdom). For a sample of many countries the paper does not list, leave the list empty and say how many \
in the sample.
- Write every symbol, variable and equation in LaTeX between dollar signs, as the paper writes them, even a single \
letter with a subscript: $\\beta$, $z_s$, $D_s^s(x)$, $\\theta_{t,n}$, \
$y_{it} = \\alpha_i + \\beta D_{it} + \\varepsilon_{it}$. Never write maths outside dollar signs, and never write a \
dollar sign for money: write USD 27,840.
- Cite other papers by their authors' family names in full and the year, as Banerjee (1992) or (Bikhchandani, \
Hirshleifer, and Welch 1992); for four or more authors, the first author's name and et al. Never cite by initials or \
an abbreviation, such as BBK (2012), even where the paper does. Mark a key term with **bold** at most once or twice in the brief; \
use no other formatting.";

fn s(d: &str) -> Value {
    json!({ "type": "string", "description": d })
}
/// A list of at most `most` (a local model held to it cannot repeat itself without end; a hosted
/// one is not, `model::strict`).
fn list(item: Value, most: usize, d: &str) -> Value {
    json!({ "type": "array", "items": item, "maxItems": most, "description": d })
}
fn object(props: Value, d: &str) -> Value {
    let required: Vec<String> = props.as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    json!({ "type": "object", "properties": props, "required": required, "additionalProperties": false, "description": d })
}

/// The brief's shape, as the model is asked to give it.
pub fn schema() -> Value {
    let designs: Vec<&str> = DESIGNS.iter().map(|d| d.1).collect();
    object(
        json!({
            "paper": object(json!({
                "title": s("The paper's title as printed on it, in its own capitalization, without footnote marks."),
                "authors": list(s(""), 30, "The authors' full names as printed, in order."),
                "year": { "type": "integer", "description": "The year the paper was published, as printed on it (the journal's issue, or the working paper's date); 0 if none is printed." },
                "journal": s("The journal it is published in, as printed on it, in full (e.g. 'Journal of Financial Economics'); empty for a working paper or when not printed."),
            }), "The paper's own details, as printed on it."),
            "tldr": s("One sentence: the question and the answer, with the headline number if there is one."),
            "kind": { "type": "string", "enum": KINDS, "description": "What the main results are. empirical: estimates from data. theory: a model's propositions, even when the model is then tested on data. structural: a model's parameters estimated from data, often with counterfactuals. experiment: the authors ran a field, lab or online experiment. methods: a new measure, estimator or test. review: a survey of a literature." },
            "jel": list(s(""), 8, "JEL codes, e.g. G32. The paper's own if printed; otherwise the 1-3 that fit best."),
            "jelPrinted": { "type": "boolean", "description": "Whether the paper prints its JEL codes." },
            "topics": list(s(""), 8, "3-6 short lowercase topic phrases a scholar would search for, e.g. 'short selling', 'audit fees'. Subjects only, not methods or data."),
            "question": s("The research question, 1-2 sentences."),
            "motivation": s("Why it matters and what gap it fills, 2-3 sentences."),
            "theory": object(json!({
                "framework": s("The theory, model or framework the paper builds on or builds; empty if none."),
                "mechanism": s("The economic mechanism or channel proposed; empty if none."),
                "hypotheses": list(s(""), 8, "Hypotheses or predictions tested, or the model's main propositions; empty if none."),
            }), ""),
            "data": object(json!({
                "sources": list(s(""), 8, "Named data sources, by their usual names (CRSP, Compustat, I/B/E/S, TAQ, Audit Analytics, ExecuComp, BoardEx, SDC, DealScan, Thomson Reuters 13F, Census, a survey, hand-collected...). At most 6."),
                "sample": s("What the sample is, in one sentence."),
                "unit": s("Unit of observation, e.g. firm-year, loan, fund-month, county."),
                "observations": s("Sample size as stated, with what is counted, e.g. '45,112 firm-years'; empty if not stated."),
                "periodFrom": { "type": "integer", "description": "First year of the sample; 0 if none." },
                "periodTo": { "type": "integer", "description": "Last year of the sample; 0 if none." },
                "countries": list(s(""), 40, "Countries the sample is from; empty for theory."),
            }), ""),
            "strategy": object(json!({
                "designs": list(json!({ "type": "string", "enum": designs }), 6, "The designs and methods the main results rest on, usually one to three; not those only mentioned, cited or used in robustness checks. structural-estimation: the parameters of an economic model (preferences, technology, costs) estimated by fitting the model to data, by maximum likelihood, GMM or simulated moments; a regression is not structural, whatever its controls. difference-in-differences: treated and untreated units compared before and after a change. panel-regression: regressions on a panel of units over time, usually with fixed effects. bunching: excess mass of observations at a threshold such as a tax kink. calibration: a model's parameters set to match moments, then simulated. theory-model: propositions proved from a model."),
                "identification": s("The variation exploited and the key identifying assumption, in plain words; for theory, the model's key assumptions."),
                "specification": s("The main specification in words: outcome, key regressor, fixed effects, clustering; empty if not empirical."),
                "measures": list(object(json!({ "name": s(""), "definition": s("") }), ""), 6, "The 2-4 key variables or constructs and how they are measured."),
            }), ""),
            "results": list(object(json!({
                "finding": s("One result, stated precisely."),
                "magnitude": s("The size with units exactly as reported, e.g. '12 bp per month', 'a one-SD rise lowers Q by 4%'; empty if none."),
            }), ""), 8, "The 3-5 main results, most important first."),
            "mechanisms": list(s(""), 6, "Evidence on channels and heterogeneity, at most 4; empty if none."),
            "robustness": list(s(""), 6, "Alternative explanations ruled out and key robustness checks, most important first, at most 4."),
            "contribution": list(object(json!({
                "literature": s("The literature, named as scholars name it."),
                "advance": s("What this paper adds to it."),
            }), ""), 4, "1-3 contributions."),
            "limitations": list(s(""), 5, "Limitations and threats to the conclusions: those the authors state and those a careful referee would raise; at most 3."),
            "implications": s("Conclusions and implications for research, policy or practice, 1-2 sentences."),
        }),
        "",
    )
}

/// The question that asks for a paper's brief: from its whole text, or (`whole` false) its excerpt.
/// `named`: the databases a text match found the paper naming as its data (the rules' reading),
/// for the model to check against the paper; it may keep or leave out each.
pub fn question(text: &str, whole: bool, named: &[String], instructions: &str) -> Question {
    let mut user = if whole {
        format!("<paper>\n{text}\n</paper>\n\nWrite the brief of this paper.")
    } else {
        format!("<paper-excerpts>\n{text}\n</paper-excerpts>\n\nThese are the paper's abstract, introduction, data section, sentences naming a method and conclusion. Write the brief of this paper from them; leave empty what they do not say.")
    };
    if !named.is_empty() {
        user.push_str(&format!(
            "\n\nA text match found the paper naming these databases as its data: {}. Check each against the paper: list in data sources those it uses, by the names it gives, and leave out the rest.",
            named.join("; ")
        ));
    }
    Question { system: instructions.into(), user, schema: schema(), long: true }
}

/// A paper's whole text, without its reference list (a brief needs none of it, and it is a tenth
/// or more of a paper's words: as long again to read), laid out as a layout reader gives it to a
/// model: headings marked ("## ", "### "), each paragraph one line with its broken words mended
/// and running on across a page or column, a table's rows with their cells parted by " | ", and
/// footnotes after the paragraph they interrupt, each marked "[footnote]". A page's number is
/// noted where a paragraph begins on a new page.
pub fn paper_text(pages: &Pages, paper: &crate::structure::Paper) -> String {
    use crate::text::Kind;
    let refs = crate::structure::reference_lines(paper, pages.lines.len()).unwrap_or(0..0);
    let headings: std::collections::HashMap<usize, &crate::structure::Heading> = paper.headings.iter().map(|h| (h.line, h)).collect();
    let mut out = String::new();
    let mut para = String::new();
    let mut feet: Vec<String> = Vec::new();
    let mut foot = String::new();
    let mut page = 0;
    let join = |into: &mut String, text: &str| {
        if into.ends_with('-') && text.chars().next().is_some_and(char::is_lowercase) && !into.ends_with(" -") {
            into.pop();
        } else if !into.is_empty() {
            into.push(' ');
        }
        into.push_str(text);
    };
    let end_foot = |foot: &mut String, feet: &mut Vec<String>| {
        if !foot.trim().is_empty() {
            feet.push(format!("[footnote] {}", cap(foot.trim(), MOST_LINE_CHARS)));
        }
        foot.clear();
    };
    let end_para = |para: &mut String, feet: &mut Vec<String>, out: &mut String| {
        if !para.trim().is_empty() {
            out.push_str(cap(para.trim(), MOST_LINE_CHARS * 16));
            out.push('\n');
        }
        para.clear();
        for f in feet.drain(..) {
            out.push_str(&f);
            out.push('\n');
        }
    };
    for (i, l) in pages.lines.iter().enumerate() {
        if refs.contains(&i) {
            continue;
        }
        if l.kind == Kind::Foot {
            join(&mut foot, &l.text);
            if l.ends {
                end_foot(&mut foot, &mut feet);
            }
            continue;
        }
        if let Some(h) = headings.get(&i) {
            end_para(&mut para, &mut feet, &mut out);
            out.push_str(&format!("\n{} {}\n", if h.level <= 1 { "##" } else { "###" }, h.title));
            continue;
        }
        if para.is_empty() && l.page != page {
            page = l.page;
            out.push_str(&format!("[page {page}]\n"));
        }
        if l.kind == Kind::Table {
            end_para(&mut para, &mut feet, &mut out);
            out.push_str(&format!("| {} |\n", cap(&l.text, MOST_LINE_CHARS)));
            continue;
        }
        join(&mut para, &l.text);
        // A paragraph whose end was not seen is parted at a sentence's end once it is long.
        let long = para.len() > MOST_LINE_CHARS * 4 && [".", "?", "!", ".\"", ".)"].iter().any(|e| l.text.ends_with(e));
        if (l.ends && !l.text.ends_with('-')) || long {
            end_para(&mut para, &mut feet, &mut out);
        }
    }
    end_foot(&mut foot, &mut feet);
    end_para(&mut para, &mut feet, &mut out);
    cap(&out, MOST_PAPER_CHARS).to_string()
}

/// What a model on this computer reads of a paper: the abstract, the introduction, the data
/// section, the sentences naming a method, and the conclusion.
pub fn excerpt(p: &Paper) -> String {
    let front = upto(p.sentences.iter().filter(|s| s.region == Region::Front && !s.foot), FRONT_WORDS);
    let body: Vec<_> = p.sentences.iter().filter(|s| s.region == Region::Body && !s.foot).collect();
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

/// An excerpt kept within what a small model is given. A PDF whose text runs together reads as
/// one endless sentence, many times longer in tokens than in words: each line is cut short too.
pub fn fit(excerpt: &str) -> String {
    let out: String = excerpt.lines().map(|l| format!("{}\n", cap(l, MOST_LINE_CHARS))).collect();
    cap(&out, MOST_EXCERPT_CHARS).to_string()
}

/// A country as one name, whatever the model wrote ("U.S.", "USA", "Korea"); none for "global".
pub fn country(name: &str) -> Option<String> {
    let n = norm(name);
    let n = n.trim_start_matches("the ");
    let out = match n {
        "" | "global" | "international" | "worldwide" | "multiple" | "various" | "cross country" | "many countries" => return None,
        "us" | "u s" | "usa" | "u s a" | "united states" | "united states of america" | "america" => "United States",
        "uk" | "u k" | "united kingdom" | "britain" | "great britain" | "england" => "United Kingdom",
        "prc" | "china" | "mainland china" | "people s republic of china" => "China",
        "korea" | "south korea" | "republic of korea" => "South Korea",
        "russia" | "russian federation" => "Russia",
        _ => {
            // A description, not a country ("59 home countries").
            if name.chars().any(|c| c.is_ascii_digit()) || name.split_whitespace().count() > 4 {
                return None;
            }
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
        "South Korea" => "south korea korea".into(),
        other => other.to_lowercase(),
    }
}

/// A design's id from how the model named it, or from an id.
pub fn design(name: &str) -> Option<&'static str> {
    DESIGNS.iter().find(|d| d.1 == name || d.0 == name).map(|d| d.0)
}

/// A JEL code as printed (`G32`), or none.
fn jel(code: &str) -> Option<String> {
    let c: String = code.trim().to_uppercase().chars().filter(|c| !c.is_whitespace()).collect();
    let mut it = c.chars();
    let letter = it.next()?;
    let digits: String = it.collect();
    (letter.is_ascii_uppercase() && letter != 'S' && letter != 'T' && letter != 'U' && letter != 'V' && letter != 'W' && letter != 'X' && digits.len() <= 2 && digits.chars().all(|d| d.is_ascii_digit()))
        .then_some(c)
}

fn clean(s: &mut String) {
    *s = s.trim().to_string();
}

fn clean_all(v: &mut Vec<String>, most: usize) {
    v.iter_mut().for_each(clean);
    v.retain(|x| !x.is_empty());
    v.truncate(most);
}

/// A model's answer read into a brief, its values made one form: designs to ids, countries to
/// one name each, JEL codes checked, topics lowercase, years sane. An answer that is not the
/// brief's shape is an error.
pub fn parse(answer: &str, model: &str, whole: bool) -> Result<Brief, String> {
    let mut v: Value = serde_json::from_str(crate::model::unwrap_json(answer)).map_err(|e| format!("the model's answer is not a brief: {e}"))?;
    // The designs as the model named them, read before the rest becomes a brief.
    let designs: Vec<String> = v["strategy"]["designs"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).filter_map(design).map(String::from).collect()).unwrap_or_default();
    if let Some(st) = v.get_mut("strategy").and_then(Value::as_object_mut) {
        st.remove("designs");
    }
    let mut b: Brief = serde_json::from_value(v).map_err(|e| format!("the model's answer is not a brief: {e}"))?;
    b.model = model.to_string();
    b.whole = whole;
    if !KINDS.contains(&b.kind.as_str()) {
        b.kind = "empirical".into();
    }
    let mut seen = std::collections::HashSet::new();
    b.strategy.designs = designs.into_iter().filter(|d| seen.insert(d.clone())).collect();
    // More designs than any paper rests on is the list read back, not the paper's: none kept.
    if b.strategy.designs.len() > MOST_DESIGNS {
        b.strategy.designs.clear();
    }
    let mut jels: Vec<String> = b.jel.iter().filter_map(|c| jel(c)).collect();
    jels.dedup();
    jels.truncate(8);
    b.jel = jels;
    let mut seen = std::collections::HashSet::new();
    b.topics = b.topics.iter().map(|t| t.trim().to_lowercase()).filter(|t| !t.is_empty() && seen.insert(t.clone())).take(8).collect();
    let mut seen = std::collections::HashSet::new();
    b.data.countries = b.data.countries.iter().filter_map(|c| country(c)).filter(|c| seen.insert(c.clone())).take(40).collect();
    let year = |y: i32| if (1500..=2100).contains(&y) { y } else { 0 };
    b.paper.year = year(b.paper.year);
    clean(&mut b.paper.title);
    clean(&mut b.paper.journal);
    // The journal's name, not its volume and issue ("Econometrica, Vol. 93, No. 3").
    let cut = [", Vol", " Vol.", " Volume", ", No", ", Issue", " ("].iter().filter_map(|m| b.paper.journal.find(m)).chain(b.paper.journal.find(|c: char| c.is_ascii_digit())).min();
    if let Some(i) = cut {
        b.paper.journal = b.paper.journal[..i].trim_end_matches([' ', '.', ',', '(']).to_string();
        // "NBER Working Paper No. 22344": the number's label goes with it.
        for tail in [" No", " Vol", " Volume", " Issue"] {
            if let Some(t) = b.paper.journal.strip_suffix(tail) {
                b.paper.journal = t.trim_end_matches([' ', ',']).to_string();
            }
        }
    }
    clean_all(&mut b.paper.authors, 30);
    b.data.period_from = year(b.data.period_from);
    b.data.period_to = year(b.data.period_to);
    if b.data.period_from == 0 {
        b.data.period_from = b.data.period_to;
    }
    if b.data.period_to == 0 {
        b.data.period_to = b.data.period_from;
    }
    if b.data.period_from > b.data.period_to {
        std::mem::swap(&mut b.data.period_from, &mut b.data.period_to);
    }
    // A theory paper with no data rests on no empirical design.
    if b.kind == "theory" && b.data.period_from == 0 && b.data.sources.iter().all(|x| x.trim().is_empty()) {
        b.strategy.designs.retain(|d| matches!(d.as_str(), "theory" | "simulation" | "calibration"));
        b.strategy.identification.clear();
        b.strategy.specification.clear();
        b.strategy.measures.clear();
    }
    for s in [&mut b.tldr, &mut b.question, &mut b.motivation, &mut b.implications, &mut b.theory.framework, &mut b.theory.mechanism, &mut b.data.sample, &mut b.data.unit, &mut b.data.observations, &mut b.strategy.identification, &mut b.strategy.specification] {
        clean(s);
    }
    clean_all(&mut b.theory.hypotheses, 8);
    clean_all(&mut b.data.sources, 8);
    clean_all(&mut b.mechanisms, 6);
    clean_all(&mut b.robustness, 6);
    clean_all(&mut b.limitations, 5);
    b.results.retain(|r| !r.finding.trim().is_empty());
    b.results.truncate(8);
    b.contribution.retain(|c| !c.advance.trim().is_empty());
    b.contribution.truncate(4);
    b.strategy.measures.retain(|m| !m.name.trim().is_empty());
    b.strategy.measures.truncate(6);
    if b.tldr.is_empty() && b.question.is_empty() {
        return Err("the model's brief is empty".into());
    }
    Ok(b)
}

impl Brief {
    /// The fields of economics a paper is in: its JEL codes' first two characters (`G3`).
    pub fn fields(&self) -> Vec<String> {
        let mut out: Vec<String> = self.jel.iter().map(|c| c.chars().take(2).collect()).filter(|c: &String| c.len() == 2).collect();
        out.sort();
        out.dedup();
        out
    }

    /// The catalogue's databases the brief names as its sources (`crsp`).
    pub fn databases(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for s in &self.data.sources {
            for d in crate::catalogue::databases() {
                if !d.mentions(s).is_empty() && !out.contains(&d.id) {
                    out.push(d.id.clone());
                }
            }
        }
        out
    }

    /// Its words, searched.
    pub fn words(&self) -> String {
        let mut w = vec![self.tldr.clone(), self.question.clone(), self.motivation.clone(), self.theory.framework.clone(), self.theory.mechanism.clone()];
        w.extend(self.theory.hypotheses.iter().cloned());
        w.extend([self.data.sample.clone(), self.data.unit.clone(), self.strategy.identification.clone(), self.implications.clone()]);
        w.extend(self.data.sources.iter().cloned());
        w.extend(self.topics.iter().cloned());
        w.extend(self.results.iter().map(|r| format!("{} {}", r.finding, r.magnitude)));
        w.extend(self.mechanisms.iter().cloned());
        w.extend(self.contribution.iter().map(|c| format!("{} {}", c.literature, c.advance)));
        w.extend(self.strategy.measures.iter().map(|m| format!("{} {}", m.name, m.definition)));
        w.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer() -> Value {
        json!({
            "tldr": "Do bank branch closures cut local lending? Yes: small business loans fall 13%.",
            "kind": "empirical", "jel": ["G21", " g28 ", "Banking"], "jelPrinted": true,
            "topics": ["Bank Branches", "small business lending", "bank branches"],
            "question": "Do closures reduce credit?", "motivation": "Branches are closing.",
            "theory": { "framework": "", "mechanism": "Soft information is lost.", "hypotheses": [] },
            "data": { "sources": ["FDIC Summary of Deposits", "CRA data"], "sample": "US counties", "unit": "county-year",
                      "observations": "45,112 county-years", "periodFrom": 2011, "periodTo": 1999, "countries": ["U.S.", "USA", "59 home countries"] },
            "strategy": { "designs": ["difference-in-differences", "instrumental-variables", "astrology"], "identification": "Mergers close overlapping branches.",
                          "specification": "", "measures": [{ "name": "Closure", "definition": "A branch closed after a merger" }] },
            "results": [{ "finding": "Lending falls.", "magnitude": "13%" }, { "finding": " ", "magnitude": "" }],
            "mechanisms": [], "robustness": ["Placebo mergers"], "contribution": [{ "literature": "Relationship lending", "advance": "Causal evidence." }],
            "limitations": [], "implications": "Closures matter."
        })
    }

    #[test]
    fn an_answer_is_read_into_one_form() {
        let b = parse(&answer().to_string(), "m", true).unwrap();
        assert_eq!(b.strategy.designs, vec!["did", "iv"], "designs as ids, an unknown one dropped");
        assert_eq!(b.data.countries, vec!["United States"], "one name each; a description is not a country");
        assert_eq!(b.jel, vec!["G21", "G28"]);
        assert_eq!(b.fields(), vec!["G2"]);
        assert_eq!(b.topics, vec!["bank branches", "small business lending"]);
        assert_eq!((b.data.period_from, b.data.period_to), (1999, 2011), "years put in order");
        assert_eq!(b.results.len(), 1, "an empty result dropped");
        assert_eq!((b.model.as_str(), b.whole), ("m", true));
        assert!(b.words().contains("soft information") || b.words().contains("Soft information"));
    }

    #[test]
    fn a_kind_or_year_out_of_bounds_is_made_safe_and_a_bad_answer_is_an_error() {
        let mut a = answer();
        a["kind"] = json!("poem");
        a["data"]["periodFrom"] = json!(0);
        a["data"]["periodTo"] = json!(20111);
        let b = parse(&a.to_string(), "m", false).unwrap();
        assert_eq!(b.kind, "empirical");
        assert_eq!((b.data.period_from, b.data.period_to), (0, 0));
        assert!(parse("not json", "m", true).is_err());
        // Thinking aloud first, or a code fence round the JSON: the brief within is read.
        let wrapped = format!("<think>The paper uses county data.</think>\n```json\n{}\n```", answer());
        assert_eq!(parse(&wrapped, "m", true).unwrap().jel, vec!["G21", "G28"]);
        assert!(parse("{}", "m", true).is_err(), "an empty brief is not a brief");
    }

    #[test]
    fn designs_read_back_from_the_list_or_given_to_a_theory_without_data_are_dropped() {
        let mut a = answer();
        a["strategy"]["designs"] = json!(["did", "iv", "rdd", "event", "synth", "matching", "natural"]);
        assert!(parse(&a.to_string(), "m", true).unwrap().strategy.designs.is_empty());
        let mut a = answer();
        a["kind"] = json!("theory");
        a["data"] = json!({"sources": [], "sample": "", "unit": "", "observations": "", "periodFrom": 0, "periodTo": 0, "countries": []});
        a["strategy"]["designs"] = json!(["theory", "rdd", "simulation"]);
        let b = parse(&a.to_string(), "m", true).unwrap();
        assert_eq!(b.strategy.designs, vec!["theory", "simulation"]);
        assert!(b.strategy.identification.is_empty() && b.strategy.specification.is_empty() && b.strategy.measures.is_empty(), "nor an empirical strategy");
    }

    #[test]
    fn the_rules_reading_of_the_data_is_given_to_the_model_to_check() {
        assert!(!question("text", true, &[], INSTRUCTIONS).user.contains("text match"));
        let q = question("text", true, &["CRSP".into(), "Compustat".into()], INSTRUCTIONS);
        assert!(q.user.contains("CRSP; Compustat") && q.user.contains("Check each against the paper"));
    }

    #[test]
    fn the_whole_paper_is_given_as_headings_paragraphs_tables_and_footnotes() {
        use crate::text::{Kind, Line, Pages};
        let l = |page: u32, text: &str, size: f32, bold: bool, kind: Kind, ends: bool| Line { page, text: text.into(), size, bold, kind, ends, x0: 72.0, x1: 500.0, ..Line::default() };
        let mut lines = vec![l(1, "1. Introduction", 12.0, true, Kind::Body, true)];
        lines.extend((0..12).map(|i| l(1, &format!("Line {i} of the introduction, which runs on and on."), 10.0, false, Kind::Body, false)));
        lines.push(l(1, "We draw returns from the CRSP monthly file of all com-", 10.0, false, Kind::Body, false));
        lines.push(l(1, "1 We thank a referee.", 8.0, false, Kind::Foot, true));
        lines.push(l(2, "mon stocks.", 10.0, false, Kind::Body, true));
        lines.push(l(2, "2. Data", 12.0, true, Kind::Body, true));
        lines.push(l(2, "Leverage | 0.231 | (0.045)", 9.0, false, Kind::Table, true));
        let pages = Pages { lines, pages: 2, scanned: false, ocr: false };
        let paper = crate::structure::structure(&pages);
        let t = paper_text(&pages, &paper);
        assert!(t.contains("## Introduction\n"), "{t}");
        assert!(t.contains("of all common stocks.\n[footnote] 1 We thank a referee.\n"), "the footnote after the paragraph it interrupts: {t}");
        assert!(t.contains("## Data\n") && t.contains("| Leverage | 0.231 | (0.045) |\n"), "{t}");
        assert!(t.find("## Data").unwrap() < t.find("[page 2]").unwrap(), "a page's number where a paragraph begins on it, not inside one: {t}");
    }

    #[test]
    fn the_paper_as_printed_is_kept_cleaned() {
        let mut a = answer();
        a["paper"] = json!({"title": "  Branch Closures and Lending ", "authors": ["Ann Smith", " "], "year": 20171, "journal": "Journal of Made-Up Finance, Vol. 93, No. 3"});
        let b = parse(&a.to_string(), "m", true).unwrap();
        assert_eq!((b.paper.title.as_str(), b.paper.authors.clone(), b.paper.year), ("Branch Closures and Lending", vec!["Ann Smith".to_string()], 0));
        assert_eq!(b.paper.journal, "Journal of Made-Up Finance", "its name without volume and issue");
        for (printed, kept) in [("NBER Working Paper No. 22344", "NBER Working Paper"), ("Working Paper (November 2023)", "Working Paper")] {
            a["paper"]["journal"] = json!(printed);
            assert_eq!(parse(&a.to_string(), "m", true).unwrap().paper.journal, kept);
        }
        a["paper"]["journal"] = json!("Journal of Money, Credit and Banking");
        assert_eq!(parse(&a.to_string(), "m", true).unwrap().paper.journal, "Journal of Money, Credit and Banking", "a comma in a name kept");
    }

    #[test]
    fn the_schema_names_every_design_and_is_strict() {
        let s = schema();
        let names = s["properties"]["strategy"]["properties"]["designs"]["items"]["enum"].as_array().unwrap();
        assert_eq!(names.len(), DESIGNS.len());
        assert_eq!(s["additionalProperties"], json!(false));
        assert_eq!(s["required"].as_array().unwrap().len(), s["properties"].as_object().unwrap().len());
        assert!(question("text", true, &[], INSTRUCTIONS).user.contains("<paper>"));
        assert!(question("text", false, &[], INSTRUCTIONS).user.contains("excerpts"));
    }

    #[test]
    fn a_brief_names_the_catalogues_databases() {
        let mut b = Brief::default();
        b.data.sources = vec!["CRSP daily stock file".into(), "Compustat".into(), "hand-collected filings".into()];
        let d = b.databases();
        assert!(d.contains(&"crsp".to_string()), "{d:?}");
    }

    #[test]
    fn a_text_run_together_is_cut_to_fit_a_small_model() {
        let long = "word ".repeat(40_000);
        let f = fit(&long);
        assert!(f.chars().count() <= MOST_LINE_CHARS + 1);
    }

    /// Dumps each PDF's excerpt and whole text as JSON lines, for measuring briefs outside the
    /// app (FRDS_BRIEF_DUMP: a folder of PDFs; FRDS_BRIEF_OUT: the file to write).
    #[test]
    #[ignore]
    fn dump_papers() {
        let (Some(dir), Some(out)) = (std::env::var_os("FRDS_BRIEF_DUMP"), std::env::var_os("FRDS_BRIEF_OUT")) else { return };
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
            let line = serde_json::json!({ "file": p.file_name().unwrap_or_default().to_string_lossy(), "excerpt": excerpt(&paper), "text": paper_text(&pages, &paper), "pages": pages.pages });
            writeln!(w, "{line}").unwrap();
        }
    }
}
