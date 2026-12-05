//! Stage 2: a language model checks what the rules found. Two questions a
//! paper, as the bake-off settled them (see the spec's Stage 2): on a short
//! excerpt (front matter, data section, every sentence naming a known
//! database), *which of the databases it names does the paper use?*, given
//! the rules' verdicts; on a long one (the paper from its start, the whole
//! introduction included, then the data section), *what is its main
//! sample period?* The answers are JSON in a fixed shape, and a claim
//! counts only when its quote is in the excerpt: the model overturns the
//! rules only by quoting the paper.
//!
//! The model itself is not here: the app asks it (a local llama.cpp server
//! or a hosted model) and hands the answers to [`apply`].

use serde_json::{json, Value};

use crate::catalogue::databases;
use crate::findings::{Evidence, Findings, Period, Use};
use crate::structure::{Paper, Region, Sentence};

/// Bumped when the questions or how answers are used change, so papers are checked again.
pub const MODEL_VERSION: u32 = 2;

const SHORT_CHARS: usize = 16_000;
const FRONT_CHARS: usize = 1_500;
const NAMED_CHARS: usize = 6_000;
const LONG_CHARS: usize = 64_000;
const OPENING_WORDS: usize = 5_000;
const DATA_WORDS: usize = 3_000;
const SHORT_DATA_WORDS: usize = 2_500;

/// What a model is shown of a paper.
#[derive(Debug, Clone, PartialEq)]
pub struct Excerpts {
    pub short: String,
    pub long: String,
}

fn line(s: &Sentence) -> String {
    format!("[p{}] {}\n", s.page, s.text)
}

fn cap(s: &str, chars: usize) -> &str {
    match s.char_indices().nth(chars) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// Sentences in order until `words` words have been taken.
fn upto<'a>(it: impl Iterator<Item = &'a Sentence>, words: usize) -> String {
    let mut out = String::new();
    let mut n = 0;
    for s in it {
        out.push_str(&line(s));
        n += s.text.split_whitespace().count();
        if n > words {
            break;
        }
    }
    out
}

pub fn excerpts(p: &Paper) -> Excerpts {
    let named: String = p
        .sentences
        .iter()
        .filter(|s| s.region != Region::References && databases().iter().any(|d| !d.mentions(&s.text).is_empty()))
        .map(|s| format!("[p{} {:?}] {}\n", s.page, s.region, s.text))
        .collect();
    let named = cap(&named, NAMED_CHARS);
    let main = if p.data_found { Region::Data } else { Region::Body };

    let front: String = p.sentences.iter().filter(|s| s.region == Region::Front).take(12).map(|s| format!("{}\n", s.text)).collect();
    let front = cap(&front, FRONT_CHARS);
    let data = upto(p.sentences.iter().filter(|s| s.region == main), SHORT_DATA_WORDS);
    let room = SHORT_CHARS.saturating_sub(front.chars().count() + named.chars().count());
    let short = format!("## Front (first sentences)\n{front}\n## {main:?} (up to 2,500 words)\n{}\n## Sentences naming a known database (outside the references)\n{named}", cap(&data, room));

    let opening = upto(p.sentences.iter().take_while(|s| s.region != Region::Data && s.region != Region::References), OPENING_WORDS);
    let data = if p.data_found { upto(p.sentences.iter().filter(|s| s.region == Region::Data), DATA_WORDS) } else { String::new() };
    let data = cap(&data, 16_000);
    let room = LONG_CHARS.saturating_sub(data.chars().count() + named.chars().count() + 200);
    let long = format!(
        "## Opening (title, abstract, introduction; up to 5,000 words)\n{}\n## Data (up to 3,000 words)\n{data}\n## Sentences naming a known database (outside the references)\n{named}",
        cap(&opening, room)
    );
    Excerpts { short, long }
}

/// One question for a model: its instructions, the paper, and the JSON shape of the answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub system: String,
    pub user: String,
    pub schema: Value,
}

const READ: &str = "You read the data section of an academic paper in finance, accounting or economics. \
Say which databases THIS paper obtains data from for its own analysis, choosing only from the \
candidates listed, and the first and last year of its main (final) sample. A database only named \
when describing other studies, in citations, or as a possible source is not used. A rating or index \
used as a variable is not its provider's database unless the paper names the provider as its source. \
For each database used and for the period, copy a short exact quote from the excerpt that shows it. \
If the excerpt states no sample period, give null. Answer with JSON only.";

const CHECK: &str = "You check what a reading program found in an academic paper in finance, accounting or economics. \
For EACH database listed, decide from the excerpt whether THIS paper obtains data from it for its own analysis \
(\"used\") or only names it, for example when describing other studies, in a citation, or as a possible source \
(\"mentioned\"). A rating or index used as a variable is not its provider's database unless the paper names the \
provider as its source. Copy a short exact quote from the excerpt for each decision. Then give the first and last \
year of the paper's main (final) sample, with a quote, or null if the excerpt states none. Answer with JSON only.";

fn period_schema() -> Value {
    json!({ "anyOf": [
        { "type": "null" },
        { "type": "object", "properties": { "from": { "type": "integer" }, "to": { "type": "integer" }, "quote": { "type": "string", "maxLength": 400 } }, "required": ["from", "to", "quote"] }
    ]})
}

/// Which of the databases the paper names it uses, given the rules' verdicts: (id, name, rules say used).
pub fn check_question(ex: &Excerpts, named: &[(String, String, bool)]) -> Question {
    let list: String = named.iter().map(|(id, name, used)| format!("{id}: {name}; found {}\n", if *used { "used" } else { "mentioned" })).collect();
    Question {
        system: CHECK.into(),
        user: format!("Databases the paper names (id: name; what the program found):\n{list}\nExcerpt:\n{}", ex.short),
        schema: json!({
            "type": "object",
            "properties": {
                "databases": { "type": "array", "items": { "type": "object",
                    "properties": { "id": { "type": "string" }, "use": { "enum": ["used", "mentioned"] }, "quote": { "type": "string", "maxLength": 400 } },
                    "required": ["id", "use", "quote"] } },
                "period": period_schema()
            },
            "required": ["databases", "period"]
        }),
    }
}

/// The paper's main sample period, from the long excerpt (the databases it names are listed as context).
pub fn period_question(ex: &Excerpts, named: &[(String, String, bool)]) -> Question {
    let list: String = named.iter().map(|(id, name, _)| format!("{id}: {name}\n")).collect();
    Question {
        system: READ.into(),
        user: format!("Candidate databases (id: name):\n{list}\nExcerpt:\n{}", ex.long),
        schema: json!({
            "type": "object",
            "properties": {
                "databases": { "type": "array", "items": { "type": "object",
                    "properties": { "id": { "type": "string" }, "quote": { "type": "string", "maxLength": 400 } }, "required": ["id", "quote"] } },
                "period": period_schema()
            },
            "required": ["databases", "period"]
        }),
    }
}

/// The databases a paper names, with the rules' verdicts, for [`check_question`].
/// Listed in the catalogue's order, as the bake-off asked (a small model is sensitive to it).
pub fn named(f: &Findings) -> Vec<(String, String, bool)> {
    databases()
        .iter()
        .filter_map(|c| f.databases.iter().find(|d| d.id == c.id))
        .map(|d| (d.id.clone(), d.name.clone(), d.use_ == Use::Used))
        .collect()
}

/// Lower case, anything not a letter or digit a space, spaces run together.
pub fn norm(s: &str) -> String {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// A quote is the excerpt's when it is in it, or any six of its words in a row are (models slip when copying).
pub fn grounded(quote: &str, excerpt_norm: &str) -> bool {
    let q = norm(quote);
    if q.is_empty() {
        return false;
    }
    if excerpt_norm.contains(&q) {
        return true;
    }
    let w: Vec<&str> = q.split(' ').collect();
    w.len() >= 6 && w.windows(6).any(|x| excerpt_norm.contains(&x.join(" ")))
}

/// The sentence of an excerpt a quote comes from, with its page: the excerpt's line holding most of its words.
fn locate(quote: &str, excerpt: &str) -> Option<Evidence> {
    let q = norm(quote);
    let words: Vec<&str> = q.split(' ').filter(|w| w.len() > 2).collect();
    let (line, hits) = excerpt
        .lines()
        .filter(|l| l.starts_with("[p"))
        .map(|l| {
            let n = norm(l);
            (l, words.iter().filter(|w| n.contains(**w)).count())
        })
        .max_by_key(|x| x.1)?;
    if hits == 0 {
        return None;
    }
    let close = line.find(']')?;
    let page = line[2..close].split(' ').next()?.parse().ok()?;
    Some(Evidence { page, sentence: line[close + 1..].trim().to_string() })
}

/// What an answer changed.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Applied {
    /// "db:<id>" and "period", as findings are keyed elsewhere.
    pub changed: Vec<String>,
    /// Claims whose quote was not in the excerpt.
    pub dropped: usize,
}

fn parse(answer: Option<&str>) -> Option<Value> {
    let a = answer?.trim();
    // Some models wrap JSON in a code fence despite the schema.
    let a = a.trim_start_matches("```json").trim_start_matches("```").trim_end_matches("```").trim();
    serde_json::from_str(a).ok()
}

/// Merge a model's answers into the rules' findings: the check (on the short excerpt) and the period (on the long).
/// An answer that is not JSON, or a claim without a quote found in the paper, changes nothing.
pub fn apply(f: &mut Findings, ex: &Excerpts, check: Option<&str>, period: Option<&str>, model: &str) -> Applied {
    let mut out = Applied::default();
    if let Some(v) = parse(check) {
        let short = norm(&ex.short);
        for d in v["databases"].as_array().into_iter().flatten() {
            let (Some(id), Some(use_), Some(quote)) = (d["id"].as_str(), d["use"].as_str(), d["quote"].as_str()) else { continue };
            let Some(found) = f.databases.iter_mut().find(|x| x.id == id) else { continue };
            if !grounded(quote, &short) {
                out.dropped += 1;
                continue;
            }
            let want = match use_ {
                "used" => Use::Used,
                "mentioned" => Use::Mentioned,
                _ => continue,
            };
            if found.use_ != want {
                found.use_ = want;
                found.by_model = true;
                if let Some(e) = locate(quote, &ex.short) {
                    found.evidence.retain(|x| x.sentence != e.sentence);
                    found.evidence.insert(0, e);
                    found.evidence.truncate(3);
                }
                out.changed.push(format!("db:{id}"));
            }
        }
    }
    if let Some(v) = parse(period) {
        let p = &v["period"];
        if let (Some(from), Some(to)) = (p["from"].as_i64(), p["to"].as_i64()) {
            let (from, to) = (from as i32, to as i32);
            let ok = (1900..=2035).contains(&from) && (from..=from + 80).contains(&to) && ex.long.contains(&from.to_string()) && ex.long.contains(&to.to_string());
            if ok {
                let quote = p["quote"].as_str().unwrap_or("");
                let evidence = locate(quote, &ex.long)
                    .or_else(|| ex.long.lines().find(|l| l.contains(&from.to_string()) && l.contains(&to.to_string())).and_then(|l| locate(l, &ex.long)));
                if let Some(evidence) = evidence {
                    if f.period.as_ref().is_none_or(|x| (x.from, x.to) != (from, to)) {
                        out.changed.push("period".into());
                    }
                    f.period = Some(Period { from, to, evidence, by_model: true });
                }
            } else {
                out.dropped += 1;
            }
        }
    }
    f.model = Some(model.to_string());
    out
}

/// How a model is asked: in instructions with a JSON schema (an instruction model, or a hosted one), or with a
/// JSON template, the document as the whole message (NuExtract, made for extraction).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Style {
    #[default]
    Chat,
    Template,
}

/// A question for a template model: the document, its template and what the fields mean.
#[derive(Debug, Clone, PartialEq)]
pub struct TemplateQuestion {
    pub document: String,
    pub template: Value,
    pub instructions: String,
}

const CHECK_TEMPLATE: &str = "For each database: \"used\" if THIS paper obtains data from it for its own analysis; \
\"only mentioned\" if it is only named for other studies, in a citation, or as a possible source.";
const PERIOD_TEMPLATE: &str = "sample_period: the first and last year of the paper's main (final) sample, as the paper \
states it; sentence: the sentence that states it, copied exactly. Leave null when the paper states none.";

/// The check as a template: each database the paper names, used or only mentioned (on the short excerpt).
pub fn check_template(ex: &Excerpts, named: &[(String, String, bool)]) -> TemplateQuestion {
    let mut t = serde_json::Map::new();
    for (_, name, _) in named {
        t.insert(name.clone(), json!(["used", "only mentioned"]));
    }
    TemplateQuestion { document: ex.short.clone(), template: Value::Object(t), instructions: CHECK_TEMPLATE.into() }
}

/// The period as a template (on the long excerpt).
pub fn period_template(ex: &Excerpts) -> TemplateQuestion {
    TemplateQuestion {
        document: ex.long.clone(),
        template: json!({ "sample_period": { "first_year": "integer", "last_year": "integer" }, "sentence": "verbatim-string" }),
        instructions: PERIOD_TEMPLATE.into(),
    }
}

/// A template model's answers in the chat answers' shape, for [`apply`]: verdicts by name become verdicts by id
/// (the quote is the database's own sentence where the rules found it, there being none in the answer), the
/// period's sentence its quote.
pub fn from_template(f: &Findings, ex: &Excerpts, check: Option<&str>, period: Option<&str>) -> (Option<String>, Option<String>) {
    let short = norm(&ex.short);
    let check = parse(check).map(|v| {
        let databases: Vec<Value> = v
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, verdict)| {
                let d = f.databases.iter().find(|d| &d.name == name)?;
                let use_ = match verdict.as_str()? {
                    "used" => "used",
                    "only mentioned" => "mentioned",
                    _ => return None,
                };
                // Grounded by the rules' own evidence for it: a sentence of the paper naming it, one the model was shown.
                let quote = d.evidence.iter().find(|e| grounded(&e.sentence, &short)).or(d.evidence.first()).map(|e| e.sentence.clone()).unwrap_or_default();
                Some(json!({ "id": d.id, "use": use_, "quote": quote }))
            })
            .collect();
        json!({ "databases": databases, "period": null }).to_string()
    });
    let period = parse(period).map(|v| {
        let p = &v["sample_period"];
        let per = match (p["first_year"].as_i64(), p["last_year"].as_i64()) {
            (Some(a), Some(b)) => json!({ "from": a, "to": b, "quote": v["sentence"].as_str().unwrap_or("") }),
            _ => Value::Null,
        };
        json!({ "databases": [], "period": per }).to_string()
    });
    (check, period)
}

/// A model recommended for the questions here, from `models.toml`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ListedModel {
    pub id: String,
    pub name: String,
    pub file: String,
    pub size: u64,
    pub sha256: String,
    pub licence: String,
    /// The model's own page, for the user to read and download from.
    pub page: String,
    pub link: String,
    pub scores: String,
    pub recommended: bool,
    /// How it is asked.
    #[serde(default)]
    pub style: Style,
}

/// How a model file is asked: as listed, or by its name (NuExtract's are templates).
pub fn style_of(file_name: &str) -> Style {
    listed_models()
        .into_iter()
        .find(|m| m.file == file_name)
        .map(|m| m.style)
        .unwrap_or(if file_name.to_lowercase().contains("nuextract") { Style::Template } else { Style::Chat })
}

/// The largest model file frds takes (the user's limit): 5 GB.
pub const MOST_MODEL_BYTES: u64 = 5 * 1024 * 1024 * 1024;

pub fn listed_models() -> Vec<ListedModel> {
    #[derive(serde::Deserialize)]
    struct File {
        model: Vec<ListedModel>,
    }
    toml::from_str::<File>(include_str!("../models.toml")).expect("models.toml").model
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::findings::{Confidence, DatabaseFinding};

    #[test]
    fn listed_models_are_small_and_checkable() {
        let m = listed_models();
        assert!(m.iter().filter(|x| x.recommended).count() == 1);
        for x in &m {
            assert!(x.size <= MOST_MODEL_BYTES && x.sha256.len() == 64 && x.file.ends_with(".gguf") && x.link.ends_with(&x.file), "{x:?}");
        }
    }

    fn paper(words: usize) -> Paper {
        let mut sentences = vec![Sentence { page: 1, text: "We study how firms hold cash over the business cycle in the United States.".into(), region: Region::Front }];
        for i in 0..words / 10 {
            sentences.push(Sentence { page: 2 + (i / 40) as u32, text: format!("Filler sentence {i} of the introduction says little about data at all."), region: Region::Body });
        }
        sentences.push(Sentence { page: 9, text: "We obtain stock returns from CRSP and accounting data from Compustat for our analysis.".into(), region: Region::Data });
        sentences.push(Sentence { page: 9, text: "Our sample period runs from 1990 to 2015 and includes 45,210 firm-year observations.".into(), region: Region::Data });
        sentences.push(Sentence { page: 3, text: "Prior studies of liquidity use TAQ quotes, which we do not need here.".into(), region: Region::Body });
        Paper { headings: Vec::new(), sentences, data_found: true, data_title: Some("2. Data".into()) }
    }

    fn findings() -> Findings {
        let db = |id: &str, name: &str, used: bool| DatabaseFinding {
            id: id.into(),
            name: name.into(),
            family: "market".into(),
            use_: if used { Use::Used } else { Use::Mentioned },
            evidence: vec![],
            by_model: false,
        };
        Findings {
            databases: vec![db("crsp", "CRSP", true), db("compustat", "Compustat", true), db("taq", "TAQ", true)],
            period: None,
            frequency: None,
            sizes: vec![],
            filters: vec![],
            variables: vec![],
            confidence: Confidence::Section,
            data_title: None,
            model: None,
        }
    }

    #[test]
    fn excerpts_are_capped() {
        let ex = excerpts(&paper(20_000));
        assert!(ex.short.chars().count() <= SHORT_CHARS + 200, "{}", ex.short.len());
        assert!(ex.long.chars().count() <= LONG_CHARS + 200, "{}", ex.long.len());
        assert!(ex.long.contains("1990 to 2015") && ex.short.contains("from CRSP"));
        assert!(ex.long.contains("Filler sentence 0 of the introduction"), "the long excerpt starts at the paper's start");
    }

    #[test]
    fn grounded_quote_overturns_the_rules() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        let a = apply(&mut f, &ex, Some(r#"{"databases":[{"id":"taq","use":"mentioned","quote":"Prior studies of liquidity use TAQ quotes"}],"period":null}"#), None, "m");
        let taq = f.databases.iter().find(|d| d.id == "taq").unwrap();
        assert_eq!((taq.use_, taq.by_model), (Use::Mentioned, true));
        assert_eq!(taq.evidence[0].page, 3);
        assert_eq!(a.changed, ["db:taq"]);
        assert_eq!(f.model.as_deref(), Some("m"));
    }

    #[test]
    fn ungrounded_or_unknown_or_bad_answers_change_nothing() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        let before = f.databases.clone();
        let a = apply(&mut f, &ex, Some(r#"{"databases":[{"id":"crsp","use":"mentioned","quote":"words that appear nowhere in this paper at all"},{"id":"orbis","use":"used","quote":"We obtain stock returns from CRSP"}]}"#), None, "m");
        assert_eq!(a.dropped, 1);
        apply(&mut f, &ex, Some("Sure! Here is the JSON you asked for"), Some("{not json"), "m");
        assert_eq!(f.databases, before);
        assert!(f.period.is_none());
    }

    #[test]
    fn period_needs_its_years_in_the_text() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        apply(&mut f, &ex, None, Some(r#"{"databases":[],"period":{"from":1985,"to":2015,"quote":"from 1985 to 2015"}}"#), "m");
        assert!(f.period.is_none(), "1985 is nowhere in the paper");
        let a = apply(&mut f, &ex, None, Some(r#"```json
{"databases":[],"period":{"from":1990,"to":2015,"quote":"Our sample period runs from 1990 to 2015"}}
```"#), "m");
        let p = f.period.as_ref().unwrap();
        assert_eq!((p.from, p.to, p.by_model, p.evidence.page), (1990, 2015, true, 9));
        assert_eq!(a.changed, ["period"]);
    }

    #[test]
    fn questions_carry_the_excerpts_and_verdicts() {
        let ex = excerpts(&paper(200));
        let f = findings();
        let c = check_question(&ex, &named(&f));
        assert!(c.user.contains("taq: TAQ; found used") && c.user.contains(&ex.short));
        assert_eq!(c.schema["properties"]["databases"]["items"]["properties"]["use"]["enum"][1], "mentioned");
        let p = period_question(&ex, &named(&f));
        assert!(p.user.contains(&ex.long));
        // A local model's grammar follows the schema's order: the years before the quote, the verdict before its
        // quote, or a long quote can use up the answer before the rest is given.
        let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&p.schema["properties"]["period"]["anyOf"][1]["properties"]), ["from", "to", "quote"]);
        assert_eq!(keys(&c.schema["properties"]["databases"]["items"]["properties"]), ["id", "use", "quote"]);
    }

    #[test]
    fn template_answers_check_the_rules_and_give_the_period() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        f.databases[2].evidence = vec![Evidence { page: 3, sentence: "Prior studies of liquidity use TAQ quotes, which we do not need here.".into() }];
        let t = check_template(&ex, &named(&f));
        assert_eq!(t.template["TAQ"], json!(["used", "only mentioned"]));
        let (c, p) = from_template(
            &f,
            &ex,
            Some(r#"{"CRSP": "used", "TAQ": "only mentioned", "Nowhere": "used"}"#),
            Some(r#"{"sample_period": {"first_year": 1990, "last_year": 2015}, "sentence": "Our sample period runs from 1990 to 2015"}"#),
        );
        let a = apply(&mut f, &ex, c.as_deref(), p.as_deref(), "nuextract");
        assert_eq!(f.databases.iter().find(|d| d.id == "taq").unwrap().use_, Use::Mentioned);
        assert_eq!(f.period.as_ref().map(|p| (p.from, p.to)), Some((1990, 2015)));
        assert_eq!(a.changed, ["db:taq", "period"]);
        assert_eq!(style_of("NuExtract-2.0-4B-Q4_K_M.gguf"), Style::Template);
        assert_eq!(style_of("Llama-3.2-3B-Instruct-Q4_K_M.gguf"), Style::Chat);
    }

    #[test]
    fn quotes_match_through_small_slips() {
        let ex = norm("We obtain stock returns from CRSP and accounting data from Compustat for our analysis.");
        assert!(grounded("We obtain stock returns from CRSP and accounting data", &ex));
        assert!(grounded("we obtain stock returns from CRSP, plus accounting data", &ex), "six words in a row are enough");
        assert!(!grounded("CRSP", &ex.replace("crsp", "")));
        assert!(!grounded("", &ex));
    }
}
