//! Stage 2: a language model checks the databases the rules found. On an
//! excerpt of the paper (its front matter, its data section, every sentence
//! naming a known database), it says of each database the paper names
//! whether the paper uses it or only mentions it. An extraction model
//! (NuExtract) is asked with a JSON template; an instruction model, or a
//! hosted one, with instructions and a JSON schema, quoting the paper for
//! each verdict. A verdict counts only when its quote is in the excerpt: the
//! model overturns the rules only by the paper's own words.
//!
//! The model itself is not here: the app asks it (a local llama.cpp server
//! or a hosted model) and hands the answers to [`apply`].

use serde_json::{json, Value};

use crate::catalogue::databases;
use crate::findings::{Evidence, Findings, Use};
use crate::structure::{Paper, Region, Sentence};

/// Bumped when the question or how answers are used change, so papers are checked again.
pub const MODEL_VERSION: u32 = 4;

const SHORT_CHARS: usize = 16_000;
const FRONT_CHARS: usize = 1_500;
const NAMED_CHARS: usize = 6_000;
const DATA_WORDS: usize = 2_500;

/// What a model is shown of a paper.
#[derive(Debug, Clone, PartialEq)]
pub struct Excerpts {
    pub short: String,
}

pub(crate) fn line(s: &Sentence) -> String {
    format!("[p{}] {}\n", s.page, s.text)
}

pub(crate) fn cap(s: &str, chars: usize) -> &str {
    match s.char_indices().nth(chars) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// Sentences in order until `words` words have been taken.
pub(crate) fn upto<'a>(it: impl Iterator<Item = &'a Sentence>, words: usize) -> String {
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
        .map(|s| format!("[p{} {:?}{}] {}\n", s.page, s.region, if s.foot { " footnote" } else { "" }, s.text))
        .collect();
    let named = cap(&named, NAMED_CHARS);
    let main = if p.data_found { Region::Data } else { Region::Body };
    let front: String = p.sentences.iter().filter(|s| s.region == Region::Front && !s.foot).take(12).map(|s| format!("{}\n", s.text)).collect();
    let front = cap(&front, FRONT_CHARS);
    let data = upto(p.sentences.iter().filter(|s| s.region == main), DATA_WORDS);
    let room = SHORT_CHARS.saturating_sub(front.chars().count() + named.chars().count());
    let short = format!("## Front (first sentences)\n{front}\n## {main:?} (up to 2,500 words)\n{}\n## Sentences naming a known database (outside the references)\n{named}", cap(&data, room));
    Excerpts { short }
}

/// One question for a model: its instructions, the paper, and the JSON shape of the answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub system: String,
    pub user: String,
    pub schema: Value,
    /// A long written answer (a brief), which a local model is sampled for so that it does not
    /// repeat itself; a short one (a check) is answered greedily.
    pub long: bool,
}

const CHECK: &str = "You check what a reading program found in an academic paper in finance, accounting or economics. \
For EACH database listed, decide from the excerpt whether THIS paper obtains data from it for its own analysis \
(\"used\") or only names it, for example when describing other studies, in a citation, or as a possible source \
(\"mentioned\"). A rating or index used as a variable is not its provider's database unless the paper names the \
provider as its source. Copy a short exact quote from the excerpt for each decision. Answer with JSON only.";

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
                    "required": ["id", "use", "quote"] } }
            },
            "required": ["databases"]
        }),
        long: false,
    }
}

/// The databases a paper names, with the rules' verdicts, in the catalogue's order (a small model is sensitive to it).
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
pub(crate) fn locate(quote: &str, excerpt: &str) -> Option<Evidence> {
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
    /// "db:<id>", as findings are keyed elsewhere.
    pub changed: Vec<String>,
    /// Verdicts whose quote was not in the excerpt.
    pub dropped: usize,
}

/// A model's answer without what may wrap its JSON: its thinking aloud, and a code fence some
/// models put round JSON despite the schema.
pub fn unwrap_json(text: &str) -> &str {
    let t = match text.find("</think>") {
        Some(e) if text.contains("<think>") => &text[e + "</think>".len()..],
        _ => text,
    };
    t.trim().trim_start_matches("```json").trim_start_matches("```").trim_end_matches("```").trim()
}

fn parse(answer: Option<&str>) -> Option<Value> {
    serde_json::from_str(unwrap_json(answer?)).ok()
}

/// Merge a model's check into the rules' findings. An answer that is not JSON, or a verdict without a quote found
/// in the paper, changes nothing.
pub fn apply(f: &mut Findings, ex: &Excerpts, check: Option<&str>, model: &str) -> Applied {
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
            // The model only takes a database the rules found used down to mentioned. Promoting a mention was wrong
            // three times in four on the papers measured (21 wrong against 7 right, NuExtract 2.0 4B); taking a
            // wrong "used" down is where it helps.
            let want = match use_ {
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

/// The check as a template: each database the paper names, used or only mentioned.
pub fn check_template(ex: &Excerpts, named: &[(String, String, bool)]) -> TemplateQuestion {
    let mut t = serde_json::Map::new();
    for (_, name, _) in named {
        t.insert(name.clone(), json!(["used", "only mentioned"]));
    }
    TemplateQuestion { document: ex.short.clone(), template: Value::Object(t), instructions: CHECK_TEMPLATE.into() }
}

/// A template model's answer in the chat answer's shape, for [`apply`]: verdicts by name become verdicts by id,
/// each quoting the rules' own sentence for that database that the model was shown (there is none in the answer).
pub fn from_template(f: &Findings, ex: &Excerpts, check: Option<&str>) -> Option<String> {
    let short = norm(&ex.short);
    parse(check).map(|v| {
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
                let quote = d.evidence.iter().find(|e| grounded(&e.sentence, &short)).or(d.evidence.first()).map(|e| e.sentence.clone()).unwrap_or_default();
                Some(json!({ "id": d.id, "use": use_, "quote": quote }))
            })
            .collect();
        json!({ "databases": databases }).to_string()
    })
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
    /// The model's own page.
    pub page: String,
    /// Where frds downloads it from.
    pub link: String,
    pub scores: String,
    pub recommended: bool,
    /// How it is asked.
    #[serde(default)]
    pub style: Style,
}

/// The largest model file frds takes (the user's limit): 5 GB, as the whole model goes on the GPU.
pub const MOST_MODEL_BYTES: u64 = 5 * 1024 * 1024 * 1024;
/// A mixture of experts runs its experts from memory, so its file may be larger: 40 GB.
pub const MOST_MIXTURE_BYTES: u64 = 40 * 1024 * 1024 * 1024;

/// A mixture of experts (`Qwen4-35B-A3B`: 3 billion of its 35 billion weights used for each word), by
/// its file's name.
pub fn mixture(file_name: &str) -> bool {
    let name = file_name.to_ascii_uppercase();
    name.split(['-', '_', '.']).any(|p| p.len() >= 3 && p.starts_with('A') && p.ends_with('B') && p[1..p.len() - 1].chars().all(|c| c.is_ascii_digit() || c == '.'))
}

/// The largest file frds takes for a model of this name.
pub fn most_bytes(file_name: &str) -> u64 {
    if mixture(file_name) {
        MOST_MIXTURE_BYTES
    } else {
        MOST_MODEL_BYTES
    }
}

pub fn listed_models() -> Vec<ListedModel> {
    #[derive(serde::Deserialize)]
    struct File {
        model: Vec<ListedModel>,
    }
    toml::from_str::<File>(include_str!("../models.toml")).expect("models.toml").model
}

/// How a model file is asked: as listed, or by its name (NuExtract's are templates).
pub fn style_of(file_name: &str) -> Style {
    listed_models()
        .into_iter()
        .find(|m| m.file == file_name)
        .map(|m| m.style)
        .unwrap_or(if file_name.to_lowercase().contains("nuextract") { Style::Template } else { Style::Chat })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::findings::{Confidence, DatabaseFinding};

    #[test]
    fn a_mixture_of_experts_is_told_by_its_name() {
        assert!(mixture("Qwen4-35B-A3B-IQ3_XXS.gguf") && mixture("qwen3-30b-a3b-q4_k_m.gguf"));
        assert!(!mixture("Qwen3-8B-Q4_K_M.gguf") && !mixture("Llama-3.2-3B-Instruct-Q4_K_M.gguf"));
        assert_eq!(most_bytes("Qwen3-8B-Q4_K_M.gguf"), MOST_MODEL_BYTES);
    }

    #[test]
    fn listed_models_are_small_and_checkable() {
        let m = listed_models();
        assert!(m.iter().filter(|x| x.recommended).count() == 1);
        for x in &m {
            assert!(x.size <= most_bytes(&x.file) && x.sha256.len() == 64 && x.file.ends_with(".gguf") && x.link.ends_with(&x.file), "{x:?}");
        }
    }

    fn paper(words: usize) -> Paper {
        let mut sentences = vec![Sentence { page: 1, text: "We study how firms hold cash over the business cycle in the United States.".into(), region: Region::Front, foot: false }];
        for i in 0..words / 10 {
            sentences.push(Sentence { page: 9, text: format!("Filler sentence {i} of the data section says little about data at all."), region: Region::Data, foot: false });
        }
        sentences.push(Sentence { page: 9, text: "We obtain stock returns from CRSP and accounting data from Compustat for our analysis.".into(), region: Region::Data, foot: false });
        sentences.push(Sentence { page: 3, text: "Prior studies of liquidity use TAQ quotes, which we do not need here.".into(), region: Region::Body, foot: false });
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
    fn the_excerpt_is_capped_and_keeps_the_sentences_naming_databases() {
        let ex = excerpts(&paper(20_000));
        assert!(ex.short.chars().count() <= SHORT_CHARS + 200, "{}", ex.short.len());
        assert!(ex.short.contains("Prior studies of liquidity use TAQ"), "a long data section does not crowd out the sentences naming databases");
    }

    #[test]
    fn grounded_quote_overturns_the_rules() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        let a = apply(&mut f, &ex, Some(r#"{"databases":[{"id":"taq","use":"mentioned","quote":"Prior studies of liquidity use TAQ quotes"}]}"#), "m");
        let taq = f.databases.iter().find(|d| d.id == "taq").unwrap();
        assert_eq!((taq.use_, taq.by_model), (Use::Mentioned, true));
        assert_eq!(taq.evidence[0].page, 3);
        assert_eq!(a.changed, ["db:taq"]);
        assert_eq!(f.model.as_deref(), Some("m"));
    }

    #[test]
    fn the_model_never_promotes_a_mention() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        f.databases[2].use_ = Use::Mentioned;
        let a = apply(&mut f, &ex, Some(r#"{"databases":[{"id":"taq","use":"used","quote":"Prior studies of liquidity use TAQ quotes"}]}"#), "m");
        assert_eq!(f.databases[2].use_, Use::Mentioned);
        assert!(a.changed.is_empty());
    }

    #[test]
    fn ungrounded_or_unknown_or_bad_answers_change_nothing() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        let before = f.databases.clone();
        let a = apply(&mut f, &ex, Some(r#"{"databases":[{"id":"crsp","use":"mentioned","quote":"words that appear nowhere in this paper at all"},{"id":"orbis","use":"used","quote":"We obtain stock returns from CRSP"}]}"#), "m");
        assert_eq!(a.dropped, 1);
        apply(&mut f, &ex, Some("Sure! Here is the JSON you asked for"), "m");
        assert_eq!(f.databases, before);
    }

    #[test]
    fn the_question_carries_the_excerpt_and_verdicts_in_order() {
        let ex = excerpts(&paper(200));
        let c = check_question(&ex, &named(&findings()));
        assert!(c.user.contains("taq: TAQ; found used") && c.user.contains(&ex.short));
        // A local model's grammar follows the schema's order: the verdict before its quote, or a long quote can
        // use up the answer before the verdict is given.
        let keys = |v: &Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(&c.schema["properties"]["databases"]["items"]["properties"]), ["id", "use", "quote"]);
    }

    #[test]
    fn template_answers_check_the_rules() {
        let ex = excerpts(&paper(200));
        let mut f = findings();
        f.databases[2].evidence = vec![Evidence { page: 3, sentence: "Prior studies of liquidity use TAQ quotes, which we do not need here.".into() }];
        let t = check_template(&ex, &named(&f));
        assert_eq!(t.template["TAQ"], json!(["used", "only mentioned"]));
        let c = from_template(&f, &ex, Some(r#"{"CRSP": "used", "TAQ": "only mentioned", "Nowhere": "used"}"#));
        let a = apply(&mut f, &ex, c.as_deref(), "nuextract");
        assert_eq!(f.databases.iter().find(|d| d.id == "taq").unwrap().use_, Use::Mentioned);
        assert_eq!(a.changed, ["db:taq"]);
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
