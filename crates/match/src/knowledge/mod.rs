//! What Match knows before it sees a task: how firms' names are written,
//! places as codes, and the shape of name agreement among true links.
//!
//! Knowledge is data, kept in packs (see
//! `docs/superpowers/specs/2026-12-11-match-knowledge-design.md`). The base
//! pack ships inside the engine and is read once.

pub mod columns;
pub mod memory;
pub mod packs;
pub mod tuning;

use serde::Deserialize;
use std::sync::OnceLock;

/// Ordered pairs (a word, what it stands for): the first entry for a word wins.
pub type Pairs = Vec<(&'static str, &'static str)>;

/// The words of names and places.
#[derive(Debug)]
pub struct Vocab {
    /// Legal forms, each with its family.
    pub legal: Pairs,
    /// Descriptors and places in names, each with its canonical form.
    pub descriptors: Pairs,
    /// Abbreviations, each with the word spelled out.
    pub abbreviations: Pairs,
    /// A vendor's tags after the legal form: no part of the name.
    pub tags: Vec<&'static str>,
    /// Words that say nothing about which firm it is.
    pub noise: Vec<&'static str>,
    /// Place names, each with its code.
    pub places: Pairs,
}

/// Starting shapes for EM: how a comparison's levels fall among true links.
#[derive(Debug)]
pub struct Shapes {
    /// The name's levels.
    pub name: Vec<f64>,
}

/// A pack, read.
#[derive(Debug)]
pub struct Knowledge {
    pub id: String,
    pub version: String,
    pub vocab: Vocab,
    pub shapes: Shapes,
    /// What columns mean.
    pub meanings: Vec<columns::Meaning>,
    /// Industries known by the words of their names.
    pub domains: Vec<Domain>,
    /// Headers that say a column holds firms' names.
    pub name_headers: Vec<&'static str>,
}

/// Names of one industry, known by their words.
#[derive(Debug)]
pub struct Domain {
    pub id: &'static str,
    pub words: Vec<&'static str>,
    /// The share of names with one of the words from which a task is in it.
    pub min_share: f64,
}

impl Domain {
    /// The share of `names` with one of the domain's words.
    pub fn share(&self, names: &[String]) -> f64 {
        if names.is_empty() {
            return 0.0;
        }
        let hit = names.iter().filter(|n| n.replace('.', "").to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|w| self.words.contains(&w))).count();
        hit as f64 / names.len() as f64
    }
}

/// The first entry for `w` in an ordered list of pairs.
pub fn lookup(list: &[(&'static str, &'static str)], w: &str) -> Option<&'static str> {
    list.iter().find(|(k, _)| *k == w).map(|(_, v)| *v)
}

/// The base pack, read once.
pub fn base() -> &'static Knowledge {
    static BASE: OnceLock<Knowledge> = OnceLock::new();
    BASE.get_or_init(|| read_base().unwrap_or_else(|e| panic!("the base pack does not read: {e}")))
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct Manifest {
    id: String,
    version: String,
    schema: u32,
    licence: String,
    description: String,
    files: Vec<String>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct PairClass {
    source: String,
    since: String,
    entries: Vec<(String, String)>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct WordClass {
    source: String,
    since: String,
    entries: Vec<String>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct DomainEntry {
    id: String,
    source: String,
    since: String,
    min_share: f64,
    words: Vec<String>,
}

#[derive(Deserialize)]
struct LexiconFile {
    legal: PairClass,
    descriptors: PairClass,
    abbreviations: PairClass,
    tags: WordClass,
    noise: WordClass,
    #[serde(default)]
    domain: Vec<DomainEntry>,
}

#[derive(Deserialize)]
struct PlacesFile {
    places: PairClass,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct Shape {
    source: String,
    since: String,
    mean: Vec<f64>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct MeaningEntry {
    id: String,
    source: String,
    headers: Vec<String>,
    check: String,
    compare: String,
    #[serde(default)]
    strict: bool,
    #[serde(default)]
    changes_hands: bool,
    #[serde(default)]
    memory_rank: Option<u32>,
}

#[derive(Deserialize)]
struct ColumnsFile {
    name_headers: WordClass,
    meaning: Vec<MeaningEntry>,
}

#[derive(Deserialize)]
struct ShapesFile {
    name: Shape,
}

/// The schema this engine reads.
const SCHEMA: u32 = 1;

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn pairs(c: PairClass) -> Pairs {
    c.entries.into_iter().map(|(a, b)| (leak(a), leak(b))).collect()
}

fn words(c: WordClass) -> Vec<&'static str> {
    c.entries.into_iter().map(leak).collect()
}

fn read_base() -> Result<Knowledge, String> {
    let parse = |what: &str, text: &str| -> Result<toml::Table, String> { text.parse::<toml::Table>().map_err(|e| format!("{what}: {e}")) };
    let manifest: Manifest = parse("manifest.toml", include_str!("../../knowledge/base/manifest.toml"))?.try_into().map_err(|e| format!("manifest.toml: {e}"))?;
    if manifest.schema != SCHEMA {
        return Err(format!("schema {} where this engine reads {SCHEMA}", manifest.schema));
    }
    let lexicon: LexiconFile = parse("lexicon.toml", include_str!("../../knowledge/base/lexicon.toml"))?.try_into().map_err(|e| format!("lexicon.toml: {e}"))?;
    let places: PlacesFile = parse("places.toml", include_str!("../../knowledge/base/places.toml"))?.try_into().map_err(|e| format!("places.toml: {e}"))?;
    let columns: ColumnsFile = parse("columns.toml", include_str!("../../knowledge/base/columns.toml"))?.try_into().map_err(|e| format!("columns.toml: {e}"))?;
    let shapes: ShapesFile = parse("shapes.toml", include_str!("../../knowledge/base/shapes.toml"))?.try_into().map_err(|e| format!("shapes.toml: {e}"))?;
    let domains = lexicon.domain.into_iter().map(|d| Domain { id: leak(d.id), words: d.words.into_iter().map(leak).collect(), min_share: d.min_share }).collect();
    let name_headers = words(columns.name_headers);
    Ok(Knowledge {
        domains,
        name_headers,
        id: manifest.id,
        version: manifest.version,
        vocab: Vocab {
            legal: pairs(lexicon.legal),
            descriptors: pairs(lexicon.descriptors),
            abbreviations: pairs(lexicon.abbreviations),
            tags: words(lexicon.tags),
            noise: words(lexicon.noise),
            places: pairs(places.places),
        },
        shapes: Shapes { name: shapes.name.mean },
        meanings: columns
            .meaning
            .into_iter()
            .map(|m| columns::Meaning { id: leak(m.id), headers: m.headers.into_iter().map(leak).collect(), check: leak(m.check), compare: leak(m.compare), strict: m.strict, changes_hands: m.changes_hands, memory_rank: m.memory_rank })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_base_pack_reads_and_no_word_repeats_within_a_list() {
        let k = base();
        assert_eq!(k.id, "base");
        let v = &k.vocab;
        for (what, list) in [("legal", &v.legal), ("descriptors", &v.descriptors), ("abbreviations", &v.abbreviations), ("places", &v.places)] {
            let mut seen = HashSet::new();
            for (w, _) in list.iter() {
                assert!(seen.insert(*w), "{what}: {w} twice");
            }
        }
        for (what, list) in [("tags", &v.tags), ("noise", &v.noise)] {
            let mut seen = HashSet::new();
            for w in list.iter() {
                assert!(seen.insert(*w), "{what}: {w} twice");
            }
        }
        assert_eq!(k.shapes.name.len(), 8);
        assert!((k.shapes.name.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}
