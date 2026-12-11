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
    /// Abbreviations in alias mode (a vendor's): a name with one gets the
    /// spelled-out name as another name, and keeps its own.
    pub alias_abbreviations: Pairs,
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

static ACTIVE: OnceLock<Knowledge> = OnceLock::new();

/// The knowledge in use: the base pack and any knowledge packs installed
/// before the first match.
pub fn get() -> &'static Knowledge {
    ACTIVE.get_or_init(|| read_base().unwrap_or_else(|e| panic!("the base pack does not read: {e}")))
}

/// Installs the knowledge packs in `dir` (folders whose manifest says
/// `kind = "knowledge"`) over the base pack. Must come before the first
/// match; says what each pack added.
pub fn install(dir: &std::path::Path) -> Result<Vec<String>, String> {
    let (k, report) = layered(read_base()?, dir)?;
    ACTIVE.set(k).map_err(|_| "knowledge is already in use: install packs before the first match".to_string())?;
    Ok(report)
}

/// The base pack with the knowledge packs in `dir` over it.
pub fn layered(mut k: Knowledge, dir: &std::path::Path) -> Result<(Knowledge, Vec<String>), String> {
    let mut report = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return Ok((k, report)) };
    let mut dirs: Vec<std::path::PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.join("manifest.toml").is_file()).collect();
    dirs.sort();
    for d in dirs {
        let text = std::fs::read_to_string(d.join("manifest.toml")).map_err(|e| e.to_string())?;
        let m: Manifest = toml::from_str(&text).map_err(|e| format!("{}: {e}", d.display()))?;
        if m.kind.as_deref() != Some("knowledge") {
            continue;
        }
        if m.schema != SCHEMA {
            return Err(format!("pack {}: schema {} where this engine reads {SCHEMA}", m.id, m.schema));
        }
        let mut added = Vec::new();
        for f in &m.files {
            let text = std::fs::read_to_string(d.join(f)).map_err(|e| format!("pack {}: {f}: {e}", m.id))?;
            let n = match f.as_str() {
                "lexicon.toml" => k.add_lexicon(toml::from_str(&text).map_err(|e| format!("pack {}: {f}: {e}", m.id))?)?,
                "columns.toml" => k.add_columns(toml::from_str(&text).map_err(|e| format!("pack {}: {f}: {e}", m.id))?)?,
                _ => return Err(format!("pack {}: {f}: a knowledge pack holds lexicon.toml or columns.toml", m.id)),
            };
            added.push(format!("{n} from {f}"));
        }
        report.push(format!("knowledge pack {} {}: {}", m.id, m.version, added.join(", ")));
    }
    Ok((k, report))
}

/// A layer's ordered pairs go before the base's (the first entry for a word
/// wins); returns how many were new.
fn prepend(list: &mut Pairs, c: Option<PairClass>) -> usize {
    let Some(c) = c else { return 0 };
    let new: Pairs = pairs(c).into_iter().filter(|p| !list.contains(p)).collect();
    let n = new.len();
    list.splice(0..0, new);
    n
}

fn append(list: &mut Vec<&'static str>, c: Option<WordClass>) -> usize {
    let Some(c) = c else { return 0 };
    let mut n = 0;
    for w in words(c) {
        if !list.contains(&w) {
            list.push(w);
            n += 1;
        }
    }
    n
}

impl Knowledge {
    fn add_lexicon(&mut self, l: LexiconLayer) -> Result<usize, String> {
        let v = &mut self.vocab;
        let mut n = prepend(&mut v.legal, l.legal) + prepend(&mut v.descriptors, l.descriptors) + prepend(&mut v.abbreviations, l.abbreviations) + prepend(&mut v.alias_abbreviations, l.alias_abbreviations);
        n += append(&mut v.tags, l.tags) + append(&mut v.noise, l.noise);
        for d in l.domain {
            match self.domains.iter_mut().find(|x| x.id == d.id) {
                Some(x) => {
                    for w in d.words {
                        if !x.words.contains(&w.as_str()) {
                            x.words.push(leak(w));
                            n += 1;
                        }
                    }
                }
                None => {
                    let min_share = d.min_share.ok_or_else(|| format!("domain {}: a new domain needs min_share", d.id))?;
                    n += d.words.len();
                    self.domains.push(Domain { id: leak(d.id), words: d.words.into_iter().map(leak).collect(), min_share });
                }
            }
        }
        Ok(n)
    }

    fn add_columns(&mut self, c: ColumnsLayer) -> Result<usize, String> {
        let mut n = append(&mut self.name_headers, c.name_headers);
        for m in c.meaning {
            match self.meanings.iter_mut().find(|x| x.id == m.id) {
                Some(x) => {
                    for h in m.headers {
                        let h = h.to_lowercase();
                        if !x.headers.contains(&h.as_str()) {
                            x.headers.push(leak(h));
                            n += 1;
                        }
                    }
                }
                None => {
                    let (Some(check), Some(compare)) = (m.check, m.compare) else { return Err(format!("meaning {}: a new meaning needs check and compare", m.id)) };
                    if !["exact", "identifier"].contains(&compare.as_str()) {
                        return Err(format!("meaning {}: compare is exact or identifier", m.id));
                    }
                    n += 1;
                    self.meanings.push(columns::Meaning {
                        id: leak(m.id),
                        headers: m.headers.into_iter().map(|h| leak(h.to_lowercase())).collect(),
                        check: leak(check),
                        compare: leak(compare),
                        strict: m.strict.unwrap_or(false),
                        changes_hands: m.changes_hands.unwrap_or(false),
                        memory_rank: m.memory_rank,
                        agree: m.agree,
                    });
                }
            }
        }
        Ok(n)
    }
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct Manifest {
    id: String,
    version: String,
    schema: u32,
    #[serde(default)]
    kind: Option<String>,
    licence: String,
    description: String,
    #[serde(default)]
    files: Vec<String>,
}

/// A knowledge pack's lexicon: any class, each with its source.
#[derive(Deserialize)]
struct LexiconLayer {
    legal: Option<PairClass>,
    descriptors: Option<PairClass>,
    abbreviations: Option<PairClass>,
    alias_abbreviations: Option<PairClass>,
    tags: Option<WordClass>,
    noise: Option<WordClass>,
    #[serde(default)]
    domain: Vec<DomainLayer>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct DomainLayer {
    id: String,
    source: String,
    min_share: Option<f64>,
    words: Vec<String>,
}

/// A knowledge pack's column meanings: headers for a known one, or a new one.
#[derive(Deserialize)]
struct ColumnsLayer {
    name_headers: Option<WordClass>,
    #[serde(default)]
    meaning: Vec<MeaningLayer>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct MeaningLayer {
    id: String,
    source: String,
    #[serde(default)]
    headers: Vec<String>,
    check: Option<String>,
    compare: Option<String>,
    strict: Option<bool>,
    changes_hands: Option<bool>,
    memory_rank: Option<u32>,
    agree: Option<f64>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct PairClass {
    source: String,
    #[serde(default)]
    since: String,
    entries: Vec<(String, String)>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct WordClass {
    source: String,
    #[serde(default)]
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
    /// Proposals the miner found and the bench gate admitted.
    mined_abbreviations: Option<PairClass>,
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
    #[serde(default)]
    agree: Option<f64>,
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
            abbreviations: {
                let mut v = pairs(lexicon.abbreviations);
                let mined = lexicon.mined_abbreviations.map(pairs).unwrap_or_default();
                for p in mined {
                    if !v.iter().any(|q| q.0 == p.0) {
                        v.push(p);
                    }
                }
                v
            },
            alias_abbreviations: Vec::new(),
            tags: words(lexicon.tags),
            noise: words(lexicon.noise),
            places: pairs(places.places),
        },
        shapes: Shapes { name: shapes.name.mean },
        meanings: columns
            .meaning
            .into_iter()
            .map(|m| columns::Meaning { id: leak(m.id), headers: m.headers.into_iter().map(leak).collect(), check: leak(m.check), compare: leak(m.compare), strict: m.strict, changes_hands: m.changes_hands, memory_rank: m.memory_rank, agree: m.agree })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_base_pack_reads_and_no_word_repeats_within_a_list() {
        let k = get();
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

    #[test]
    fn a_users_knowledge_pack_adds_a_header_a_legal_form_and_a_domain() {
        let dir = std::env::temp_dir().join(format!("frds_match_know_{}", std::process::id()));
        let p = dir.join("mine");
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join("manifest.toml"), "id = \"mine\"\nversion = \"1\"\nschema = 1\nkind = \"knowledge\"\nlicence = \"mine\"\ndescription = \"d\"\nfiles = [\"columns.toml\", \"lexicon.toml\"]\n").unwrap();
        std::fs::write(p.join("columns.toml"), "[[meaning]]\nid = \"permno\"\nsource = \"our team's files\"\nheaders = [\"crsp_id\"]\n").unwrap();
        std::fs::write(p.join("lexicon.toml"), "[legal]\nsource = \"Dutch registry\"\nentries = [[\"bv\", \"ltd\"]]\n\n[[domain]]\nid = \"insurers\"\nsource = \"us\"\nmin_share = 0.3\nwords = [\"insurance\", \"assurance\"]\n").unwrap();
        let (k, report) = layered(read_base().unwrap(), &dir).unwrap();
        assert_eq!(report.len(), 1, "{report:?}");
        let permno = k.meanings.iter().find(|m| m.id == "permno").unwrap();
        assert!(permno.headers.contains(&"crsp_id"));
        // An unseen header now has its meaning.
        assert_eq!(columns::meaning_in(&k, "CRSP_ID", &["10107", "14593"]).map(|m| m.id), Some("permno"));
        assert_eq!(columns::meaning_in(&read_base().unwrap(), "CRSP_ID", &["10107", "14593"]).map(|m| m.id), None);
        assert_eq!(lookup(&k.vocab.legal, "bv"), Some("ltd"));
        assert!(k.domains.iter().any(|d| d.id == "insurers"));
        // The base is untouched where the pack says nothing.
        assert_eq!(k.vocab.noise, read_base().unwrap().vocab.noise);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
