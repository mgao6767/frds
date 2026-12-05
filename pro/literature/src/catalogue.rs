//! The databases and filters Literature knows, from `catalogue.toml` and
//! `filters.toml`, compiled once.

use std::sync::OnceLock;

use regex::Regex;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct CatalogueFile {
    database: Vec<DatabaseSpec>,
}

#[derive(Debug, Deserialize)]
struct DatabaseSpec {
    id: String,
    name: String,
    family: String,
    patterns: Vec<String>,
    #[serde(default)]
    not: Vec<String>,
    #[serde(default)]
    mnemonics: Vec<String>,
    #[serde(default)]
    tables: Vec<Table>,
}

/// A table of a database, and how a dataset file is recognised as it.
#[derive(Debug, Clone, Deserialize)]
pub struct Table {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default)]
    pub stems: Vec<String>,
    #[serde(default)]
    pub columns: Vec<String>,
}

pub struct Database {
    pub id: String,
    pub name: String,
    pub family: String,
    pub patterns: Vec<Regex>,
    pub not: Vec<Regex>,
    pub mnemonics: Vec<String>,
    pub tables: Vec<Table>,
}

impl Database {
    /// Where the sentence names this database: the byte ranges of its mentions.
    pub fn mentions(&self, sentence: &str) -> Vec<(usize, usize)> {
        let others: Vec<(usize, usize)> = self.not.iter().flat_map(|r| r.find_iter(sentence).map(|m| (m.start(), m.end()))).collect();
        let mut out: Vec<(usize, usize)> = self
            .patterns
            .iter()
            .flat_map(|r| r.find_iter(sentence).map(|m| (m.start(), m.end())))
            .filter(|(s, e)| !others.iter().any(|(os, oe)| os < e && s < oe))
            .collect();
        out.sort();
        out.dedup();
        out
    }
}

#[derive(Debug, Deserialize)]
struct FiltersFile {
    filter: Vec<FilterSpec>,
}

#[derive(Debug, Deserialize)]
struct FilterSpec {
    id: String,
    label: String,
    #[serde(default)]
    verbs: Vec<String>,
    patterns: Vec<String>,
}

pub struct Filter {
    pub id: String,
    pub label: String,
    pub verbs: Option<Regex>,
    pub patterns: Vec<Regex>,
}

fn compile(p: &str) -> Regex {
    Regex::new(p).unwrap_or_else(|e| panic!("catalogue pattern {p}: {e}"))
}

pub fn databases() -> &'static [Database] {
    static D: OnceLock<Vec<Database>> = OnceLock::new();
    D.get_or_init(|| {
        let f: CatalogueFile = toml::from_str(include_str!("../catalogue.toml")).expect("catalogue.toml");
        f.database
            .into_iter()
            .map(|d| Database {
                patterns: d.patterns.iter().map(|p| compile(p)).collect(),
                not: d.not.iter().map(|p| compile(p)).collect(),
                id: d.id,
                name: d.name,
                family: d.family,
                mnemonics: d.mnemonics,
                tables: d.tables,
            })
            .collect()
    })
}

pub fn database(id: &str) -> Option<&'static Database> {
    databases().iter().find(|d| d.id == id)
}

pub fn filters() -> &'static [Filter] {
    static F: OnceLock<Vec<Filter>> = OnceLock::new();
    F.get_or_init(|| {
        let f: FiltersFile = toml::from_str(include_str!("../filters.toml")).expect("filters.toml");
        f.filter
            .into_iter()
            .map(|x| Filter {
                id: x.id,
                label: x.label,
                verbs: (!x.verbs.is_empty()).then(|| compile(&format!("(?i){}", x.verbs.join("|")))),
                patterns: x.patterns.iter().map(|p| compile(&format!("(?i){p}"))).collect(),
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_and_compiles() {
        assert!(databases().len() >= 90);
        assert!(filters().len() >= 15);
        let ids: std::collections::HashSet<&str> = databases().iter().map(|d| d.id.as_str()).collect();
        assert_eq!(ids.len(), databases().len(), "ids are unique");
    }

    #[test]
    fn names_and_their_case() {
        let hits = |id: &str, s: &str| !database(id).unwrap().mentions(s).is_empty();
        assert!(hits("crsp", "returns are from CRSP."));
        assert!(hits("crsp", "the Center for Research in Security Prices"));
        assert!(hits("trace", "bond trades from TRACE"));
        assert!(!hits("trace", "we trace the effect"));
        assert!(!hits("iss", "the issue is"));
        assert!(hits("iss", "governance data from ISS"));
        assert!(hits("ibes", "forecasts from I/B/E/S"));
        assert!(hits("compustat", "data from Compustat"));
        assert!(!hits("compustat", "data from Compustat Global"));
        assert!(hits("compustat_global", "data from Compustat Global"));
        assert!(hits("dealscan", "the Loan Pricing Corporation's DealScan"));
        assert!(hits("ff_library", "factors from Kenneth French's data library"));
        assert!(!hits("lipper", "Lipper TASS hedge funds"));
        assert!(hits("tass", "Lipper TASS hedge funds"));
    }
}
