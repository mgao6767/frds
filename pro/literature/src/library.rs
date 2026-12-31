//! The library's records, by rules: a paper's details (`Ref`), its DOI and
//! title worked into keys, whether two records are one paper, BibTeX read and
//! written, and a search typed as on phds.io turned into the index's own.

use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

/// A paper's details, from a PDF, a BibTeX entry, a lookup or the user.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Ref {
    pub title: Option<String>,
    /// "Family, Given" each, in order.
    pub authors: Vec<String>,
    pub year: Option<i64>,
    /// The journal, or the series of a working paper.
    pub venue: Option<String>,
    pub doi: Option<String>,
    #[serde(rename = "abstract")]
    pub abstract_: Option<String>,
    /// "article", "working paper", "book", "chapter", "thesis" or "other".
    pub kind: Option<String>,
    pub volume: Option<String>,
    pub issue: Option<String>,
    pub pages: Option<String>,
    pub url: Option<String>,
}

fn re(cell: &'static OnceLock<Regex>, p: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(p).unwrap())
}

/// A DOI as kept: lower case, without `https://doi.org/` or `doi:`, without what ends the sentence
/// it was in. None when it is not one.
pub fn doi(s: &str) -> Option<String> {
    static R: OnceLock<Regex> = OnceLock::new();
    // First the form older Wiley articles have, 10.1002/(SICI)1097-0266(199801)19:1<1::AID-SMJ1>3.0.CO;2-X:
    // cut at its `<`, it would be the same for every article of an issue.
    let m = re(&R, r"(?i)\b10\.\d{4,9}/(?:\(SICI\)[^\s<>\x22]+<[^\s<>\x22]+>[^\s<>\x22]+|[^\s<>\x22]+)").find(s)?;
    let mut d = m.as_str().to_lowercase();
    // A closing bracket ends it unless the DOI opened one ("10.1016/s0304-405x(96)00001-x").
    while let Some(last) = d.chars().last() {
        let unbalanced = |o: char, c: char| d.matches(c).count() > d.matches(o).count();
        if ".,;:'".contains(last) || (last == ')' && unbalanced('(', ')')) || (last == ']' && unbalanced('[', ']')) {
            d.pop();
        } else {
            break;
        }
    }
    (d.len() > 8).then_some(d)
}

/// A DOI as it goes in a web address: what an address gives another meaning (`<`, `#`, `%`) written as its code.
pub fn doi_in_link(d: &str) -> String {
    d.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~/:;()".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// A title as compared: lower case, letters and digits only, accents and punctuation gone.
pub fn title_key(t: &str) -> String {
    let mut out = String::new();
    for c in t.chars().flat_map(fold) {
        if c.is_alphanumeric() {
            out.extend(c.to_lowercase());
        } else if !out.ends_with(' ') && !out.is_empty() {
            out.push(' ');
        }
    }
    out.trim_end().to_string()
}

/// A letter without its accent, for the accents names and titles carry most.
fn fold(c: char) -> std::iter::Once<char> {
    let plain = match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' => 'a',
        'ç' | 'č' | 'ć' => 'c',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ę' | 'ě' => 'e',
        'ì' | 'í' | 'î' | 'ï' | 'ī' => 'i',
        'ñ' | 'ń' | 'ň' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ő' => 'o',
        'ù' | 'ú' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' => 'u',
        'ý' | 'ÿ' => 'y',
        'š' | 'ś' | 'ş' => 's',
        'ž' | 'ź' | 'ż' => 'z',
        'ł' => 'l',
        'ř' => 'r',
        'ğ' => 'g',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'A',
        'É' | 'È' | 'Ê' | 'Ë' => 'E',
        'Ö' | 'Ó' | 'Ø' => 'O',
        'Ü' | 'Ú' => 'U',
        'Ç' | 'Č' => 'C',
        'Š' | 'Ś' => 'S',
        'Ž' => 'Z',
        'ß' => 's',
        c => c,
    };
    std::iter::once(plain)
}

/// A person's family name, compared: from "Family, Given" or "Given Family".
pub fn family(name: &str) -> String {
    let n = name.trim();
    let fam = match n.split_once(',') {
        Some((f, _)) => f.trim(),
        None => n.split_whitespace().last().unwrap_or(""),
    };
    title_key(fam)
}

/// A name as kept: "Family, Given", from either order.
pub fn person(name: &str) -> String {
    let n = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if n.contains(',') || !n.contains(' ') {
        return n;
    }
    let (given, fam) = n.rsplit_once(' ').unwrap_or(("", &n));
    // "van der Waals": a particle goes with the family name.
    let words: Vec<&str> = given.split(' ').collect();
    let cut = words.iter().position(|w| ["van", "von", "de", "der", "den", "del", "della", "di", "da", "du", "la", "le"].contains(w)).unwrap_or(words.len());
    let fam = [words[cut..].join(" "), fam.to_string()].iter().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join(" ");
    format!("{fam}, {}", words[..cut].join(" ")).trim_end_matches(", ").to_string()
}

/// Words of a title, for comparing titles that differ a little.
fn words(t: &str) -> Vec<String> {
    title_key(t).split(' ').filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// Two titles are the same paper's: equal once compared, or nearly so when long enough to tell
/// (a subtitle dropped, a word changed between the working paper and the article).
pub fn same_title(a: &str, b: &str) -> bool {
    let (ka, kb) = (title_key(a), title_key(b));
    if ka.is_empty() || kb.is_empty() {
        return false;
    }
    if ka == kb {
        return true;
    }
    let (wa, wb) = (words(a), words(b));
    if wa.len().min(wb.len()) < 4 {
        return false;
    }
    // One is the other with its subtitle: "Title" and "Title: evidence from X".
    let (short, long) = if ka.len() <= kb.len() { (&ka, &kb) } else { (&kb, &ka) };
    if long.starts_with(&format!("{short} ")) && wa.len().min(wb.len()) >= 5 {
        return true;
    }
    let sa: std::collections::HashSet<&String> = wa.iter().collect();
    let sb: std::collections::HashSet<&String> = wb.iter().collect();
    let common = sa.intersection(&sb).count() as f64;
    common / (sa.len().max(sb.len()) as f64) >= 0.9
}

/// How far a record found (a lookup's) agrees with the one held.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Agreement {
    /// The same DOI, or title, year and first author all agree: taken.
    Same,
    /// The title agrees but the year or author is missing or a little off: offered to confirm.
    Likely,
    Different,
}

/// Whether `found` is the paper `held` is.
pub fn agreement(held: &Ref, found: &Ref) -> Agreement {
    if let (Some(a), Some(b)) = (&held.doi, &found.doi) {
        if doi(a) == doi(b) {
            return Agreement::Same;
        }
    }
    let (Some(ta), Some(tb)) = (&held.title, &found.title) else { return Agreement::Different };
    if !same_title(ta, tb) {
        return Agreement::Different;
    }
    // A working paper's year is often a year or two before the article's.
    let year = match (held.year, found.year) {
        (Some(a), Some(b)) if a == b => Some(true),
        (Some(a), Some(b)) if (b - a).abs() <= 3 => None,
        (Some(_), Some(_)) => Some(false),
        _ => None,
    };
    let author = match (held.authors.first(), found.authors.first()) {
        (Some(a), Some(b)) => Some(family(a) == family(b) || found.authors.iter().any(|f| family(f) == family(a))),
        _ => None,
    };
    match (year, author) {
        (Some(false), _) | (_, Some(false)) => Agreement::Different,
        (Some(true), Some(true)) => Agreement::Same,
        _ => Agreement::Likely,
    }
}

/// What a lookup adds to a record: only what the record lacks, so a value the user typed or the
/// PDF gave is never replaced. The DOI and abstract are taken when the record has none.
pub fn fill(held: &mut Ref, found: &Ref) {
    fn take(a: &mut Option<String>, b: &Option<String>) {
        if a.as_deref().is_none_or(|s| s.trim().is_empty()) {
            a.clone_from(b);
        }
    }
    take(&mut held.title, &found.title);
    take(&mut held.venue, &found.venue);
    take(&mut held.doi, &found.doi);
    take(&mut held.abstract_, &found.abstract_);
    take(&mut held.kind, &found.kind);
    take(&mut held.volume, &found.volume);
    take(&mut held.issue, &found.issue);
    take(&mut held.pages, &found.pages);
    take(&mut held.url, &found.url);
    if held.year.is_none() {
        held.year = found.year;
    }
    if held.authors.is_empty() {
        held.authors.clone_from(&found.authors);
    }
}

/// A record read from BibTeX, with its key.
#[derive(Debug, Clone, PartialEq)]
pub struct BibEntry {
    pub key: String,
    pub reference: Ref,
}

/// The entries of a BibTeX or BibLaTeX file. Entries it cannot read are left out and counted.
pub fn read_bibtex(src: &str) -> (Vec<BibEntry>, usize) {
    use biblatex::ChunksExt;
    // A file that does not parse whole is read entry by entry, so one bad entry costs only itself.
    let bib = match biblatex::Bibliography::parse(src) {
        Ok(b) => vec![b],
        // Each with the file's `@string` names before it: an entry that writes `journal = jfe` needs them to be read.
        Err(_) => {
            let strings = strings_of(src);
            split_entries(src).into_iter().filter_map(|e| biblatex::Bibliography::parse(&format!("{strings}\n{e}")).ok()).collect()
        }
    };
    let total = split_entries(src).len();
    let mut out = Vec::new();
    for b in &bib {
        for e in b.iter() {
            let get = |f: &str| e.get(f).map(|c| clean(&c.format_verbatim())).filter(|s| !s.is_empty());
            let year = get("year").or_else(|| get("date")).and_then(|y| y.get(..4).and_then(|y| y.parse().ok()));
            // A name wholly in braces of its own (`{World Bank}`) is a body's, kept as written: not a given and a family name.
            const HELD: char = '\u{1}';
            let written: String = e.get("author").map(|chunks| chunks.iter().map(|c| if matches!(c.v, biblatex::Chunk::Verbatim(_)) { c.v.get().replace(' ', &HELD.to_string()) } else { c.v.get().to_string() }).collect()).unwrap_or_default();
            let authors: Vec<String> = written
                .split(" and ")
                .map(|p| {
                    let body = p.contains(HELD) && !p.trim().contains(' ');
                    let name = clean(&p.replace(HELD, " "));
                    if body { name } else { person(&name) }
                })
                .filter(|p| !p.is_empty())
                .collect();
            let kind = match e.entry_type.to_string().to_lowercase().as_str() {
                "article" => "article",
                "techreport" | "report" | "unpublished" | "misc" if get("institution").is_some() || get("number").is_some() => "working paper",
                "book" | "mvbook" => "book",
                "incollection" | "inbook" | "inproceedings" => "chapter",
                "phdthesis" | "mastersthesis" | "thesis" => "thesis",
                _ => "other",
            };
            out.push(BibEntry {
                key: e.key.clone(),
                reference: Ref {
                    title: get("title"),
                    authors,
                    year,
                    venue: get("journal").or_else(|| get("journaltitle")).or_else(|| get("booktitle")).or_else(|| get("institution")).or_else(|| get("school")),
                    doi: get("doi").and_then(|d| doi(&d)),
                    abstract_: get("abstract"),
                    kind: Some(kind.to_string()),
                    volume: get("volume"),
                    issue: get("number").filter(|_| kind == "article"),
                    pages: get("pages").map(|p| p.replace("--", "–")),
                    url: get("url"),
                },
            });
        }
    }
    let read = out.len();
    (out, total.saturating_sub(read))
}

/// Text from BibTeX without its braces and with the TeX accents it often carries made letters.
fn clean(s: &str) -> String {
    let mut t = s.replace(['{', '}'], "");
    for (a, b) in [("\\&", "&"), ("\\%", "%"), ("\\_", "_"), ("\\#", "#"), ("\\$", "$"), ("--", "–"), ("\\'e", "é"), ("\\'a", "á"), ("\\\"o", "ö"), ("\\\"u", "ü"), ("\\\"a", "ä"), ("\\`e", "è")] {
        t = t.replace(a, b);
    }
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A BibTeX file's `@string` blocks, one after another: the short names its entries may use.
fn strings_of(src: &str) -> String {
    let mut starts: Vec<usize> = src.match_indices("\n@").map(|(i, _)| i + 1).chain(src.starts_with('@').then_some(0)).collect();
    starts.sort_unstable();
    let blocks = starts.iter().enumerate().map(|(n, &s)| &src[s..starts.get(n + 1).copied().unwrap_or(src.len())]);
    blocks.filter(|e| e.get(..7).is_some_and(|h| h.eq_ignore_ascii_case("@string"))).collect::<Vec<_>>().join("\n")
}

/// A BibTeX file's entries as text, each from its `@` to the next.
fn split_entries(src: &str) -> Vec<&str> {
    let starts: Vec<usize> = src.match_indices("\n@").map(|(i, _)| i + 1).chain(src.starts_with('@').then_some(0)).collect();
    let mut starts = starts;
    starts.sort_unstable();
    starts.iter().enumerate().map(|(n, &s)| &src[s..starts.get(n + 1).copied().unwrap_or(src.len())]).filter(|e| !e.trim_start().starts_with("@comment") && !e.trim_start().to_lowercase().starts_with("@string") && !e.trim_start().to_lowercase().starts_with("@preamble")).collect()
}

/// A citation key for a record: the first author's family name and the year, made unique by the
/// caller ("fama1993").
pub fn cite_key(r: &Ref) -> String {
    let fam: String = r.authors.first().map(|a| family(a).replace(' ', "")).unwrap_or_default();
    let first = title_key(r.title.as_deref().unwrap_or("")).split(' ').find(|w| w.len() > 3).unwrap_or("").to_string();
    let base = if fam.is_empty() { first } else { fam };
    format!("{}{}", if base.is_empty() { "paper".into() } else { base }, r.year.map(|y| y.to_string()).unwrap_or_default())
}

/// A reference to a record in author-date form (as Chicago's): "Smith, Jane, and Wei Zhang. 2015.
/// "Title." Journal 70 (3): 1–40. https://doi.org/…".
pub fn reference(r: &Ref) -> String {
    let name = |a: &str, first: bool| match a.split_once(',') {
        Some((f, g)) if !first => format!("{} {}", g.trim(), f.trim()),
        Some((f, g)) => format!("{}, {}", f.trim(), g.trim()).trim_end_matches(", ").to_string(),
        None => a.trim().to_string(),
    };
    let names: Vec<String> = r.authors.iter().enumerate().map(|(i, a)| name(a, i == 0)).collect();
    let authors = match names.len() {
        0 => String::new(),
        1 => names[0].clone(),
        2 => format!("{}, and {}", names[0], names[1]),
        _ => format!("{}, and {}", names[..names.len() - 1].join(", "), names[names.len() - 1]),
    };
    let mut out = String::new();
    let end = |s: &mut String, part: &str| {
        let part = part.trim();
        if part.is_empty() {
            return;
        }
        if !s.is_empty() {
            s.push(' ');
        }
        s.push_str(part);
        if !part.ends_with(['.', '?', '!', '"']) {
            s.push('.');
        }
    };
    end(&mut out, &authors);
    end(&mut out, &r.year.map(|y| y.to_string()).unwrap_or_else(|| "n.d".into()));
    if let Some(t) = r.title.as_deref().filter(|t| !t.trim().is_empty()) {
        let t = t.trim();
        let t = if t.ends_with(['.', '?', '!']) { t.to_string() } else { format!("{t}.") };
        end(&mut out, &format!("\"{t}\""));
    }
    let mut venue = r.venue.clone().unwrap_or_default();
    if let Some(v) = r.volume.as_deref().filter(|v| !v.is_empty()) {
        venue.push_str(&format!(" {v}"));
    }
    if let Some(i) = r.issue.as_deref().filter(|v| !v.is_empty()) {
        venue.push_str(&format!(" ({i})"));
    }
    if let Some(p) = r.pages.as_deref().filter(|v| !v.is_empty()) {
        venue.push_str(&format!(": {}", p.replace("--", "–").replace('-', "–")));
    }
    end(&mut out, &venue);
    if let Some(d) = r.doi.as_deref() {
        end(&mut out, &format!("https://doi.org/{}", doi_in_link(d)));
    } else if let Some(u) = r.url.as_deref().filter(|u| !u.is_empty()) {
        end(&mut out, u);
    }
    out
}

/// Records as BibTeX, each under its key.
pub fn write_bibtex(entries: &[(String, Ref)]) -> String {
    let mut out = String::new();
    for (key, r) in entries {
        let kind = match r.kind.as_deref() {
            Some("article") => "article",
            Some("working paper") => "techreport",
            Some("book") => "book",
            Some("chapter") => "incollection",
            Some("thesis") => "phdthesis",
            _ if r.venue.is_some() => "article",
            _ => "misc",
        };
        out.push_str(&format!("@{kind}{{{key},\n"));
        // The signs TeX takes for its own. A `$` in pairs is mathematics and left, with what lies in it; one alone
        // (`$700 Billion`) would end the run of LaTeX. A DOI and an address are written as they are.
        let esc = |s: &str| {
            let t = s.replace('&', "\\&").replace('%', "\\%").replace('#', "\\#").replace('–', "--");
            if s.matches('$').count() % 2 == 1 { t.replace('$', "\\$").replace('_', "\\_") } else if s.contains('$') { t } else { t.replace('_', "\\_") }
        };
        let mut field = |name: &str, v: Option<&str>| {
            if let Some(v) = v.filter(|v| !v.trim().is_empty()) {
                let text = if matches!(name, "doi" | "url") { v.to_string() } else { esc(v) };
                out.push_str(&format!("  {name} = {{{text}}},\n"));
            }
        };
        field("title", r.title.as_deref());
        // Names as they are kept. A body's is not put in braces: a person's typed as "Ann Smith" is kept the same way,
        // and braces would make that one word to BibTeX.
        let authors = r.authors.join(" and ");
        field("author", Some(&authors));
        field("year", r.year.map(|y| y.to_string()).as_deref());
        field(if kind == "techreport" { "institution" } else if kind == "incollection" { "booktitle" } else if kind == "phdthesis" { "school" } else { "journal" }, r.venue.as_deref());
        field("volume", r.volume.as_deref());
        field("number", r.issue.as_deref());
        field("pages", r.pages.as_deref());
        field("doi", r.doi.as_deref());
        field("url", r.url.as_deref());
        out.push_str("}\n\n");
    }
    out
}

/// A search as typed (phds.io's way: `author:"Fama"`, `year:2010-2020`, `journal:`) in the search
/// index's own syntax: field names as the index has them and a span of years as a range.
pub fn query(q: &str) -> String {
    static YEARS: OnceLock<Regex> = OnceLock::new();
    static FIELD: OnceLock<Regex> = OnceLock::new();
    static AFTER: OnceLock<Regex> = OnceLock::new();
    static PERIOD: OnceLock<Regex> = OnceLock::new();
    // A sample's years overlap the period asked.
    let q = re(&PERIOD, r"(?i)\b(?:period|sample):(\d{4})(?:\s*[-–]\s*(\d{4}))?\b").replace_all(q, |c: &regex::Captures| {
        let (a, b) = (&c[1], c.get(2).map_or(&c[1], |m| m.as_str()));
        format!("(sample_from:[* TO {b}] AND sample_to:[{a} TO *])")
    });
    let q = re(&YEARS, r"(?i)\byear:(\d{4})\s*[-–]\s*(\d{4})\b").replace_all(&q, "year:[$1 TO $2]");
    let q = re(&AFTER, r"(?i)\byear:([<>]=?)(\d{4})\b").replace_all(&q, |c: &regex::Captures| match &c[1] {
        ">" => format!("year:{{{} TO *}}", &c[2]),
        ">=" => format!("year:[{} TO *]", &c[2]),
        "<" => format!("year:{{* TO {}}}", &c[2]),
        _ => format!("year:[* TO {}]", &c[2]),
    });
    re(&FIELD, r"(?i)\b(author|authors|journal|venue|title|abstract|doi|tag|tags|list|lists|db|database|databases|design|designs|method|methods|kind|text|note|notes|country|countries|unit|type):").replace_all(&q, |c: &regex::Captures| {
        let f = match c[1].to_lowercase().as_str() {
            "author" | "authors" => "authors",
            "journal" | "venue" => "venue",
            "tag" | "tags" => "tags",
            "list" | "lists" => "lists",
            "db" | "database" | "databases" => "databases",
            "design" | "designs" | "method" | "methods" => "methods",
            "countries" => "country",
            "note" | "notes" => "note",
            other => return format!("{other}:"),
        };
        format!("{f}:")
    })
    .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_doi_is_read_from_a_link_or_a_sentence_without_what_ends_it() {
        assert_eq!(doi("https://doi.org/10.1111/JOFI.12345."), Some("10.1111/jofi.12345".into()));
        assert_eq!(doi("(see doi:10.1016/s0304-405x(96)00001-x)."), Some("10.1016/s0304-405x(96)00001-x".into()));
        assert_eq!(doi("DOI 10.2139/ssrn.123456, 2020"), Some("10.2139/ssrn.123456".into()));
        assert_eq!(doi("no doi here 10.12/x"), None);
        let old = "10.1002/(sici)1097-0266(199801)19:1<1::aid-smj1>3.0.co;2-x";
        assert_eq!(doi("doi: 10.1002/(SICI)1097-0266(199801)19:1<1::AID-SMJ1>3.0.CO;2-X."), Some(old.into()));
        assert_eq!(doi_in_link(old), "10.1002/(sici)1097-0266(199801)19:1%3C1::aid-smj1%3E3.0.co;2-x");
        assert_eq!(doi("<a>10.1111/jofi.1</a>"), Some("10.1111/jofi.1".into()));
    }

    #[test]
    fn titles_compare_without_case_accents_or_punctuation() {
        assert_eq!(title_key("Bank Capital—and Lending: Évidence!"), "bank capital and lending evidence");
        assert!(same_title("Bank capital and lending", "BANK CAPITAL AND LENDING."));
        assert!(same_title("Stress tests and bank lending decisions", "Stress Tests and Bank Lending Decisions: Evidence from the United States"));
        assert!(!same_title("Bank capital", "Bank capital and lending"), "too short to tell");
        assert!(!same_title("The cross-section of expected stock returns", "The cross-section of expected bond returns in Europe"));
    }

    #[test]
    fn names_are_kept_family_first() {
        assert_eq!(person("Eugene F. Fama"), "Fama, Eugene F.");
        assert_eq!(person("Fama, Eugene"), "Fama, Eugene");
        assert_eq!(person("Johannes van der Waals"), "van der Waals, Johannes");
        assert_eq!(family("Kenneth R. French"), "french");
        assert_eq!(family("Müller, Anna"), "muller");
    }

    fn r(title: &str, author: &str, year: i64) -> Ref {
        Ref { title: Some(title.into()), authors: vec![person(author)], year: Some(year), ..Ref::default() }
    }

    #[test]
    fn a_lookup_is_taken_only_when_title_year_and_author_agree() {
        let held = r("Stress tests and bank lending decisions", "Ann Smith", 2019);
        assert_eq!(agreement(&held, &r("Stress Tests and Bank Lending Decisions", "Smith, A.", 2019)), Agreement::Same);
        assert_eq!(agreement(&held, &r("Stress Tests and Bank Lending Decisions", "Smith, A.", 2021)), Agreement::Likely, "a working paper's year");
        assert_eq!(agreement(&held, &r("Stress Tests and Bank Lending Decisions", "Jones, B.", 2019)), Agreement::Different);
        assert_eq!(agreement(&held, &r("Stress Tests and Bank Lending Decisions", "Smith, A.", 2005)), Agreement::Different);
        let mut d = held.clone();
        d.doi = Some("10.1/abc.12".into());
        let mut f = r("Something else", "X Y", 1990);
        f.doi = Some("https://doi.org/10.1/ABC.12".into());
        assert_eq!(agreement(&d, &f), Agreement::Same, "the DOI decides");
    }

    #[test]
    fn a_lookup_fills_only_what_is_missing() {
        let mut held = r("My title", "Ann Smith", 2019);
        held.venue = Some("Typed by the user".into());
        let mut found = r("Their title", "B Jones", 2020);
        found.venue = Some("Journal of Finance".into());
        found.doi = Some("10.1111/jofi.1".into());
        fill(&mut held, &found);
        assert_eq!(held.title.as_deref(), Some("My title"));
        assert_eq!(held.venue.as_deref(), Some("Typed by the user"));
        assert_eq!(held.doi.as_deref(), Some("10.1111/jofi.1"));
        assert_eq!(held.year, Some(2019));
    }

    /// One entry that cannot be read costs only itself, also where the others use the file's `@string` names;
    /// a thesis keeps its school, there and back.
    #[test]
    fn a_bad_entry_costs_only_itself_where_names_are_short() {
        let src = r#"@string{jmf = "Journal of Made-up Finance"}
@article{a2019, title = {One}, author = {Smith, Ann}, journal = jmf, year = {2019}}
@phdthesis{b2020, title = {Two}, author = {Lee, C.}, school = {Made-up University}, year = {2020}}
@article{broken, title = {Unclosed
"#;
        let (entries, skipped) = read_bibtex(src);
        assert_eq!((entries.len(), skipped), (2, 1));
        assert_eq!(entries[0].reference.venue.as_deref(), Some("Journal of Made-up Finance"));
        let thesis = &entries[1].reference;
        assert_eq!(thesis.venue.as_deref(), Some("Made-up University"));
        let out = write_bibtex(&[("b2020".into(), thesis.clone())]);
        assert!(out.contains("school = {Made-up University}"), "{out}");
        assert_eq!(read_bibtex(&out).0[0].reference.venue.as_deref(), Some("Made-up University"));
    }

    /// A body is one name, and the signs TeX takes for its own come back as they went.
    #[test]
    fn a_bodys_name_and_tex_signs_come_back_as_they_went() {
        let src = r#"@article{wb2020, title = {The \$700 Billion Bailout \& \#1 of a\_b}, author = {{World Bank} and Ann Smith and {Organisation for Made-up Co-operation and Development}}, journal = {J}, year = {2020}, url = {https://example.org/a_b?x=1&y=2}}"#;
        let (entries, skipped) = read_bibtex(src);
        assert_eq!(skipped, 0);
        let r = &entries[0].reference;
        assert_eq!(r.authors, ["World Bank", "Smith, Ann", "Organisation for Made-up Co-operation and Development"]);
        assert_eq!(r.title.as_deref(), Some("The $700 Billion Bailout & #1 of a_b"));
        let out = write_bibtex(&[("wb2020".into(), r.clone())]);
        assert!(out.contains(r"The \$700 Billion Bailout \& \#1 of a\_b"), "{out}");
        assert!(out.contains("url = {https://example.org/a_b?x=1&y=2}"), "{out}");
        let (again, skipped) = read_bibtex(&out);
        assert_eq!(skipped, 0, "{out}");
        assert_eq!(again[0].reference.title, r.title);
        assert_eq!(again[0].reference.url, r.url);
        // A person's name typed given name first is written as typed, for BibTeX to read as a person's.
        let typed = Ref { title: Some("T".into()), authors: vec!["Ann Smith".into(), "Jones, Bob".into()], ..Ref::default() };
        assert!(write_bibtex(&[("k".into(), typed)]).contains("author = {Ann Smith and Jones, Bob}"));
    }

    #[test]
    fn bibtex_is_read_and_written_back() {
        let src = r#"
@article{smith2019,
  title = {Stress Tests and {Bank} Lending},
  author = {Smith, Ann and Bob Jones},
  journal = {Journal of Made-up Finance},
  year = {2019}, volume = {74}, number = {2}, pages = {100--130},
  doi = {https://doi.org/10.1111/JMF.1}
}
@techreport{lee2020, title={A working paper}, author={Lee, C.}, institution={Made-up Bureau}, year={2020}}
@article{broken, title = {Unclosed
"#;
        let (entries, skipped) = read_bibtex(src);
        assert_eq!(entries.len(), 2);
        assert_eq!(skipped, 1);
        let a = &entries[0].reference;
        assert_eq!(entries[0].key, "smith2019");
        assert_eq!(a.title.as_deref(), Some("Stress Tests and Bank Lending"));
        assert_eq!(a.authors, vec!["Smith, Ann".to_string(), "Jones, Bob".to_string()]);
        assert_eq!(a.doi.as_deref(), Some("10.1111/jmf.1"));
        assert_eq!(a.pages.as_deref(), Some("100–130"));
        assert_eq!(entries[1].reference.kind.as_deref(), Some("working paper"));
        assert_eq!(entries[1].reference.venue.as_deref(), Some("Made-up Bureau"));

        let out = write_bibtex(&[(cite_key(a), a.clone())]);
        assert!(out.starts_with("@article{smith2019,"));
        let (back, _) = read_bibtex(&out);
        assert_eq!(&back[0].reference, a);
    }

    #[test]
    fn a_search_typed_as_on_phds_is_the_index_s() {
        assert_eq!(query("author:\"Fama\" year:2010-2020"), "authors:\"Fama\" year:[2010 TO 2020]");
        assert_eq!(query("journal:finance db:crsp design:iv"), "venue:finance databases:crsp methods:iv");
        assert_eq!(query("method:did period:2000-2010 country:china"), "methods:did (sample_from:[* TO 2010] AND sample_to:[2000 TO *]) country:china");
        assert_eq!(query("year:>2015 bank"), "year:{2015 TO *} bank");
        assert_eq!(query("year:<=2000"), "year:[* TO 2000]");
        assert_eq!(query("plain words"), "plain words");
    }

    #[test]
    fn a_reference_reads_as_author_date() {
        let r = Ref {
            title: Some("Cash Holdings and Credit Supply".into()),
            authors: vec!["Smith, Jane".into(), "Zhang, Wei".into(), "Chen, Li".into()],
            year: Some(2015),
            venue: Some("Journal of Finance".into()),
            volume: Some("70".into()),
            issue: Some("3".into()),
            pages: Some("1--40".into()),
            doi: Some("10.1000/x.1".into()),
            ..Default::default()
        };
        assert_eq!(reference(&r), "Smith, Jane, Wei Zhang, and Li Chen. 2015. \"Cash Holdings and Credit Supply.\" Journal of Finance 70 (3): 1–40. https://doi.org/10.1000/x.1.");
        let two = Ref { authors: vec!["Smith, Jane".into(), "Zhang, Wei".into()], title: Some("Why Banks?".into()), ..Default::default() };
        assert_eq!(reference(&two), "Smith, Jane, and Wei Zhang. n.d. \"Why Banks?\"");
    }
}
