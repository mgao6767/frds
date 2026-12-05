//! Papers: title, authors, journal, year and DOI from PDF files.
//!
//! Metadata comes from the document's XMP packet and Info dictionary; when
//! those are missing or are only a file name, the first page's text is used.

use std::path::Path;
use std::sync::OnceLock;

use lopdf::{Document, Object};
use regex::Regex;
use serde::Serialize;

use crate::error::{Error, Result};
use crate::t;

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Paper {
    pub title: Option<String>,
    pub authors: Vec<String>,
    pub journal: Option<String>,
    pub year: Option<i32>,
    pub doi: Option<String>,
    pub pages: u32,
    /// The text of the first pages, for search and for a preview.
    pub excerpt: String,
}

/// PDFs larger than this are not read.
const MAX_BYTES: u64 = 200 << 20;

fn doi_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+[A-Za-z0-9]").unwrap())
}

/// Decode a PDF text string: UTF-16 with a byte-order mark, UTF-8 with one,
/// or PDFDocEncoding (close enough to Latin-1).
fn pdf_text(b: &[u8]) -> String {
    let s = if let Some(rest) = b.strip_prefix(&[0xFE, 0xFF]) {
        let units: Vec<u16> = rest.as_chunks::<2>().0.iter().map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
        String::from_utf16_lossy(&units)
    } else if let Some(rest) = b.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        String::from_utf8_lossy(rest).into_owned()
    } else {
        b.iter().map(|&c| c as char).collect()
    };
    s.trim().to_string()
}

fn info_string(doc: &Document, key: &[u8]) -> Option<String> {
    let info = doc.trailer.get(b"Info").ok()?;
    let dict = match info {
        Object::Reference(id) => doc.get_object(*id).ok()?.as_dict().ok()?,
        Object::Dictionary(d) => d,
        _ => return None,
    };
    match dict.get(key).ok()? {
        Object::String(b, _) => Some(pdf_text(b)).filter(|s| !s.is_empty()),
        _ => None,
    }
}

fn xmp(doc: &Document) -> Option<String> {
    let catalog = doc.catalog().ok()?;
    let id = catalog.get(b"Metadata").ok()?.as_reference().ok()?;
    let stream = doc.get_object(id).ok()?.as_stream().ok()?;
    let content = stream.decompressed_content().unwrap_or_else(|_| stream.content.clone());
    Some(String::from_utf8_lossy(&content).into_owned())
}

/// The text inside an XMP element, or the `rdf:li` items in it.
fn xmp_values(xmp: &str, tag: &str) -> Vec<String> {
    let Some(start) = xmp.find(&format!("<{tag}")) else { return Vec::new() };
    let Some(open_end) = xmp[start..].find('>').map(|i| start + i + 1) else { return Vec::new() };
    let Some(end) = xmp[open_end..].find(&format!("</{tag}>")).map(|i| open_end + i) else { return Vec::new() };
    let inner = &xmp[open_end..end];
    static LI: OnceLock<Regex> = OnceLock::new();
    let li = LI.get_or_init(|| Regex::new(r"(?s)<rdf:li[^>]*>(.*?)</rdf:li>").unwrap());
    let items: Vec<String> = li.captures_iter(inner).map(|c| unescape(c[1].trim())).filter(|s| !s.is_empty()).collect();
    if items.is_empty() {
        Some(unescape(inner.trim())).filter(|s| !s.is_empty() && !s.contains('<')).into_iter().collect()
    } else {
        items
    }
}

fn unescape(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&")
}

/// Titles that tools fill in from the file name or the typesetting job rather than the paper
/// ("[09:15 31/3/2022 RFS-OP-REVF210101.tex]"), and text that is not words: a cover page in a font whose
/// letters do not map to text reads "& L W D W L R Q  I R U".
fn is_placeholder_title(t: &str) -> bool {
    let l = t.to_lowercase();
    let words: Vec<&str> = t.split_whitespace().collect();
    let letters = t.chars().filter(|c| c.is_alphabetic()).count();
    let odd = t.chars().filter(|c| c.is_control() || *c == '\u{fffd}' || ('\u{e000}'..='\u{f8ff}').contains(c)).count();
    l.starts_with("microsoft word") || l.ends_with(".pdf") || l.ends_with(".docx") || l.ends_with(".doc")
        || l.ends_with(".tex") || l.contains(".tex]") || l.contains(".tex ") || l == "untitled" || words.len() < 2
        || odd > 0
        || letters * 2 < t.chars().filter(|c| !c.is_whitespace()).count()
        || words.iter().filter(|w| w.chars().count() == 1).count() * 2 > words.len()
}

/// The year an article was published, as its first pages say it: "Published online 12 May 2021",
/// "Accepted 3 March 2020", "© 2022 The Authors". The latest such year, as an article accepted in one year
/// is often published in the next.
fn published_year(text: &str) -> Option<i32> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?i)(?:©|\(c\)|copyright)\s*((?:19|20)\d{2})|(?:published|accepted|available online)[^.;\n]{0,40}?\b((?:19|20)\d{2})\b").unwrap()
    });
    re.captures_iter(text).filter_map(|c| c.get(1).or_else(|| c.get(2))).filter_map(|m| m.as_str().parse().ok()).max()
}

fn year_of(s: &str) -> Option<i32> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(19|20)\d{2}").unwrap());
    re.find(s).and_then(|m| m.as_str().parse().ok())
}

/// Lines of text on a page, split where the content moves to a new line.
fn first_page_lines(doc: &Document, page: lopdf::ObjectId) -> Vec<String> {
    let content = doc.get_page_content(page);
    let Ok(ops) = lopdf::content::Content::decode(&content) else { return Vec::new() };
    let mut lines = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, lines: &mut Vec<String>| {
        let t = cur.split_whitespace().collect::<Vec<_>>().join(" ");
        if !t.is_empty() {
            lines.push(t);
        }
        cur.clear();
    };
    for op in ops.operations {
        match op.operator.as_str() {
            "Tj" | "'" | "\"" => {
                if matches!(op.operator.as_str(), "'" | "\"") {
                    flush(&mut cur, &mut lines);
                }
                if let Some(Object::String(b, _)) = op.operands.last() {
                    cur.push_str(&pdf_text(b));
                }
            }
            "TJ" => {
                if let Some(Object::Array(items)) = op.operands.first() {
                    for it in items {
                        match it {
                            Object::String(b, _) => cur.push_str(&pdf_text(b)),
                            // A large negative adjustment is a word space.
                            Object::Integer(n) if *n < -200 => cur.push(' '),
                            Object::Real(n) if *n < -200.0 => cur.push(' '),
                            _ => {}
                        }
                    }
                }
            }
            "Td" | "TD" | "T*" | "Tm" | "ET" => flush(&mut cur, &mut lines),
            _ => {}
        }
    }
    flush(&mut cur, &mut lines);
    lines
}

pub fn read(path: &Path) -> Result<Paper> {
    if std::fs::metadata(path)?.len() > MAX_BYTES {
        return Err(Error::Other(t!("error.pdfTooLarge")));
    }
    let doc = Document::load(path).map_err(|e| Error::Other(t!("error.pdf", error = e)))?;
    let pages = doc.get_pages();
    let first: Vec<u32> = pages.keys().copied().take(2).collect();
    let excerpt = doc.extract_text(&first).unwrap_or_default();
    let excerpt: String = excerpt.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(4000).collect();
    let x = xmp(&doc).unwrap_or_default();

    // Each in turn, passing over one that is not the paper's title (a repository's copy may keep the
    // typesetter's stamp in its XMP, or open with a cover page).
    let title = xmp_values(&x, "dc:title")
        .into_iter()
        .next()
        .filter(|t| !is_placeholder_title(t))
        .or_else(|| info_string(&doc, b"Title").filter(|t| !is_placeholder_title(t)))
        .or_else(|| {
            // The first line of the first page that reads like a title.
            let page = *pages.values().next()?;
            first_page_lines(&doc, page)
                .into_iter()
                .find(|l| l.split_whitespace().count() >= 3 && l.len() < 200 && !doi_re().is_match(l) && !is_placeholder_title(l))
        });
    let mut authors = xmp_values(&x, "dc:creator");
    if authors.is_empty() {
        if let Some(a) = info_string(&doc, b"Author") {
            authors = a.split([';', ',']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            if authors.len() > 1 && a.contains(" and ") {
                authors = a.split(" and ").map(|s| s.trim().to_string()).collect();
            }
        }
    }
    let journal = xmp_values(&x, "prism:publicationName").into_iter().next();
    let doi = xmp_values(&x, "prism:doi")
        .into_iter()
        .next()
        .or_else(|| doi_re().find(&x).map(|m| m.as_str().to_string()))
        .or_else(|| info_string(&doc, b"Subject").and_then(|s| doi_re().find(&s).map(|m| m.as_str().to_string())))
        .or_else(|| doi_re().find(&excerpt).map(|m| m.as_str().to_string()));
    // The file's creation date last: a repository's copy is made years after the article.
    let year = xmp_values(&x, "prism:coverDate")
        .into_iter()
        .next()
        .and_then(|s| year_of(&s))
        .or_else(|| published_year(&excerpt))
        .or_else(|| info_string(&doc, b"CreationDate").and_then(|s| year_of(&s)));
    Ok(Paper { title, authors, journal, year, doi, pages: pages.len() as u32, excerpt })
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;

    #[test]
    fn reads_xmp_metadata() {
        let p = read(&fixture("paper_xmp.pdf")).unwrap();
        assert_eq!(p.title.as_deref(), Some("Bank Capital and Lending: Evidence from Stress Tests"));
        assert_eq!(p.authors, ["Jane Doe", "John Roe"]);
        assert_eq!(p.journal.as_deref(), Some("Journal of Finance"));
        assert_eq!(p.doi.as_deref(), Some("10.1111/jofi.12345"));
        assert_eq!(p.year, Some(2021));
        assert_eq!(p.pages, 1);
        assert!(p.excerpt.contains("Compustat and CRSP"));
    }

    #[test]
    fn typesetting_stamps_and_garbled_text_are_not_titles() {
        assert!(is_placeholder_title("[09:15 31/3/2022 RFS-OP-REVF210101.tex]"));
        assert!(is_placeholder_title(" & L W D W L R Q  I R U  S X E O L V K H G  Y H U V L R Q"));
        assert!(is_placeholder_title("\u{1}\u{2}\u{3} title"));
        assert!(!is_placeholder_title("Responding to Activist Short Sellers: Allegations, Firm Responses, and Outcomes"));
        assert!(!is_placeholder_title("ES Risks and Shareholder Voice"));
    }

    #[test]
    fn the_year_published_comes_from_the_article() {
        assert_eq!(published_year("Received 2 May 2019; Accepted 4 March 2020; Published online 1 May 2021. We study 1990 to 2015."), Some(2021));
        assert_eq!(published_year("© 2022 The Authors. Published by Elsevier B.V."), Some(2022));
        assert_eq!(published_year("Our sample runs from 1990 to 2015."), None);
    }

    #[test]
    fn falls_back_to_the_first_page() {
        let p = read(&fixture("paper_plain.pdf")).unwrap();
        assert_eq!(p.title.as_deref(), Some("Leverage Cycles and Asset Prices"), "the Word file name is ignored");
        assert_eq!(p.doi.as_deref(), Some("10.2139/ssrn.987654"));
        assert!(p.authors.is_empty());
    }
}
