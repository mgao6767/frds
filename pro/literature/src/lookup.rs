//! Lookups' answers read: phds.io's search, Crossref's works and OpenAlex's
//! works as records (`Ref`), and the one that is the paper held, if any.
//! Asking is the app's (`src-tauri/src/lookup.rs`); here is only reading.

use serde_json::Value;

use crate::library::{self, Agreement, Ref};

fn s(v: &Value) -> Option<String> {
    v.as_str().map(|x| entities(x).split_whitespace().collect::<Vec<_>>().join(" ")).filter(|x| !x.is_empty())
}

/// Text with the HTML character references some services send (`Gon&#x00E7;alves`) spelt out.
pub fn entities(t: &str) -> String {
    if !t.contains('&') {
        return t.to_string();
    }
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest.find(';').filter(|&e| e <= 10);
        let named = end.and_then(|e| {
            let name = &rest[1..e];
            let c = if let Some(hex) = name.strip_prefix("#x").or_else(|| name.strip_prefix("#X")) {
                u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
            } else if let Some(dec) = name.strip_prefix('#') {
                dec.parse().ok().and_then(char::from_u32)
            } else {
                match name {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ => None,
                }
            };
            c.map(|c| (c, e))
        });
        match named {
            Some((c, e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Text without the JATS or HTML tags abstracts come in.
fn plain(t: &str) -> String {
    let mut out = String::new();
    let mut tag = false;
    for c in t.chars() {
        match c {
            '<' => tag = true,
            '>' if tag => {
                tag = false;
                out.push(' ');
            }
            c if !tag => out.push(c),
            _ => {}
        }
    }
    let t = entities(&out).split_whitespace().collect::<Vec<_>>().join(" ");
    t.strip_prefix("Abstract ").or_else(|| t.strip_prefix("ABSTRACT ")).unwrap_or(&t).to_string()
}

fn person(given: Option<String>, family: Option<String>) -> Option<String> {
    match (family, given) {
        (Some(f), Some(g)) => Some(format!("{f}, {g}")),
        (Some(f), None) => Some(f),
        (None, Some(g)) => Some(library::person(&g)),
        _ => None,
    }
}

/// phds.io's `/api/search` answer.
pub fn from_phds(body: &Value) -> Vec<Ref> {
    body["papers"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|p| Ref {
                    title: s(&p["title"]),
                    authors: p["authors"].as_array().map(|x| x.iter().filter_map(|a| person(s(&a["given"]), s(&a["family"]))).collect()).unwrap_or_default(),
                    year: p["year"].as_i64(),
                    venue: s(&p["journal"]),
                    doi: p["doi"].as_str().and_then(library::doi),
                    abstract_: s(&p["abstract"]).map(|a| plain(&a)),
                    kind: Some("article".into()),
                    volume: s(&p["volume"]),
                    issue: s(&p["issue"]),
                    pages: s(&p["pages"]),
                    url: s(&p["url"]),
                })
                .collect()
        })
        .unwrap_or_default()
}

fn crossref_one(m: &Value) -> Ref {
    let year = ["published-print", "published-online", "issued", "published", "created"].iter().find_map(|k| m[*k]["date-parts"][0][0].as_i64());
    let kind = match m["type"].as_str().unwrap_or("") {
        "journal-article" => "article",
        "posted-content" | "report" | "report-component" => "working paper",
        "book" | "monograph" | "edited-book" => "book",
        "book-chapter" | "proceedings-article" => "chapter",
        "dissertation" => "thesis",
        _ => "other",
    };
    Ref {
        title: m["title"][0].as_str().and_then(|t| s(&Value::from(t))),
        authors: m["author"].as_array().map(|x| x.iter().filter_map(|a| person(s(&a["given"]), s(&a["family"])).or_else(|| s(&a["name"]))).collect()).unwrap_or_default(),
        year,
        venue: s(&m["container-title"][0]).or_else(|| s(&m["institution"][0]["name"])),
        doi: m["DOI"].as_str().and_then(library::doi),
        abstract_: m["abstract"].as_str().map(plain).filter(|a| !a.is_empty()),
        kind: Some(kind.into()),
        volume: s(&m["volume"]),
        issue: s(&m["issue"]),
        pages: s(&m["page"]).map(|p| p.replace('-', "–")),
        url: s(&m["URL"]),
    }
}

/// Crossref's answer: one work (`/works/{doi}`) or a search (`/works?query…`).
pub fn from_crossref(body: &Value) -> Vec<Ref> {
    let m = &body["message"];
    match m["items"].as_array() {
        Some(items) => items.iter().map(crossref_one).collect(),
        None if m.is_object() => vec![crossref_one(m)],
        None => Vec::new(),
    }
}

/// An abstract OpenAlex gives as each word's places.
fn uninvert(v: &Value) -> Option<String> {
    let o = v.as_object()?;
    let mut words: Vec<(u64, &str)> = Vec::new();
    for (w, at) in o {
        for p in at.as_array()? {
            words.push((p.as_u64()?, w.as_str()));
        }
    }
    words.sort_unstable();
    let t = words.into_iter().map(|(_, w)| w).collect::<Vec<_>>().join(" ");
    (!t.is_empty()).then_some(t)
}

fn openalex_one(w: &Value) -> Ref {
    let kind = match w["type"].as_str().unwrap_or("") {
        "article" | "review" | "letter" => "article",
        "preprint" | "report" => "working paper",
        "book" => "book",
        "book-chapter" => "chapter",
        "dissertation" => "thesis",
        _ => "other",
    };
    let pages = match (s(&w["biblio"]["first_page"]), s(&w["biblio"]["last_page"])) {
        (Some(a), Some(b)) if a != b => Some(format!("{a}–{b}")),
        (Some(a), _) => Some(a),
        _ => None,
    };
    Ref {
        title: s(&w["title"]).or_else(|| s(&w["display_name"])),
        authors: w["authorships"].as_array().map(|x| x.iter().filter_map(|a| s(&a["author"]["display_name"]).map(|n| library::person(&n))).collect()).unwrap_or_default(),
        year: w["publication_year"].as_i64(),
        venue: s(&w["primary_location"]["source"]["display_name"]),
        doi: w["doi"].as_str().and_then(library::doi),
        abstract_: uninvert(&w["abstract_inverted_index"]),
        kind: Some(kind.into()),
        volume: s(&w["biblio"]["volume"]),
        issue: s(&w["biblio"]["issue"]),
        pages,
        url: s(&w["id"]),
    }
}

/// OpenAlex's answer: one work or a search's `results`.
pub fn from_openalex(body: &Value) -> Vec<Ref> {
    match body["results"].as_array() {
        Some(r) => r.iter().map(openalex_one).collect(),
        None if body["id"].is_string() => vec![openalex_one(body)],
        None => Vec::new(),
    }
}

/// The record found that is the paper held: one that agrees fully, else the best that likely
/// does (to confirm). A DOI found for a paper whose DOI came from its PDF is checked against the
/// title too, since a PDF's first page may carry a DOI it cites.
pub fn best(held: &Ref, found: &[Ref]) -> Option<(Agreement, Ref)> {
    let mut likely = None;
    for f in found {
        let mut a = library::agreement(held, f);
        // The DOI agrees but the titles say these are two papers.
        if a == Agreement::Same {
            if let (Some(t1), Some(t2)) = (&held.title, &f.title) {
                let long = |t: &str| library::title_key(t).split(' ').count() >= 4;
                if long(t1) && long(t2) && !library::same_title(t1, t2) {
                    a = Agreement::Likely;
                }
            }
        }
        match a {
            Agreement::Same => return Some((a, f.clone())),
            Agreement::Likely if likely.is_none() => likely = Some((a, f.clone())),
            _ => {}
        }
    }
    likely
}

/// What a title search sends: the title, and the first author's family name when known.
pub fn search_words(r: &Ref) -> Option<String> {
    let t = r.title.as_deref()?.trim();
    if library::title_key(t).split(' ').count() < 3 {
        return None;
    }
    let author = r.authors.first().map(|a| library::family(a)).filter(|a| !a.is_empty());
    Some(match author {
        Some(a) => format!("{t} {a}"),
        None => t.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn character_references_in_names_are_spelt_out() {
        assert_eq!(entities("Gon&#x00E7;alves, Andrei S."), "Gonçalves, Andrei S.");
        assert_eq!(entities("M&#252;ller &amp; Sons"), "Müller & Sons");
        assert_eq!(entities("R&D; AT&T"), "R&D; AT&T");
        let cr = json!({"message": {"title": ["Prices &amp; duration"], "author": [{"given": "Andrei S.", "family": "Gon&#x00E7;alves"}]}});
        let r = &from_crossref(&cr)[0];
        assert_eq!(r.title.as_deref(), Some("Prices & duration"));
        assert_eq!(r.authors, vec!["Gonçalves, Andrei S.".to_string()]);
    }

    #[test]
    fn phds_crossref_and_openalex_answers_are_read_as_records() {
        let phds = json!({"papers": [{"title": "Stress Tests and Bank Lending", "authors": [{"given": "Ann", "family": "Smith"}], "journal": "Journal of Made-up Finance", "year": 2019, "volume": "74", "issue": "2", "pages": "1-30", "doi": "10.1000/made.1", "abstract": "<p>We study lending.</p>", "url": "https://example.org/p/1"}]});
        let r = &from_phds(&phds)[0];
        assert_eq!(r.authors, vec!["Smith, Ann".to_string()]);
        assert_eq!(r.abstract_.as_deref(), Some("We study lending."));
        assert_eq!(r.doi.as_deref(), Some("10.1000/made.1"));

        let cr = json!({"message": {"title": ["Stress tests and  bank lending"], "author": [{"given": "Ann", "family": "Smith"}], "issued": {"date-parts": [[2019, 3]]}, "container-title": ["Journal of Made-up Finance"], "DOI": "10.1000/MADE.1", "type": "journal-article", "abstract": "<jats:title>Abstract</jats:title><jats:p>We study lending.</jats:p>", "page": "1-30"}});
        let r = &from_crossref(&cr)[0];
        assert_eq!(r.title.as_deref(), Some("Stress tests and bank lending"));
        assert_eq!(r.year, Some(2019));
        assert_eq!(r.abstract_.as_deref(), Some("We study lending."));
        assert_eq!(r.pages.as_deref(), Some("1–30"));
        assert_eq!(r.kind.as_deref(), Some("article"));
        let search = json!({"message": {"items": [cr["message"].clone(), cr["message"].clone()]}});
        assert_eq!(from_crossref(&search).len(), 2);

        let oa = json!({"results": [{"id": "https://openalex.org/W1", "title": "Stress tests and bank lending", "authorships": [{"author": {"display_name": "Ann Smith"}}], "publication_year": 2019, "primary_location": {"source": {"display_name": "Journal of Made-up Finance"}}, "doi": "https://doi.org/10.1000/made.1", "abstract_inverted_index": {"We": [0], "lending.": [2], "study": [1]}, "type": "article", "biblio": {"volume": "74", "first_page": "1", "last_page": "30"}}]});
        let r = &from_openalex(&oa)[0];
        assert_eq!(r.authors, vec!["Smith, Ann".to_string()]);
        assert_eq!(r.abstract_.as_deref(), Some("We study lending."));
        assert_eq!(r.pages.as_deref(), Some("1–30"));
    }

    #[test]
    fn the_paper_held_is_taken_only_when_it_agrees() {
        let held = Ref { title: Some("Stress tests and bank lending decisions".into()), authors: vec!["Smith, Ann".into()], year: Some(2019), ..Ref::default() };
        let same = Ref { title: Some("Stress Tests and Bank Lending Decisions".into()), authors: vec!["Smith, A.".into()], year: Some(2019), doi: Some("10.1000/made.1".into()), ..Ref::default() };
        let other = Ref { title: Some("Bank lending and monetary policy shocks".into()), authors: vec!["Smith, Ann".into()], year: Some(2019), ..Ref::default() };
        assert_eq!(best(&held, &[other.clone(), same.clone()]).unwrap().0, Agreement::Same);
        assert!(best(&held, &[other]).is_none());
        // A DOI from the PDF that is another paper's: offered, not taken.
        let held_doi = Ref { doi: Some("10.1000/made.1".into()), ..held.clone() };
        let cited = Ref { title: Some("A different paper about mutual fund flows".into()), doi: Some("10.1000/made.1".into()), ..Ref::default() };
        assert_eq!(best(&held_doi, &[cited]).unwrap().0, Agreement::Likely);
        assert_eq!(search_words(&held).as_deref(), Some("Stress tests and bank lending decisions smith"));
        assert_eq!(search_words(&Ref { title: Some("Short".into()), ..Ref::default() }), None);
    }
}
