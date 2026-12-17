//! The literature library's search, on this computer (Tantivy): each paper's
//! details, card, note, tags and lists, and its PDF's text, searched by word
//! and phrase, by field (`author:`, `year:2010-2020`, `db:`, `method:`,
//! `country:`, `unit:`, `type:`, `period:2000-2010`) and
//! ranked. Made from the records and the PDFs, so it can always be made
//! again: it is in the local data folder, opened on first use, and made anew
//! when its layout changes.

use std::path::PathBuf;
use std::sync::Mutex;

use serde::Serialize;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::schema::{Field, Schema, Value, FAST, INDEXED, STORED, STRING, TEXT};
use tantivy::snippet::SnippetGenerator;
use tantivy::{doc, Index, IndexReader, IndexWriter, ReloadPolicy, TantivyDocument, Term};

use crate::error::{Error, Result};
use crate::records::Paper;

/// Bumped when the index's layout changes: it is made again.
const LAYOUT: u32 = 3;

fn err(e: impl std::fmt::Display) -> Error {
    Error::Other(format!("library search: {e}"))
}

#[derive(Clone, Copy)]
struct Fields {
    id: Field,
    title: Field,
    authors: Field,
    venue: Field,
    year: Field,
    doi: Field,
    abstract_: Field,
    card: Field,
    text: Field,
    designs: Field,
    databases: Field,
    tags: Field,
    lists: Field,
    note: Field,
    kind: Field,
    /// The card's designs and the brief's, by id and name (`method:did`, `method:difference-in-differences`).
    methods: Field,
    country: Field,
    unit: Field,
    paper_type: Field,
    sample_from: Field,
    sample_to: Field,
    distilled: Field,
}

fn schema() -> (Schema, Fields) {
    let mut s = Schema::builder();
    let f = Fields {
        id: s.add_u64_field("id", INDEXED | STORED | FAST),
        title: s.add_text_field("title", TEXT),
        authors: s.add_text_field("authors", TEXT),
        venue: s.add_text_field("venue", TEXT),
        year: s.add_i64_field("year", INDEXED | FAST),
        doi: s.add_text_field("doi", STRING),
        abstract_: s.add_text_field("abstract", TEXT | STORED),
        // The card and the text are kept, so a paper's entry can be made again when its tags change
        // without reading its PDF again.
        card: s.add_text_field("card", TEXT | STORED),
        text: s.add_text_field("text", TEXT | STORED),
        designs: s.add_text_field("designs", TEXT | STORED),
        databases: s.add_text_field("databases", TEXT | STORED),
        tags: s.add_text_field("tags", TEXT),
        lists: s.add_text_field("lists", TEXT),
        note: s.add_text_field("note", TEXT),
        kind: s.add_text_field("kind", TEXT),
        methods: s.add_text_field("methods", TEXT),
        country: s.add_text_field("country", TEXT),
        unit: s.add_text_field("unit", TEXT),
        paper_type: s.add_text_field("type", TEXT),
        sample_from: s.add_i64_field("sample_from", INDEXED | FAST),
        sample_to: s.add_i64_field("sample_to", INDEXED | FAST),
        distilled: s.add_text_field("distilled", TEXT | STORED),
    };
    (s.build(), f)
}

/// What a paper's entry holds beyond its record: from its PDF (when read) and the user's lists and note.
#[derive(Debug, Clone, Default)]
pub struct Extra {
    /// The card's sentences, and the designs and databases it names (ids such as "did", "crsp").
    pub card: Option<String>,
    pub designs: Option<Vec<String>>,
    pub databases: Option<Vec<String>>,
    /// The PDF's text, when just read; else the entry keeps what it had.
    pub text: Option<String>,
    pub lists: Vec<String>,
    pub note: String,
    /// The paper's brief (kept with the records, so always given).
    pub brief: Option<frds_pro_literature::brief::Brief>,
}

/// A paper found, with where the search matched.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Hit {
    pub id: i64,
    pub score: f32,
    /// A passage of the text or abstract with the words matched marked (`<b>`), HTML escaped.
    pub snippet: Option<String>,
    /// Found by its meaning, not its words (`crate::meaning`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub meaning: bool,
}

struct Open {
    index: Index,
    reader: IndexReader,
    writer: IndexWriter,
    f: Fields,
}

pub struct LitIndex {
    dir: PathBuf,
    open: Mutex<Option<Open>>,
    /// Made anew when opened: every paper's entry is to be written, and the PDFs read again for their text.
    fresh: std::sync::atomic::AtomicBool,
}

impl LitIndex {
    pub fn new(dir: PathBuf) -> LitIndex {
        LitIndex { dir, open: Mutex::new(None), fresh: std::sync::atomic::AtomicBool::new(false) }
    }

    /// Opened now, if not yet.
    pub fn ready(&self) -> Result<()> {
        self.with(|_| Ok(()))
    }

    /// Whether the index was made anew since this was last asked.
    pub fn take_fresh(&self) -> bool {
        self.fresh.swap(false, std::sync::atomic::Ordering::SeqCst)
    }

    fn layout_file(&self) -> PathBuf {
        self.dir.join("frds-layout")
    }

    fn with<T>(&self, f: impl FnOnce(&mut Open) -> Result<T>) -> Result<T> {
        let mut g = self.open.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.is_none() {
            *g = Some(self.open_dir()?);
        }
        f(g.as_mut().expect("opened"))
    }

    fn open_dir(&self) -> Result<Open> {
        let (schema, f) = schema();
        let current = std::fs::read_to_string(self.layout_file()).ok().and_then(|s| s.trim().parse::<u32>().ok());
        if current != Some(LAYOUT) && self.dir.exists() {
            crate::own::remove_dir_all(&self.dir)?;
        }
        let made = !self.dir.exists();
        crate::own::create_dir_all(&self.dir)?;
        let dir = tantivy::directory::MmapDirectory::open(crate::own::check(&self.dir)?).map_err(err)?;
        let mut remade = false;
        let index = match Index::open_or_create(dir, schema.clone()) {
            Ok(i) => i,
            // Another layout, or a damaged index: made anew (it is made from the records), and so
            // filled again like a new one.
            Err(_) => {
                crate::own::remove_dir_all(&self.dir)?;
                crate::own::create_dir_all(&self.dir)?;
                remade = true;
                Index::open_or_create(tantivy::directory::MmapDirectory::open(crate::own::check(&self.dir)?).map_err(err)?, schema).map_err(err)?
            }
        };
        if made || remade || current != Some(LAYOUT) {
            crate::own::write(self.layout_file(), LAYOUT.to_string().as_bytes())?;
            self.fresh.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        let writer = index.writer(30_000_000).map_err(err)?;
        let reader = index.reader_builder().reload_policy(ReloadPolicy::Manual).try_into().map_err(err)?;
        Ok(Open { index, reader, writer, f })
    }

    /// What an entry kept: its card, designs, databases and text.
    fn kept(o: &Open, id: i64) -> Result<Option<TantivyDocument>> {
        let searcher = o.reader.searcher();
        let q = tantivy::query::TermQuery::new(Term::from_field_u64(o.f.id, id as u64), tantivy::schema::IndexRecordOption::Basic);
        let top = searcher.search(&q, &TopDocs::with_limit(1).order_by_score()).map_err(err)?;
        match top.first() {
            Some((_, a)) => Ok(Some(searcher.doc(*a).map_err(err)?)),
            None => Ok(None),
        }
    }

    /// Write these papers' entries and take those gone out, in one commit.
    pub fn update(&self, papers: &[(Paper, Extra)], gone: &[i64]) -> Result<()> {
        if papers.is_empty() && gone.is_empty() {
            return Ok(());
        }
        self.with(|o| {
            let f = o.f;
            for id in gone {
                o.writer.delete_term(Term::from_field_u64(f.id, *id as u64));
            }
            for (p, x) in papers {
                let old = Self::kept(o, p.id)?;
                let old_str = |field: Field| old.as_ref().and_then(|d| d.get_first(field).and_then(|v| v.as_str().map(str::to_string)));
                let card = x.card.clone().or_else(|| old_str(f.card)).unwrap_or_default();
                let designs = x.designs.as_ref().map(|d| d.join(" ")).or_else(|| old_str(f.designs)).unwrap_or_default();
                let databases = x.databases.as_ref().map(|d| d.join(" ")).or_else(|| old_str(f.databases)).unwrap_or_default();
                let text = x.text.clone().or_else(|| old_str(f.text)).unwrap_or_default();
                // The card's designs, then the brief's (the same ids), each by its id ("event") and as
                // the model names it ("event-study").
                let dist = x.brief.as_ref();
                let mut methods: Vec<String> = Vec::new();
                for id in designs.split_whitespace().map(str::to_string).chain(dist.into_iter().flat_map(|d| d.strategy.designs.iter().cloned())) {
                    let named = frds_pro_literature::brief::DESIGNS.iter().find(|x| x.0 == id).map(|x| x.1.to_string());
                    for m in std::iter::once(id).chain(named) {
                        if !methods.contains(&m) {
                            methods.push(m);
                        }
                    }
                }
                o.writer.delete_term(Term::from_field_u64(f.id, p.id as u64));
                let r = &p.reference;
                let mut d = doc!(
                    f.id => p.id as u64,
                    f.title => r.title.clone().unwrap_or_default(),
                    f.authors => r.authors.join("; "),
                    f.venue => r.venue.clone().unwrap_or_default(),
                    f.abstract_ => r.abstract_.clone().unwrap_or_default(),
                    f.card => card,
                    f.text => text,
                    f.designs => designs,
                    f.databases => databases,
                    f.tags => p.tags.join(" ; "),
                    f.lists => x.lists.join(" ; "),
                    f.note => x.note.clone(),
                    f.kind => r.kind.clone().unwrap_or_default(),
                    f.methods => methods.join(" "),
                );
                if let Some(dd) = dist {
                    use frds_pro_literature::brief::country_words;
                    d.add_text(f.country, dd.data.countries.iter().map(|c| country_words(c)).collect::<Vec<_>>().join(" ; "));
                    d.add_text(f.unit, dd.data.unit.clone());
                    d.add_text(f.paper_type, dd.kind.clone());
                    d.add_text(f.distilled, format!("{}\n{}", dd.words(), dd.jel.join(" ")));
                    if dd.data.period_from > 0 {
                        d.add_i64(f.sample_from, dd.data.period_from as i64);
                        d.add_i64(f.sample_to, dd.data.period_to as i64);
                    }
                }
                if let Some(y) = r.year {
                    d.add_i64(f.year, y);
                }
                if let Some(doi) = &r.doi {
                    d.add_text(f.doi, doi);
                }
                o.writer.add_document(d).map_err(err)?;
            }
            o.writer.commit().map_err(err)?;
            o.reader.reload().map_err(err)?;
            Ok(())
        })
    }


    /// The papers matching a search as typed (`frds_pro_literature::library::query`'s syntax), best first.
    pub fn search(&self, typed: &str, limit: usize) -> Result<Vec<Hit>> {
        let q = frds_pro_literature::library::query(typed);
        self.with(|o| {
            let f = o.f;
            let searcher = o.reader.searcher();
            let mut parser = QueryParser::for_index(&o.index, vec![f.title, f.authors, f.abstract_, f.card, f.distilled, f.text, f.venue, f.note, f.tags, f.lists, f.methods, f.databases]);
            parser.set_conjunction_by_default();
            parser.set_field_boost(f.title, 4.0);
            parser.set_field_boost(f.authors, 3.0);
            parser.set_field_boost(f.abstract_, 2.0);
            parser.set_field_boost(f.card, 1.5);
            parser.set_field_boost(f.distilled, 1.5);
            parser.set_field_boost(f.tags, 2.0);
            parser.set_field_boost(f.note, 1.5);
            parser.set_field_boost(f.text, 0.6);
            let (query, _) = parser.parse_query_lenient(&q);
            let top = searcher.search(&query, &TopDocs::with_limit(limit).order_by_score()).map_err(err)?;
            let mut text_snip = SnippetGenerator::create(&searcher, &*query, f.text).map_err(err)?;
            text_snip.set_max_num_chars(220);
            let mut abs_snip = SnippetGenerator::create(&searcher, &*query, f.abstract_).map_err(err)?;
            abs_snip.set_max_num_chars(220);
            let mut card_snip = SnippetGenerator::create(&searcher, &*query, f.card).map_err(err)?;
            card_snip.set_max_num_chars(220);
            let mut out = Vec::new();
            for (score, addr) in top {
                let d: TantivyDocument = searcher.doc(addr).map_err(err)?;
                let Some(id) = d.get_first(f.id).and_then(|v| v.as_u64()) else { continue };
                let snippet = [&abs_snip, &card_snip, &text_snip].iter().map(|g| g.snippet_from_doc(&d)).find(|s| !s.highlighted().is_empty()).map(|s| s.to_html());
                out.push(Hit { id: id as i64, score, snippet, meaning: false });
            }
            Ok(out)
        })
    }

    /// The PDF's text an entry keeps.
    #[cfg(test)]
    pub fn text(&self, id: i64) -> Result<Option<String>> {
        self.with(|o| Ok(Self::kept(o, id)?.and_then(|d| d.get_first(o.f.text).and_then(|v| v.as_str().map(str::to_string))).filter(|t| !t.is_empty())))
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use frds_pro_literature::library::Ref;

    fn paper(id: i64, title: &str, author: &str, year: i64) -> Paper {
        Paper {
            id,
            reference: Ref { title: Some(title.into()), authors: vec![author.into()], year: Some(year), venue: Some("Journal of Made-up Finance".into()), ..Ref::default() },
            doi_checked: false,
            edited: vec![],
            source: "pdf".into(),
            added: 0,
            copies: vec![],
            tags: vec![],
            lists: vec![],
            has_note: false,
            lookup: None,
        }
    }

    fn index() -> (LitIndex, PathBuf) {
        let dir = std::env::temp_dir().join(format!("frds-lit-index-{}-{}", std::process::id(), rand_suffix()));
        crate::own::claim(&dir);
        (LitIndex::new(dir.join("index")), dir)
    }

    fn rand_suffix() -> u128 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    }

    #[test]
    fn papers_are_found_by_word_field_year_and_their_pdf_s_text() {
        let (ix, dir) = index();
        let a = paper(1, "Branch closures and small business credit", "Smith, Ann", 2019);
        let mut b = paper(2, "Mutual fund flows and returns", "Jones, Bob", 2012);
        b.tags = vec!["funds".into()];
        let xa = Extra { card: Some("We instrument for closures with mergers.".into()), designs: Some(vec!["did".into(), "iv".into()]), databases: Some(vec!["call-reports".into()]), text: Some("The county panel covers rural lenders.".into()), ..Extra::default() };
        ix.update(&[(a.clone(), xa), (b.clone(), Extra { databases: Some(vec!["crsp".into()]), ..Extra::default() })], &[]).unwrap();
        assert!(ix.take_fresh(), "a new index says so once");
        assert!(!ix.take_fresh());
        let ids = |q: &str| ix.search(q, 10).unwrap().into_iter().map(|h| h.id).collect::<Vec<_>>();
        assert_eq!(ids("closures"), vec![1]);
        assert_eq!(ids("author:smith"), vec![1]);
        assert_eq!(ids("year:2010-2015"), vec![2]);
        assert_eq!(ids("db:crsp"), vec![2]);
        assert_eq!(ids("design:iv"), vec![1]);
        assert_eq!(ids("tag:funds"), vec![2]);
        assert_eq!(ids("rural lenders"), vec![1], "the PDF's text is searched");
        assert_eq!(ids("\"small business credit\""), vec![1]);
        assert!(ids("closures funds").is_empty(), "every word must match");
        let hit = &ix.search("rural", 10).unwrap()[0];
        assert!(hit.snippet.as_deref().unwrap().contains("<b>rural</b>"));

        // The page puts a passage in as HTML: what the paper says is text, never markup.
        let c = paper(3, "Markup in a paper", "Lee, Kim", 2020);
        let xc = Extra { text: Some("A wordy <img src=x onerror=alert(1)> passage & more.".into()), ..Extra::default() };
        ix.update(&[(c, xc)], &[]).unwrap();
        let s = ix.search("wordy", 10).unwrap()[0].snippet.clone().unwrap();
        assert!(s.contains("<b>wordy</b>") && !s.contains("<img") && s.contains("&lt;img"), "{s}");

        // Tags changed: the entry is written again and keeps the text it had.
        let mut a2 = a.clone();
        a2.tags = vec!["credit".into()];
        ix.update(&[(a2, Extra::default())], &[]).unwrap();
        assert_eq!(ids("tag:credit"), vec![1]);
        assert_eq!(ids("rural"), vec![1]);
        assert_eq!(ids("design:iv"), vec![1]);
        assert_eq!(ix.text(1).unwrap().as_deref(), Some("The county panel covers rural lenders."));

        // Briefed by a model: searched by method, country, unit, type, the sample's years and its words.
        use frds_pro_literature::brief::Brief;
        let mut dd = Brief { kind: "empirical".into(), ..Brief::default() };
        dd.strategy.designs = vec!["synth".into()];
        dd.data.unit = "county-year".into();
        (dd.data.period_from, dd.data.period_to) = (1999, 2012);
        dd.data.countries = vec!["United States".into()];
        dd.question = "Do mergers of rival banks cut lending?".into();
        dd.jel = vec!["G21".into()];
        ix.update(&[(b.clone(), Extra { brief: Some(dd), ..Extra::default() })], &[]).unwrap();
        assert_eq!(ids("method:synthetic-control"), vec![2]);
        assert_eq!(ids("design:iv"), vec![1], "the card's designs are methods too");
        assert_eq!(ids("method:iv"), vec![1]);
        assert_eq!(ids("country:us"), vec![2]);
        assert_eq!(ids("unit:county"), vec![2]);
        assert_eq!(ids("type:empirical"), vec![2]);
        assert_eq!(ids("period:2010-2020"), vec![2], "the sample's years overlap");
        assert!(ids("period:2013-2020").is_empty());
        assert_eq!(ids("period:2005"), vec![2]);
        assert_eq!(ids("rival banks"), vec![2], "the brief's words are searched");
        assert_eq!(ids("method:synth"), vec![2], "by its id too");
        assert_eq!(ids("G21"), vec![2], "and its JEL codes");

        ix.update(&[], &[1]).unwrap();
        assert!(ids("closures").is_empty());
        drop(ix);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_damaged_index_is_made_anew_and_filled_again() {
        let (ix, dir) = index();
        ix.update(&[(paper(1, "Branch closures", "Smith, Ann", 2019), Extra::default())], &[]).unwrap();
        assert!(ix.take_fresh());
        drop(ix);
        std::fs::write(dir.join("index").join("meta.json"), b"not an index").unwrap();
        let ix = LitIndex::new(dir.join("index"));
        ix.ready().unwrap();
        assert!(ix.take_fresh(), "every paper's entry is written again");
        assert!(dir.join("index").join("frds-layout").exists(), "and the layout kept, so it is not made anew each time");
        assert!(ix.search("closures", 10).unwrap().is_empty());
        drop(ix);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_search_that_does_not_parse_still_searches() {
        let (ix, dir) = index();
        ix.update(&[(paper(1, "Branch closures", "Smith, Ann", 2019), Extra::default())], &[]).unwrap();
        assert_eq!(ix.search("closures AND (", 10).unwrap().len(), 1);
        assert!(ix.search("author:", 10).is_ok());
        drop(ix);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
