//! frds Pro's literature library at work: the records (`records`) kept in
//! step with the PDFs in every project's literature folders, and the search
//! (`lit_index`) with the records, each paper's card and data, and its PDF's
//! text as Literature reads it. Done in the background, one pass at a time;
//! asked again while passing, it passes once more.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use frds_pro_literature::card::Card;
use frds_pro_literature::Use;
use serde::Serialize;

use crate::error::Result;
use crate::lit_index::{Extra, LitIndex};
use crate::literature::{Kept, Read};
use crate::records::{Paper, Records};
use crate::store::Pdf;

pub struct Shelf {
    pub records: Records,
    pub index: LitIndex,
    running: AtomicBool,
    again: AtomicBool,
    /// PDFs read since the last pass, with their text, by path.
    texts: Mutex<HashMap<String, String>>,
    /// What the last pass did, and whether one is running, for the page.
    pub status: Mutex<Status>,
    /// Lookups at work (`lookup`).
    pub lookups: crate::lookup::Lookups,
    /// Why the user's records could not be opened; the library then takes no changes.
    pub broken: Mutex<Option<Broken>>,
}

/// The user's records could not be opened: why, and what can be done.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Broken {
    pub why: String,
    /// Saved by a newer frds: only updating frds opens it.
    pub newer: bool,
    pub file: String,
    /// The newest backup, by name ("papers-2026-12-13"), to restore.
    pub backup: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub syncing: bool,
    pub error: Option<String>,
}

/// What a paper's PDF gave, as the library shows and searches it.
#[derive(Debug, Clone, Default, Serialize)]
pub struct FromPdf {
    pub card: Option<Card>,
    /// Databases the paper uses (ids and names).
    pub databases: Vec<(String, String)>,
    pub path: Option<String>,
}

/// The card's sentences as one text, for searching.
pub fn card_text(c: &Card) -> String {
    let mut out: Vec<&str> = Vec::new();
    for e in c.summary.iter().chain(&c.question).chain(&c.instrument).chain(&c.findings).chain(&c.conclusion) {
        out.push(&e.sentence);
    }
    for d in &c.designs {
        out.push(&d.name);
        out.extend(d.evidence.iter().map(|e| e.sentence.as_str()));
    }
    out.join("\n")
}

/// What a paper's PDFs gave: the first copy that was read.
pub fn from_pdf(p: &Paper, kept: Option<&Kept>) -> FromPdf {
    let Some(kept) = kept else { return FromPdf::default() };
    for c in &p.copies {
        let Some(read) = kept.get(&c.path) else { continue };
        let Some(a) = read.analysis else { continue };
        let databases = a.findings.map(|f| f.databases.into_iter().filter(|d| d.use_ == Use::Used).map(|d| (d.id, d.name)).collect()).unwrap_or_default();
        return FromPdf { card: a.card, databases, path: Some(c.path.clone()) };
    }
    FromPdf::default()
}

impl Shelf {
    pub fn new(records: Records, index: LitIndex) -> Shelf {
        Shelf { records, index, running: AtomicBool::new(false), again: AtomicBool::new(false), texts: Mutex::default(), status: Mutex::default(), lookups: crate::lookup::Lookups::default(), broken: Mutex::default() }
    }

    /// Whether the library can be used, or why not.
    pub fn usable(&self) -> Result<()> {
        match &*self.broken.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
            Some(b) => Err(crate::error::Error::Other(b.why.clone())),
            None => Ok(()),
        }
    }

    /// A PDF was read: its text goes to the search at the next pass.
    pub fn read(&self, pdf: &Pdf, _read: &Read, text: String) {
        self.texts.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(pdf.path.clone(), text);
    }

    /// Start a pass unless one is running; if one is, it passes once more when through.
    /// `pdfs` gives the PDFs of every literature folder and those folders; `done` hears each pass end.
    pub fn refresh(
        self: &Arc<Self>,
        pdfs: impl Fn() -> (Vec<Pdf>, Vec<String>) + Send + 'static,
        reader: Option<Arc<crate::literature::Reader>>,
        done: impl Fn(bool) + Send + 'static,
    ) {
        if self.usable().is_err() {
            return;
        }
        if self.running.swap(true, Ordering::SeqCst) {
            self.again.store(true, Ordering::SeqCst);
            return;
        }
        let me = self.clone();
        std::thread::spawn(move || {
            let mut fresh = false;
            loop {
                me.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).syncing = true;
                loop {
                    me.again.store(false, Ordering::SeqCst);
                    let (list, roots) = pdfs();
                    let r = me.pass(&list, &roots, reader.as_ref().and_then(|r| r.kept().ok()));
                    let mut st = me.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    match r {
                        Ok(f) => {
                            fresh |= f;
                            st.error = None;
                        }
                        Err(e) => st.error = Some(e.to_string()),
                    }
                    drop(st);
                    if !me.again.load(Ordering::SeqCst) {
                        break;
                    }
                }
                me.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).syncing = false;
                me.running.store(false, Ordering::SeqCst);
                // Asked between the last check and now: passed again, unless another pass began.
                if !me.again.load(Ordering::SeqCst) || me.running.swap(true, Ordering::SeqCst) {
                    break;
                }
            }
            done(fresh);
        });
    }

    /// One pass: copies brought up to date, then the search. True when the search was made anew,
    /// so the PDFs are to be read again for their text.
    pub fn pass(&self, pdfs: &[Pdf], roots: &[String], kept: Option<&Kept>) -> Result<bool> {
        self.records.sync(pdfs, roots, |p| crate::commands::literature::file_sha256(p).ok())?;
        self.index.ready()?;
        let fresh = self.index.take_fresh();
        if fresh {
            self.records.all_dirty()?;
            if let Some(k) = kept {
                k.forget_reads();
            }
        }
        self.update_entries(kept)?;
        Ok(fresh)
    }

    /// The search entries of papers changed since (and of PDFs read since) written again.
    pub fn update_entries(&self, kept: Option<&Kept>) -> Result<()> {
        let texts: HashMap<String, String> = std::mem::take(&mut *self.texts.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let mut ids = self.records.take_dirty()?;
        let mut text_of: HashMap<i64, String> = HashMap::new();
        for (path, text) in texts {
            if let Some(id) = self.records.paper_of(&path)? {
                text_of.insert(id, text);
                ids.push(id);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        // What a failure partway leaves unwritten is kept for the next time: the papers stay waiting
        // (`written` is not told of them), and the text read from their PDFs, held nowhere else, is put back.
        let wrote = self.write_entries(&ids, &mut text_of, kept);
        if wrote.is_err() && !text_of.is_empty() {
            let left: Vec<i64> = text_of.keys().copied().collect();
            let back: Vec<(String, String)> = self
                .records
                .papers_by_id(&left)
                .unwrap_or_default()
                .into_iter()
                .filter_map(|p| Some((p.copies.first()?.path.clone(), text_of.remove(&p.id)?)))
                .collect();
            let mut texts = self.texts.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for (path, text) in back {
                // A text read since is the newer one.
                texts.entry(path).or_insert(text);
            }
        }
        wrote
    }

    fn write_entries(&self, ids: &[i64], text_of: &mut HashMap<i64, String>, kept: Option<&Kept>) -> Result<()> {
        let lists: HashMap<i64, String> = self.records.lists()?.into_iter().map(|l| (l.id, l.name)).collect();
        let mut docs = Vec::new();
        let mut gone = Vec::new();
        for chunk in ids.chunks(500) {
            for p in self.records.papers_by_id(chunk)? {
                let got = from_pdf(&p, kept);
                let extra = Extra {
                    card: got.card.as_ref().map(card_text),
                    designs: got.card.as_ref().map(|c| c.designs.iter().map(|d| d.id.clone()).collect()),
                    databases: Some(got.databases.iter().map(|d| d.0.clone()).collect()),
                    // A copy: the text is let go only once its batch is written.
                    text: text_of.get(&p.id).cloned(),
                    lists: p.lists.iter().filter_map(|l| lists.get(l).cloned()).collect(),
                    note: self.records.note(p.id)?,
                    brief: self.records.brief(p.id)?.map(|d| d.1),
                };
                docs.push((p, extra));
            }
            let found: std::collections::HashSet<i64> = docs.iter().map(|(p, _)| p.id).collect();
            gone.extend(chunk.iter().filter(|id| !found.contains(id)));
            self.index.update(&docs, &gone)?;
            self.records.written(chunk)?;
            for id in chunk {
                text_of.remove(id);
            }
            docs.clear();
            gone.clear();
        }
        Ok(())
    }

    /// The paper's PDF a page shows: the first copy on this computer.
    pub fn viewable(p: &Paper) -> Option<String> {
        p.copies.iter().find(|c| !c.cloud && Path::new(&c.path).exists()).or(p.copies.first()).map(|c| c.path.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_brings_records_and_search_up_to_date_and_takes_pdf_text() {
        let dir = std::env::temp_dir().join(format!("frds-shelf-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        crate::own::claim(&dir);
        let shelf = Shelf::new(Records::in_memory(), LitIndex::new(dir.join("index")));
        let pdf = Pdf { path: "/made-up/lit/a.pdf".into(), size: 1, mtime: 1, cloud: true, title: Some("Branch closures and small business credit".into()), ..Default::default() };
        assert!(shelf.pass(std::slice::from_ref(&pdf), &["/made-up/lit".into()], None).unwrap(), "the search is new");
        assert_eq!(shelf.index.search("closures", 5).unwrap().len(), 1);
        shelf.read(&pdf, &Read { analysis: None, error: None }, "Rural counties lose lenders.".into());
        assert!(!shelf.pass(std::slice::from_ref(&pdf), &["/made-up/lit".into()], None).unwrap());
        assert_eq!(shelf.index.search("rural", 5).unwrap().len(), 1);
        // A tag: found by it, the text kept.
        let id = shelf.records.papers().unwrap()[0].id;
        shelf.records.set_tags(id, &["banks".into()]).unwrap();
        shelf.pass(std::slice::from_ref(&pdf), &["/made-up/lit".into()], None).unwrap();
        assert_eq!(shelf.index.search("tag:banks rural", 5).unwrap().len(), 1);
        drop(shelf);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_paper_is_never_removed_by_itself_and_a_moved_pdf_stays_the_same_paper() {
        let dir = std::env::temp_dir().join(format!("frds-shelf-keep-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        crate::own::claim(&dir);
        let lit = dir.join("lit");
        std::fs::create_dir_all(lit.join("a")).unwrap();
        std::fs::create_dir_all(lit.join("b")).unwrap();
        let (one, moved) = (lit.join("a").join("one.pdf"), lit.join("b").join("renamed.pdf"));
        std::fs::write(&one, b"%PDF-1.4 the same bytes").unwrap();
        let shelf = Shelf::new(Records::in_memory(), LitIndex::new(dir.join("index")));
        let root = lit.display().to_string();
        let pdf = |p: &std::path::Path| Pdf { path: p.display().to_string(), size: 23, mtime: 1, title: Some("Branch closures and small business credit".into()), ..Default::default() };
        shelf.pass(&[pdf(&one)], std::slice::from_ref(&root), None).unwrap();
        let id = shelf.records.papers().unwrap()[0].id;
        shelf.records.set_note(id, "Read again.").unwrap();
        // Moved and renamed: the same paper, its note kept.
        std::fs::rename(&one, &moved).unwrap();
        shelf.pass(&[pdf(&moved)], std::slice::from_ref(&root), None).unwrap();
        let papers = shelf.records.papers().unwrap();
        assert_eq!(papers.len(), 1);
        assert_eq!((papers[0].id, papers[0].copies.len()), (id, 1));
        // Deleted, or its folder no longer literature: the paper stays, without a PDF, with its note.
        std::fs::remove_file(&moved).unwrap();
        shelf.pass(&[], &[], None).unwrap();
        let papers = shelf.records.papers().unwrap();
        assert_eq!(papers.len(), 1);
        assert!(papers[0].copies.is_empty() && papers[0].has_note);
        drop(shelf);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
