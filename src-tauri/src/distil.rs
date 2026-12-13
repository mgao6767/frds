//! Papers distilled by the model chosen for literature (`frds_pro_literature::distil`), in the
//! background, one at a time: each PDF's excerpt asked three questions, what the paper's own words
//! bear out kept with its record, and its search entry brought up to date. Stopped and resumed
//! at will; a paper is asked again only when the questions change.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use frds_pro_literature::distil::{self as d, Distilled, DISTIL_VERSION};
use frds_pro_literature::model::Style;
use serde::Serialize;

use crate::error::{Error, Result};
use crate::model::Provider;
use crate::shelf::Shelf;

/// Papers the model fails on in a row before the run stops (a server that died, a key that ran out).
const MOST_FAILURES: usize = 3;
/// Papers distilled between updates of the search.
const BATCH: usize = 5;
/// The longest answer to one question, in tokens.
const ANSWER_TOKENS: u32 = 900;

#[derive(Default)]
pub struct Distiller {
    running: AtomicBool,
    stop: AtomicBool,
    /// Why the last run stopped short.
    error: Mutex<Option<String>>,
    /// The model of the run going on.
    model: Mutex<Option<String>>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub on: bool,
    pub running: bool,
    /// Papers with a PDF here distilled, of how many.
    pub done: usize,
    pub total: usize,
    pub model: Option<String>,
    pub error: Option<String>,
}

/// One paper distilled: its PDF read, its excerpt asked. A PDF that cannot be read is distilled as
/// nothing (so it is not asked again); a model that cannot answer is an error.
pub fn distil_one(provider: &dyn Provider, path: &Path) -> Result<Distilled> {
    let empty = || Distilled { model: provider.id(), ..Distilled::default() };
    let Ok(bytes) = std::fs::read(path) else { return Ok(empty()) };
    let Ok(pages) = frds_pro_literature::text::read_pdf(&bytes, frds_pro_literature::MOST_PAGES) else { return Ok(empty()) };
    let paper = frds_pro_literature::structure::structure(&pages);
    let card = frds_pro_literature::card::card(&pages, &paper);
    let excerpt = d::excerpt(&paper);
    // A scanned PDF, or one whose text could not be read: nothing to ask about.
    if excerpt.split_whitespace().count() < 50 {
        return Ok(empty());
    }
    let flagged: Vec<String> = card.designs.iter().filter(|x| x.id != "fe").map(|x| d::method_of_design(&x.id).to_string()).collect();
    // An answer that did come back is kept; the paper fails only when none does.
    let mut answers: [Option<String>; 3] = Default::default();
    let mut failed = None;
    for (i, q) in d::questions(&excerpt, &flagged).iter().enumerate() {
        match provider.ask(q, ANSWER_TOKENS) {
            Ok(a) => answers[i] = Some(a),
            Err(e) => failed = Some(e),
        }
    }
    if let (true, Some(e)) = (answers.iter().all(Option::is_none), failed) {
        return Err(e);
    }
    Ok(d::apply(&excerpt, [answers[0].as_deref(), answers[1].as_deref(), answers[2].as_deref()], &flagged, &provider.id()))
}

impl Distiller {
    pub fn status(&self, sh: &Shelf, on: bool) -> Status {
        let (done, total) = sh.records.distil_count(DISTIL_VERSION).unwrap_or((0, 0));
        Status {
            on,
            running: self.running.load(Ordering::SeqCst),
            done,
            total,
            model: self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
            error: self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
        }
    }

    /// Stop after the paper being asked.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    pub fn running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    fn fail(&self, e: impl std::fmt::Display) {
        *self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e.to_string());
    }

    /// Distil the papers not yet distilled, in the background, unless a run is going on.
    /// `updated` is told after each few papers (the search is then brought up to date).
    pub fn start(self: &Arc<Self>, sh: Arc<Shelf>, provider: Option<Arc<dyn Provider>>, updated: impl Fn() + Send + 'static) {
        let Some(provider) = provider else {
            self.fail(crate::t!("library.distilNoModel"));
            return;
        };
        if provider.style() == Style::Template {
            self.fail(crate::t!("library.distilTemplate"));
            return;
        }
        if self.running.swap(true, Ordering::SeqCst) {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
        *self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(provider.id());
        updated();
        let me = self.clone();
        std::thread::spawn(move || {
            me.drain(&sh, &|path| distil_one(provider.as_ref(), path), &updated);
            *me.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            me.running.store(false, Ordering::SeqCst);
            updated();
        });
    }

    /// The papers not yet distilled, each given to `one`: what it gives kept, a paper it fails on
    /// left for the next run (and said), the run stopped when it fails on several in a row (a
    /// server that died, a key that ran out) or when asked to.
    fn drain(&self, sh: &Shelf, one: &dyn Fn(&Path) -> Result<Distilled>, updated: &dyn Fn()) {
        let mut failures = 0;
        let mut skipped: std::collections::HashSet<i64> = std::collections::HashSet::new();
        loop {
            let batch: Vec<(i64, String)> = match sh.records.to_distil(DISTIL_VERSION, BATCH + skipped.len()) {
                Ok(b) => b.into_iter().filter(|(id, _)| !skipped.contains(id)).take(BATCH).collect(),
                Err(e) => return self.fail(e),
            };
            if batch.is_empty() {
                return;
            }
            for (id, path) in batch {
                if self.stop.load(Ordering::SeqCst) || sh.usable().is_err() {
                    return;
                }
                match one(Path::new(&path)) {
                    Ok(got) => {
                        failures = 0;
                        if let Err(e) = sh.records.set_distilled(id, DISTIL_VERSION, &got) {
                            return self.fail(e);
                        }
                    }
                    Err(e) => {
                        failures += 1;
                        skipped.insert(id);
                        self.fail(&e);
                        if failures >= MOST_FAILURES {
                            return;
                        }
                    }
                }
            }
            updated();
        }
    }
}

/// Why a run could not start, as an error for a command.
pub fn need_model(provider: &Option<Arc<dyn Provider>>) -> Result<()> {
    match provider {
        None => Err(Error::Other(crate::t!("library.distilNoModel"))),
        Some(p) if p.style() == Style::Template => Err(Error::Other(crate::t!("library.distilTemplate"))),
        Some(_) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frds_pro_literature::model::Question;

    /// A model answering as told, counting questions.
    struct Told(Vec<&'static str>, Mutex<usize>);
    impl Provider for Told {
        fn id(&self) -> String {
            "told".into()
        }
        fn ask(&self, _: &Question, _: u32) -> Result<String> {
            let mut n = self.1.lock().unwrap();
            *n += 1;
            self.0.get((*n - 1) % self.0.len().max(1)).map(|s| s.to_string()).ok_or_else(|| Error::Other("no answer".into()))
        }
    }

    #[test]
    fn a_pdf_that_cannot_be_read_is_distilled_as_nothing_and_a_failing_model_is_an_error() {
        let told = Told(vec![], Mutex::new(0));
        let d = distil_one(&told, Path::new("/made-up/none.pdf")).unwrap();
        assert_eq!(d, Distilled { model: "told".into(), ..Distilled::default() });
        assert_eq!(*told.1.lock().unwrap(), 0, "nothing asked");
        assert!(need_model(&None).is_err());
        assert!(need_model(&Some(Arc::new(told))).is_ok());
    }

    fn shelf_with(names: &[&str]) -> Arc<Shelf> {
        use crate::store::Pdf;
        let dir = std::env::temp_dir().join(format!("frds-distil-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        crate::own::claim(&dir);
        let sh = Arc::new(Shelf::new(crate::records::Records::in_memory(), crate::lit_index::LitIndex::new(dir.join("index"))));
        let pdfs: Vec<Pdf> = names.iter().map(|n| Pdf { path: format!("/made-up/lit/{n}.pdf"), size: 1, mtime: 1, title: Some(format!("Paper {n} about credit")), ..Default::default() }).collect();
        sh.pass(&pdfs, &["/made-up/lit".into()], None).unwrap();
        sh
    }

    #[test]
    fn a_paper_the_model_fails_on_is_left_for_later_and_the_others_are_distilled() {
        let sh = shelf_with(&["a", "b", "c", "d"]);
        let dl = Distiller::default();
        let one = |p: &Path| if p.to_string_lossy().contains("/b.pdf") { Err(Error::Other("too long".into())) } else { Ok(Distilled { model: "m".into(), ..Distilled::default() }) };
        dl.drain(&sh, &one, &|| {});
        assert_eq!(sh.records.distil_count(DISTIL_VERSION).unwrap(), (3, 4), "the run went past it and ended");
        assert!(dl.error.lock().unwrap().as_deref().is_some_and(|e| e.contains("too long")), "and says why");
        // A model that fails on every paper: the run stops after a few, not one by one through all.
        let sh = shelf_with(&["a", "b", "c", "d", "e", "f"]);
        let asked = std::sync::atomic::AtomicUsize::new(0);
        let dead = |_: &Path| -> Result<Distilled> {
            asked.fetch_add(1, Ordering::SeqCst);
            Err(Error::Other("no server".into()))
        };
        Distiller::default().drain(&sh, &dead, &|| {});
        assert_eq!(asked.load(Ordering::SeqCst), MOST_FAILURES);
    }

    /// Distilling measured through the app's own questions and checks: the excerpts in
    /// `FRDS_DISTIL_EXCERPTS` (JSON lines: excerpt, designs; those listed in `FRDS_DISTIL_PICK`, a
    /// JSON list of line numbers, when given) asked of `FRDS_DISTIL_MODEL` on llama.cpp's
    /// `FRDS_LIT_RUNTIME`, each result written to `FRDS_DISTIL_OUT` with its seconds. Read only.
    #[test]
    #[ignore]
    fn bench_distil() {
        let (Some(src), Some(model), Some(runtime), Some(out)) =
            (std::env::var_os("FRDS_DISTIL_EXCERPTS"), std::env::var_os("FRDS_DISTIL_MODEL"), std::env::var_os("FRDS_LIT_RUNTIME"), std::env::var_os("FRDS_DISTIL_OUT"))
        else {
            return;
        };
        use std::io::Write;
        let provider = crate::model::Local::new(Path::new(&runtime), Path::new(&model));
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(src).unwrap().lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        let pick: Vec<usize> = std::env::var("FRDS_DISTIL_PICK").ok().and_then(|f| serde_json::from_str(&std::fs::read_to_string(f).ok()?).ok()).unwrap_or_else(|| (0..lines.len()).collect());
        let mut w = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
        for (k, i) in pick.iter().enumerate() {
            let x = &lines[*i];
            let excerpt = &d::fit(x["excerpt"].as_str().unwrap_or_default());
            let flagged: Vec<String> = x["designs"].as_array().into_iter().flatten().filter_map(|d| d.as_str()).filter(|d| *d != "fe").map(|d| d::method_of_design(d).to_string()).collect();
            let t = std::time::Instant::now();
            let mut answers: [Option<String>; 3] = Default::default();
            let mut errors = Vec::new();
            for (j, q) in d::questions(excerpt, &flagged).iter().enumerate() {
                match provider.ask(q, ANSWER_TOKENS) {
                    Ok(a) => answers[j] = Some(a),
                    Err(e) => errors.push(e.to_string().chars().take(300).collect::<String>()),
                }
            }
            let got = d::apply(excerpt, [answers[0].as_deref(), answers[1].as_deref(), answers[2].as_deref()], &flagged, &provider.id());
            let line = serde_json::json!({ "gid": format!("p{k:02}"), "secs": t.elapsed().as_secs_f64(), "failed": answers.iter().filter(|a| a.is_none()).count(), "errors": errors, "distilled": got });
            writeln!(w, "{line}").unwrap();
        }
    }
}
