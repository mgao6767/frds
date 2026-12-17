//! Papers briefed by the model chosen for literature (`frds_pro_literature::brief`), in the
//! background, one at a time: each PDF read whole (or, by a model on this computer, its excerpt),
//! its brief kept with its record and its search entry brought up to date. Stopped and resumed at
//! will; a paper is briefed again only when the template changes.

use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use frds_pro_literature::brief::{self as b, Brief, BRIEF_TOKENS, BRIEF_VERSION, LOCAL_BRIEF_TOKENS};
use frds_pro_literature::model::Style;
use serde::Serialize;

use crate::error::{Error, Result};
use crate::model::Provider;
use crate::shelf::Shelf;

/// Papers the model fails on in a row before the run stops (a server that died, a key that ran out).
const MOST_FAILURES: usize = 3;
/// Papers failing each for itself (an answer not a brief, a paper too long) in a row before the
/// run stops all the same: so many is the model or its settings, not the papers.
const MOST_PAPER_FAILURES: usize = 10;
/// Papers briefed between updates of the search.
const BATCH: usize = 3;
/// Too few words to brief: a scan, or a PDF whose text could not be read.
const FEWEST_WORDS: usize = 30;

#[derive(Default)]
pub struct Briefer {
    running: AtomicBool,
    stop: AtomicBool,
    /// Why the last run stopped short.
    error: Mutex<Option<String>>,
    /// The model of the run going on.
    model: Mutex<Option<String>>,
    /// Papers the user asked to have briefed now, briefed or not: before any other.
    wanted: Mutex<std::collections::VecDeque<i64>>,
    /// Papers the model (by its id) failed on for themselves in this session: passed over by later
    /// runs, so they do not hold up the papers after them, until asked for or the model changes.
    passed: Mutex<(String, HashSet<i64>)>,
    /// A run asked for while one stopped winds down: started when it has.
    next: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub on: bool,
    pub running: bool,
    /// Papers with a PDF here briefed, of how many.
    pub done: usize,
    pub total: usize,
    pub model: Option<String>,
    pub error: Option<String>,
}

/// The most a brief may run to: a local model is stopped sooner, as one repeating itself would
/// otherwise write for many minutes.
fn tokens(provider: &dyn Provider) -> u32 {
    if provider.id().starts_with("local:") {
        LOCAL_BRIEF_TOKENS
    } else {
        BRIEF_TOKENS
    }
}

/// The library's setting: the user's own instructions to the model, in place of [`b::INSTRUCTIONS`].
pub const INSTRUCTIONS: &str = "brief.instructions";

/// One paper briefed: its PDF read, the model asked. A PDF that cannot be read now (moved, on a
/// drive unplugged, locked) is an error, tried again later; one read but with too little text
/// (a scan) or not a PDF is briefed as nothing (an empty brief, so it is not asked again); a
/// model that cannot answer is an error.
pub fn brief_one(provider: &dyn Provider, path: &Path, instructions: &str) -> Result<Brief> {
    let whole = provider.whole();
    let empty = || Brief { model: provider.id(), whole, ..Brief::default() };
    // The library's note that a copy is on disk can be older than the cloud freeing it: asked again here.
    if crate::cloud::is_online_only(path) {
        return Err(Error::CloudOnly(path.display().to_string()));
    }
    let bytes = std::fs::read(path)?;
    let Ok(pages) = frds_pro_literature::text::read_pdf(&bytes, frds_pro_literature::MOST_PAGES) else { return Ok(empty()) };
    let paper = frds_pro_literature::structure::structure(&pages);
    let text = if whole { b::paper_text(&pages, &paper) } else { b::excerpt(&paper) };
    let text = if whole && provider.id().starts_with("local:") { b::shorten(&text, b::MOST_LOCAL_PAPER_CHARS).to_string() } else { text };
    if text.split_whitespace().count() < FEWEST_WORDS {
        return Ok(empty());
    }
    // The rules' reading of the data it uses, for the model to check.
    let named: Vec<String> = frds_pro_literature::findings::findings(&paper).databases.into_iter().filter(|d| d.use_ == frds_pro_literature::findings::Use::Used).map(|d| d.name).collect();
    let answer = provider.ask(&b::question(&text, whole, &named, instructions), tokens(provider))?;
    b::parse(&answer, &provider.id(), whole).map_err(Error::Paper)
}

impl Briefer {
    pub fn status(&self, sh: &Shelf, on: bool) -> Status {
        let (done, total) = sh.records.brief_count(BRIEF_VERSION).unwrap_or((0, 0));
        Status {
            on,
            running: self.running.load(Ordering::SeqCst),
            done,
            total,
            model: self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
            error: self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
        }
    }

    /// Stop after the paper being briefed; the papers asked for, and a run asked for meanwhile,
    /// are let go too.
    pub fn stop(&self) {
        self.next.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        self.stop.store(true, Ordering::SeqCst);
        self.wanted.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }

    /// Brief these papers next, whether they have a brief or not.
    pub fn want(&self, ids: &[i64]) {
        self.passed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).1.retain(|id| !ids.contains(id));
        let mut w = self.wanted.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for id in ids {
            if !w.contains(id) {
                w.push_back(*id);
            }
        }
    }

    fn next_wanted(&self) -> Option<i64> {
        self.wanted.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front()
    }

    pub fn running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    fn fail(&self, e: impl std::fmt::Display) {
        *self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e.to_string());
    }

    /// Brief the papers without a brief, in the background, unless a run is going on; asked while
    /// a stopped run winds down, once it has.
    /// `updated` is told after each few papers (the search is then brought up to date).
    /// `all`: whether the papers not asked for are briefed too (briefs are on), asked as the
    /// run goes, so a run started for a paper asked for briefs only it while briefs are off.
    pub fn start(self: &Arc<Self>, sh: Arc<Shelf>, provider: Option<Arc<dyn Provider>>, all: impl Fn() -> bool + Send + 'static, updated: impl Fn() + Send + 'static) {
        if let Err(e) = need_model(&provider) {
            self.fail(e);
            return;
        }
        let Some(provider) = provider else { return };
        {
            let mut next = self.next.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.running.load(Ordering::SeqCst) {
                // Stopped (briefs turned off and on, say): the new run follows, with what it was given.
                if self.stop.load(Ordering::SeqCst) {
                    let me = self.clone();
                    *next = Some(Box::new(move || me.start(sh, Some(provider), all, updated)));
                }
                return;
            }
            self.running.store(true, Ordering::SeqCst);
        }
        self.stop.store(false, Ordering::SeqCst);
        {
            // Another model: the papers passed over are tried by it.
            let mut passed = self.passed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if passed.0 != provider.id() {
                *passed = (provider.id(), HashSet::new());
            }
        }
        *self.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(provider.id());
        updated();
        let me = self.clone();
        // The user's own instructions, if they wrote them, for the whole run.
        let instructions = sh.records.setting(INSTRUCTIONS).unwrap_or_else(|| b::INSTRUCTIONS.to_string());
        std::thread::spawn(move || {
            loop {
                me.drain(&sh, &|path| brief_one(provider.as_ref(), path, &instructions), &updated, &all);
                // A paper asked for as the run was ending is not left waiting for the next.
                if me.stop.load(Ordering::SeqCst) || me.wanted.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_empty() {
                    break;
                }
            }
            me.finish(&updated);
        });
    }

    /// A run ended: said, and a run asked for as it wound down started.
    fn finish(&self, updated: &dyn Fn()) {
        *self.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        self.running.store(false, Ordering::SeqCst);
        updated();
        let next = self.next.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        if let Some(start) = next {
            start();
        }
    }

    /// The papers without a brief, each given to `one`: what it gives kept, a paper it fails on
    /// left for the next run (and said), the run stopped when it fails on several in a row (a
    /// server that died, a key that ran out) or when asked to. A paper failing for itself (an
    /// answer that is not a brief) or whose PDF cannot be read now does not count toward the stop;
    /// the first is passed over by later runs too.
    fn drain(&self, sh: &Shelf, one: &dyn Fn(&Path) -> Result<Brief>, updated: &dyn Fn(), all: &dyn Fn() -> bool) {
        let mut failures = 0;
        let mut own_failures = 0;
        let mut skipped: HashSet<i64> = self.passed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).1.clone();
        loop {
            // Stopped: papers asked for since are left for the run that follows, not taken and dropped.
            if self.stop.load(Ordering::SeqCst) {
                return;
            }
            // The papers asked for first, then (briefs on) those without a brief.
            let mut batch: Vec<(i64, String)> = Vec::new();
            while let Some(id) = self.next_wanted() {
                if let Ok(Some(path)) = sh.records.copy_of(id) {
                    batch.push((id, path));
                }
            }
            if batch.is_empty() && all() {
                batch = match sh.records.to_brief(BRIEF_VERSION, BATCH + skipped.len()) {
                    Ok(b) => b.into_iter().filter(|(id, _)| !skipped.contains(id)).take(BATCH).collect(),
                    Err(e) => return self.fail(e),
                };
            }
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
                        own_failures = 0;
                        if let Err(e) = sh.records.set_brief(id, BRIEF_VERSION, &got).and_then(|()| sh.records.take_printed(id, &got.paper).map(drop)) {
                            return self.fail(e);
                        }
                    }
                    // The run stopped with the model's server: the paper is left for the next run.
                    Err(_) if self.stop.load(Ordering::SeqCst) => return,
                    // The PDF cannot be read now (or is only in the cloud): tried again by the next run.
                    Err(e @ (Error::Io(_) | Error::CloudOnly(_))) => {
                        skipped.insert(id);
                        self.fail(&e);
                    }
                    Err(e @ Error::Paper(_)) => {
                        own_failures += 1;
                        skipped.insert(id);
                        self.passed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).1.insert(id);
                        self.fail(&e);
                        if own_failures >= MOST_PAPER_FAILURES {
                            return;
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
        None => Err(Error::Other(crate::t!("library.briefNoModel"))),
        Some(p) if p.style() == Style::Template => Err(Error::Other(crate::t!("library.briefTemplate"))),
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
    fn a_pdf_not_there_now_is_tried_again_one_that_is_no_pdf_is_briefed_as_nothing_and_a_model_is_needed() {
        let told = Told(vec![], Mutex::new(0));
        // Moved, or on a drive unplugged: an error, so the paper is briefed when it is back.
        assert!(matches!(brief_one(&told, Path::new("/made-up/none.pdf"), b::INSTRUCTIONS), Err(Error::Io(_))));
        // Read, but no text to brief: an empty brief, not asked again.
        let dir = std::env::temp_dir().join(format!("frds-brief-read-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        let junk = dir.join("junk.pdf");
        std::fs::write(&junk, b"not a pdf at all").unwrap();
        let d = brief_one(&told, &junk, b::INSTRUCTIONS).unwrap();
        assert_eq!(d, Brief { model: "told".into(), whole: true, ..Brief::default() });
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(*told.1.lock().unwrap(), 0, "nothing asked");
        assert!(need_model(&None).is_err());
        assert!(need_model(&Some(Arc::new(told))).is_ok());
    }

    fn shelf_with(names: &[&str]) -> Arc<Shelf> {
        use crate::store::Pdf;
        let dir = std::env::temp_dir().join(format!("frds-brief-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        crate::own::claim(&dir);
        let sh = Arc::new(Shelf::new(crate::records::Records::in_memory(), crate::lit_index::LitIndex::new(dir.join("index"))));
        let pdfs: Vec<Pdf> = names.iter().map(|n| Pdf { path: format!("/made-up/lit/{n}.pdf"), size: 1, mtime: 1, title: Some(format!("Paper {n} about credit")), ..Default::default() }).collect();
        sh.pass(&pdfs, &["/made-up/lit".into()], None).unwrap();
        sh
    }

    #[test]
    fn a_paper_the_model_fails_on_is_left_for_later_and_the_others_are_briefed() {
        let sh = shelf_with(&["a", "b", "c", "d"]);
        let br = Briefer::default();
        let one = |p: &Path| if p.to_string_lossy().contains("/b.pdf") { Err(Error::Other("too long".into())) } else { Ok(Brief { tldr: "t".into(), model: "m".into(), ..Brief::default() }) };
        br.drain(&sh, &one, &|| {}, &|| true);
        assert_eq!(sh.records.brief_count(BRIEF_VERSION).unwrap(), (3, 4), "the run went past it and ended");
        assert!(br.error.lock().unwrap().as_deref().is_some_and(|e| e.contains("too long")), "and says why");
        // A model that fails on every paper: the run stops after a few, not one by one through all.
        let sh = shelf_with(&["a", "b", "c", "d", "e", "f"]);
        let asked = std::sync::atomic::AtomicUsize::new(0);
        let dead = |_: &Path| -> Result<Brief> {
            asked.fetch_add(1, Ordering::SeqCst);
            Err(Error::Other("no server".into()))
        };
        Briefer::default().drain(&sh, &dead, &|| {}, &|| true);
        assert_eq!(asked.load(Ordering::SeqCst), MOST_FAILURES);
    }

    #[test]
    fn papers_failing_each_for_itself_or_not_readable_now_do_not_hold_up_the_rest() {
        let sh = shelf_with(&["a", "b", "c", "d", "e", "f", "g"]);
        let br = Briefer::default();
        let asked = Mutex::new(Vec::new());
        // Three answers that are never a brief, then three PDFs not there now, then a good paper.
        let one = |p: &Path| -> Result<Brief> {
            let p = p.to_string_lossy().into_owned();
            asked.lock().unwrap().push(p.clone());
            if ["/a.pdf", "/b.pdf", "/c.pdf"].iter().any(|x| p.ends_with(x)) {
                Err(Error::Paper("the model's answer is not a brief".into()))
            } else if ["/d.pdf", "/e.pdf", "/f.pdf"].iter().any(|x| p.ends_with(x)) {
                Err(Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "not there")))
            } else {
                Ok(Brief { tldr: "t".into(), model: "m".into(), ..Brief::default() })
            }
        };
        br.drain(&sh, &one, &|| {}, &|| true);
        assert_eq!(sh.records.brief_count(BRIEF_VERSION).unwrap(), (1, 7), "the paper after them is briefed");
        assert_eq!(asked.lock().unwrap().len(), 7);
        // The next run passes over the papers that failed for themselves, and tries the PDFs again.
        asked.lock().unwrap().clear();
        br.drain(&sh, &one, &|| {}, &|| true);
        let again = asked.lock().unwrap().clone();
        assert_eq!(again.len(), 3, "{again:?}");
        assert!(again.iter().all(|p| ["/d.pdf", "/e.pdf", "/f.pdf"].iter().any(|x| p.ends_with(x))), "{again:?}");
        // Asked for by the user: tried again.
        let a = sh.records.to_brief(BRIEF_VERSION, 10).unwrap()[0].0;
        br.want(&[a]);
        asked.lock().unwrap().clear();
        br.drain(&sh, &one, &|| {}, &|| false);
        assert!(asked.lock().unwrap()[0].ends_with("/a.pdf"));
    }

    #[test]
    fn a_run_asked_for_while_a_stopped_one_winds_down_starts_when_it_has() {
        let sh = shelf_with(&["a"]);
        let br = Arc::new(Briefer::default());
        let id = sh.records.to_brief(BRIEF_VERSION, 10).unwrap()[0].0;
        // A run stopped, its paper not yet let go.
        br.running.store(true, Ordering::SeqCst);
        br.stop.store(true, Ordering::SeqCst);
        br.want(&[id]);
        let told: Arc<dyn Provider> = Arc::new(Told(vec![], Mutex::new(0)));
        br.start(sh.clone(), Some(told), || false, || {});
        assert!(br.stop.load(Ordering::SeqCst), "the stopped run is not revived");
        // Winding down, it takes no paper asked for since.
        br.drain(&sh, &|_| panic!("asked after the stop"), &|| {}, &|| true);
        assert_eq!(br.wanted.lock().unwrap().len(), 1);
        // It ends: the run asked for starts, and briefs the paper asked for (its PDF is made up, so it fails).
        br.finish(&|| {});
        let t = std::time::Instant::now();
        while br.running() && t.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(!br.running());
        assert!(br.wanted.lock().unwrap().is_empty(), "the paper asked for was taken");
        assert!(br.error.lock().unwrap().is_some(), "and tried");
    }

    #[test]
    fn a_paper_asked_for_is_briefed_now_with_briefs_off_or_a_brief_already_and_no_other() {
        let sh = shelf_with(&["a", "b", "c"]);
        let br = Briefer::default();
        let asked = Mutex::new(Vec::new());
        let one = |p: &Path| -> Result<Brief> {
            asked.lock().unwrap().push(p.to_string_lossy().into_owned());
            Ok(Brief { tldr: "t".into(), model: "m".into(), ..Brief::default() })
        };
        let ids: Vec<i64> = sh.records.to_brief(BRIEF_VERSION, 10).unwrap().into_iter().map(|x| x.0).collect();
        // Briefs off: only the paper asked for.
        br.want(&[ids[1]]);
        br.drain(&sh, &one, &|| {}, &|| false);
        assert_eq!(asked.lock().unwrap().len(), 1);
        assert!(asked.lock().unwrap()[0].contains("/b.pdf"));
        // Asked again with a brief already: written again.
        br.want(&[ids[1]]);
        br.drain(&sh, &one, &|| {}, &|| false);
        assert_eq!(asked.lock().unwrap().len(), 2, "briefed again");
        assert_eq!(sh.records.brief_count(BRIEF_VERSION).unwrap(), (1, 3));
    }

    #[test]
    fn a_paper_cut_off_by_briefs_turned_off_is_no_failure_and_the_run_ends() {
        let sh = shelf_with(&["a", "b", "c"]);
        let br = Briefer::default();
        let asked = std::sync::atomic::AtomicUsize::new(0);
        // Briefs turned off while the first paper is read: its server stopped under it.
        let cut = |_: &Path| -> Result<Brief> {
            asked.fetch_add(1, Ordering::SeqCst);
            br.stop();
            Err(Error::Other("the model could not be reached".into()))
        };
        br.drain(&sh, &cut, &|| {}, &|| true);
        assert_eq!(asked.load(Ordering::SeqCst), 1, "no paper asked after");
        assert!(br.error.lock().unwrap().is_none(), "and nothing said to have gone wrong");
        assert_eq!(sh.records.brief_count(BRIEF_VERSION).unwrap(), (0, 3), "the paper left for the next run");
    }

    /// Briefs written through the app's own question and reading: the papers in
    /// `FRDS_BRIEF_PAPERS` (JSON lines with `file`, `text` and `excerpt`, as `dump_papers` writes
    /// them) asked of a hosted Anthropic model (`FRDS_BRIEF_ANTHROPIC`: a file holding the key;
    /// `FRDS_BRIEF_MODEL`: the model) or, with `FRDS_LIT_RUNTIME` and a GGUF `FRDS_BRIEF_MODEL`,
    /// a model on this computer, or with `FRDS_BRIEF_OPENAI` an OpenAI-compatible server started by
    /// hand (`FRDS_BRIEF_EXCERPT` to send it the excerpt, not the paper); each brief written to
    /// `FRDS_BRIEF_OUT` with its seconds.
    #[test]
    #[ignore]
    fn bench_brief() {
        let (Some(src), Some(model), Some(out)) = (std::env::var_os("FRDS_BRIEF_PAPERS"), std::env::var("FRDS_BRIEF_MODEL").ok(), std::env::var_os("FRDS_BRIEF_OUT")) else {
            return;
        };
        use std::io::Write;
        let provider: Box<dyn Provider> = match (std::env::var_os("FRDS_BRIEF_ANTHROPIC"), std::env::var_os("FRDS_LIT_RUNTIME")) {
            // A server started by hand (llama.cpp with its own settings), asked as any OpenAI-compatible one.
            _ if std::env::var("FRDS_BRIEF_OPENAI").is_ok() => Box::new(crate::model::Hosted {
                kind: crate::model::Kind::OpenAi,
                endpoint: std::env::var("FRDS_BRIEF_OPENAI").unwrap(),
                model,
                key: "none".into(),
            }),
            (Some(key), _) => Box::new(crate::model::Hosted {
                kind: crate::model::Kind::Anthropic,
                endpoint: crate::model::ANTHROPIC_ENDPOINT.into(),
                model,
                key: std::fs::read_to_string(key).unwrap().trim().to_string(),
            }),
            // `FRDS_BRIEF_ARGS`: the server's settings to measure, in place of frds's.
            (None, Some(runtime)) => match std::env::var("FRDS_BRIEF_ARGS") {
                Ok(args) => Box::new(crate::model::Local::tuned(Path::new(&runtime), Path::new(&model), &args.split_whitespace().collect::<Vec<_>>(), crate::model::mixture(Path::new(&model)))),
                Err(_) => Box::new(crate::model::Local::new(Path::new(&runtime), Path::new(&model))),
            },
            _ => return,
        };
        let whole = provider.whole() && std::env::var_os("FRDS_BRIEF_EXCERPT").is_none();
        let mut w = std::fs::OpenOptions::new().create(true).append(true).open(out).unwrap();
        for l in std::fs::read_to_string(src).unwrap().lines() {
            let x: serde_json::Value = serde_json::from_str(l).unwrap();
            let text = if whole { x["text"].as_str().unwrap_or_default().to_string() } else { b::fit(x["excerpt"].as_str().unwrap_or_default()) };
            let t = std::time::Instant::now();
            let got = provider.ask(&b::question(&text, whole, &[], b::INSTRUCTIONS), tokens(provider.as_ref())).map_err(|e| e.to_string()).and_then(|a| b::parse(&a, &provider.id(), whole));
            let line = match got {
                Ok(brief) => serde_json::json!({ "file": x["file"], "secs": t.elapsed().as_secs_f64(), "brief": brief }),
                Err(e) => serde_json::json!({ "file": x["file"], "secs": t.elapsed().as_secs_f64(), "error": e.chars().take(300).collect::<String>() }),
            };
            writeln!(w, "{line}").unwrap();
        }
    }
}
