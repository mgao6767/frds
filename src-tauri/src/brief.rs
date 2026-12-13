//! Papers briefed by the model chosen for literature (`frds_pro_literature::brief`), in the
//! background, one at a time: each PDF read whole (or, by a model on this computer, its excerpt),
//! its brief kept with its record and its search entry brought up to date. Stopped and resumed at
//! will; a paper is briefed again only when the template changes.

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

/// One paper briefed: its PDF read, the model asked. A PDF that cannot be read is briefed as
/// nothing (an empty brief, so it is not asked again); a model that cannot answer is an error.
pub fn brief_one(provider: &dyn Provider, path: &Path, instructions: &str) -> Result<Brief> {
    let whole = provider.whole();
    let empty = || Brief { model: provider.id(), whole, ..Brief::default() };
    let Ok(bytes) = std::fs::read(path) else { return Ok(empty()) };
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
    b::parse(&answer, &provider.id(), whole).map_err(Error::Other)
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

    /// Stop after the paper being briefed; the papers asked for are let go too.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.wanted.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }

    /// Brief these papers next, whether they have a brief or not.
    pub fn want(&self, ids: &[i64]) {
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

    /// Brief the papers without a brief, in the background, unless a run is going on.
    /// `updated` is told after each few papers (the search is then brought up to date).
    /// `all`: whether the papers not asked for are briefed too (briefs are on), asked as the
    /// run goes, so a run started for a paper asked for briefs only it while briefs are off.
    pub fn start(self: &Arc<Self>, sh: Arc<Shelf>, provider: Option<Arc<dyn Provider>>, all: impl Fn() -> bool + Send + 'static, updated: impl Fn() + Send + 'static) {
        if let Err(e) = need_model(&provider) {
            self.fail(e);
            return;
        }
        let Some(provider) = provider else { return };
        if self.running.swap(true, Ordering::SeqCst) {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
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
            *me.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            me.running.store(false, Ordering::SeqCst);
            updated();
        });
    }

    /// The papers without a brief, each given to `one`: what it gives kept, a paper it fails on
    /// left for the next run (and said), the run stopped when it fails on several in a row (a
    /// server that died, a key that ran out) or when asked to.
    fn drain(&self, sh: &Shelf, one: &dyn Fn(&Path) -> Result<Brief>, updated: &dyn Fn(), all: &dyn Fn() -> bool) {
        let mut failures = 0;
        let mut skipped: std::collections::HashSet<i64> = std::collections::HashSet::new();
        loop {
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
                        if let Err(e) = sh.records.set_brief(id, BRIEF_VERSION, &got).and_then(|()| sh.records.take_printed(id, &got.paper).map(drop)) {
                            return self.fail(e);
                        }
                    }
                    // The run stopped with the model's server: the paper is left for the next run.
                    Err(_) if self.stop.load(Ordering::SeqCst) => return,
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
    fn a_pdf_that_cannot_be_read_is_briefed_as_nothing_and_a_model_is_needed() {
        let told = Told(vec![], Mutex::new(0));
        let d = brief_one(&told, Path::new("/made-up/none.pdf"), b::INSTRUCTIONS).unwrap();
        assert_eq!(d, Brief { model: "told".into(), whole: true, ..Brief::default() });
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
