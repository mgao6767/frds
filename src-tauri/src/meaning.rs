//! Search by meaning (frds Pro): each paper's title and abstract (or the abstract its card read
//! from the PDF) as a vector from a small embedding model run on this computer with llama.cpp, so a
//! search finds papers that say what was asked in other words. Optional, like the model that checks
//! Literature's findings: off, word search is as it was. The vectors are derived, kept in the app's
//! local data (`literature-vectors.sqlite`) and made again from the records; a search mixes the
//! papers nearest in meaning with the word search's by rank.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use rusqlite::{params, Connection};
use serde::Serialize;

use crate::error::{Error, Result};

/// The embedding model frds downloads when search by meaning is turned on.
pub const MODEL_ID: &str = "nomic-embed-text-v1.5";
pub const MODEL_NAME: &str = "nomic-embed-text v1.5";
pub const MODEL_FILE: &str = "nomic-embed-text-v1.5.Q8_0.gguf";
pub const MODEL_SIZE: u64 = 146_146_432;
pub const MODEL_SHA256: &str = "3e24342164b3d94991ba9692fdc0dd08e3fd7362e0aacc396a9a5c54a544c3b7";
pub const MODEL_LINK: &str = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf";
pub const MODEL_PAGE: &str = "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF";

/// Papers nearest in meaning that a search takes, and how near one must be. Measured with
/// nomic-embed-text v1.5 on 600 public papers (`tests::bench`), each searched for of the abstracts
/// by its title's two longest words: words alone put it in the first ten 73 times in 200, words
/// and meaning at 0.6 130 times, at 0.65 103; a search of one or two words is not much nearer
/// to its paper than to others, so a higher cutoff leaves meaning out of short searches.
const NEAREST: usize = 20;
const NEAR_ENOUGH: f32 = 0.6;
/// Texts embedded at once.
const BATCH: usize = 16;
/// A paper's text is cut here: the title and abstract say what it is about.
const MOST_CHARS: usize = 1600;

/// What asks for vectors: llama.cpp's server on this computer, or (in end-to-end tests of a debug
/// build) a server of the test's own.
pub trait Embed: Send + Sync {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

impl Embed for crate::model::Local {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        crate::model::Local::embed(self, texts)
    }
}

pub struct At(pub String);

impl Embed for At {
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        crate::model::embeddings(&self.0, texts)
    }
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub on: bool,
    /// Turned on, and getting what it needs (llama.cpp, the model) or starting.
    pub starting: bool,
    /// Every paper has its vector.
    pub ready: bool,
    /// What is being downloaded ("runtime" or "model"), how much, of how much.
    pub download: Option<(String, u64, u64)>,
    /// Papers given their vectors in this pass, of how many.
    pub embedding: Option<(usize, usize)>,
    pub error: Option<String>,
    pub model: &'static str,
    pub size: u64,
    pub page: &'static str,
    /// The model is on this computer already (turning on downloads nothing, but llama.cpp if missing).
    pub here: bool,
}

pub struct Meaning {
    db: Mutex<Connection>,
    embedder: Mutex<Option<Arc<dyn Embed>>>,
    /// The vectors, unit length, by paper.
    vectors: RwLock<Vec<(i64, Vec<f32>)>>,
    pub status: Mutex<Status>,
    running: AtomicBool,
    again: AtomicBool,
    /// One start at a time: a second click while the model downloads does nothing.
    pub starting: AtomicBool,
    /// When a search last could not ask the model: searches go by words alone for a while.
    failed_at: Mutex<Option<std::time::Instant>>,
}

/// How long searches leave meaning out after the model failed.
const REST: std::time::Duration = std::time::Duration::from_secs(60);

fn db_err(e: rusqlite::Error) -> Error {
    Error::Other(e.to_string())
}

fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    v
}

fn to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_blob(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn hash(text: &str) -> String {
    ring::digest::digest(&ring::digest::SHA256, text.as_bytes()).as_ref().iter().take(12).map(|b| format!("{b:02x}")).collect()
}

/// A paper's text for its vector: its title, then its abstract, as the model expects a document.
pub fn document(title: Option<&str>, abstract_: Option<&str>) -> Option<String> {
    let t = [title.unwrap_or("").trim(), abstract_.unwrap_or("").trim()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join(". ");
    if t.split_whitespace().count() < 3 {
        return None;
    }
    Some(format!("search_document: {}", t.chars().take(MOST_CHARS).collect::<String>()))
}

impl Meaning {
    pub fn open(file: &Path) -> Result<Meaning> {
        if let Some(dir) = file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        Self::init(Connection::open(crate::own::check(file)?).map_err(db_err)?)
    }

    #[cfg(test)]
    pub fn in_memory() -> Meaning {
        Self::init(Connection::open_in_memory().unwrap()).unwrap()
    }

    fn init(db: Connection) -> Result<Meaning> {
        db.execute_batch("CREATE TABLE IF NOT EXISTS vectors (paper INTEGER PRIMARY KEY, model TEXT NOT NULL, hash TEXT NOT NULL, v BLOB NOT NULL);").map_err(db_err)?;
        let m = Meaning {
            db: Mutex::new(db),
            embedder: Mutex::default(),
            vectors: RwLock::default(),
            status: Mutex::new(Status { model: MODEL_NAME, size: MODEL_SIZE, page: MODEL_PAGE, ..Status::default() }),
            running: AtomicBool::new(false),
            again: AtomicBool::new(false),
            starting: AtomicBool::new(false),
            failed_at: Mutex::new(None),
        };
        m.load()?;
        Ok(m)
    }

    fn load(&self) -> Result<()> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut st = db.prepare("SELECT paper, v FROM vectors WHERE model = ?1").map_err(db_err)?;
        let rows = st.query_map(params![MODEL_ID], |r| Ok((r.get::<_, i64>(0)?, from_blob(&r.get::<_, Vec<u8>>(1)?)))).map_err(db_err)?.filter_map(|r| r.ok()).collect();
        *self.vectors.write().unwrap_or_else(std::sync::PoisonError::into_inner) = rows;
        Ok(())
    }

    fn set(&self, f: impl FnOnce(&mut Status)) {
        f(&mut self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    }

    pub fn status(&self) -> Status {
        self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Use `e` for vectors from now on (search by meaning turned on), or none (off).
    pub fn use_embedder(&self, e: Option<Arc<dyn Embed>>) {
        *self.failed_at.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let on = e.is_some();
        *self.embedder.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = e;
        self.set(|s| {
            s.on = on;
            s.error = None;
            if !on {
                s.ready = false;
                s.embedding = None;
            }
        });
    }

    fn embedder(&self) -> Option<Arc<dyn Embed>> {
        self.embedder.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    /// Give each paper of `docs` (id, text) whose text changed its vector, and drop those of papers
    /// gone. One pass at a time; one asked for meanwhile runs when it ends. `done` hears it end.
    pub fn refresh(self: &Arc<Self>, docs: impl Fn() -> Vec<(i64, String)> + Send + 'static, done: impl Fn() + Send + 'static) {
        if self.embedder().is_none() {
            return;
        }
        if self.running.swap(true, Ordering::SeqCst) {
            self.again.store(true, Ordering::SeqCst);
            return;
        }
        let me = self.clone();
        std::thread::spawn(move || loop {
            loop {
                me.again.store(false, Ordering::SeqCst);
                if let Err(e) = me.pass(&docs()) {
                    me.set(|s| s.error = Some(e.to_string()));
                }
                me.set(|s| s.embedding = None);
                done();
                if !me.again.load(Ordering::SeqCst) {
                    break;
                }
            }
            me.running.store(false, Ordering::SeqCst);
            // Asked between the last check and now: passed again, unless another pass began.
            if !me.again.load(Ordering::SeqCst) || me.running.swap(true, Ordering::SeqCst) {
                break;
            }
        });
    }

    fn pass(&self, docs: &[(i64, String)]) -> Result<()> {
        let Some(e) = self.embedder() else { return Ok(()) };
        let held: HashMap<i64, String> = {
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut st = db.prepare("SELECT paper, hash FROM vectors WHERE model = ?1").map_err(db_err)?;
            let rows = st.query_map(params![MODEL_ID], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))).map_err(db_err)?.filter_map(|r| r.ok()).collect();
            rows
        };
        let wanted: HashMap<i64, &String> = docs.iter().map(|(id, t)| (*id, t)).collect();
        let todo: Vec<(i64, &String, String)> = docs.iter().map(|(id, t)| (*id, t, hash(t))).filter(|(id, _, h)| held.get(id) != Some(h)).collect();
        {
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for id in held.keys().filter(|id| !wanted.contains_key(id)) {
                db.execute("DELETE FROM vectors WHERE paper = ?1", params![id]).map_err(db_err)?;
            }
            db.execute("DELETE FROM vectors WHERE model != ?1", params![MODEL_ID]).map_err(db_err)?;
        }
        let total = todo.len();
        self.set(|s| s.ready = total == 0);
        for (i, chunk) in todo.chunks(BATCH).enumerate() {
            if self.embedder().is_none() {
                return Ok(());
            }
            self.set(|s| s.embedding = Some((i * BATCH, total)));
            let texts: Vec<String> = chunk.iter().map(|c| c.1.clone()).collect();
            let vs = e.embed(&texts)?;
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for ((id, _, h), v) in chunk.iter().zip(vs) {
                db.execute("INSERT OR REPLACE INTO vectors (paper, model, hash, v) VALUES (?1, ?2, ?3, ?4)", params![id, MODEL_ID, h, to_blob(&unit(v))]).map_err(db_err)?;
            }
        }
        self.load()?;
        self.set(|s| {
            s.ready = true;
            s.error = None;
        });
        Ok(())
    }

    /// The papers nearest in meaning to `query`, nearest first, with how near (cosine); none when
    /// search by meaning is off or no paper has its vector yet.
    pub fn nearest(&self, query: &str) -> Result<Vec<(i64, f32)>> {
        let Some(e) = self.embedder() else { return Ok(Vec::new()) };
        if self.vectors.read().unwrap_or_else(std::sync::PoisonError::into_inner).is_empty() {
            return Ok(Vec::new());
        }
        if self.failed_at.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some_and(|t| t.elapsed() < REST) {
            return Ok(Vec::new());
        }
        let all = self.similarities(e.as_ref(), query)?;
        // Working again: what failed is no longer said.
        if self.failed_at.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take().is_some() {
            self.set(|s| s.error = None);
        }
        let mut near: Vec<(i64, f32)> = all.into_iter().filter(|(_, s)| *s >= NEAR_ENOUGH).collect();
        near.truncate(NEAREST);
        Ok(near)
    }

    /// A search could not ask the model: said on the page, the search goes on by words.
    pub fn failed(&self, e: &crate::error::Error) {
        let why = e.to_string();
        *self.failed_at.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(std::time::Instant::now());
        self.set(|s| s.error = Some(why));
    }

    /// Every paper with its cosine to `query`, nearest first.
    fn similarities(&self, e: &dyn Embed, query: &str) -> Result<Vec<(i64, f32)>> {
        let q = unit(e.embed(&[format!("search_query: {query}")])?.pop().unwrap_or_default());
        let vs = self.vectors.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut all: Vec<(i64, f32)> = vs.iter().filter(|(_, v)| v.len() == q.len()).map(|(id, v)| (*id, v.iter().zip(&q).map(|(a, b)| a * b).sum())).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(all)
    }
}

/// Whether a search is words a reader typed, to be met in meaning too; one with fields, phrases or
/// operators (`author:`, "a phrase", -word) asks for exactly that.
pub fn plain(query: &str) -> bool {
    !query.contains(':') && !query.contains('"') && !query.split_whitespace().any(|w| w.starts_with('-') || w == "OR" || w == "AND")
}

/// The word search's hits and the papers nearest in meaning, as one list by rank (reciprocal rank
/// fusion): a paper both find comes first. Each id with whether only its meaning matched.
/// Words and meaning count alike, rank for rank; at the same score, a paper with the words typed
/// comes before one that only means them.
pub fn fuse(words: &[i64], meaning: &[i64]) -> Vec<(i64, bool)> {
    fuse_weighted(words, meaning, 1.0)
}

fn fuse_weighted(words: &[i64], meaning: &[i64], weight: f64) -> Vec<(i64, bool)> {
    let mut score: HashMap<i64, f64> = HashMap::new();
    for (r, id) in words.iter().enumerate() {
        *score.entry(*id).or_default() += 1.0 / (60.0 + r as f64);
    }
    for (r, id) in meaning.iter().enumerate() {
        *score.entry(*id).or_default() += weight / (60.0 + r as f64);
    }
    let by_words: std::collections::HashSet<i64> = words.iter().copied().collect();
    let mut out: Vec<(i64, f64)> = score.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then(by_words.contains(&b.0).cmp(&by_words.contains(&a.0))).then(a.0.cmp(&b.0)));
    out.into_iter().map(|(id, _)| (id, !by_words.contains(&id))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vectors by concept: words of one meaning point the same way.
    struct Concepts;

    impl Embed for Concepts {
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let groups = [&["cash", "liquidity", "saving"][..], &["merger", "mergers", "takeover", "takeovers", "acquisition"], &["bank", "lending", "credit"]];
            Ok(texts
                .iter()
                .map(|t| {
                    let t = t.to_lowercase();
                    groups.iter().map(|g| g.iter().filter(|w| t.split(|c: char| !c.is_alphanumeric()).any(|x| x == **w)).count() as f32 + 0.01).collect()
                })
                .collect())
        }
    }

    #[test]
    fn papers_are_found_by_what_they_mean_and_vectors_follow_the_records() {
        let m = Arc::new(Meaning::in_memory());
        assert!(m.nearest("takeovers").unwrap().is_empty(), "off: nothing");
        m.use_embedder(Some(Arc::new(Concepts)));
        let docs = vec![(1, document(Some("Merger waves and credit"), Some("Deals follow the supply of credit to buyers.")).unwrap()), (2, document(Some("Cash holdings"), Some("Firms keep liquidity when banks lend less.")).unwrap())];
        m.pass(&docs).unwrap();
        assert!(m.status().ready);
        let near = m.nearest("takeovers").unwrap();
        assert_eq!(near.first().map(|x| x.0), Some(1), "{near:?}");
        // A paper gone loses its vector; one unchanged is not asked again.
        m.pass(&docs[..1]).unwrap();
        assert_eq!(m.vectors.read().unwrap().len(), 1);
        m.use_embedder(None);
        assert!(m.nearest("takeovers").unwrap().is_empty());
    }

    #[test]
    fn a_search_mixes_both_by_rank_and_fields_ask_for_words_only() {
        assert_eq!(fuse(&[1, 2], &[3, 1]), vec![(1, false), (3, true), (2, false)], "found by both first, then by rank");
        assert_eq!(fuse(&[9], &[3]), vec![(9, false), (3, true)], "at the same rank, words first, whatever the ids");
        assert_eq!(fuse(&[], &[3, 1]), vec![(3, true), (1, true)]);
        assert!(plain("bank lending to small firms"));
        assert!(!plain("author:smith") && !plain("\"a phrase\"") && !plain("cash -bank"));
        assert!(document(Some("A"), None).is_none(), "too little to mean anything");
    }

    /// Whether meaning helps, measured on public papers (phds.io's export, a .bib with abstracts):
    /// each title asked, of the abstracts alone, and whether its paper comes in the first ten, by
    /// words as the library searches and by words and meaning. Needs llama.cpp and the model in
    /// frds's local folder: `FRDS_MEANING_BENCH=<.bib> FRDS_LOCAL=<folder> cargo test --release
    /// --lib meaning::tests::bench -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench() {
        let (Ok(bib), Ok(local)) = (std::env::var("FRDS_MEANING_BENCH"), std::env::var("FRDS_LOCAL")) else { return };
        let local = std::path::PathBuf::from(local);
        let runtime = crate::runtime::installed(&local).expect("llama.cpp in the local folder");
        let model = local.join("models").join(MODEL_FILE);
        let entries: Vec<_> = frds_pro_literature::library::read_bibtex(&std::fs::read_to_string(bib).unwrap())
            .0
            .into_iter()
            .filter(|e| e.reference.title.is_some() && e.reference.abstract_.as_deref().is_some_and(|a| a.split_whitespace().count() > 40))
            .take(600)
            .collect();
        let dir = std::env::temp_dir().join(format!("frds-meaning-bench-{}", std::process::id()));
        crate::own::claim(&dir);
        let index = crate::lit_index::LitIndex::new(dir.join("index"));
        let papers: Vec<_> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let p = crate::records::Paper {
                    id: i as i64,
                    reference: frds_pro_literature::library::Ref { abstract_: e.reference.abstract_.clone(), ..Default::default() },
                    doi_checked: false,
                    edited: vec![],
                    source: "bib".into(),
                    added: 0,
                    copies: vec![],
                    tags: vec![],
                    lists: vec![],
                    has_note: false,
                    lookup: None,
                };
                (p, crate::lit_index::Extra::default())
            })
            .collect();
        index.update(&papers, &[]).unwrap();
        let m = Meaning::in_memory();
        m.use_embedder(Some(Arc::new(crate::model::Local::embedder(&runtime, &model))));
        let start = std::time::Instant::now();
        m.pass(&entries.iter().enumerate().filter_map(|(i, e)| document(None, e.reference.abstract_.as_deref()).map(|d| (i as i64, d))).collect::<Vec<_>>()).unwrap();
        let took = start.elapsed();
        let short = |t: &str| t.split_whitespace().take(5).collect::<Vec<_>>().join(" ");
        // A researcher's search: the title's longest words, as one would pick the words that matter.
        let longest = |n: usize| {
            move |t: &str| {
                let mut w: Vec<&str> = t.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 3).collect();
                w.sort_by_key(|w| std::cmp::Reverse(w.len()));
                w.truncate(n);
                w.join(" ")
            }
        };
        let (two, one) = (longest(2), longest(1));
        for (name, ask) in [("whole title", &(|t: &str| t.to_string()) as &dyn Fn(&str) -> String), ("first five words", &short), ("its two longest words", &two), ("its longest word", &one)] {
            let (mut words, mut both, mut added) = (0, 0, 0);
            let (mut target, mut tenth) = (Vec::new(), Vec::new());
            let mut above = [(0usize, 0usize); 5];
            let grid = [(0.55f32, 1.0f64), (0.6, 1.0), (0.65, 1.0), (0.55, 0.5), (0.6, 0.5), (0.65, 0.5)];
            let mut gridded = [(0usize, 0usize); 6];
            let e = m.embedder().unwrap();
            for (i, en) in entries.iter().enumerate().take(200) {
                let q = ask(en.reference.title.as_deref().unwrap()).replace([':', '"', '-'], " ");
                let w: Vec<i64> = index.search(&q, 2000).unwrap().into_iter().map(|h| h.id).collect();
                let n: Vec<i64> = m.nearest(&q).unwrap().into_iter().map(|x| x.0).collect();
                words += w.iter().take(10).any(|x| *x == i as i64) as usize;
                let fused = fuse(&w, &n);
                both += fused.iter().take(10).any(|x| x.0 == i as i64) as usize;
                added += fused.iter().filter(|x| x.1).count();
                let sims = m.similarities(e.as_ref(), &q).unwrap();
                let t = sims.iter().find(|x| x.0 == i as i64).map(|x| x.1).unwrap_or(0.0);
                for (k, c) in [0.55f32, 0.6, 0.65, 0.7, 0.75].iter().enumerate() {
                    above[k].0 += (t >= *c) as usize;
                    above[k].1 += sims.iter().filter(|x| x.0 != i as i64 && x.1 >= *c).count();
                }
                target.push(t);
                for (k, (c, wt)) in grid.iter().enumerate() {
                    let n: Vec<i64> = sims.iter().filter(|x| x.1 >= *c).take(20).map(|x| x.0).collect();
                    let f = fuse_weighted(&w, &n, *wt);
                    gridded[k].0 += f.iter().take(10).any(|x| x.0 == i as i64) as usize;
                    gridded[k].1 += f.iter().take(10).filter(|x| x.1 && x.0 != i as i64).count();
                }
                tenth.push(sims.iter().filter(|x| x.0 != i as i64).nth(9).map(|x| x.1).unwrap_or(0.0));
            }
            let mid = |v: &mut Vec<f32>| {
                v.sort_by(f32::total_cmp);
                v[v.len() / 2]
            };
            println!(
                "{} papers, 200 asked by {name}: in the first ten by words {words}, by words and meaning {both}; papers added by meaning a search {:.1}; cosine of the paper asked for (median) {:.2}, of the tenth nearest other {:.2}",
                entries.len(),
                added as f32 / 200.0,
                mid(&mut target),
                mid(&mut tenth)
            );
            for (k, c) in [0.55f32, 0.6, 0.65, 0.7, 0.75].iter().enumerate() {
                println!("  at {c}: the paper asked for passes in {} of 200; others passing a search {:.1}", above[k].0, above[k].1 as f32 / 200.0);
            }
            for (k, (c, wt)) in grid.iter().enumerate() {
                println!("  cutoff {c} weight {wt}: in the first ten {}; other papers by meaning only in the first ten {:.1}", gridded[k].0, gridded[k].1 as f32 / 200.0);
            }
        }
        println!("vectors for {} abstracts in {:.1} s", entries.len(), took.as_secs_f32());
        let _ = crate::own::remove_dir_all(&dir);
    }

    /// llama.cpp's server as search by meaning starts it, on any GGUF model at hand: a full batch of
    /// long texts gets a vector each. `FRDS_EMBED_SMOKE=<model.gguf> FRDS_LOCAL=<folder>`.
    #[test]
    #[ignore]
    fn smoke() {
        let (Ok(model), Ok(local)) = (std::env::var("FRDS_EMBED_SMOKE"), std::env::var("FRDS_LOCAL")) else { return };
        let runtime = crate::runtime::installed(std::path::Path::new(&local)).expect("llama.cpp in the local folder");
        let e = crate::model::Local::embedder(&runtime, std::path::Path::new(&model));
        let long = "search_document: Banks lend less to small firms in downturns, and the firms hold more cash. ".repeat(20);
        let texts: Vec<String> = (0..BATCH).map(|i| format!("{i} {}", &long[..MOST_CHARS.min(long.len())])).collect();
        let vs = e.embed(&texts).unwrap();
        assert_eq!(vs.len(), BATCH);
        assert!(vs.iter().all(|v| v.len() > 100 && v.len() == vs[0].len()), "{}", vs[0].len());
        println!("{} vectors of {} numbers", vs.len(), vs[0].len());
    }
}
