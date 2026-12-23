//! Looking papers up, when the user asks: phds.io, Crossref and (with the
//! user's own key) OpenAlex, for a paper's DOI, its published details and its
//! abstract. Only a DOI, or a title with the first author's family name, is
//! sent; never a PDF or its text. One request a second, papers one after
//! another; a paper found surely is filled in (never over what the user
//! typed), one found likely is offered to confirm, and one not found is kept
//! as not found so it is not asked again unless the user asks.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use frds_pro_literature::library::{Agreement, Ref};
use frds_pro_literature::lookup;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::records::Records;

/// The time between two requests.
const PACE: Duration = Duration::from_millis(1000);

/// Where lookups go and with what, as the user set them.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub phds: bool,
    pub crossref: bool,
    /// OpenAlex, used only with the user's own key.
    pub openalex_key: Option<String>,
    /// The user's email, sent to Crossref only when given (its "polite" pool).
    pub email: Option<String>,
    /// Each paper's publication details found by itself, in the background (on unless turned off).
    #[serde(default = "yes")]
    pub auto: bool,
}

fn yes() -> bool {
    true
}

impl Default for Settings {
    fn default() -> Self {
        Settings { phds: true, crossref: true, openalex_key: None, email: None, auto: true }
    }
}

impl Settings {
    pub fn load(r: &Records) -> Settings {
        r.setting("lookup").and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }

    pub fn save(&self, r: &Records) -> Result<()> {
        let clean = Settings {
            email: self.email.as_deref().map(str::trim).filter(|e| e.contains('@')).map(str::to_string),
            openalex_key: self.openalex_key.as_deref().map(str::trim).filter(|k| !k.is_empty()).map(str::to_string),
            ..self.clone()
        };
        r.set_setting("lookup", Some(&serde_json::to_string(&clean).unwrap_or_default()))
    }

    /// The services a lookup may ask, by name, for the page to say before asking.
    pub fn services(&self) -> Vec<&'static str> {
        let mut v = Vec::new();
        if self.phds {
            v.push("phds.io");
        }
        if self.crossref {
            v.push("Crossref");
        }
        if self.openalex_key.is_some() {
            v.push("OpenAlex");
        }
        v
    }
}

/// Asks a service for JSON. The app's asks over the network; tests answer from what they hold.
pub trait Ask {
    fn get(&self, url: &str, query: &[(&str, &str)]) -> Result<Value>;
    /// The services left out of this run for asking to slow down.
    fn busy(&self) -> Vec<String> {
        Vec::new()
    }
}

/// The longest a lookup waits when a service asks it to slow down.
const MOST_WAIT: u64 = 30;

fn host(url: &str) -> String {
    url.split("://").nth(1).unwrap_or(url).split(['/', '?']).next().unwrap_or("").to_string()
}

pub struct Http {
    agent: ureq::Agent,
    user_agent: String,
    /// Set when the run is stopped: a wait ends at once.
    stop: Arc<AtomicBool>,
    /// Services that asked to slow down twice: not asked again in this run.
    busy: Mutex<Vec<String>>,
}

impl Http {
    pub fn new(email: Option<&str>) -> Http {
        let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(20))).http_status_as_error(false).build().into();
        let contact = email.map(|e| format!("; mailto:{e}")).unwrap_or_default();
        Http { agent, user_agent: format!("frds/{} (https://frds.io{contact})", env!("CARGO_PKG_VERSION")), stop: Arc::default(), busy: Mutex::default() }
    }

    /// One that stops waiting when `stop` is set.
    pub fn stopped_by(self, stop: Arc<AtomicBool>) -> Http {
        Http { stop, ..self }
    }
}

/// Where a request goes: as given, except that end-to-end tests of a debug build send every
/// service's requests to a server of their own (`FRDS_E2E_LOOKUP`), never to the services.
fn routed(url: &str) -> String {
    #[cfg(debug_assertions)]
    if let Ok(base) = std::env::var("FRDS_E2E_LOOKUP") {
        for (host, name) in [("https://phds.io", "phds"), ("https://api.crossref.org", "crossref"), ("https://api.openalex.org", "openalex")] {
            if let Some(rest) = url.strip_prefix(host) {
                return format!("{base}/{name}{rest}");
            }
        }
    }
    url.to_string()
}

impl Ask for Http {
    fn get(&self, url: &str, query: &[(&str, &str)]) -> Result<Value> {
        let url = routed(url);
        let host = host(&url);
        if self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).contains(&host) {
            return Err(Error::Other(crate::t!("library.lookupBusy", host = host)));
        }
        let mut tries = 0;
        let (status, text) = loop {
            let mut req = self.agent.get(&url).header("User-Agent", &self.user_agent).header("Accept", "application/json");
            for (k, v) in query {
                req = req.query(*k, *v);
            }
            let mut res = req.call().map_err(|e| Error::Other(crate::t!("library.lookupUnreached", error = e.to_string())))?;
            let status = res.status().as_u16();
            // Asked to slow down: wait as long as asked (at most half a minute), then once more.
            if (status == 429 || status == 503) && tries == 0 {
                tries += 1;
                let after = res.headers().get("Retry-After").and_then(|v| v.to_str().ok()).and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(5);
                let until = std::time::Instant::now() + Duration::from_secs(after.min(MOST_WAIT));
                while std::time::Instant::now() < until && !self.stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(100));
                }
                continue;
            }
            break (status, res.body_mut().read_to_string().unwrap_or_default());
        };
        if status == 404 {
            return Ok(Value::Null);
        }
        if status == 429 || status == 503 {
            self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(host.clone());
            return Err(Error::Other(crate::t!("library.lookupBusy", host = host)));
        }
        if status >= 400 {
            return Err(Error::Other(crate::t!("library.lookupRefused", status = status.to_string())));
        }
        serde_json::from_str(&text).map_err(|_| Error::Other(crate::t!("library.lookupNotJson")))
    }

    fn busy(&self) -> Vec<String> {
        self.busy.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }
}

/// What a lookup came to.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Found(Ref, &'static str),
    Offered(Ref, &'static str),
    None,
}

/// Look one paper up: by its DOI first, then by its title at each service in turn, stopping at
/// the first sure answer. `wait` is called between requests (the pace).
pub fn look_up(held: &Ref, s: &Settings, ask: &dyn Ask, wait: &dyn Fn()) -> Result<Outcome> {
    let mut offered: Option<(Ref, &'static str)> = None;
    let mut asked = 0;
    let mut errors = Vec::new();
    let mut step = |source: &'static str, r: Result<Vec<Ref>>| -> Option<Outcome> {
        match r {
            Ok(found) => match lookup::best(held, &found) {
                Some((Agreement::Same, f)) => return Some(Outcome::Found(f, source)),
                Some((_, f)) if offered.is_none() => offered = Some((f, source)),
                _ => {}
            },
            Err(e) => errors.push(e.to_string()),
        }
        None
    };
    let mut pace = || {
        if asked > 0 {
            wait();
        }
        asked += 1;
    };
    let words = lookup::search_words(held);
    if let Some(doi) = held.doi.as_deref().map(frds_pro_literature::library::doi_in_link) {
        if s.crossref {
            pace();
            if let Some(o) = step("Crossref", ask.get(&format!("https://api.crossref.org/works/{doi}"), &mailto(s)).map(|v| lookup::from_crossref(&v))) {
                return Ok(o);
            }
        }
        if let Some(key) = &s.openalex_key {
            pace();
            if let Some(o) = step("OpenAlex", ask.get(&format!("https://api.openalex.org/works/doi:{doi}"), &[("api_key", key.as_str())]).map(|v| lookup::from_openalex(&v))) {
                return Ok(o);
            }
        }
    }
    if let Some(w) = &words {
        let title = held.title.as_deref().unwrap_or(w);
        if s.phds {
            pace();
            if let Some(o) = step("phds.io", ask.get("https://phds.io/api/search", &[("q", title), ("scope", "title"), ("per_page", "5")]).map(|v| lookup::from_phds(&v))) {
                return Ok(o);
            }
        }
        if s.crossref {
            pace();
            let mut q = vec![("query.bibliographic", w.as_str()), ("rows", "5")];
            q.extend(mailto(s));
            if let Some(o) = step("Crossref", ask.get("https://api.crossref.org/works", &q).map(|v| lookup::from_crossref(&v))) {
                return Ok(o);
            }
        }
        if let Some(key) = &s.openalex_key {
            pace();
            if let Some(o) = step("OpenAlex", ask.get("https://api.openalex.org/works", &[("search", title), ("per_page", "5"), ("api_key", key.as_str())]).map(|v| lookup::from_openalex(&v))) {
                return Ok(o);
            }
        }
    }
    match offered {
        Some((f, src)) => Ok(Outcome::Offered(f, src)),
        // Every service failed: the network, not the paper.
        None if asked > 0 && errors.len() == asked => Err(Error::Other(errors.remove(0))),
        None => Ok(Outcome::None),
    }
}

fn mailto(s: &Settings) -> Vec<(&'static str, &str)> {
    s.email.as_deref().map(|e| vec![("mailto", e)]).unwrap_or_default()
}

/// Lookups at work: papers waiting, one looked up at a time.
#[derive(Default)]
pub struct Lookups {
    running: AtomicBool,
    stop: Arc<AtomicBool>,
    /// Stopped by the user, or by failing paper after paper (the network is down): papers are not
    /// looked up by themselves again until the settings change or the user asks.
    held: AtomicBool,
    /// Papers whose lookup failed in this session (the network or a service, not the paper): not
    /// kept as the paper's outcome, and not looked up by themselves again until the user asks.
    failed: Mutex<HashSet<i64>>,
    queue: Mutex<VecDeque<i64>>,
    /// (done, of) in this run.
    pub progress: Mutex<Option<(usize, usize)>>,
    pub error: Mutex<Option<String>>,
}

impl Lookups {
    /// Papers to look up, after those waiting.
    pub fn add(&self, ids: &[i64]) {
        let mut q = self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        for id in ids {
            if !q.contains(id) {
                q.push_back(*id);
            }
        }
        let mut p = self.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let (done, _) = p.unwrap_or((0, 0));
        *p = Some((done, done + q.len()));
    }

    /// Stop after the paper being looked up; none is looked up by itself until asked.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.held.store(true, Ordering::SeqCst);
        self.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }

    pub fn running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    /// Whether papers are left alone until the settings change or the user asks.
    pub fn held(&self) -> bool {
        self.held.load(Ordering::SeqCst)
    }

    /// The user asked, or changed the settings: papers are looked up by themselves again, those
    /// that failed too.
    pub fn release(&self) {
        self.held.store(false, Ordering::SeqCst);
        self.failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }

    /// Of these papers, at most `most` whose lookup has not failed in this session.
    pub fn not_failed(&self, ids: Vec<i64>, most: usize) -> Vec<i64> {
        let failed = self.failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        ids.into_iter().filter(|id| !failed.contains(id)).take(most).collect()
    }

    /// How many papers' lookups have failed in this session.
    pub fn failed(&self) -> usize {
        self.failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len()
    }
}

/// Look the papers waiting up, in the background; `changed` hears each paper done. Asked while a
/// run stopped by the user winds down, that run looks up the papers asked for.
pub fn run(shelf: Arc<crate::shelf::Shelf>, changed: impl Fn() + Send + 'static) {
    let me = &shelf.lookups;
    me.stop.store(false, Ordering::SeqCst);
    if me.running.swap(true, Ordering::SeqCst) {
        return;
    }
    std::thread::spawn(move || {
        let http = |s: &Settings, stop: Arc<AtomicBool>| -> Box<dyn Ask> { Box::new(Http::new(s.email.as_deref()).stopped_by(stop)) };
        look_up_waiting(&shelf, &changed, &http, PACE);
    });
}

/// What a run asks services through, made for its settings and stopped by its stop.
type MakeAsk = dyn Fn(&Settings, Arc<AtomicBool>) -> Box<dyn Ask>;

/// A run's work, `running` already set: the papers waiting, each asked of what `ask` makes,
/// `pace` apart. Papers asked for as it ends are looked up too.
fn look_up_waiting(shelf: &crate::shelf::Shelf, changed: &dyn Fn(), ask: &MakeAsk, pace: Duration) {
    let me = &shelf.lookups;
    loop {
        *me.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let mut failures = 0;
        let mut asker: Option<Box<dyn Ask>> = None;
        loop {
            // Stopped: a paper asked for after is not taken and lost, but left for the run it asks for.
            if me.stop.load(Ordering::SeqCst) {
                break;
            }
            let next = me.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front();
            let Some(id) = next else { break };
            let settings = Settings::load(&shelf.records);
            let asker = asker.get_or_insert_with(|| ask(&settings, me.stop.clone()));
            let Ok(Some(paper)) = shelf.records.paper(id) else { continue };
            let wait = || {
                if !me.stop.load(Ordering::SeqCst) {
                    std::thread::sleep(pace);
                }
            };
            let _ = match look_up(&paper.reference, &settings, asker.as_ref(), &wait) {
                Ok(o) => {
                    failures = 0;
                    // A service left out is said, though others answer.
                    if let Some(h) = asker.busy().first() {
                        *me.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(crate::t!("library.lookupBusy", host = h.as_str()));
                    }
                    match o {
                        Outcome::Found(f, src) => shelf.records.take_lookup(id, &f, src),
                        Outcome::Offered(f, src) => shelf.records.note_lookup(id, "offered", Some(src), Some(&f)),
                        Outcome::None => shelf.records.note_lookup(id, "none", None, None),
                    }
                }
                // The network or a service, not the paper: nothing kept, so it is looked up again
                // when the user asks (or frds starts again), not now and again by itself.
                Err(e) => {
                    failures += 1;
                    *me.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e.to_string());
                    me.failed.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(id);
                    Ok(())
                }
            };
            if let Some(p) = me.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
                p.0 += 1;
            }
            changed();
            // The network is down or a service refuses: stop, say why, and wait to be asked.
            if failures >= 3 {
                me.held.store(true, Ordering::SeqCst);
                me.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
                break;
            }
            wait();
        }
        *me.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        me.running.store(false, Ordering::SeqCst);
        changed();
        // Papers asked for as the run ended (after a stop, say): looked up now, unless another run took them.
        let waiting = me.queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len();
        if waiting == 0 || me.stop.load(Ordering::SeqCst) || me.running.swap(true, Ordering::SeqCst) {
            break;
        }
        *me.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((0, waiting));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::cell::RefCell;

    /// Answers by URL, and keeps what was asked.
    struct Fixed {
        answers: Vec<(&'static str, Value)>,
        asked: RefCell<Vec<String>>,
    }

    impl Ask for Fixed {
        fn get(&self, url: &str, query: &[(&str, &str)]) -> Result<Value> {
            self.asked.borrow_mut().push(format!("{url}?{}", query.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("&")));
            Ok(self.answers.iter().find(|(u, _)| url.starts_with(u)).map(|(_, v)| v.clone()).unwrap_or(Value::Null))
        }
    }

    fn held() -> Ref {
        Ref { title: Some("Stress tests and bank lending decisions".into()), authors: vec!["Smith, Ann".into()], year: Some(2019), ..Ref::default() }
    }

    fn work() -> Value {
        json!({"title": ["Stress Tests and Bank Lending Decisions"], "author": [{"given": "Ann", "family": "Smith"}], "issued": {"date-parts": [[2019]]}, "container-title": ["Journal of Made-up Finance"], "DOI": "10.1000/made.1", "type": "journal-article"})
    }

    #[test]
    fn a_title_is_looked_up_at_phds_then_crossref_and_only_the_title_and_author_are_sent() {
        let ask = Fixed { answers: vec![("https://phds.io/", json!({"papers": []})), ("https://api.crossref.org/works", json!({"message": {"items": [work()]}}))], asked: RefCell::new(vec![]) };
        let waits = RefCell::new(0);
        let s = Settings { email: Some("someone@example.org".into()), ..Settings::default() };
        let o = look_up(&held(), &s, &ask, &|| *waits.borrow_mut() += 1).unwrap();
        let Outcome::Found(f, src) = o else { panic!("{o:?}") };
        assert_eq!(src, "Crossref");
        assert_eq!(f.doi.as_deref(), Some("10.1000/made.1"));
        let asked = ask.asked.borrow();
        assert_eq!(asked.len(), 2);
        assert!(asked[0].starts_with("https://phds.io/api/search?q=Stress tests and bank lending decisions&scope=title"));
        assert!(asked[1].contains("query.bibliographic=Stress tests and bank lending decisions smith"));
        assert!(asked[1].contains("mailto=someone@example.org"), "the email goes to Crossref when given");
        assert!(!asked[0].contains("mailto"), "and only to Crossref");
        assert_eq!(*waits.borrow(), 1, "paced between requests");
    }

    #[test]
    fn a_doi_is_asked_first_and_openalex_only_with_a_key() {
        let ask = Fixed { answers: vec![("https://api.crossref.org/works/", json!({"message": work()}))], asked: RefCell::new(vec![]) };
        let held = Ref { doi: Some("10.1000/made.1".into()), ..held() };
        let o = look_up(&held, &Settings::default(), &ask, &|| {}).unwrap();
        assert!(matches!(o, Outcome::Found(_, "Crossref")));
        assert_eq!(ask.asked.borrow().len(), 1);
        assert!(ask.asked.borrow().iter().all(|u| !u.contains("openalex")));
    }

    #[test]
    fn a_likely_record_is_offered_and_none_is_none() {
        let mut w = work();
        w["issued"] = json!({"date-parts": [[2021]]});
        let ask = Fixed { answers: vec![("https://api.crossref.org/works", json!({"message": {"items": [w]}}))], asked: RefCell::new(vec![]) };
        let s = Settings { phds: false, ..Settings::default() };
        assert!(matches!(look_up(&held(), &s, &ask, &|| {}).unwrap(), Outcome::Offered(_, "Crossref")));
        let ask = Fixed { answers: vec![], asked: RefCell::new(vec![]) };
        assert_eq!(look_up(&held(), &s, &ask, &|| {}).unwrap(), Outcome::None);
        let short = Ref { title: Some("Notes".into()), ..Ref::default() };
        assert_eq!(look_up(&short, &s, &ask, &|| {}).unwrap(), Outcome::None, "too little to search by");
    }

    /// A shelf with papers of these titles, and their ids.
    fn shelf_of(titles: &[&str]) -> (Arc<crate::shelf::Shelf>, Vec<i64>) {
        use crate::store::Pdf;
        let dir = std::env::temp_dir().join(format!("frds-lookup-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        crate::own::claim(&dir);
        let sh = Arc::new(crate::shelf::Shelf::new(Records::in_memory(), crate::lit_index::LitIndex::new(dir.join("index"))));
        let pdfs: Vec<Pdf> = titles.iter().enumerate().map(|(i, t)| Pdf { path: format!("/made-up/lit/{i}.pdf"), size: 1, mtime: 1, title: Some(t.to_string()), ..Default::default() }).collect();
        sh.pass(&pdfs, &["/made-up/lit".into()], None).unwrap();
        let ids = sh.records.details_not_looked_up(100).unwrap();
        (sh, ids)
    }

    /// Fails for a title holding "unreachable" (as with no network), finds nothing for the others.
    struct Patchy;
    impl Ask for Patchy {
        fn get(&self, _: &str, query: &[(&str, &str)]) -> Result<Value> {
            if query.iter().any(|(_, v)| v.contains("unreachable")) {
                return Err(Error::Other("could not reach".into()));
            }
            Ok(Value::Null)
        }
    }

    fn patchy(_: &Settings, _: Arc<AtomicBool>) -> Box<dyn Ask> {
        Box::new(Patchy)
    }

    fn outcome(sh: &crate::shelf::Shelf, id: i64) -> Option<String> {
        sh.records.paper(id).unwrap().unwrap().lookup.map(|l| l.outcome)
    }

    #[test]
    fn failing_offline_keeps_nothing_and_holds_lookups_until_asked() {
        let (sh, ids) = shelf_of(&["Stress tests unreachable one", "Bank lending unreachable two", "Credit supply unreachable three", "Deposit flows unreachable four"]);
        sh.lookups.running.store(true, Ordering::SeqCst);
        sh.lookups.add(&ids);
        look_up_waiting(&sh, &|| {}, &patchy, Duration::ZERO);
        assert!(!sh.lookups.running());
        assert!(sh.lookups.held(), "three failures in a row stop lookups by themselves");
        assert_eq!(sh.lookups.failed(), 3);
        assert!(ids.iter().all(|id| outcome(&sh, *id).is_none()), "no paper kept as failed");
        assert!(sh.lookups.error.lock().unwrap().as_deref().is_some_and(|e| e.contains("could not reach")), "and why is said");
        // The user asks, or changes the settings: tried again.
        sh.lookups.release();
        assert!(!sh.lookups.held());
        assert_eq!(sh.lookups.not_failed(sh.records.details_not_looked_up(100).unwrap(), 100).len(), 4);
    }

    #[test]
    fn a_stop_holds_lookups_and_a_paper_failing_alone_is_not_asked_again_by_itself() {
        let (sh, ids) = shelf_of(&["Stress tests and bank lending decisions", "Bank lending unreachable decisions", "Credit supply and small business"]);
        sh.lookups.running.store(true, Ordering::SeqCst);
        sh.lookups.add(&ids);
        look_up_waiting(&sh, &|| {}, &patchy, Duration::ZERO);
        assert!(!sh.lookups.held(), "one failure does not stop lookups");
        assert_eq!((outcome(&sh, ids[0]).as_deref(), outcome(&sh, ids[1]), outcome(&sh, ids[2]).as_deref()), (Some("none"), None, Some("none")));
        // What a run's end would look up by itself: not the paper that failed, again and again.
        let next = sh.lookups.not_failed(sh.records.details_not_looked_up(100 + sh.lookups.failed()).unwrap(), 100);
        assert!(next.is_empty(), "{next:?}");
        sh.lookups.stop();
        assert!(sh.lookups.held(), "stopped: not started again by itself");
    }

    #[test]
    fn papers_asked_for_after_a_stop_are_looked_up_by_the_run_winding_down() {
        let (sh, ids) = shelf_of(&["Stress tests and bank lending decisions", "Credit supply and small business"]);
        // A run going on is stopped, and papers asked for at once.
        sh.lookups.running.store(true, Ordering::SeqCst);
        sh.lookups.stop();
        sh.lookups.release();
        sh.lookups.add(&ids);
        run(sh.clone(), || {});
        // The run winding down goes on to them, rather than dropping them.
        look_up_waiting(&sh, &|| {}, &patchy, Duration::ZERO);
        assert!(ids.iter().all(|id| outcome(&sh, *id).as_deref() == Some("none")));
        assert!(!sh.lookups.running());
    }

    #[test]
    fn settings_keep_only_a_real_email_and_key() {
        let r = Records::in_memory();
        Settings { email: Some("  not-an-email ".into()), openalex_key: Some("  ".into()), ..Settings::default() }.save(&r).unwrap();
        let s = Settings::load(&r);
        assert_eq!((s.email, s.openalex_key), (None, None));
        Settings { email: Some(" me@example.org ".into()), ..Settings::default() }.save(&r).unwrap();
        assert_eq!(Settings::load(&r).email.as_deref(), Some("me@example.org"));
        assert_eq!(Settings::load(&r).services(), vec!["phds.io", "Crossref"]);
    }

    /// The services themselves, asked about a published paper (from phds.io's public export), with
    /// no email: `FRDS_LOOKUP_LIVE=1 cargo test --lib live -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live() {
        if std::env::var("FRDS_LOOKUP_LIVE").is_err() {
            return;
        }
        let http = Http::new(None);
        let title = "Frictions in a Competitive, Regulated Market: Evidence from Taxis";
        let held = Ref { title: Some(title.into()), ..Ref::default() };
        for (name, s) in [("phds.io", Settings { crossref: false, ..Settings::default() }), ("Crossref", Settings { phds: false, ..Settings::default() })] {
            let o = look_up(&held, &s, &http, &|| std::thread::sleep(Duration::from_secs(1)));
            println!("{name} by title: {}", match &o {
                Ok(Outcome::Found(f, src)) => format!("found at {src}, doi {:?}, venue {}", f.doi, f.venue.is_some()),
                Ok(Outcome::Offered(f, src)) => format!("offered at {src}, doi {:?}", f.doi),
                Ok(Outcome::None) => "none".into(),
                Err(e) => format!("error {e}"),
            });
        }
        let by_doi = Ref { doi: Some("10.1257/aer.20161720".into()), ..held };
        let o = look_up(&by_doi, &Settings { phds: false, ..Settings::default() }, &http, &|| std::thread::sleep(Duration::from_secs(1)));
        println!("Crossref by DOI: {}", matches!(o, Ok(Outcome::Found(..))));
    }

    #[test]
    fn a_service_asking_to_slow_down_is_waited_for_once_then_named() {
        use std::io::{Read, Write};
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        // Busy, then an answer; then busy twice.
        let answers = ["429 Too Many Requests\r\nRetry-After: 1", "200 OK", "429 Too Many Requests\r\nRetry-After: 0", "429 Too Many Requests\r\nRetry-After: 0"];
        std::thread::spawn(move || {
            for a in answers {
                let (mut c, _) = server.accept().unwrap();
                let mut buf = [0u8; 2048];
                let _ = c.read(&mut buf);
                let body = "{\"ok\": true}";
                let _ = write!(c, "HTTP/1.1 {a}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        let http = Http::new(None);
        let start = std::time::Instant::now();
        assert_eq!(http.get(&format!("http://127.0.0.1:{port}/works"), &[]).unwrap()["ok"], true);
        assert!(start.elapsed() >= Duration::from_secs(1), "it waited as asked");
        let e = http.get(&format!("http://127.0.0.1:{port}/works"), &[]).unwrap_err().to_string();
        assert!(e.contains("127.0.0.1"), "{e}");
        assert_eq!(http.busy(), vec![format!("127.0.0.1:{port}")]);
        // Not asked again in this run.
        let start = std::time::Instant::now();
        let e = http.get(&format!("http://127.0.0.1:{port}/works"), &[]).unwrap_err().to_string();
        assert!(e.contains("slow down") && start.elapsed() < Duration::from_millis(50), "{e}");
        // A wait ends when the run is stopped.
        let stop = Arc::new(AtomicBool::new(true));
        let quick = Http::new(None).stopped_by(stop);
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = server.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut c, _) = server.accept().unwrap();
                let mut buf = [0u8; 2048];
                let _ = c.read(&mut buf);
                let _ = write!(c, "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 30\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        });
        let start = std::time::Instant::now();
        assert!(quick.get(&format!("http://127.0.0.1:{port}/works"), &[]).is_err());
        assert!(start.elapsed() < Duration::from_secs(5), "stopped, it did not wait half a minute");
    }
}
