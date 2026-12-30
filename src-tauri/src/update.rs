//! Whether a newer frds is out. Each time it starts, and at most once a day
//! while it stays open, frds asks its own website for the number of the latest release, and says so when that is newer than
//! this one. Nothing is sent but the request for the file: no account, no
//! project, no identifier. The person can turn it off (Settings), and frds
//! downloads and installs nothing: the notice opens the download page.

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Where the latest release's number is: `{"version": "3.1.0"}`, written by the site's build once a release is out.
const LATEST: &str = "https://frds.io/latest.json";
/// The page the notice opens. Fixed here: an address is never taken from what the site answers.
pub const DOWNLOAD: &str = "https://frds.io/download";
/// How long an answer is kept before the site is asked again.
const EVERY: Duration = Duration::from_secs(24 * 3600);

/// What the site says. Anything else in the file is ignored, so it can say more later.
#[derive(Deserialize)]
struct Latest {
    version: String,
    /// A line on what is new in it, shown as plain words beside the number.
    #[serde(default)]
    note: Option<String>,
}

/// What was last heard, kept in frds's data folder (`update.json`).
#[derive(Serialize, Deserialize, Default)]
struct Heard {
    /// When the site last answered or was last tried, in seconds since 1970.
    asked: u64,
    /// The latest release it named, if it answered.
    version: Option<String>,
    /// And its line on what is new, if it gave one.
    #[serde(default)]
    note: Option<String>,
}

/// The site's line on what is new, as plain words: one line, nothing but text, 140 characters at most. It is shown
/// as text and never followed as an address.
fn plain(note: &str) -> Option<String> {
    let line: String = note.lines().next().unwrap_or("").chars().filter(|c| !c.is_control()).take(140).collect();
    let line = line.trim().to_string();
    (!line.is_empty()).then_some(line)
}

/// The version `latest` names, when it is a release newer than `current`. A
/// pre-release is not offered, and anything that is not a version is nothing.
pub fn newer(current: &str, latest: &str) -> Option<String> {
    let have = semver::Version::parse(current).ok()?;
    let out = stable_release(latest)?;
    out.cmp_precedence(&have).is_gt().then(|| out.to_string())
}

fn stable_release(text: &str) -> Option<semver::Version> {
    let text = text.trim();
    let version = semver::Version::parse(text.strip_prefix('v').unwrap_or(text)).ok()?;
    version.pre.is_empty().then_some(version)
}

/// The version in the site's answer, if it reads.
#[cfg(test)]
fn named(body: &str) -> Option<String> {
    said(body).map(|l| l.0)
}

/// The version and the line on what is new in the site's answer.
fn said(body: &str) -> Option<(String, Option<String>)> {
    let latest = serde_json::from_str::<Latest>(body).ok()?;
    Some((stable_release(&latest.version)?.to_string(), latest.note.as_deref().and_then(plain)))
}

/// Where to ask. A debug build asks nowhere unless FRDS_UPDATE_URL says where,
/// so tests and screenshots never reach the website.
fn address() -> Option<String> {
    if cfg!(debug_assertions) {
        return std::env::var("FRDS_UPDATE_URL").ok().filter(|u| !u.is_empty());
    }
    Some(LATEST.to_string())
}

/// Ask the site. Nothing when it cannot be reached, answers with an error, or says something unreadable.
fn ask(url: &str) -> Option<(String, Option<String>)> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(8))).build().into();
    let body = agent.get(url).call().ok()?.body_mut().with_config().limit(64 * 1024).read_to_string().ok()?;
    said(&body)
}

/// What is new in the newer release last heard of, in the site's words; nothing when it said nothing or the release
/// is not newer than this one. Asks nothing: `check` does.
pub fn note(data: &Path, current: &str) -> Option<String> {
    let heard: Heard = std::fs::read_to_string(data.join("update.json")).ok().and_then(|t| serde_json::from_str(&t).ok())?;
    newer(current, heard.version.as_deref()?)?;
    heard.note.as_deref().and_then(plain)
}

/// The newer release to tell of, if there is one: by asking when `fresh` (as frds
/// starts), otherwise from what was heard within the day. Every failure is silent.
pub fn check(data: &Path, current: &str, fresh: bool) -> Option<String> {
    check_at(&address()?, data, current, fresh)
}

fn check_at(url: &str, data: &Path, current: &str, fresh: bool) -> Option<String> {
    let file = data.join("update.json");
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let mut heard: Heard = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    if fresh || heard.asked == 0 || now.saturating_sub(heard.asked) >= EVERY.as_secs() {
        // A failed try counts as asked, so a computer that is offline is not asked for again all day; what was heard before is kept.
        if let Some((v, note)) = ask(url) {
            heard.version = Some(v);
            heard.note = note;
        }
        heard.asked = now;
        if let Ok(text) = serde_json::to_string(&heard) {
            let _ = crate::own::write(&file, text);
        }
    }
    newer(current, heard.version.as_deref()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_newer_release_is_told_of() {
        assert_eq!(newer("3.0.0", "3.0.1").as_deref(), Some("3.0.1"));
        assert_eq!(newer("3.0.0", "v3.1.0").as_deref(), Some("3.1.0"));
        assert_eq!(newer("3.0.0", " 4.0.0\n").as_deref(), Some("4.0.0"));
        assert_eq!(newer("3.9.0", "3.10.0").as_deref(), Some("3.10.0"));
        for not in ["3.0.0", "3.0.0+windows", "2.4.1", "3.1.0-beta.1", "", "latest", "3.1", "<html>"] {
            assert_eq!(newer("3.0.0", not), None, "{not}");
        }
    }

    #[test]
    fn the_answer_is_read_and_more_in_it_is_ignored() {
        assert_eq!(named(r#"{"version": "3.1.0"}"#).as_deref(), Some("3.1.0"));
        assert_eq!(named(r#"{"version": "3.1.0", "notes": "x", "url": "https://elsewhere.example/"}"#).as_deref(), Some("3.1.0"));
        for bad in ["", "not json", "{}", r#"{"version": 3}"#, r#"{"version": "unknown"}"#, r#"{"version": "3.4.0-beta.1"}"#, "<!doctype html>"] {
            assert_eq!(named(bad), None, "{bad}");
        }
    }

    #[test]
    fn what_is_new_is_plain_words_and_only_for_a_newer_release() {
        assert_eq!(said(r#"{"version": "3.2.0", "note": "See what an AI agent changed"}"#), Some(("3.2.0".into(), Some("See what an AI agent changed".into()))));
        assert_eq!(said(r#"{"version": "3.2.0"}"#), Some(("3.2.0".into(), None)));
        assert_eq!(plain("one\ntwo").as_deref(), Some("one"));
        assert_eq!(plain(&"x".repeat(500)).map(|s| s.len()), Some(140));
        assert_eq!(plain(" \u{7}\t "), None);
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("update.json"), r#"{"asked": 1, "version": "9.0.0", "note": "New things"}"#).unwrap();
        assert_eq!(note(dir.path(), "3.0.0").as_deref(), Some("New things"));
        assert_eq!(note(dir.path(), "9.0.0"), None, "not newer than this one");
    }

    #[test]
    fn what_was_heard_within_the_day_is_not_asked_for_again() {
        let dir = tempfile::tempdir().unwrap();
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        std::fs::write(dir.path().join("update.json"), format!(r#"{{"asked": {now}, "version": "9.0.0"}}"#)).unwrap();
        // A debug build with no address asks nowhere and tells of nothing.
        if std::env::var("FRDS_UPDATE_URL").is_err() {
            assert_eq!(check(dir.path(), "3.0.0", false), None);
        }
        // What was heard is compared with this version, whichever it now is.
        let heard: Heard = serde_json::from_str(&std::fs::read_to_string(dir.path().join("update.json")).unwrap()).unwrap();
        assert_eq!(newer("3.0.0", heard.version.as_deref().unwrap()).as_deref(), Some("9.0.0"));
        assert_eq!(newer("9.0.0", heard.version.as_deref().unwrap()), None);
    }

    #[test]
    fn a_start_asks_again_within_the_day() {
        use std::io::{Read, Write};
        // A site that names 9.1.0 and counts how often it is asked.
        let site = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/latest.json", site.local_addr().unwrap());
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = asked.clone();
        std::thread::spawn(move || {
            for stream in site.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut buf = [0u8; 2048];
                let _ = s.read(&mut buf);
                count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let body = r#"{"version": "9.1.0"}"#;
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        let dir = tempfile::tempdir().unwrap();
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        std::fs::write(dir.path().join("update.json"), format!(r#"{{"asked": {now}, "version": "9.0.0"}}"#)).unwrap();
        // Within the day, what was heard is told of, and the site is not asked.
        assert_eq!(check_at(&url, dir.path(), "3.0.0", false).as_deref(), Some("9.0.0"));
        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 0);
        // As frds starts, it is asked all the same, and its answer kept.
        assert_eq!(check_at(&url, dir.path(), "3.0.0", true).as_deref(), Some("9.1.0"));
        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(check_at(&url, dir.path(), "3.0.0", false).as_deref(), Some("9.1.0"));
        assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
