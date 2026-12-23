//! Plugins: folders with a manifest and an ES module that add viewers and
//! language support to the interface.
//!
//! Plugins come from two places: those shipped with the app (in its
//! resources) and those the user installed (in the data folder). When both
//! have a plugin with the same id, the higher version wins, so a fix can be
//! delivered by dropping in a folder instead of reinstalling the app.
//! The interface loads plugin files through the `frds-plugin` URL scheme.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::t;

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub id: String,
    pub name: String,
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_main")]
    pub main: String,
    #[serde(default)]
    pub min_app_version: Option<String>,
    #[serde(default)]
    pub contributes: serde_json::Value,
}

fn default_main() -> String {
    "index.js".into()
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    Builtin,
    User,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Plugin {
    #[serde(flatten)]
    pub manifest: Manifest,
    pub source: Source,
    pub enabled: bool,
    /// Why the plugin cannot be used, e.g. it needs a newer frds.
    pub problem: Option<String>,
    /// Older copies that this one replaces, as "version (source)".
    pub replaces: Vec<String>,
    #[serde(skip)]
    pub dir: PathBuf,
}

fn read_manifest(dir: &Path) -> Option<Manifest> {
    let text = std::fs::read_to_string(dir.join("manifest.json")).ok()?;
    let m: Manifest = serde_json::from_str(&text).ok()?;
    (valid_id(&m.id) && semver::Version::parse(&m.version).is_ok()).then_some(m)
}

/// A plugin id names a folder of its own: letters, digits, `-`, `_` and
/// `.`, never starting with a dot, so `.` and `..` cannot reach elsewhere.
fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && !id.starts_with('.')
        && !id.contains("..")
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.' || c == '_')
}

/// Plugins held back for now: not built into frds (scripts/build-plugins.mjs), and a copy an earlier
/// version left behind is not loaded either. Blueprint: see `OFFERED` in blueprint.rs.
const HELD: &[&str] = &["frds.pro.blueprint"];

fn scan(dir: &Path, source: Source) -> Vec<(Manifest, Source, PathBuf)> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    entries
        .filter_map(|e| e.ok())
        // One whose name begins with a dot is being installed.
        .filter(|e| e.path().is_dir() && !e.file_name().to_string_lossy().starts_with('.'))
        .filter_map(|e| read_manifest(&e.path()).map(|m| (m, source, e.path())))
        .filter(|(m, _, _)| !HELD.contains(&m.id.as_str()))
        .collect()
}

/// Every plugin, one per id, choosing the highest version. Pro plugins
/// (ids starting with `frds.pro.`, wherever they come from) are off without a
/// licence.
pub fn discover(builtin: &Path, user: &Path, disabled: &HashSet<String>, app_version: &str, pro: bool) -> Vec<Plugin> {
    let app = semver::Version::parse(app_version).ok();
    let mut by_id: BTreeMap<String, Vec<(Manifest, Source, PathBuf)>> = BTreeMap::new();
    for found in scan(builtin, Source::Builtin).into_iter().chain(scan(user, Source::User)) {
        by_id.entry(found.0.id.clone()).or_default().push(found);
    }
    by_id
        .into_values()
        .map(|mut copies| {
            // Highest version first; a user copy wins a tie.
            copies.sort_by(|a, b| {
                let va = semver::Version::parse(&a.0.version).unwrap();
                let vb = semver::Version::parse(&b.0.version).unwrap();
                vb.cmp(&va).then((b.1 == Source::User).cmp(&(a.1 == Source::User)))
            });
            let (manifest, source, dir) = copies.remove(0);
            let problem = match (&manifest.min_app_version, &app) {
                (Some(min), Some(app)) => match semver::Version::parse(min) {
                    Ok(min) if &min > app => Some(t!("plugin.needsVersion", version = min)),
                    Err(_) => Some(t!("plugin.badMinVersion")),
                    _ => None,
                },
                _ => None,
            }
            .or_else(|| (!pro && manifest.id.starts_with(crate::licence::PRO_PREFIX)).then(|| t!("plugin.needsPro")));
            Plugin {
                enabled: !disabled.contains(&manifest.id) && problem.is_none(),
                replaces: copies
                    .iter()
                    .map(|c| format!("{} ({})", c.0.version, if c.1 == Source::User { "user" } else { "built in" }))
                    .collect(),
                manifest,
                source,
                problem,
                dir,
            }
        })
        .collect()
}

/// The file a plugin URL path `id/relative/path` refers to, refusing paths
/// that leave the plugin's folder.
pub fn resolve(plugins: &[Plugin], url_path: &str) -> Option<PathBuf> {
    let url_path = url_path.trim_start_matches('/');
    let (id, rest) = url_path.split_once('/')?;
    let plugin = plugins.iter().find(|p| p.manifest.id == id)?;
    let rest = percent_decode(rest.split(['?', '#']).next().unwrap_or(""));
    let candidate = plugin.dir.join(rest.replace('/', std::path::MAIN_SEPARATOR_STR));
    let dir = std::fs::canonicalize(&plugin.dir).ok()?;
    let file = std::fs::canonicalize(&candidate).ok()?;
    (file.starts_with(&dir) && file.is_file()).then_some(file)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn mime_of(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("js" | "mjs") => "text/javascript",
        Some("css") => "text/css",
        Some("json") => "application/json",
        Some("wasm") => "application/wasm",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("bcmap") => "application/octet-stream",
        Some("pfb" | "ttf") => "font/ttf",
        Some("html") => "text/html",
        _ => "application/octet-stream",
    }
}

/// Copy a plugin folder into the user plugin folder, replacing any older
/// copy with the same id.
pub fn install(from: &Path, user: &Path) -> Result<Manifest> {
    let m = read_manifest(from).ok_or_else(|| Error::Other(t!("error.plugin.manifest")))?;
    let dest = user.join(&m.id);
    if dest.parent() != Some(user) {
        return Err(Error::Other(t!("error.plugin.id", id = m.id)));
    }
    // The installed copy itself, picked: it is where it should be.
    if let (Ok(a), Ok(b)) = (std::fs::canonicalize(from), std::fs::canonicalize(&dest)) {
        if a == b {
            return Ok(m);
        }
    }
    // Copied beside the old one first, which goes only once the new one is whole.
    let new = user.join(format!(".{}.new", m.id));
    if new.exists() {
        crate::own::remove_dir_all(&new)?;
    }
    if let Err(e) = copy_dir(from, &new) {
        let _ = crate::own::remove_dir_all(&new);
        return Err(e);
    }
    if dest.exists() {
        crate::own::remove_dir_all(&dest)?;
    }
    crate::own::rename(&new, &dest)?;
    Ok(m)
}

fn copy_dir(from: &Path, to: &Path) -> Result<()> {
    crate::own::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let target = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy_dir(&e.path(), &target)?;
        } else {
            crate::own::copy_in(e.path(), target)?;
        }
    }
    Ok(())
}

/// Remove a user-installed plugin. Shipped plugins can only be disabled.
pub fn uninstall(id: &str, user: &Path) -> Result<()> {
    let dir = user.join(id);
    if !valid_id(id) || read_manifest(&dir).is_none() {
        return Err(Error::Other(t!("error.plugin.notUser", id = id)));
    }
    crate::own::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plugin_ids_stay_in_their_folder() {
        for id in ["pdf", "my-viewer", "org.example.csv_2"] {
            assert!(valid_id(id), "{id}");
        }
        for id in ["", ".", "..", ".hidden", "a..b", "a/b", r"a", "C:"] {
            assert!(!valid_id(id), "{id}");
        }
        // Installing a plugin whose id is `..` must not touch the data folder.
        let dir = tempfile::tempdir().unwrap();
        let user = dir.path().join("plugins");
        std::fs::create_dir(&user).unwrap();
        std::fs::write(dir.path().join("settings.json"), "{}").unwrap();
        let bad = dir.path().join("bad");
        std::fs::create_dir(&bad).unwrap();
        std::fs::write(bad.join("manifest.json"), r#"{"id": "..", "name": "x", "version": "1.0.0"}"#).unwrap();
        assert!(install(&bad, &user).is_err());
        assert!(uninstall("..", &user).is_err());
        assert!(dir.path().join("settings.json").exists());
    }

    fn make(dir: &Path, id: &str, version: &str, extra: &str) -> PathBuf {
        let d = dir.join(format!("{id}-{version}"));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("manifest.json"),
            format!(r#"{{"id": "{id}", "name": "{id}", "version": "{version}"{extra}}}"#),
        )
        .unwrap();
        std::fs::write(d.join("index.js"), "export function activate() {}").unwrap();
        d
    }

    #[test]
    fn installing_replaces_an_older_copy_and_never_loses_the_one_there() {
        let t = tempfile::tempdir().unwrap();
        let (from, user) = (t.path().join("from"), t.path().join("user"));
        std::fs::create_dir_all(&user).unwrap();
        install(&make(&from, "viewer", "1.0.0", ""), &user).unwrap();
        install(&make(&from, "viewer", "1.1.0", ""), &user).unwrap();
        let there = user.join("viewer");
        assert_eq!(read_manifest(&there).unwrap().version, "1.1.0");
        // Its own folder, picked.
        install(&there, &user).unwrap();
        assert_eq!(read_manifest(&there).unwrap().version, "1.1.0");
        assert!(there.join("index.js").is_file());
        assert_eq!(std::fs::read_dir(&user).unwrap().count(), 1, "nothing left beside it");
    }

    #[test]
    fn newer_user_copy_wins_by_semver() {
        let t = tempfile::tempdir().unwrap();
        let (b, u) = (t.path().join("builtin"), t.path().join("user"));
        make(&b, "pdf", "1.9.0", "");
        make(&u, "pdf", "1.10.0", ""); // larger by semver, smaller as text
        make(&b, "highlight", "2.0.0", "");
        make(&u, "highlight", "1.5.0", "");
        let p = discover(&b, &u, &HashSet::new(), "3.0.0", false);
        let pdf = p.iter().find(|p| p.manifest.id == "pdf").unwrap();
        assert_eq!((pdf.manifest.version.as_str(), pdf.source), ("1.10.0", Source::User));
        assert_eq!(pdf.replaces, ["1.9.0 (built in)"]);
        let hl = p.iter().find(|p| p.manifest.id == "highlight").unwrap();
        assert_eq!((hl.manifest.version.as_str(), hl.source), ("2.0.0", Source::Builtin));
    }

    #[test]
    fn disabled_and_too_new_plugins_are_off() {
        let t = tempfile::tempdir().unwrap();
        let b = t.path().join("builtin");
        make(&b, "a", "1.0.0", "");
        make(&b, "b", "1.0.0", r#", "minAppVersion": "9.0.0""#);
        std::fs::create_dir_all(b.join("junk")).unwrap(); // no manifest: ignored
        let p = discover(&b, &t.path().join("none"), &HashSet::from(["a".to_string()]), "3.0.0", false);
        assert_eq!(p.len(), 2);
        assert!(!p[0].enabled);
        assert!(!p[1].enabled && p[1].problem.as_deref() == Some("needs frds 9.0.0 or later"));
    }

    #[test]
    fn pro_plugins_need_a_licence_wherever_they_come_from() {
        let t = tempfile::tempdir().unwrap();
        let (b, u) = (t.path().join("builtin"), t.path().join("user"));
        make(&b, "frds.pro.a", "1.0.0", "");
        make(&u, "frds.pro.b", "1.0.0", "");
        make(&b, "frds.prose", "1.0.0", "");
        let off = discover(&b, &u, &HashSet::new(), "3.0.0", false);
        let get = |p: &[Plugin], id: &str| p.iter().find(|p| p.manifest.id == id).map(|p| (p.enabled, p.problem.clone())).unwrap();
        assert_eq!(get(&off, "frds.pro.a"), (false, Some("needs frds Pro".into())));
        assert_eq!(get(&off, "frds.pro.b"), (false, Some("needs frds Pro".into())));
        assert_eq!(get(&off, "frds.prose"), (true, None));
        let on = discover(&b, &u, &HashSet::new(), "3.0.0", true);
        assert!(on.iter().all(|p| p.enabled && p.problem.is_none()));
    }

    #[test]
    fn urls_stay_inside_the_plugin() {
        let t = tempfile::tempdir().unwrap();
        let d = make(t.path(), "pdf", "1.0.0", "");
        std::fs::create_dir_all(d.join("cmaps")).unwrap();
        std::fs::write(d.join("cmaps").join("a b.bcmap"), "x").unwrap();
        std::fs::write(t.path().join("secret.txt"), "no").unwrap();
        let p = discover(t.path(), &t.path().join("none"), &HashSet::new(), "3.0.0", false);
        assert!(resolve(&p, "/pdf/index.js").is_some());
        assert!(resolve(&p, "pdf/cmaps/a%20b.bcmap?v=1").is_some());
        assert!(resolve(&p, "/pdf/../secret.txt").is_none());
        assert!(resolve(&p, "/pdf/..%2F..%2Fsecret.txt").is_none());
        assert!(resolve(&p, "/other/index.js").is_none());
    }

    #[test]
    fn installs_and_removes_user_plugins() {
        let t = tempfile::tempdir().unwrap();
        let src = make(t.path(), "md", "1.0.0", "");
        let user = t.path().join("user");
        install(&src, &user).unwrap();
        assert!(user.join("md").join("index.js").exists());
        uninstall("md", &user).unwrap();
        assert!(!user.join("md").exists());
        assert!(install(&t.path().join("user"), &user).is_err());
    }
}
