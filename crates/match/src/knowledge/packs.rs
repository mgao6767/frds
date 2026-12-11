//! Packs installed beside the engine: folders each holding a `manifest.toml`
//! and the tables it names. A helper pack (a vendor's name history, a
//! register of parents) is attached to a task when a column of A or B means
//! what the pack is keyed by: a CRSP pack when a table has PERMNOs.
//!
//! A pack built from a licensed source stays on the machine that built it;
//! only its builder ships.

use serde::Deserialize;
use std::path::{Path, PathBuf};

/// An installed pack.
#[derive(Debug, Clone)]
pub struct Pack {
    pub id: String,
    pub version: String,
    pub description: String,
    /// Where it may be used: "public", or what licence the source has.
    pub licence: String,
    /// The column meanings that make it apply.
    pub attach: Vec<String>,
    /// Its tables (CSV files), as paths.
    pub tables: Vec<PathBuf>,
}

#[derive(Deserialize)]
struct Manifest {
    id: String,
    version: String,
    schema: u32,
    kind: String,
    licence: String,
    description: String,
    #[serde(default)]
    attach: Vec<String>,
    #[serde(default)]
    tables: Vec<String>,
}

/// The helper packs in `dir` (each a folder with `manifest.toml`), sorted by
/// id, and a line for each folder that does not read.
pub fn find(dir: &Path) -> (Vec<Pack>, Vec<String>) {
    let (mut packs, mut problems) = (Vec::new(), Vec::new());
    let Ok(rd) = std::fs::read_dir(dir) else { return (packs, problems) };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.join("manifest.toml").is_file()).collect();
    dirs.sort();
    for d in dirs {
        match read(&d) {
            Ok(Some(p)) => packs.push(p),
            Ok(None) => {}
            Err(e) => problems.push(format!("pack {}: {e}", d.display())),
        }
    }
    packs.sort_by(|a, b| a.id.cmp(&b.id));
    (packs, problems)
}

fn read(dir: &Path) -> Result<Option<Pack>, String> {
    let text = std::fs::read_to_string(dir.join("manifest.toml")).map_err(|e| e.to_string())?;
    let m: Manifest = toml::from_str(&text).map_err(|e| e.to_string())?;
    if m.schema != 1 {
        return Err(format!("schema {} where this engine reads 1", m.schema));
    }
    if m.kind != "helpers" {
        return Ok(None);
    }
    let known: Vec<&str> = super::base().meanings.iter().map(|x| x.id).collect();
    if let Some(a) = m.attach.iter().find(|a| !known.contains(&a.as_str())) {
        return Err(format!("attaches by {a}, which is no column meaning the engine knows"));
    }
    let tables: Vec<PathBuf> = m.tables.iter().map(|t| dir.join(t)).collect();
    if let Some(t) = tables.iter().find(|t| !t.is_file()) {
        return Err(format!("{} is missing", t.display()));
    }
    Ok(Some(Pack { id: m.id, version: m.version, description: m.description, licence: m.licence, attach: m.attach, tables }))
}

fn same_columns(x: &crate::Table, y: &crate::Table) -> bool {
    x.columns.len() == y.columns.len() && x.columns.iter().zip(&y.columns).all(|(p, q)| p.0.eq_ignore_ascii_case(&q.0))
}

/// Whether a pack applies to a task whose columns mean `meanings`.
pub fn applies(pack: &Pack, meanings: &[&str]) -> bool {
    pack.attach.iter().any(|a| meanings.contains(&a.as_str()))
}

/// Adds to `helpers` the tables of every pack in `dir` that applies, read by
/// `load`. A pack applies when a column of A or B means what it is keyed by.
/// (Not through helpers or other packs: a bank pack reached that way from
/// every Compustat task sank the tasks that are not about banks.) A task's
/// own table of the same name wins over a pack's. Returns what was done.
pub fn attach(dir: &Path, a: &crate::Table, b: &crate::Table, helpers: &mut Vec<crate::Table>, load: &dyn Fn(&Path) -> Result<crate::Table, String>) -> Vec<String> {
    let (packs, mut report) = find(dir);
    let mut meanings = crate::auto::meanings(a);
    meanings.extend(crate::auto::meanings(b));
    let mut done = vec![false; packs.len()];
    let mut added = false;
    loop {
        let Some(k) = (0..packs.len()).find(|&k| !done[k] && applies(&packs[k], &meanings)) else { break };
        done[k] = true;
        let p = &packs[k];
        let by: Vec<&str> = p.attach.iter().map(String::as_str).filter(|m| meanings.contains(m)).collect();
        let by = by.join(", ");
        let loaded: Vec<(&PathBuf, Result<crate::Table, String>)> = p.tables.iter().map(|path| (path, load(path))).collect();
        // A pack one of whose tables is A or B is the register the task
        // matches to, at the level it chose: its tree would give B's records
        // their parents' names and blur which entity is meant.
        if let Some(t) = loaded.iter().filter_map(|(_, t)| t.as_ref().ok()).find(|t| [a, b].iter().any(|x| same_columns(x, t))) {
            report.push(format!("pack {} left out: its {} is the task's own A or B", p.id, t.label));
            continue;
        }
        let mut used = Vec::new();
        for (path, t) in loaded {
            match t {
                Ok(t) if helpers.iter().any(|h| h.label == t.label) => report.push(format!("pack {}: {} left out, the task has its own", p.id, t.label)),
                Ok(t) => {
                    used.push(t.label.clone());
                    helpers.push(t);
                    added = true;
                }
                Err(e) => report.push(format!("pack {}: {}: {e}", p.id, path.display())),
            }
        }
        if !used.is_empty() {
            report.push(format!("pack {} {} ({}): {} added, as the task has {by}", p.id, p.version, p.licence, used.join(", ")));
        }
    }
    if added {
        helpers.sort_by(|x, y| x.label.cmp(&y.label));
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_helper_pack_reads_and_attaches_by_meaning() {
        let dir = std::env::temp_dir().join(format!("frds_match_pack_{}", std::process::id()));
        let p = dir.join("names");
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join("manifest.toml"), "id = \"names\"\nversion = \"1\"\nschema = 1\nkind = \"helpers\"\nlicence = \"public\"\ndescription = \"d\"\nattach = [\"permno\"]\ntables = [\"t.csv\"]\n").unwrap();
        std::fs::write(p.join("t.csv"), "permno,name\n10001,A\n").unwrap();
        let (packs, problems) = find(&dir);
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(packs.len(), 1);
        assert!(applies(&packs[0], &["ticker", "permno"]));
        assert!(!applies(&packs[0], &["ticker"]));
        std::fs::write(p.join("manifest.toml"), "id = \"names\"\nversion = \"1\"\nschema = 1\nkind = \"helpers\"\nlicence = \"public\"\ndescription = \"d\"\nattach = [\"nonsense\"]\ntables = [\"t.csv\"]\n").unwrap();
        assert_eq!(find(&dir).1.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
