//! Packs installed beside the engine: folders each holding a `manifest.toml`
//! and the tables it names. A helper pack (a vendor's name history, a
//! register of parents) is attached to a task when a column of A or B means
//! what the pack is keyed by: a CRSP pack when a table has PERMNOs.
//!
//! A pack built from a licensed source stays on the machine that built it;
//! only its builder ships.

use serde::Deserialize;
use std::collections::HashSet;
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
    /// The industry it is about, if one: it may then attach through other
    /// tables to tasks whose names are in that industry.
    pub domain: Option<String>,
    /// Its tables (CSV files), as paths.
    pub tables: Vec<PathBuf>,
    /// A memory's: the headers of A in the task it was confirmed on. It
    /// applies only to tasks whose A looks alike (most headers the same).
    pub a_columns: Option<Vec<String>>,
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
    domain: Option<String>,
    #[serde(default)]
    tables: Vec<String>,
    #[serde(default)]
    a_columns: Option<Vec<String>>,
}

/// The helper packs in `dir` (each a folder with `manifest.toml`), sorted by
/// id, and a line for each folder that does not read.
pub fn find(dir: &Path) -> (Vec<Pack>, Vec<String>) {
    let (mut packs, mut problems) = (Vec::new(), Vec::new());
    let Ok(rd) = std::fs::read_dir(dir) else { return (packs, problems) };
    // One whose name begins with a dot is being written (`save`).
    let mut dirs: Vec<PathBuf> = rd.flatten().filter(|e| !e.file_name().to_string_lossy().starts_with('.')).map(|e| e.path()).filter(|p| p.join("manifest.toml").is_file()).collect();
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
    if m.kind != "helpers" && m.kind != "memory" {
        return Ok(None);
    }
    if m.kind == "memory" && m.a_columns.is_none() {
        return Err("a memory without a_columns".into());
    }
    let known: Vec<&str> = super::get().meanings.iter().map(|x| x.id).collect();
    if let Some(a) = m.attach.iter().find(|a| !known.contains(&a.as_str())) {
        return Err(format!("attaches by {a}, which is no column meaning the engine knows"));
    }
    let tables: Vec<PathBuf> = m.tables.iter().map(|t| dir.join(t)).collect();
    if let Some(t) = tables.iter().find(|t| !t.is_file()) {
        return Err(format!("{} is missing", t.display()));
    }
    if let Some(d) = m.domain.as_deref().filter(|d| !super::get().domains.iter().any(|x| x.id == *d)) {
        return Err(format!("is about {d}, which is no domain the engine knows"));
    }
    Ok(Some(Pack { id: m.id, version: m.version, description: m.description, licence: m.licence, attach: m.attach, domain: m.domain, tables, a_columns: m.a_columns }))
}

/// How much of a memory's task's A a task's A shares: headers in both over
/// headers in either.
fn alike(theirs: &[String], ours: &[String]) -> f64 {
    let t: std::collections::HashSet<String> = theirs.iter().map(|h| h.to_lowercase()).collect();
    let o: std::collections::HashSet<&String> = ours.iter().collect();
    let both = t.iter().filter(|h| o.contains(h)).count();
    let either = t.len() + o.len() - both;
    if either == 0 { 0.0 } else { both as f64 / either as f64 }
}

fn same_columns(x: &crate::Table, y: &crate::Table) -> bool {
    x.columns.len() == y.columns.len() && x.columns.iter().zip(&y.columns).all(|(p, q)| p.0.eq_ignore_ascii_case(&q.0))
}

/// Whether a pack applies to a task whose columns mean `meanings`.
pub fn applies(pack: &Pack, meanings: &[&str]) -> bool {
    pack.attach.iter().any(|a| meanings.contains(&a.as_str()))
}

/// Whether a pack would join a match of `a` to `b` by itself: Ok with the
/// meanings it joins by, or why not. (A pack about an industry may still
/// join through another table's identifiers; `attach` decides that.)
pub fn fit(pack: &Pack, a: &crate::Table, b: &crate::Table) -> Result<Vec<String>, String> {
    let mut meanings = crate::auto::meanings(a);
    meanings.extend(crate::auto::meanings(b));
    let direct: Vec<String> = pack.attach.iter().filter(|m| meanings.contains(&m.as_str())).cloned().collect();
    if direct.is_empty() {
        return Err(format!("needs a column of {}", pack.attach.join(" or ")));
    }
    if let Some(cols) = &pack.a_columns {
        let headers: Vec<String> = a.columns.iter().map(|c| c.0.to_lowercase()).collect();
        if alike(cols, &headers) < super::tuning::TUNING.memory_alike {
            return Err("kept from a match of other tables".to_string());
        }
    }
    Ok(direct)
}

/// Adds to `helpers` the tables of every pack in `dir` that applies, read by
/// `load`. A pack applies when a column of A or B means what it is keyed by;
/// a pack about an industry also when a helper or another pack does and A's
/// names are in that industry. (Reached that way from every Compustat task,
/// a bank pack sank the tasks not about banks.) A task's own table of the
/// same name wins over a pack's. Returns what was done, for the report, and
/// the labels of the memories' tables, for `Recipe::trusted`.
pub fn attach(dir: &Path, a: &crate::Table, b: &crate::Table, helpers: &mut Vec<crate::Table>, load: &dyn Fn(&Path) -> Result<crate::Table, String>) -> (Vec<String>, Vec<String>) {
    let (report, trusted, _) = attach_except(dir, &[], a, b, helpers, load);
    (report, trusted)
}

/// `attach`, leaving out the packs whose ids are in `off`; also says which
/// packs were added.
pub fn attach_except(dir: &Path, off: &[String], a: &crate::Table, b: &crate::Table, helpers: &mut Vec<crate::Table>, load: &dyn Fn(&Path) -> Result<crate::Table, String>) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut trusted = Vec::new();
    let mut attached = Vec::new();
    let (mut packs, mut report) = find(dir);
    packs.retain(|p| !off.contains(&p.id));
    let mut meanings = crate::auto::meanings(a);
    meanings.extend(crate::auto::meanings(b));
    // What the helpers and the packs added mean, for packs about an industry
    // the task is in.
    let mut through: Vec<&str> = helpers.iter().flat_map(crate::auto::meanings).collect();
    let names = crate::auto::names(a);
    let in_domain = |p: &Pack| -> Option<f64> {
        let d = super::get().domains.iter().find(|x| Some(x.id) == p.domain.as_deref())?;
        let s = d.share(&names);
        (s >= d.min_share).then_some(s)
    };
    let mut done = vec![false; packs.len()];
    let mut added = false;
    // A memory is for a task like the one it was confirmed on: other tasks
    // link firms at other levels (a borrower to its parent's GVKEY), and
    // their confirmations misled a lender task.
    let headers: Vec<String> = a.columns.iter().map(|c| c.0.to_lowercase()).collect();
    for p in packs.iter().filter(|p| applies(p, &meanings)) {
        if let Some(cols) = &p.a_columns {
            let s = alike(cols, &headers);
            if s < super::tuning::TUNING.memory_alike {
                report.push(format!("memory {} not used: A's columns are {:.0}% those of the task it was confirmed on", p.id, s * 100.0));
            }
        }
    }
    let usable = |p: &Pack| p.a_columns.as_ref().is_none_or(|c| alike(c, &headers) >= super::tuning::TUNING.memory_alike);
    while let Some(k) = (0..packs.len()).find(|&k| !done[k] && usable(&packs[k]) && (applies(&packs[k], &meanings) || (in_domain(&packs[k]).is_some() && applies(&packs[k], &through)))) {
        done[k] = true;
        let p = &packs[k];
        let direct: Vec<&str> = p.attach.iter().map(String::as_str).filter(|m| meanings.contains(m)).collect();
        let by = if direct.is_empty() {
            let via: Vec<&str> = p.attach.iter().map(String::as_str).filter(|m| through.contains(m)).collect();
            format!("{} in other tables, and {:.0}% of A's names are {}'", via.join(", "), in_domain(p).unwrap_or(0.0) * 100.0, p.domain.as_deref().unwrap_or(""))
        } else {
            direct.join(", ")
        };
        let mut loaded: Vec<(&PathBuf, Result<crate::Table, String>)> = p.tables.iter().map(|path| (path, load(path))).collect();
        // A big pack joined by A's or B's own IDs: only the rows about them.
        if !direct.is_empty() {
            let keys: Vec<String> = direct.iter().map(|m| m.to_string()).collect();
            let whole: Vec<&crate::Table> = loaded.iter().filter_map(|(_, t)| t.as_ref().ok()).collect();
            if let Some(cut) = cut_to(a, b, &keys, &whole) {
                let mut cut = cut.into_iter();
                for (_, t) in loaded.iter_mut() {
                    if let Ok(t) = t {
                        *t = cut.next().unwrap_or_default();
                    }
                }
            }
        }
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
                    if p.a_columns.is_some() {
                        trusted.push(t.label.clone());
                    }
                    through.extend(crate::auto::meanings(&t));
                    helpers.push(t);
                    added = true;
                }
                Err(e) => report.push(format!("pack {}: {}: {e}", p.id, path.display())),
            }
        }
        if !used.is_empty() {
            attached.push(p.id.clone());
            report.push(format!("pack {} {} ({}): {} added, as the task has {by}", p.id, p.version, p.licence, used.join(", ")));
        }
    }
    if added {
        helpers.sort_by(|x, y| x.label.cmp(&y.label));
    }
    (report, trusted, attached)
}

/// A pack's tables with more rows than this are cut to the rows about A and B.
const CUT_ROWS: usize = 100_000;

/// The first `n` values of a column.
fn first(v: &crate::Values, n: usize) -> crate::Values {
    match v {
        crate::Values::Text(x) => crate::Values::Text(x[..n].to_vec()),
        crate::Values::Number(x) => crate::Values::Number(x[..n].to_vec()),
    }
}

/// A pack's tables cut to the rows about A's and B's records, when the pack
/// is big: rows holding an ID that A or B holds (of a meaning in `keys`),
/// and the rows those rows lead to (a parent's names). None when the pack is
/// small or A and B hold no such ID: it is used whole. A pack of millions of
/// names is so read for the few hundred firms at hand.
pub fn cut_to(a: &crate::Table, b: &crate::Table, keys: &[String], tables: &[&crate::Table]) -> Option<Vec<crate::Table>> {
    if tables.iter().map(|t| t.rows()).sum::<usize>() <= CUT_ROWS {
        return None;
    }
    // What a column means, read from its first rows: a pack's columns are uniform.
    let id_cols = |t: &crate::Table| -> Vec<usize> {
        let n = t.rows().min(20_000);
        let head = crate::Table { label: t.label.clone(), columns: t.columns.iter().map(|(h, v)| (h.clone(), first(v, n))).collect() };
        crate::auto::column_meanings(&head).into_iter().enumerate().filter(|(_, m)| m.as_ref().is_some_and(|m| keys.contains(m))).map(|(i, _)| i).collect()
    };
    let mut ids: HashSet<String> = HashSet::new();
    for t in [a, b] {
        for k in crate::auto::column_meanings(t).into_iter().enumerate().filter(|(_, m)| m.as_ref().is_some_and(|m| keys.contains(m))).map(|(i, _)| i) {
            ids.extend((0..t.rows()).filter_map(|i| t.columns[k].1.text(i)));
        }
    }
    if ids.is_empty() {
        return None;
    }
    let cols: Vec<Vec<usize>> = tables.iter().map(|t| id_cols(t)).collect();
    // Whether row i holds one of the IDs, without copying its text.
    let holds = |t: &crate::Table, cs: &[usize], i: usize, ids: &HashSet<String>| -> bool {
        cs.iter().any(|&k| match &t.columns[k].1 {
            crate::Values::Text(v) => v[i].as_deref().is_some_and(|x| ids.contains(x.trim())),
            v => v.text(i).is_some_and(|x| ids.contains(&x)),
        })
    };
    // Twice: the rows about A's and B's IDs, then those about the IDs they name.
    for _ in 0..2 {
        let mut more = Vec::new();
        for (t, cs) in tables.iter().zip(&cols) {
            for i in (0..t.rows()).filter(|&i| holds(t, cs, i, &ids)) {
                more.extend(cs.iter().filter_map(|&k| t.columns[k].1.text(i)).filter(|v| !ids.contains(v)));
            }
        }
        ids.extend(more);
    }
    let cut = tables
        .iter()
        .zip(cols)
        .map(|(t, cs)| {
            if cs.is_empty() {
                return (*t).clone();
            }
            let keep: Vec<usize> = (0..t.rows()).filter(|&i| holds(t, &cs, i, &ids)).collect();
            let columns = t
                .columns
                .iter()
                .map(|(n, v)| {
                    let v = match v {
                        crate::Values::Text(x) => crate::Values::Text(keep.iter().map(|&i| x[i].clone()).collect()),
                        crate::Values::Number(x) => crate::Values::Number(keep.iter().map(|&i| x[i]).collect()),
                    };
                    (n.clone(), v)
                })
                .collect();
            crate::Table { label: t.label.clone(), columns }
        })
        .collect();
    Some(cut)
}

/// The column meanings a table can be kept as a pack by: identifiers the
/// engine knows (PERMNO, GVKEY, CIK, LEI, ...), beside a column of names.
/// `Err` says, in plain words, why it cannot.
pub fn keys_of(t: &crate::Table) -> Result<Vec<String>, String> {
    if crate::auto::name_column(t).is_none() {
        return Err("it has no column of firm names".into());
    }
    let ids: Vec<&str> = super::get().meanings.iter().filter(|m| m.memory_rank.is_some()).map(|m| m.id).collect();
    let mut keys: Vec<String> = crate::auto::column_meanings(t).into_iter().flatten().filter(|m| ids.contains(&m.as_str())).collect();
    keys.dedup();
    if keys.is_empty() {
        return Err(format!("it has no identifier the engine knows ({}): names alone cannot be joined to a later task", ids.join(", ")));
    }
    Ok(keys)
}

/// Writes `table` as a pack in `dir/<id>/`: its rows as CSV and a manifest.
/// `kind` is "helpers" or "memory" (a memory also says A's columns, so it
/// joins only tasks like the one it was confirmed on). Replaces a pack of
/// the same id.
#[allow(clippy::too_many_arguments)]
pub fn save(dir: &Path, id: &str, kind: &str, description: &str, licence: &str, attach: &[String], a_columns: Option<&[String]>, table: &crate::Table) -> Result<PathBuf, String> {
    // The name of one folder of its own: an empty one is `dir` itself, with every pack in it.
    if id.is_empty() || id.starts_with('.') || id.contains(['/', '\\', ':']) {
        return Err(format!("not a name for a pack: {id:?}"));
    }
    let place = dir.join(id);
    // Written beside it first, so the pack it replaces goes only once this one is whole.
    let out = dir.join(format!(".{id}.new"));
    if out.exists() {
        std::fs::remove_dir_all(&out).map_err(|e| e.to_string())?;
    }
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let file = format!("{}.csv", table.label);
    let cell = |v: &str| -> String { if v.contains([',', '"', '\n', '\r']) { format!("\"{}\"", v.replace('"', "\"\"")) } else { v.to_string() } };
    let mut csv = table.columns.iter().map(|c| cell(&c.0)).collect::<Vec<_>>().join(",");
    csv.push('\n');
    for i in 0..table.rows() {
        csv.push_str(&table.columns.iter().map(|c| cell(&c.1.text(i).unwrap_or_default())).collect::<Vec<_>>().join(","));
        csv.push('\n');
    }
    std::fs::write(out.join(&file), csv).map_err(|e| e.to_string())?;
    let q = |v: &str| format!("{v:?}");
    let list = |v: &[String]| v.iter().map(|x| q(x)).collect::<Vec<_>>().join(", ");
    let mut m = format!("id = {}\nversion = \"1\"\nschema = 1\nkind = {}\nlicence = {}\ndescription = {}\nattach = [{}]\ntables = [{}]\n", q(id), q(kind), q(licence), q(description), list(attach), q(&file));
    if let Some(cols) = a_columns {
        m.push_str(&format!("a_columns = [{}]\n", list(cols)));
    }
    std::fs::write(out.join("manifest.toml"), m).map_err(|e| e.to_string())?;
    if place.exists() {
        std::fs::remove_dir_all(&place).map_err(|e| e.to_string())?;
    }
    std::fs::rename(&out, &place).map_err(|e| e.to_string())?;
    Ok(place)
}

/// Removes the pack `id` from `dir`.
pub fn remove(dir: &Path, id: &str) -> Result<(), String> {
    let (packs, _) = find(dir);
    let p = packs.iter().find(|p| p.id == id).ok_or_else(|| format!("no pack {id}"))?;
    let folder = p.tables.first().and_then(|t| t.parent()).ok_or("the pack has no folder")?;
    std::fs::remove_dir_all(folder).map_err(|e| e.to_string())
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

    #[test]
    fn a_saved_pack_reads_back_and_is_removed() {
        let dir = std::env::temp_dir().join(format!("frds_match_pack3_{}", std::process::id()));
        let names: Vec<String> = (0..60).map(|i| format!("Widget, \"Maker\" {i} Inc")).collect();
        let ids: Vec<String> = (0..60).map(|i| format!("{}", 10000 + i)).collect();
        let t = crate::Table { label: "former".into(), columns: vec![("permno".into(), crate::Values::Text(ids.iter().map(|x| Some(x.clone())).collect())), ("comnam".into(), crate::Values::Text(names.iter().map(|x| Some(x.clone())).collect()))] };
        let keys = keys_of(&t).unwrap();
        assert_eq!(keys, vec!["permno".to_string()]);
        save(&dir, "my-names", "helpers", "60 names", "yours", &keys, None, &t).unwrap();
        let (packs, problems) = find(&dir);
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(packs[0].id, "my-names");
        // No name is no pack, and leaves those there as they are; the same name replaces.
        for bad in ["", ".", "..", "a/b", "a\\b"] {
            assert!(save(&dir, bad, "helpers", "60 names", "yours", &keys, None, &t).is_err(), "{bad:?}");
        }
        save(&dir, "my-names", "helpers", "60 names again", "yours", &keys, None, &t).unwrap();
        let (packs, problems) = find(&dir);
        assert!(problems.is_empty() && packs.len() == 1 && packs[0].description == "60 names again", "{problems:?}");
        let back = std::fs::read_to_string(&packs[0].tables[0]).unwrap();
        assert!(back.starts_with("permno,comnam\n10000,\"Widget, \"\"Maker\"\" 0 Inc\"\n"), "{back}");
        remove(&dir, "my-names").unwrap();
        assert!(find(&dir).0.is_empty());
        let unkeyed = crate::Table { label: "x".into(), columns: vec![("comnam".into(), crate::Values::Text(names.iter().map(|x| Some(x.clone())).collect()))] };
        assert!(keys_of(&unkeyed).unwrap_err().contains("identifier"));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A made-up LEI with right check digits (ISO 17442).
    fn lei(n: usize) -> String {
        let base = format!("5493{n:014}");
        let digits: String = format!("{base}00").chars().map(|c| c.to_digit(36).unwrap().to_string()).collect();
        let r = digits.bytes().fold(0u32, |r, c| (r * 10 + (c - b'0') as u32) % 97);
        format!("{base}{:02}", 98 - r)
    }

    #[test]
    fn a_big_pack_is_cut_to_the_firms_at_hand_and_their_parents() {
        let ids: Vec<String> = (0..100_010).map(lei).collect();
        let (x, y, parent, other) = (&ids[1], &ids[2], &ids[3], &ids[4]);
        let names: Vec<String> = (0..ids.len()).map(|i| format!("Firm {i}")).collect();
        fn s(v: &[String]) -> Vec<&str> {
            v.iter().map(String::as_str).collect()
        }
        let pack_names = table("gleif_names", &[("lei", &s(&ids)), ("name", &s(&names))]);
        let pack_parents = table("gleif_parents", &[("lei", &[x.as_str(), other.as_str()]), ("parent_lei", &[parent.as_str(), ids[5].as_str()])]);
        let a = table("A", &[("company", &["Firm 1", "Firm 2", "Firm 9"]), ("lei", &[x.as_str(), y.as_str(), ""])]);
        let b = table("B", &[("conm", &["FIRM ONE"])]);
        let cut = cut_to(&a, &b, &["lei".to_string()], &[&pack_names, &pack_parents]).unwrap();
        let col = |t: &crate::Table, k: usize| (0..t.rows()).map(|i| t.columns[k].1.text(i).unwrap_or_default()).collect::<Vec<_>>();
        assert_eq!(col(&cut[0], 1), ["Firm 1", "Firm 2", "Firm 3"]);
        assert_eq!(col(&cut[1], 0), vec![x.to_string()]);
        // A small pack is left whole.
        let small = table("gleif_names", &[("lei", &s(&ids[..10])), ("name", &s(&names[..10]))]);
        assert!(cut_to(&a, &b, &["lei".to_string()], &[&small]).is_none());
    }

    fn table(label: &str, cols: &[(&str, &[&str])]) -> crate::Table {
        crate::Table { label: label.into(), columns: cols.iter().map(|(h, v)| (h.to_string(), crate::Values::Text(v.iter().map(|x| Some(x.to_string())).collect()))).collect() }
    }

    #[test]
    fn a_pack_whose_table_is_b_stays_out_and_a_bank_pack_needs_bank_names() {
        let dir = std::env::temp_dir().join(format!("frds_match_pack2_{}", std::process::id()));
        let p = dir.join("banks");
        std::fs::create_dir_all(&p).unwrap();
        std::fs::write(p.join("manifest.toml"), "id = \"banks\"\nversion = \"1\"\nschema = 1\nkind = \"helpers\"\nlicence = \"public\"\ndescription = \"d\"\nattach = [\"permco\"]\ndomain = \"banks\"\ntables = [\"entities.csv\"]\n").unwrap();
        std::fs::write(p.join("entities.csv"), "rssd,name\n1,X\n").unwrap();
        let load = |path: &Path| -> Result<crate::Table, String> {
            let stem = path.file_stem().unwrap().to_string_lossy().to_string();
            Ok(table(&stem, &[("rssd", &["1"]), ("name", &["First Bank"])]))
        };
        // Enough names for a column of names: half of them banks'.
        let many = |f: &dyn Fn(usize) -> String| -> Vec<String> { (0..60).map(f).collect() };
        let banks = many(&|i| if i % 2 == 0 { format!("Bank Number {i} Corp") } else { format!("Widget Maker {i} Inc") });
        let others = many(&|i| format!("Widget Maker {i} Inc"));
        let (banks, others): (Vec<&str>, Vec<&str>) = (banks.iter().map(String::as_str).collect(), others.iter().map(String::as_str).collect());
        let a = table("A", &[("lender", &banks)]);
        let b = table("B", &[("gvkey", &["001690"]), ("conm", &["X"])]);
        // Reached through a helper of PERMCOs, by bank names.
        let mut helpers = vec![table("links", &[("permco", &["7952", "20436"])])];
        attach(&dir, &a, &b, &mut helpers, &load);
        assert!(helpers.iter().any(|h| h.label == "entities"));
        // Not when the names are not banks'.
        let firms = table("A", &[("borrower", &others)]);
        let mut helpers = vec![table("links", &[("permco", &["7952", "20436"])])];
        attach(&dir, &firms, &b, &mut helpers, &load);
        assert!(!helpers.iter().any(|h| h.label == "entities"));
        // Not when its table is the task's B.
        let b_is = table("B", &[("rssd", &["1"]), ("name", &["First Bank"])]);
        let mut helpers = vec![table("links", &[("permco", &["7952"])])];
        let (report, _) = attach(&dir, &a, &b_is, &mut helpers, &load);
        assert!(!helpers.iter().any(|h| h.label == "entities"), "{report:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
