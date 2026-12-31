//! Links between scripts and the files they read and write, and the
//! project graph built from them.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use rusqlite::params;
use serde::Serialize;

use super::{Index, Scope};
use crate::error::Result;
use crate::links::{self, Access, FileRef};
use crate::meta;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptUse {
    pub script: String,
    pub line: u32,
    pub target: String,
    /// False when the link rests on the file name alone.
    pub certain: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DatasetLinks {
    pub read_by: Vec<ScriptUse>,
    pub written_by: Vec<ScriptUse>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileUse {
    pub line: u32,
    pub target: String,
    pub path: Option<String>,
    pub exists: bool,
    pub dataset: bool,
    pub partial: bool,
    /// Why the path's unknown part was taken to be what it was (`agree:3`, `columns:5`, `only`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScriptLinks {
    pub reads: Vec<FileUse>,
    pub writes: Vec<FileUse>,
    /// What the script defines: functions, programs, tables and the columns it sets.
    pub defines: Vec<Definition>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Definition {
    pub name: String,
    /// function, class, program, table, column or change.
    pub kind: String,
    pub line: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum NodeKind {
    Dataset,
    Script,
    File,
    Missing,
    /// A database read from outside the project (`comp.funda` on WRDS).
    Source,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphNode {
    pub id: String,
    pub kind: NodeKind,
    pub path: String,
    /// What the node does with the column in focus, when following one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column: Option<ColumnRole>,
    /// The line to open a script at.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
}

/// What a file does with a column: a script's lines that set, change or
/// use it; whether a dataset has it; whether a script passes it on.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct ColumnRole {
    pub sets: Vec<u32>,
    pub changes: Vec<u32>,
    /// How many lines use it.
    pub uses: usize,
    pub has: bool,
    /// Reads and writes datasets that have it without naming it.
    pub passes: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub line: u32,
    pub certain: bool,
    /// The script writes the file (else it reads it, or runs another script).
    pub write: bool,
    /// Why the path's unknown part was taken to be what it was, if guessed: see `FileUse::note`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct UnresolvedVar {
    pub name: String,
    /// How many links in scripts use it.
    pub uses: u32,
    /// One of those links, as an example.
    pub script: String,
    pub line: u32,
    pub target: String,
    /// A value worked out from the files that exist, if any.
    pub suggestion: Option<String>,
    /// How many links agree on that value.
    pub agree: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct BrokenLink {
    pub script: String,
    pub line: u32,
    pub target: String,
}

/// A file a script writes that is older than what makes it, so it may not
/// show the current code or data. File times can be rewritten by sync apps
/// and Git checkouts, hence "may".
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Stale {
    pub path: String,
    /// The newer script or input; with `upstream`, the out-of-date file it is made from.
    pub because: String,
    /// How much newer `because` is, in seconds (0 with `upstream`).
    pub newer_by: i64,
    pub upstream: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ProjectGraph {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub orphans: Vec<String>,
    pub broken: Vec<BrokenLink>,
    pub stale: Vec<Stale>,
}

/// Times closer than this are the same: file systems round them.
const SAME_TIME: i64 = 2;

/// The files scripts write that may be out of date: older than the script
/// that writes them or than a file it reads, or made from such a file.
/// `writes` are (script, file) and `reads` (file, script), by node id.
/// `as_at` gives, by node id, the time to take a file as having instead of its own: a file written again with
/// what it held before (an edit taken back) is no newer for it.
fn stale_outputs(nodes: &[GraphNode], writes: &[(String, String)], reads: &[(String, String)], as_at: &HashMap<String, i64>) -> Vec<Stale> {
    let mut path: HashMap<&str, &str> = HashMap::new();
    let mut time: HashMap<&str, i64> = HashMap::new();
    for n in nodes.iter().filter(|n| n.kind != NodeKind::Missing) {
        path.insert(&n.id, &n.path);
        let modified = std::fs::metadata(&n.path).ok().filter(|m| m.is_file()).and_then(|m| m.modified().ok());
        if let Some(t) = modified.and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()) {
            time.insert(&n.id, as_at.get(&n.id).copied().unwrap_or(t.as_secs() as i64));
        }
    }
    // What a script reads of its own making (a file saved, then merged back) came of the same run: no input.
    let own: HashSet<(&str, &str)> = writes.iter().map(|(s, f)| (s.as_str(), f.as_str())).collect();
    // Each script's inputs gathered once: asked for with every file written, and again each round upstream.
    let mut read_by: HashMap<&str, Vec<&str>> = HashMap::new();
    for (f, s) in reads {
        if !own.contains(&(s.as_str(), f.as_str())) {
            read_by.entry(s.as_str()).or_default().push(f.as_str());
        }
    }
    let inputs = |script: &str| -> Vec<&str> { read_by.get(script).cloned().unwrap_or_default() };
    let mut out: HashMap<&str, Stale> = HashMap::new();
    for (script, file) in writes {
        let Some(&made) = time.get(file.as_str()) else { continue };
        // The newest of the script and its inputs, other than this file itself.
        let newest = std::iter::once(script.as_str())
            .chain(inputs(script))
            .filter(|f| *f != file)
            .filter_map(|f| time.get(f).map(|t| (*t, f)))
            .max();
        if let Some((t, by)) = newest.filter(|(t, _)| t - made > SAME_TIME) {
            let s = Stale { path: path[file.as_str()].to_string(), because: path[by].to_string(), newer_by: t - made, upstream: false };
            match out.get(file.as_str()) {
                Some(old) if old.newer_by >= s.newer_by => {}
                _ => {
                    out.insert(file, s);
                }
            }
        }
    }
    // Made from a file that may be out of date: so may this one be.
    loop {
        let mut more = Vec::new();
        for (script, file) in writes {
            if out.contains_key(file.as_str()) || !time.contains_key(file.as_str()) {
                continue;
            }
            if let Some(from) = inputs(script).into_iter().filter(|f| f != file).find(|f| out.contains_key(f)) {
                more.push((file.as_str(), Stale { path: path[file.as_str()].to_string(), because: path[from].to_string(), newer_by: 0, upstream: true }));
            }
        }
        if more.is_empty() {
            break;
        }
        out.extend(more);
    }
    let mut list: Vec<Stale> = out.into_values().collect();
    list.sort_by(|a, b| a.path.cmp(&b.path));
    list
}

/// A reference with the script it is in and that script's folder.
struct Ref {
    script: PathBuf,
    root: PathBuf,
    r: FileRef,
    /// Why the path's unknown part was taken to be what it was (`agree:3`), if guessed.
    note: Option<String>,
}

/// Equal for paths that name the same file.
pub(super) fn path_key(p: &Path) -> String {
    let s = links::normalize(p).to_string_lossy().into_owned();
    if cfg!(windows) || cfg!(target_os = "macos") {
        s.to_lowercase()
    } else {
        s
    }
}

impl Index {
    fn refs(&self, scope: &Scope, filter: &str, arg: &str) -> Result<Vec<Ref>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare(&format!(
            "SELECT f.path, f.folder_id, r.access, r.line, r.target, r.base, r.partial, r.note
             FROM refs r JOIN files f ON f.id = r.file_id
             WHERE f.folder_id IN {} {filter} ORDER BY f.path, r.line",
            scope.ids()
        ))?;
        let rows = stmt.query_map(params![arg], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                FileRef {
                    access: if r.get::<_, String>(2)? == "write" { Access::Write } else { Access::Read },
                    line: r.get(3)?,
                    target: r.get(4)?,
                    base: r.get(5)?,
                    partial: r.get(6)?,
                },
                r.get::<_, Option<String>>(7)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (script, folder, mut r, note) = row?;
            // Fill in path variables the project has set.
            if r.partial && !scope.vars.is_empty() {
                let t = links::substitute(&r.target, &scope.vars);
                if t != r.target {
                    r.partial = !links::placeholders(&t).is_empty() || t.contains('*');
                    r.target = t;
                }
            }
            let root = scope.root_of(folder).map(Path::to_path_buf).unwrap_or_default();
            out.push(Ref { script: PathBuf::from(script), root, r, note });
        }
        Ok(out)
    }

    /// Macros and variables that paths in the project's scripts depend on
    /// but frds could not expand, with a value worked out from the files
    /// that exist when the rest of a path identifies one file.
    pub fn unresolved_vars(&self, scope: &Scope) -> Result<Vec<UnresolvedVar>> {
        let files: Vec<(String, String)> = self
            .file_paths(scope)?
            .into_iter()
            .map(|p| (p.replace('\\', "/").to_lowercase(), p))
            .collect();
        let mut by_name: std::collections::BTreeMap<String, UnresolvedVar> = Default::default();
        let mut votes: HashMap<String, HashMap<String, u32>> = HashMap::new();
        for x in self.refs(scope, "AND r.partial = 1 AND ?1 = ?1", "")? {
            let names = links::placeholders(&x.r.target);
            for name in &names {
                let v = by_name.entry(name.clone()).or_insert_with(|| UnresolvedVar {
                    name: name.clone(),
                    uses: 0,
                    script: x.script.to_string_lossy().into_owned(),
                    line: x.r.line,
                    target: x.r.target.clone(),
                    suggestion: None,
                    agree: 0,
                });
                v.uses += 1;
            }
            // `$root/raw/x.dta`: if exactly one file ends in /raw/x.dta, root is the rest.
            let [name] = names.as_slice() else { continue };
            let t = x.r.target.replace('\\', "/");
            let Some(m) = links::placeholder_at_start(&t) else { continue };
            let rest = t[m..].to_lowercase();
            if !rest.starts_with('/') || rest.len() < 2 || rest.contains('*') {
                continue;
            }
            let mut hits = files.iter().filter(|(lower, _)| lower.ends_with(&rest));
            if let (Some((_, path)), None) = (hits.next(), hits.next()) {
                // Drop as many trailing components as `rest` has. Lowercasing
                // can change a name's length in bytes, but never its separators.
                let n = rest.matches('/').count();
                let Some(cut) = path.rmatch_indices(['/', '\\']).nth(n - 1).map(|(i, _)| i) else { continue };
                let value = path[..cut].to_string();
                *votes.entry(name.clone()).or_default().entry(value).or_default() += 1;
            }
        }
        for (name, vs) in votes {
            if let (Some(v), Some((value, n))) = (by_name.get_mut(&name), vs.into_iter().max_by_key(|(_, n)| *n)) {
                v.suggestion = Some(value);
                v.agree = n;
            }
        }
        let mut out: Vec<UnresolvedVar> = by_name.into_values().collect();
        out.sort_by(|a, b| b.uses.cmp(&a.uses).then_with(|| a.name.cmp(&b.name)));
        Ok(out)
    }

    /// The scripts in `scope` that read or write `dataset`.
    pub fn dataset_links(&self, scope: &Scope, dataset: &Path) -> Result<DatasetLinks> {
        let key = dataset.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut out = DatasetLinks::default();
        for x in self.refs(scope, "AND r.name_key = ?1", &key)? {
            let cands = candidates(scope, &x.r, &x.script, &x.root);
            let certain = if cands.iter().any(|c| links::same_path(c, dataset)) {
                !x.r.partial
            } else if !cands.iter().any(|c| c.exists()) && links::tail_matches(&x.r.target, dataset) {
                false
            } else {
                continue;
            };
            let entry = ScriptUse { script: x.script.to_string_lossy().into_owned(), line: x.r.line, target: x.r.target.clone(), certain };
            match x.r.access {
                Access::Read => out.read_by.push(entry),
                Access::Write => out.written_by.push(entry),
            }
        }
        Ok(out)
    }

    /// The files a script reads and writes.
    pub fn script_links(&self, scope: &Scope, script: &Path) -> Result<ScriptLinks> {
        let mut out = ScriptLinks::default();
        let key = links::normalize(script).to_string_lossy().into_owned();
        for x in self.refs(scope, "AND f.path = ?1", &key)? {
            let cands = candidates(scope, &x.r, &x.script, &x.root);
            let found = cands.iter().find(|c| c.exists());
            let path = if x.r.partial { found } else { found.or(cands.last()) };
            let entry = FileUse {
                line: x.r.line,
                target: x.r.target.clone(),
                path: path.map(|p| p.to_string_lossy().into_owned()),
                exists: found.is_some(),
                dataset: path.is_some_and(|p| meta::is_dataset(p)),
                partial: x.r.partial,
                note: x.note.clone(),
            };
            match x.r.access {
                Access::Read => out.reads.push(entry),
                Access::Write => out.writes.push(entry),
            }
        }
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare(&format!(
            "SELECT d.name, d.kind, d.line FROM defs d JOIN files f ON f.id = d.file_id
             WHERE f.path = ?1 AND f.folder_id IN {} AND d.kind NOT IN {} ORDER BY d.line",
            scope.ids(),
            crate::syntax::DefKind::LOCAL
        ))?;
        let rows = stmt.query_map([&key], |r| Ok(Definition { name: r.get(0)?, kind: r.get(1)?, line: r.get(2)? }))?;
        out.defines = rows.collect::<std::result::Result<_, _>>()?;
        Ok(out)
    }

    /// How data flows through the project.
    pub fn graph(&self, scope: &Scope) -> Result<ProjectGraph> {
        self.graph_as(scope, &HashMap::new())
    }

    /// The same, with some files taken as having another time than their own (by `path_key`, in seconds):
    /// those written again with what they held before, which make nothing out of date.
    pub fn graph_as(&self, scope: &Scope, as_at: &HashMap<String, i64>) -> Result<ProjectGraph> {
        let (datasets, scripts): (Vec<String>, Vec<String>) = {
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let list = |kind: &str| -> Result<Vec<String>> {
                let mut stmt = db.prepare(&format!("SELECT path FROM files WHERE folder_id IN {} AND kind = ?1", scope.ids()))?;
                let rows = stmt.query_map([kind], |r| r.get(0))?;
                Ok(rows.collect::<std::result::Result<_, _>>()?)
            };
            (list("data")?, list("code")?)
        };
        let refs = self.refs(scope, "AND ?1 = ?1", "")?;

        let mut g = ProjectGraph::default();
        let mut nodes: HashMap<String, usize> = HashMap::new();
        let mut add = |g: &mut ProjectGraph, kind: NodeKind, path: String, id: String| -> String {
            if !nodes.contains_key(&id) {
                nodes.insert(id.clone(), g.nodes.len());
                g.nodes.push(GraphNode { id: id.clone(), kind, path, column: None, line: None });
            }
            id
        };
        let mut by_name: HashMap<String, Vec<String>> = HashMap::new();
        for d in &datasets {
            add(&mut g, NodeKind::Dataset, d.clone(), path_key(Path::new(d)));
            by_name.entry(links::file_name_key(d)).or_default().push(d.clone());
        }
        for s in &scripts {
            add(&mut g, NodeKind::Script, s.clone(), path_key(Path::new(s)));
        }

        // A file that does not exist yet can be named from several scripts,
        // each resolving it differently; let them agree on the likeliest path.
        let mut votes: HashMap<String, usize> = HashMap::new();
        for x in refs.iter().filter(|x| !x.r.partial) {
            let cands = candidates(scope, &x.r, &x.script, &x.root);
            if cands.iter().any(|c| c.exists()) {
                continue;
            }
            for c in cands.iter().filter(|c| scope.contains(c)) {
                *votes.entry(path_key(c)).or_default() += 1;
            }
        }

        let mut seen: HashSet<(String, String)> = HashSet::new();
        // Reads of missing files, kept until we know whether a script writes them.
        let mut missing_reads: Vec<(BrokenLink, String)> = Vec::new();
        let mut written: HashSet<String> = HashSet::new();
        // (script, file) written and (file, script) read, by node id.
        let mut writes: Vec<(String, String)> = Vec::new();
        let mut reads: Vec<(String, String)> = Vec::new();
        for x in &refs {
            let r = &x.r;
            let script_id = path_key(&x.script);
            let cands = candidates(scope, r, &x.script, &x.root);
            let (file_id, certain) = if let Some(found) = cands.iter().find(|c| c.exists()) {
                let kind = if meta::is_dataset(found) {
                    NodeKind::Dataset
                } else if links::language_of(found).is_some() {
                    NodeKind::Script
                } else {
                    NodeKind::File
                };
                // A file found by matching a path's unknown part against the files is a guess.
                (add(&mut g, kind, found.to_string_lossy().into_owned(), path_key(found)), !r.partial)
            } else if let Some(db) = (r.access == Access::Read).then(|| links::database(&r.target)).flatten() {
                (add(&mut g, NodeKind::Source, db.clone(), format!("db:{db}")), true)
            } else if let Some(d) = by_name
                .get(&links::file_name_key(&r.target))
                .and_then(|ds| ds.iter().find(|d| links::tail_matches(&r.target, Path::new(d))))
            {
                (path_key(Path::new(d)), false)
            } else {
                // No candidate at all (a share the project does not use): the script's own name for it.
                // A LaTeX document's own PDF is made beside it, wherever other scripts would be run from.
                let own_pdf = r.access == Access::Write
                    && x.script.extension().is_some_and(|e| e.eq_ignore_ascii_case("tex") || e.eq_ignore_ascii_case("ltx"))
                    && x.script.file_stem().is_some_and(|s| r.target == format!("{}.pdf", s.to_string_lossy()));
                let likely = if own_pdf { cands.first() } else { cands.iter().max_by_key(|c| (votes.get(&path_key(c)).copied().unwrap_or(0), scope.contains(c))) };
                let shown = match likely {
                    Some(l) if !r.partial => l.to_string_lossy().into_owned(),
                    _ => r.target.clone(),
                };
                let id = if r.partial { format!("?{}", r.target) } else { path_key(Path::new(&shown)) };
                if r.access == Access::Read && !r.partial {
                    missing_reads.push((BrokenLink { script: x.script.to_string_lossy().into_owned(), line: r.line, target: r.target.clone() }, id.clone()));
                }
                (add(&mut g, NodeKind::Missing, shown, id), !r.partial)
            };
            if r.access == Access::Write {
                written.insert(file_id.clone());
                writes.push((script_id.clone(), file_id.clone()));
            } else {
                reads.push((file_id.clone(), script_id.clone()));
            }
            let (from, to) = match r.access {
                Access::Read => (file_id, script_id),
                Access::Write => (script_id, file_id),
            };
            if from != to && seen.insert((from.clone(), to.clone())) {
                g.edges.push(GraphEdge { from, to, line: r.line, certain, write: r.access == Access::Write, note: x.note.clone() });
            }
        }
        // A missing input that some script writes is just not made yet.
        g.broken = missing_reads.into_iter().filter(|(_, id)| !written.contains(id)).map(|(b, _)| b).collect();
        let linked: HashSet<&String> = g.edges.iter().flat_map(|e| [&e.from, &e.to]).collect();
        // Files a script names by a pattern too many to draw one by one (`parts/{c}__A.csv`
        // over a folder of one file per firm) are used all the same.
        let patterns: Vec<links::Pattern> = refs.iter().filter(|x| x.r.partial).filter_map(|x| links::Pattern::new(&x.r.target, &x.root)).collect();
        let named = |d: &str| {
            let l = d.replace('\\', "/").to_lowercase();
            patterns.iter().any(|p| p.is_match(&l))
        };
        g.orphans = datasets.iter().filter(|d| !linked.contains(&path_key(Path::new(d))) && !named(d)).cloned().collect();
        g.stale = stale_outputs(&g.nodes, &writes, &reads, as_at);
        Ok(g)
    }
}

/// Where a reference may point, leaving out network shares the project
/// does not use.
fn candidates(scope: &Scope, r: &FileRef, script: &Path, root: &Path) -> Vec<PathBuf> {
    links::candidates(r, script, root).into_iter().filter(|c| scope.may_look_at(c)).collect()
}

#[cfg(test)]
mod tests {
    use super::super::tests::{indexed, write};
    use super::*;

    /// Shares a script names are never looked at, unless a project folder
    /// or a path variable is on that share.
    #[cfg(windows)]
    #[test]
    fn network_shares_are_looked_at_only_when_the_project_uses_them() {
        let r = |t: &str| FileRef { access: Access::Read, line: 1, target: t.into(), base: None, partial: false };
        let (root, script) = (PathBuf::from(r"C:\p"), PathBuf::from(r"C:\p\a.py"));
        let mut scope = Scope { folders: vec![(1, root.clone()), (2, PathBuf::from(r"\\Server\Team\data"))], vars: vec![] };
        for t in ["//attacker/s/x.csv", r"\\attacker\s\x.csv", r"\\.\pipe\x"] {
            assert!(candidates(&scope, &r(t), &script, &root).is_empty(), "{t}");
        }
        let x = r("x.csv");
        assert!(candidates(&scope, &FileRef { base: Some("//attacker/s".into()), ..x }, &script, &root).iter().all(|c| c.starts_with(&root)));
        assert_eq!(candidates(&scope, &r("//server/team/data/x.csv"), &script, &root).len(), 1);
        assert!(candidates(&scope, &r("//other/s/x.csv"), &script, &root).is_empty());
        scope.vars = vec![("root".into(), r"\\other\s".into())];
        assert_eq!(candidates(&scope, &r("//other/s/x.csv"), &script, &root).len(), 1);
    }

    /// raw/a.csv → clean.py → clean/b.csv → reg.py → out/t1.csv, each file `ages[i]` hours old.
    fn chain(ages: [u64; 5]) -> (tempfile::TempDir, ProjectGraph) {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        let files = [
            write(r, "raw/a.csv", b"permno\n1\n"),
            write(r, "clean.py", b"pd.read_csv('raw/a.csv').to_csv('clean/b.csv')\n"),
            write(r, "clean/b.csv", b"permno\n1\n"),
            write(r, "reg.py", b"pd.read_csv('clean/b.csv').to_csv('out/t1.csv')\n"),
            write(r, "out/t1.csv", b"beta\n1\n"),
        ];
        let now = std::time::SystemTime::now();
        for (f, h) in files.iter().zip(ages) {
            let t = now - std::time::Duration::from_secs(h * 3600);
            std::fs::File::options().write(true).open(f).unwrap().set_modified(t).unwrap();
        }
        let (index, scope) = indexed(&[r]);
        let g = index.graph(&scope).unwrap();
        (dir, g)
    }

    fn stale_names(g: &ProjectGraph) -> Vec<(String, String, bool)> {
        let name = |p: &str| Path::new(p).file_name().unwrap().to_string_lossy().into_owned();
        g.stale.iter().map(|s| (name(&s.path), name(&s.because), s.upstream)).collect()
    }

    /// One file per firm, named by a pattern in a loop: too many to draw one by one, and
    /// not orphans.
    /// A file on a share the project does not use is never looked at: the graph
    /// shows it as missing, by the name the script gives it, and is still drawn.
    #[test]
    fn a_file_on_a_share_outside_the_project_is_drawn_as_missing() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "a.py", b"import pandas as pd\ndf = pd.read_csv(r'\\\\server\\s\\x.csv')\ndf2 = pd.read_csv('//server/s/y.csv')\n");
        let (index, scope) = indexed(&[r]);
        let g = index.graph(&scope).unwrap();
        assert_eq!(g.broken.len(), 2, "{:?}", g.broken);
    }

    #[test]
    fn files_a_script_names_by_a_pattern_are_not_orphans() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        for i in 0..60 {
            write(r, &format!("parts/f{i:03}__A.csv"), b"x\n1\n");
        }
        write(r, "unused.csv", b"x\n1\n");
        write(r, "join.py", b"from pathlib import Path\nimport pandas as pd\nPARTS = Path(__file__).parent / 'parts'\nfor c in codes:\n    pd.read_csv(PARTS / f'{c}__A.csv')\n");
        let (index, scope) = indexed(&[r]);
        let g = index.graph(&scope).unwrap();
        let names: Vec<String> = g.orphans.iter().map(|o| Path::new(o).file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["unused.csv"]);
    }

    #[test]
    fn outputs_made_in_order_are_not_out_of_date() {
        let (_d, g) = chain([5, 4, 3, 2, 1]);
        assert!(g.stale.is_empty(), "{:?}", g.stale);
        let (_d, g) = chain([1, 1, 1, 1, 1]);
        assert!(g.stale.is_empty(), "the same time, as after a Git checkout: {:?}", g.stale);
    }

    #[test]
    fn an_output_older_than_its_script_may_be_out_of_date() {
        let (_d, g) = chain([5, 4, 3, 1, 2]);
        assert_eq!(stale_names(&g), [("t1.csv".into(), "reg.py".into(), false)]);
        assert_eq!(g.stale[0].newer_by, 3600);
    }

    #[test]
    fn an_output_older_than_an_input_may_be_out_of_date_and_so_may_what_is_made_from_it() {
        // raw/a.csv was downloaded again after clean/b.csv was made.
        let (_d, g) = chain([1, 5, 4, 3, 2]);
        assert_eq!(stale_names(&g), [("b.csv".into(), "a.csv".into(), false), ("t1.csv".into(), "b.csv".into(), true)]);
    }

    #[test]
    fn a_file_read_and_written_by_one_script_is_not_compared_with_itself() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        let script = write(r, "append.py", b"df = pd.read_csv('log.csv')\ndf.to_csv('log.csv')\n");
        let log = write(r, "log.csv", b"a\n1\n");
        let now = std::time::SystemTime::now();
        std::fs::File::options().write(true).open(&script).unwrap().set_modified(now - std::time::Duration::from_secs(7200)).unwrap();
        std::fs::File::options().write(true).open(&log).unwrap().set_modified(now).unwrap();
        let (index, scope) = indexed(&[r]);
        assert!(index.graph(&scope).unwrap().stale.is_empty());
    }

    #[test]
    fn a_file_a_script_makes_and_reads_back_does_not_date_its_other_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        let script = write(r, "build.py", b"df.to_csv('table1.csv')
df.to_csv('tmp.csv')
t = pd.read_csv('tmp.csv')
");
        let table = write(r, "table1.csv", b"a\n1\n");
        let tmp = write(r, "tmp.csv", b"a\n1\n");
        let now = std::time::SystemTime::now();
        let at = |p: &Path, ago: u64| std::fs::File::options().write(true).open(p).unwrap().set_modified(now - std::time::Duration::from_secs(ago)).unwrap();
        at(&script, 7200);
        at(&table, 600);
        at(&tmp, 60);
        let (index, scope) = indexed(&[r]);
        assert!(index.graph(&scope).unwrap().stale.is_empty(), "tmp.csv, written later in the same run, is no newer input");
        // The script changed since is still a reason.
        at(&script, 0);
        assert_eq!(index.graph(&scope).unwrap().stale.len(), 2);
    }

    #[test]
    fn links_across_folders() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let data = write(b.path(), "msf.csv", b"permno,ret\n1,0.1\n");
        let abs = data.to_string_lossy().replace('\\', "/");
        let script = write(a.path(), "clean.do", format!("import delimited using \"{abs}\"\ngen lev = 1\nexport delimited using out.csv\n").as_bytes());
        let (index, scope) = indexed(&[a.path(), b.path()]);
        let l = index.dataset_links(&scope, &data).unwrap();
        assert_eq!(l.read_by.len(), 1);
        assert!(l.read_by[0].certain);
        let s = index.script_links(&scope, &script).unwrap();
        assert!(s.reads[0].exists && s.reads[0].dataset);
        assert_eq!(s.defines.iter().map(|d| (d.name.as_str(), d.kind.as_str(), d.line)).collect::<Vec<_>>(), [("lev", "column", 2)]);
        let g = index.graph(&scope).unwrap();
        assert!(g.orphans.is_empty());
        assert_eq!(g.edges.len(), 2);
    }

    #[test]
    fn path_variables_resolve_links() {
        let dir = tempfile::tempdir().unwrap();
        let root = crate::files::strip_verbatim(dir.path().canonicalize().unwrap());
        let code = root.join("code");
        let data = root.join("elsewhere").join("data");
        std::fs::create_dir_all(&code).unwrap();
        std::fs::create_dir_all(data.join("raw")).unwrap();
        std::fs::write(data.join("raw").join("crsp.csv"), "permno\n1\n").unwrap();
        std::fs::write(code.join("a.do"), "use \"$root/raw/crsp.csv\", clear\nuse \"$other/x.dta\"\n").unwrap();
        let index = Index::in_memory();
        let mut scope = index.scope(&[root.to_string_lossy().into_owned()]).unwrap();
        index.scan((scope.folders[0].0, &root), &crate::settings::Settings::default(), &|_| String::new(), |_, _| {}).unwrap();

        // Unresolved: both macros are listed, and $root's value is worked out.
        let u = index.unresolved_vars(&scope).unwrap();
        assert_eq!(u.iter().map(|v| v.name.as_str()).collect::<Vec<_>>(), ["other", "root"]);
        let r = u.iter().find(|v| v.name == "root").unwrap();
        assert!(links::same_path(Path::new(r.suggestion.as_deref().unwrap()), &data), "{:?}", r.suggestion);

        // Once set, the link resolves to the file.
        let csv = data.join("raw").join("crsp.csv");
        assert!(index.dataset_links(&scope, &csv).unwrap().read_by.iter().all(|u| !u.certain));
        scope.vars = vec![("root".into(), data.to_string_lossy().into_owned())];
        let links = index.dataset_links(&scope, &csv).unwrap();
        assert!(links.read_by.iter().any(|u| u.certain), "{links:?}");
        assert_eq!(index.unresolved_vars(&scope).unwrap().len(), 1);
    }

    /// Unknown folders worked out in a scan: two paths on `$out` agree on one folder; of two
    /// datasets of one name, the script's columns say which, once the datasets have been read.
    #[test]
    fn unknown_folders_worked_out_in_a_scan() {
        let dir = tempfile::tempdir().unwrap();
        let root = crate::files::strip_verbatim(dir.path().canonicalize().unwrap());
        for (rel, text) in [
            ("data/clean/firms.csv", "gvkey,leverage,roa_w,sales_g,tangib\n1,0.1,0.2,0.3,0.4\n"),
            ("data/raw/firms.csv", "permno,ret\n1,0.1\n"),
            ("out/grid/grid.log", "x"),
            ("out/grid/grid_results.dta", "x"),
            ("old/grid.log", "x"),
            (
                "code/a.do",
                "import delimited \"$d/firms.csv\", clear\nreg leverage roa_w sales_g tangib, cluster(gvkey)\nlog using \"${out}/grid.log\"\nsave \"${out}/grid_results.dta\"\nsave \"${out}/grid_desc.dta\"\n",
            ),
        ] {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, text).unwrap();
        }
        let index = Index::in_memory();
        let scope = index.scope(&[root.to_string_lossy().into_owned()]).unwrap();
        index.scan((scope.folders[0].0, &root), &crate::settings::Settings::default(), &|_| String::new(), |_, _| {}).unwrap();
        let links = index.script_links(&scope, &root.join("code/a.do")).unwrap();
        let read = links.reads.iter().find(|u| u.target.ends_with("firms.csv")).unwrap();
        assert!(!read.partial && read.note.as_deref() == Some("columns:5"), "{read:?}");
        assert!(links::same_path(Path::new(read.path.as_deref().unwrap()), &root.join("data/clean/firms.csv")));
        let desc = links.writes.iter().find(|u| u.target.ends_with("grid_desc.dta")).unwrap();
        assert!(!desc.partial && !desc.exists && desc.note.as_deref() == Some("agree:2"), "{desc:?}");
        assert!(links::same_path(Path::new(desc.path.as_deref().unwrap()), &root.join("out/grid/grid_desc.dta")));
    }

    /// Letters whose lowercase is longer or shorter in bytes (İ, the Kelvin
    /// sign) once cut the suggested folder in the wrong place, or panicked.
    #[test]
    fn suggestions_survive_letters_that_change_length() {
        let dir = tempfile::tempdir().unwrap();
        let root = crate::files::strip_verbatim(dir.path().canonicalize().unwrap());
        let data = root.join("café");
        std::fs::create_dir_all(data.join("raw")).unwrap();
        std::fs::write(data.join("raw").join("İ.csv"), "x\n1\n").unwrap();
        std::fs::write(data.join("raw").join("\u{212A}.csv"), "x\n1\n").unwrap();
        std::fs::write(root.join("a.do"), "use \"$root/raw/İ.csv\"\nuse \"$k/raw/\u{212A}.csv\"\n").unwrap();
        let index = Index::in_memory();
        let scope = index.scope(&[root.to_string_lossy().into_owned()]).unwrap();
        index.scan((scope.folders[0].0, &root), &crate::settings::Settings::default(), &|_| String::new(), |_, _| {}).unwrap();
        let u = index.unresolved_vars(&scope).unwrap();
        for name in ["root", "k"] {
            let v = u.iter().find(|v| v.name == name).unwrap();
            assert!(links::same_path(Path::new(v.suggestion.as_deref().unwrap()), &data), "{name}: {:?}", v.suggestion);
        }
    }

    #[test]
    fn project_graph() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, "raw/msf.csv", b"permno,ret\n1,0.1\n");
        write(root, "raw/unused.csv", b"x\n1\n");
        write(root, "clean/panel.csv", b"permno\n1\n");
        write(root, "figs/f1.png", b"png");
        write(root, "01_clean.py", b"pd.read_csv('raw/msf.csv').to_csv('clean/panel.csv')\npd.read_csv('raw/gone.csv')\n");
        write(root, "02_plot.py", b"df = pd.read_csv('clean/panel.csv')\nplt.savefig('figs/f1.png')\nplt.savefig('figs/f2.png')\n");
        write(root, "plot.R", b"ggsave(\"figures/f3.pdf\")\n");
        write(root, "paper/main.tex", br"\documentclass{article} \includegraphics{../figures/f3}");
        let (index, scope) = indexed(&[root]);
        let g = index.graph(&scope).unwrap();
        let name = |id: &str| Path::new(&g.nodes.iter().find(|n| n.id == id).unwrap().path).file_name().unwrap().to_string_lossy().into_owned();
        let edges: HashSet<(String, String)> = g.edges.iter().map(|e| (name(&e.from), name(&e.to))).collect();
        for e in [
            ("01_clean.py", "panel.csv"),
            ("msf.csv", "01_clean.py"),
            ("gone.csv", "01_clean.py"),
            ("02_plot.py", "f2.png"),
            ("plot.R", "f3.pdf"),
            ("f3.pdf", "main.tex"),
            ("main.tex", "main.pdf"),
        ] {
            assert!(edges.contains(&(e.0.into(), e.1.into())), "missing {e:?} in {edges:?}");
        }
        assert_eq!(g.nodes.iter().filter(|n| n.path.ends_with("f3.pdf")).count(), 1);
        assert_eq!(g.orphans.len(), 1, "{:?}", g.orphans);
        assert!(g.orphans[0].ends_with("unused.csv"));
        assert_eq!(g.broken.len(), 1);
    }

    /// Paths worked out across the project's scripts: a master do-file runs a config that sets
    /// the folders, then do-files that use them in loops; a Python script imports its folders from
    /// a module that finds them from its own place; an R script sources its paths; a SAS program
    /// names a library.
    #[test]
    fn links_across_scripts() {
        let dir = tempfile::tempdir().unwrap();
        let root = crate::files::strip_verbatim(dir.path().canonicalize().unwrap());
        for y in [2001, 2002] {
            write(&root, &format!("data/raw/firms_{y}.dta"), b"x");
        }
        write(&root, "data/raw/prices.csv", b"x\n");
        write(&root, "data/raw/funda.sas7bdat", b"x");
        write(&root, "code/config.do", b"global data \"`c(pwd)'/data\"\nglobal out \"$data/clean\"\n");
        write(&root, "master.do", b"do code/config.do\ndo code/clean.do\n");
        write(&root, "code/clean.do", b"foreach y in 2001 2002 {\n  use \"$data/raw/firms_`y'.dta\", clear\n  save \"$out/firms_`y'\", replace\n}\n");
        write(&root, "src/paths.py", b"from pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\nRAW = ROOT / 'data' / 'raw'\n");
        write(&root, "src/build.py", b"from paths import RAW\nimport pandas as pd\npd.read_csv(RAW / 'prices.csv')\n");
        write(&root, "R/paths.R", b"raw <- \"data/raw\"\n");
        write(&root, "R/run.R", b"source(\"R/paths.R\")\nd <- read.csv(file.path(raw, \"prices.csv\"))\n");
        write(&root, "sas/run.sas", b"libname raw \"../data/raw\";\ndata x; set raw.funda; run;\n");
        let (index, scope) = indexed(&[&root]);
        let g = index.graph(&scope).unwrap();
        let name = |id: &str| Path::new(&g.nodes.iter().find(|n| n.id == id).unwrap().path).file_name().unwrap().to_string_lossy().into_owned();
        let edges: HashSet<(String, String, bool)> = g.edges.iter().map(|e| (name(&e.from), name(&e.to), e.certain)).collect();
        for e in [
            ("firms_2001.dta", "clean.do"),
            ("firms_2002.dta", "clean.do"),
            ("clean.do", "firms_2001.dta"),
            ("config.do", "master.do"),
            ("clean.do", "master.do"),
            ("prices.csv", "build.py"),
            ("paths.R", "run.R"),
            ("prices.csv", "run.R"),
            ("funda.sas7bdat", "run.sas"),
        ] {
            assert!(edges.contains(&(e.0.into(), e.1.into(), true)), "missing {e:?} in {edges:?}");
        }
        // The outputs are written where the config says, though they do not exist yet.
        assert!(g.nodes.iter().any(|n| n.path.replace('\\', "/").ends_with("data/clean/firms_2002.dta")), "{:?}", g.nodes);
    }
}

/// The lineage graph of one real project, read only, with the index in memory:
/// `FRDS_GRAPH_REAL=<project>`; what it links and what it leaves out.
#[cfg(test)]
mod real {
    use super::*;

    #[test]
    #[ignore]
    fn graph_of_a_real_project() {
        let Ok(root) = std::env::var("FRDS_GRAPH_REAL") else { return };
        let root = PathBuf::from(root);
        let index = super::super::Index::in_memory();
        let scope = index.scope(&[root.to_string_lossy().into_owned()]).unwrap();
        let t = std::time::Instant::now();
        let folder = (scope.folders[0].0, scope.folders[0].1.as_path());
        // Told twice: links worked out once the scripts are read, then the datasets read. Stops
        // there: the rest of a large project (texts, papers) is not needed for this.
        let mut told = 0;
        let _ = index.scan_with(folder, &crate::settings::Settings::default(), &|_| String::new(), |_, _| {}, &mut || {
            told += 1;
            let s = index.summary(&scope).unwrap();
            let g = index.graph(&scope).unwrap();
            let count = |k: NodeKind| g.nodes.iter().filter(|n| n.kind == k).count();
            println!("linked after {:.1}s: {} scripts, {} datasets indexed", t.elapsed().as_secs_f64(), s.scripts, s.datasets);
            println!(
                "graph: {} datasets, {} scripts, {} files, {} missing; {} edges; {} orphans; {} broken; {} stale",
                count(NodeKind::Dataset),
                count(NodeKind::Script),
                count(NodeKind::File),
                count(NodeKind::Missing),
                g.edges.len(),
                g.orphans.len(),
                g.broken.len(),
                g.stale.len()
            );
            if told < 2 {
                return;
            }
            for o in g.orphans.iter().take(25) {
                println!("orphan: {o}");
            }
            std::process::exit(0);
        });
    }

    /// The whole scan of a real project, read only: `FRDS_SCAN_REAL=<project>`; how long,
    /// and the bulk folders it found.
    #[test]
    #[ignore]
    fn scan_of_a_real_project() {
        let Ok(root) = std::env::var("FRDS_SCAN_REAL") else { return };
        let root = PathBuf::from(root);
        let index = super::super::Index::in_memory();
        let scope = index.scope(&[root.to_string_lossy().into_owned()]).unwrap();
        let t = std::time::Instant::now();
        let folder = (scope.folders[0].0, scope.folders[0].1.as_path());
        let mut when = Vec::new();
        let r = index
            .scan_with(folder, &crate::settings::Settings::default(), &|_| String::new(), |_, _| {}, &mut || when.push(t.elapsed().as_secs_f64()))
            .unwrap();
        println!("scan: {:.1}s, told at {when:?}, {r:?}", t.elapsed().as_secs_f64());
        let s = index.summary(&scope).unwrap();
        println!("summary: {} files, {} scripts, {} datasets, {} texts", s.files, s.scripts, s.datasets, s.texts);
        for b in &s.bulk {
            println!("bulk: {} .{} files in {}", b.files, b.ext, b.path);
        }
    }
}
