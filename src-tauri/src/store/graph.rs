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

#[derive(Debug, Clone, Default, Serialize)]
pub struct ProjectGraph {
    pub nodes: Vec<GraphNode>,
    pub edges: Vec<GraphEdge>,
    pub orphans: Vec<String>,
    pub broken: Vec<BrokenLink>,
}

/// A reference with the script it is in and that script's folder.
struct Ref {
    script: PathBuf,
    root: PathBuf,
    r: FileRef,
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
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare(&format!(
            "SELECT f.path, f.folder_id, r.access, r.line, r.target, r.base, r.partial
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
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (script, folder, mut r) = row?;
            // Fill in path variables the project has set.
            if r.partial && !scope.vars.is_empty() {
                let t = links::substitute(&r.target, &scope.vars);
                if t != r.target {
                    r.partial = !links::placeholders(&t).is_empty() || t.contains('*');
                    r.target = t;
                }
            }
            let root = scope.root_of(folder).map(Path::to_path_buf).unwrap_or_default();
            out.push(Ref { script: PathBuf::from(script), root, r });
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
            };
            match x.r.access {
                Access::Read => out.reads.push(entry),
                Access::Write => out.writes.push(entry),
            }
        }
        let db = self.db.lock().unwrap();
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
        let (datasets, scripts): (Vec<String>, Vec<String>) = {
            let db = self.db.lock().unwrap();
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
            } else if let Some(d) = by_name
                .get(&links::file_name_key(&r.target))
                .and_then(|ds| ds.iter().find(|d| links::tail_matches(&r.target, Path::new(d))))
            {
                (path_key(Path::new(d)), false)
            } else {
                let likely = cands.iter().max_by_key(|c| (votes.get(&path_key(c)).copied().unwrap_or(0), scope.contains(c))).unwrap();
                let shown = if r.partial { r.target.clone() } else { likely.to_string_lossy().into_owned() };
                let id = if r.partial { format!("?{}", r.target) } else { path_key(Path::new(&shown)) };
                if r.access == Access::Read && !r.partial {
                    missing_reads.push((BrokenLink { script: x.script.to_string_lossy().into_owned(), line: r.line, target: r.target.clone() }, id.clone()));
                }
                (add(&mut g, NodeKind::Missing, shown, id), !r.partial)
            };
            if r.access == Access::Write {
                written.insert(file_id.clone());
            }
            let (from, to) = match r.access {
                Access::Read => (file_id, script_id),
                Access::Write => (script_id, file_id),
            };
            if from != to && seen.insert((from.clone(), to.clone())) {
                g.edges.push(GraphEdge { from, to, line: r.line, certain });
            }
        }
        // A missing input that some script writes is just not made yet.
        g.broken = missing_reads.into_iter().filter(|(_, id)| !written.contains(id)).map(|(b, _)| b).collect();
        let linked: HashSet<&String> = g.edges.iter().flat_map(|e| [&e.from, &e.to]).collect();
        g.orphans = datasets.iter().filter(|d| !linked.contains(&path_key(Path::new(d)))).cloned().collect();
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
