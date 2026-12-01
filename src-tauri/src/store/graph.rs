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
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphEdge {
    pub from: String,
    pub to: String,
    pub line: u32,
    pub certain: bool,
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
fn path_key(p: &Path) -> String {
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
            let (script, folder, r) = row?;
            let root = scope.root_of(folder).map(Path::to_path_buf).unwrap_or_default();
            out.push(Ref { script: PathBuf::from(script), root, r });
        }
        Ok(out)
    }

    /// The scripts in `scope` that read or write `dataset`.
    pub fn dataset_links(&self, scope: &Scope, dataset: &Path) -> Result<DatasetLinks> {
        let key = dataset.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut out = DatasetLinks::default();
        for x in self.refs(scope, "AND r.name_key = ?1", &key)? {
            let cands = links::candidates(&x.r, &x.script, &x.root);
            let certain = if cands.iter().any(|c| links::same_path(c, dataset)) {
                true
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
            let cands = links::candidates(&x.r, &x.script, &x.root);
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
                g.nodes.push(GraphNode { id: id.clone(), kind, path });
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
            let cands = links::candidates(&x.r, &x.script, &x.root);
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
            let cands = links::candidates(r, &x.script, &x.root);
            let (file_id, certain) = if let Some(found) = cands.iter().find(|c| c.exists()) {
                let kind = if meta::is_dataset(found) {
                    NodeKind::Dataset
                } else if links::language_of(found).is_some() {
                    NodeKind::Script
                } else {
                    NodeKind::File
                };
                (add(&mut g, kind, found.to_string_lossy().into_owned(), path_key(found)), true)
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

#[cfg(test)]
mod tests {
    use super::super::tests::{indexed, write};
    use super::*;

    #[test]
    fn links_across_folders() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let data = write(b.path(), "msf.csv", b"permno,ret\n1,0.1\n");
        let abs = data.to_string_lossy().replace('\\', "/");
        let script = write(a.path(), "clean.do", format!("import delimited using \"{abs}\"\nexport delimited using out.csv\n").as_bytes());
        let (index, scope) = indexed(&[a.path(), b.path()]);
        let l = index.dataset_links(&scope, &data).unwrap();
        assert_eq!(l.read_by.len(), 1);
        assert!(l.read_by[0].certain);
        let s = index.script_links(&scope, &script).unwrap();
        assert!(s.reads[0].exists && s.reads[0].dataset);
        let g = index.graph(&scope).unwrap();
        assert!(g.orphans.is_empty());
        assert_eq!(g.edges.len(), 2);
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
}
