//! What each file of a project is for: raw data, derived data, a script, an
//! output, a document or something else. Worked out from the lineage graph,
//! once per project until the index changes, and corrected by the user's own
//! choices from the library. The side bar's view by role and Timeline read it.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::store::{path_key_of, Index, NodeKind, ProjectGraph, RoleSource, Scope};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileRole {
    Raw,
    Derived,
    Script,
    Output,
    Document,
    Other,
}

impl FileRole {
    pub const ALL: [FileRole; 6] = [FileRole::Raw, FileRole::Derived, FileRole::Script, FileRole::Output, FileRole::Document, FileRole::Other];

    pub fn parse(s: &str) -> Option<FileRole> {
        Some(match s {
            "raw" => FileRole::Raw,
            "derived" => FileRole::Derived,
            "script" => FileRole::Script,
            "output" => FileRole::Output,
            "document" => FileRole::Document,
            "other" => FileRole::Other,
            _ => return None,
        })
    }
}

/// Code frds reads that is a document, not a script that is run: LaTeX and BibTeX.
const DOCUMENT_CODE: [&str; 4] = ["tex", "bib", "sty", "cls"];

/// Each file's role, in the order given, from its kind (as the index names
/// it) and the links scripts make to it.
pub fn classify(files: &[(String, String)], g: &ProjectGraph) -> Vec<FileRole> {
    let kinds: HashMap<&str, NodeKind> = g.nodes.iter().map(|n| (n.id.as_str(), n.kind)).collect();
    let path_of: HashMap<&str, &str> = g.nodes.iter().map(|n| (n.id.as_str(), n.path.as_str())).collect();
    let mut written = HashSet::new();
    let mut read = HashSet::new();
    for e in &g.edges {
        let (Some(a), Some(b)) = (kinds.get(e.from.as_str()), kinds.get(e.to.as_str())) else { continue };
        if matches!(a, NodeKind::Missing | NodeKind::Source) || matches!(b, NodeKind::Missing | NodeKind::Source) {
            continue;
        }
        if e.write {
            written.insert(path_key_of(path_of[e.to.as_str()]));
        } else {
            read.insert(path_key_of(path_of[e.from.as_str()]));
        }
    }
    files
        .iter()
        .map(|(path, kind)| {
            let k = path_key_of(path);
            let w = written.contains(&k);
            match kind.as_str() {
                "data" if w => FileRole::Derived,
                "data" => FileRole::Raw,
                _ if w => FileRole::Output,
                "code" => {
                    let ext = Path::new(path).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
                    if DOCUMENT_CODE.contains(&ext.as_str()) { FileRole::Document } else { FileRole::Script }
                }
                "paper" | "text" => FileRole::Document,
                _ if read.contains(&k) => FileRole::Document,
                _ => FileRole::Other,
            }
        })
        .collect()
}

/// One file with the role frds worked out for it.
#[derive(Debug, Clone)]
pub struct Entry {
    pub path: String,
    pub key: String,
    name_lc: String,
    folder_lc: String,
    /// The extension, lower case, without the dot; empty if none.
    ext: String,
    pub kind: String,
    pub size: i64,
    pub mtime: i64,
    pub bulk: bool,
    pub auto: FileRole,
}

/// A project's files with their roles, as worked out at one time.
#[derive(Debug, Default)]
pub struct Classified {
    pub files: Vec<Entry>,
    by_key: HashMap<String, usize>,
}

impl Classified {
    pub fn new(sources: Vec<RoleSource>, roles: Vec<FileRole>) -> Classified {
        let mut c = Classified::default();
        for (s, auto) in sources.into_iter().zip(roles) {
            let key = path_key_of(&s.path);
            let p = Path::new(&s.path);
            let name_lc = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            let folder_lc = p.parent().map(|f| f.to_string_lossy().to_lowercase()).unwrap_or_default();
            c.by_key.insert(key.clone(), c.files.len());
            let ext = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            c.files.push(Entry { path: s.path, key, name_lc, folder_lc, ext, kind: s.kind, size: s.size, mtime: s.mtime, bulk: s.bulk, auto });
        }
        c
    }

    /// A file's role, the user's if they gave one.
    pub fn role_of(&self, path: &str, fixes: &HashMap<String, String>) -> Option<FileRole> {
        let key = path_key_of(path);
        let e = &self.files[*self.by_key.get(&key)?];
        Some(fixed(e, fixes).unwrap_or(e.auto))
    }
}

fn fixed(e: &Entry, fixes: &HashMap<String, String>) -> Option<FileRole> {
    fixes.get(&e.key).and_then(|r| FileRole::parse(r))
}

/// How many files each role has, split by type (extension), and how many were
/// left out for being in bulk folders.
#[derive(Debug, Serialize, PartialEq)]
pub struct RoleCounts {
    pub counts: HashMap<FileRole, u64>,
    /// Each role's types, the most common first.
    pub types: HashMap<FileRole, Vec<TypeCount>>,
    pub bulk: u64,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct TypeCount {
    /// Lower case, without the dot; empty for files without one.
    pub ext: String,
    /// The kind the index gives its files (data, code…), the first seen.
    pub kind: String,
    pub count: u64,
}

pub fn counts(c: &Classified, fixes: &HashMap<String, String>) -> RoleCounts {
    let mut counts: HashMap<FileRole, u64> = FileRole::ALL.iter().map(|r| (*r, 0)).collect();
    let mut by: HashMap<(FileRole, &str), (&str, u64)> = HashMap::new();
    let mut bulk = 0;
    for e in &c.files {
        let fix = fixed(e, fixes);
        if e.bulk && fix.is_none() {
            bulk += 1;
            continue;
        }
        let role = fix.unwrap_or(e.auto);
        *counts.entry(role).or_default() += 1;
        by.entry((role, e.ext.as_str())).or_insert((e.kind.as_str(), 0)).1 += 1;
    }
    let mut types: HashMap<FileRole, Vec<TypeCount>> = FileRole::ALL.iter().map(|r| (*r, Vec::new())).collect();
    for ((role, ext), (kind, count)) in by {
        types.entry(role).or_default().push(TypeCount { ext: ext.to_string(), kind: kind.to_string(), count });
    }
    for list in types.values_mut() {
        list.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.ext.cmp(&b.ext)));
    }
    RoleCounts { counts, types, bulk }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SortKey {
    Name,
    Folder,
    Kind,
    Size,
    Modified,
}

/// One page of a role's files, of one type if `ext` is given, sorted and filtered.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PageQuery {
    #[serde(default)]
    pub role: Option<FileRole>,
    #[serde(default)]
    pub ext: Option<String>,
    pub sort: SortKey,
    pub desc: bool,
    #[serde(default)]
    pub filter: String,
    pub offset: usize,
    pub limit: usize,
}

#[derive(Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RoleFile {
    pub path: String,
    pub kind: String,
    pub size: i64,
    pub mtime: i64,
    /// The user gave it this role.
    pub set: bool,
}

#[derive(Debug, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RolePage {
    /// Files matching, before paging.
    pub total: u64,
    pub size: i64,
    pub files: Vec<RoleFile>,
}

pub fn page(c: &Classified, fixes: &HashMap<String, String>, q: &PageQuery) -> RolePage {
    let filter = q.filter.trim().to_lowercase();
    let mut hits: Vec<(&Entry, bool)> = c
        .files
        .iter()
        .filter_map(|e| {
            let fix = fixed(e, fixes);
            let wanted = q.role.is_none_or(|r| r == fix.unwrap_or(e.auto)) && q.ext.as_ref().is_none_or(|x| e.ext == x.to_lowercase());
            if !wanted || (e.bulk && fix.is_none()) {
                return None;
            }
            if !filter.is_empty() && !e.name_lc.contains(&filter) && !e.folder_lc.contains(&filter) {
                return None;
            }
            Some((e, fix.is_some()))
        })
        .collect();
    hits.sort_by(|(a, _), (b, _)| {
        let o = match q.sort {
            SortKey::Name => a.name_lc.cmp(&b.name_lc),
            SortKey::Folder => a.folder_lc.cmp(&b.folder_lc).then_with(|| a.name_lc.cmp(&b.name_lc)),
            SortKey::Kind => a.kind.cmp(&b.kind).then_with(|| ext(&a.name_lc).cmp(ext(&b.name_lc))),
            SortKey::Size => a.size.cmp(&b.size),
            SortKey::Modified => a.mtime.cmp(&b.mtime),
        }
        .then_with(|| a.key.cmp(&b.key));
        if q.desc { o.reverse() } else { o }
    });
    let size = hits.iter().map(|(e, _)| e.size).sum();
    let files = hits
        .iter()
        .skip(q.offset)
        .take(q.limit)
        .map(|(e, set)| RoleFile { path: e.path.clone(), kind: e.kind.clone(), size: e.size, mtime: e.mtime, set: *set })
        .collect();
    RolePage { total: hits.len() as u64, size, files }
}

fn ext(name: &str) -> &str {
    name.rsplit_once('.').map(|(_, e)| e).unwrap_or("")
}

/// The project's files with their roles, worked out once and kept until the
/// index changes or the project's folders or path variables do.
#[derive(Default)]
pub struct RoleCache {
    inner: Mutex<Option<(String, Arc<Classified>)>>,
}

impl RoleCache {
    pub fn clear(&self) {
        *self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    pub fn get(&self, index: &Index, scope: &Scope) -> Result<Arc<Classified>> {
        let id = format!("{:?}|{:?}", scope.folders, scope.vars);
        // Held while building, so two callers don't work it out twice.
        let mut inner = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((k, c)) = inner.as_ref() {
            if *k == id {
                return Ok(c.clone());
            }
        }
        let sources = index.role_files(scope)?;
        let g = index.graph(scope)?;
        let files: Vec<(String, String)> = sources.iter().map(|s| (s.path.clone(), s.kind.clone())).collect();
        let c = Arc::new(Classified::new(sources, classify(&files, &g)));
        *inner = Some((id, c.clone()));
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{GraphEdge, GraphNode};

    fn node(kind: NodeKind, path: &str) -> GraphNode {
        GraphNode { id: path_key_of(path), kind, path: path.to_string(), column: None, line: None }
    }

    fn edge(from: &str, to: &str, write: bool) -> GraphEdge {
        GraphEdge { from: path_key_of(from), to: path_key_of(to), line: 1, certain: true, write, note: None }
    }

    fn files(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter().map(|(p, k)| (p.to_string(), k.to_string())).collect()
    }

    #[test]
    fn raw_and_derived() {
        let g = ProjectGraph {
            nodes: vec![node(NodeKind::Dataset, "/p/raw.dta"), node(NodeKind::Script, "/p/clean.do"), node(NodeKind::Dataset, "/p/clean.dta")],
            edges: vec![edge("/p/raw.dta", "/p/clean.do", false), edge("/p/clean.do", "/p/clean.dta", true)],
            ..Default::default()
        };
        let r = classify(&files(&[("/p/raw.dta", "data"), ("/p/clean.dta", "data"), ("/p/clean.do", "code")]), &g);
        assert_eq!(r, [FileRole::Raw, FileRole::Derived, FileRole::Script]);
    }

    #[test]
    fn outputs() {
        let g = ProjectGraph {
            nodes: vec![node(NodeKind::Script, "/p/a.py"), node(NodeKind::File, "/p/fig.png"), node(NodeKind::Script, "/p/t1.tex")],
            edges: vec![edge("/p/a.py", "/p/fig.png", true), edge("/p/a.py", "/p/t1.tex", true)],
            ..Default::default()
        };
        let r = classify(&files(&[("/p/fig.png", "other"), ("/p/t1.tex", "code")]), &g);
        assert_eq!(r, [FileRole::Output, FileRole::Output]);
    }

    #[test]
    fn scripts_and_documents() {
        let g = ProjectGraph {
            nodes: vec![node(NodeKind::File, "/p/list.xyz"), node(NodeKind::Script, "/p/a.py")],
            edges: vec![edge("/p/list.xyz", "/p/a.py", false)],
            ..Default::default()
        };
        let r = classify(
            &files(&[("/p/a.py", "code"), ("/p/paper.tex", "code"), ("/p/refs.BIB", "code"), ("/p/x.pdf", "paper"), ("/p/n.md", "text"), ("/p/list.xyz", "other")]),
            &g,
        );
        assert_eq!(r, [FileRole::Script, FileRole::Document, FileRole::Document, FileRole::Document, FileRole::Document, FileRole::Document]);
    }

    #[test]
    fn other_and_missing() {
        let g = ProjectGraph {
            nodes: vec![node(NodeKind::Script, "/p/a.py"), node(NodeKind::Missing, "/p/b.dta")],
            edges: vec![edge("/p/a.py", "/p/b.dta", true)],
            ..Default::default()
        };
        let r = classify(&files(&[("/p/x.zip", "other"), ("/p/b.dta", "data")]), &g);
        assert_eq!(r, [FileRole::Other, FileRole::Raw]);
    }

    fn source(path: &str, kind: &str, size: i64, bulk: bool) -> RoleSource {
        RoleSource { path: path.to_string(), kind: kind.to_string(), size, mtime: size, bulk }
    }

    fn fixes(list: &[(&str, &str)]) -> HashMap<String, String> {
        list.iter().map(|(p, r)| (path_key_of(p), r.to_string())).collect()
    }

    #[test]
    fn counts_apply_corrections() {
        let c = Classified::new(vec![source("/p/a.dta", "data", 1, false), source("/p/b.dta", "data", 1, false)], vec![FileRole::Raw, FileRole::Raw]);
        let n = counts(&c, &fixes(&[("/p/a.dta", "script")]));
        assert_eq!(n.counts[&FileRole::Raw], 1);
        assert_eq!(n.counts[&FileRole::Script], 1);
        assert_eq!(c.role_of("/p/a.dta", &fixes(&[("/p/a.dta", "script")])), Some(FileRole::Script));
    }

    #[test]
    fn bulk_left_out_unless_corrected() {
        let c = Classified::new(vec![source("/p/bulk/1.txt", "text", 1, true), source("/p/bulk/2.txt", "text", 1, true)], vec![FileRole::Document; 2]);
        let f = fixes(&[("/p/bulk/1.txt", "document")]);
        let n = counts(&c, &f);
        assert_eq!((n.counts[&FileRole::Document], n.bulk), (1, 1));
        let q = PageQuery { ext: None, role: Some(FileRole::Document), sort: SortKey::Name, desc: false, filter: String::new(), offset: 0, limit: 10 };
        assert_eq!(page(&c, &f, &q).files.len(), 1);
    }

    #[test]
    fn page_sorts_filters_and_pages() {
        let c = Classified::new(
            vec![
                source("/p/clean/a.dta", "data", 5, false),
                source("/p/clean/b.dta", "data", 9, false),
                source("/p/CLEANER/c.dta", "data", 7, false),
                source("/p/raw/d.dta", "data", 8, false),
            ],
            vec![FileRole::Derived; 4],
        );
        let f = fixes(&[("/p/clean/a.dta", "derived")]);
        let q = PageQuery { ext: None, role: Some(FileRole::Derived), sort: SortKey::Size, desc: true, filter: "Clean".into(), offset: 1, limit: 2 };
        let p = page(&c, &f, &q);
        assert_eq!(p.total, 3);
        assert_eq!(p.size, 21);
        let paths: Vec<&str> = p.files.iter().map(|x| x.path.as_str()).collect();
        assert_eq!(paths, ["/p/CLEANER/c.dta", "/p/clean/a.dta"]);
        assert_eq!(p.files.iter().map(|x| x.set).collect::<Vec<_>>(), [false, true]);
    }

    #[test]
    fn roles_split_by_type() {
        let c = Classified::new(
            vec![source("/p/a.DTA", "data", 1, false), source("/p/b.dta", "data", 1, false), source("/p/c.csv", "data", 1, false), source("/p/README", "other", 1, false), source("/p/bulk/d.dta", "data", 1, true)],
            vec![FileRole::Raw, FileRole::Raw, FileRole::Raw, FileRole::Other, FileRole::Raw],
        );
        let n = counts(&c, &HashMap::new());
        let raw: Vec<(&str, u64)> = n.types[&FileRole::Raw].iter().map(|t| (t.ext.as_str(), t.count)).collect();
        assert_eq!(raw, [("dta", 2), ("csv", 1)]);
        assert_eq!(n.types[&FileRole::Other][0].ext, "");
        assert!(n.types[&FileRole::Script].is_empty());
        assert_eq!(n.bulk, 1);
        // A role's files of one type; a correction moves a file's type with it.
        let f = fixes(&[("/p/b.dta", "script")]);
        let q = PageQuery { role: Some(FileRole::Raw), ext: Some("dta".into()), sort: SortKey::Name, desc: false, filter: String::new(), offset: 0, limit: 10 };
        let p = page(&c, &f, &q);
        assert_eq!(p.files.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["/p/a.DTA"]);
        assert_eq!(counts(&c, &f).types[&FileRole::Script][0].ext, "dta");
    }

    #[test]
    fn hundred_thousand_files_fast() {
        let n = 100_000;
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut list = Vec::new();
        for i in 0..n {
            let path = format!("/p/f{}/file{i}.{}", i % 500, if i % 5 == 0 { "do" } else { "dta" });
            let kind = if i % 5 == 0 { "code" } else { "data" };
            if i < 20_000 {
                nodes.push(node(if i % 5 == 0 { NodeKind::Script } else { NodeKind::Dataset }, &path));
            }
            list.push((path, kind.to_string()));
        }
        for i in (0..20_000).step_by(5) {
            edges.push(edge(&list[i].0, &list[i + 1].0, true));
            edges.push(edge(&list[i + 2].0, &list[i].0, false));
        }
        let g = ProjectGraph { nodes, edges, ..Default::default() };
        let sources: Vec<RoleSource> = list.iter().enumerate().map(|(i, (p, k))| source(p, k, i as i64, false)).collect();
        let start = std::time::Instant::now();
        let c = Classified::new(sources, classify(&list, &g));
        let n = counts(&c, &HashMap::new());
        let q = PageQuery { ext: None, role: Some(FileRole::Raw), sort: SortKey::Size, desc: true, filter: String::new(), offset: 0, limit: 200 };
        let p = page(&c, &HashMap::new(), &q);
        let took = start.elapsed();
        assert_eq!(n.counts[&FileRole::Derived], 4_000);
        assert_eq!(p.files.len(), 200);
        let most = if cfg!(debug_assertions) { 2_000 } else { 200 };
        assert!(took.as_millis() < most, "took {took:?}");
    }
}
