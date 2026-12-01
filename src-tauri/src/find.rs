//! Finding files across a project, and the tags, notes and saved searches
//! people attach to them. All of it is kept in the index, never in the project.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::index::Index;
use crate::meta::Variable;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HitKind {
    Dataset,
    Script,
    Paper,
    File,
}

#[derive(Debug, Clone, Serialize)]
pub struct Snippet {
    pub line: Option<u32>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileHit {
    pub path: String,
    pub kind: HitKind,
    pub format: Option<String>,
    pub rows: Option<u64>,
    pub variable_count: Option<u64>,
    /// Variables that matched, for datasets.
    pub matches: Vec<Variable>,
    /// Lines or passages that matched.
    pub snippets: Vec<Snippet>,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Note {
    pub tags: Vec<String>,
    pub note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SmartFolder {
    pub id: i64,
    pub name: String,
    pub query: String,
}

#[derive(Default)]
struct Detail {
    matches: Vec<Variable>,
    snippets: Vec<Snippet>,
}

fn prefix(root: &Path) -> String {
    let mut s = root.to_string_lossy().into_owned();
    if !s.ends_with(std::path::MAIN_SEPARATOR) {
        s.push(std::path::MAIN_SEPARATOR);
    }
    s
}

fn clean_tags(tags: &[String]) -> Vec<String> {
    let mut out: Vec<String> = tags
        .iter()
        .flat_map(|t| t.split(','))
        .map(|t| t.trim().trim_start_matches('#').to_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    out.sort();
    out.dedup();
    out
}

fn split_tags(s: &str) -> Vec<String> {
    s.split(',').filter(|t| !t.is_empty()).map(String::from).collect()
}

/// A word for an FTS query, matching words that start with it.
fn fts_term(word: &str) -> String {
    format!("\"{}\"*", word.replace('"', ""))
}

impl Index {
    /// Files under `root` matching every term of `query`.
    ///
    /// - a plain word matches datasets with that variable (see `search`)
    /// - `tag:name` matches files tagged `name`
    /// - `reads:x` and `writes:x` match scripts that read or write a path containing `x`
    /// - `text:x` matches scripts and notes containing words starting with `x`
    pub fn find(&self, root: &Path, query: &str, limit: usize) -> Result<Vec<FileHit>> {
        let terms: Vec<&str> = query.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()).collect();
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let root_prefix = prefix(root);
        let mut result: Option<BTreeMap<String, Detail>> = None;

        for term in terms {
            let mut found: BTreeMap<String, Detail> = BTreeMap::new();
            let (op, arg) = match term.split_once(':') {
                // Variable names are matched as written; Stata and Python are case-sensitive.
                Some(("uses", arg)) if !arg.is_empty() => ("uses", arg.to_string()),
                Some((op, arg)) if matches!(op, "tag" | "reads" | "writes" | "text") && !arg.is_empty() => {
                    (op, arg.to_lowercase())
                }
                _ => ("var", term.to_lowercase()),
            };
            match op {
                "uses" => {
                    for u in self.variable_uses(root, &arg, None)? {
                        found.entry(u.script).or_default().snippets.push(Snippet { line: Some(u.line), text: u.text });
                    }
                }
                "var" => {
                    for hit in self.search(root, &arg, usize::MAX)? {
                        found.entry(hit.path).or_default().matches = hit.matches;
                    }
                }
                "tag" => {
                    let db = self.db.lock().unwrap();
                    let mut stmt = db.prepare(
                        "SELECT path FROM notes WHERE substr(path, 1, length(?1)) = ?1
                         AND instr(',' || tags || ',', ',' || ?2 || ',') > 0",
                    )?;
                    for p in stmt.query_map(params![root_prefix, arg], |r| r.get::<_, String>(0))? {
                        found.entry(p?).or_default();
                    }
                }
                "reads" | "writes" => {
                    let access = if op == "reads" { "read" } else { "write" };
                    let db = self.db.lock().unwrap();
                    let mut stmt = db.prepare(
                        "SELECT s.path, r.line, r.target FROM refs r JOIN scripts s ON s.id = r.script_id
                         WHERE substr(s.path, 1, length(?1)) = ?1 AND r.access = ?2
                           AND instr(lower(replace(r.target, '\\', '/')), ?3) > 0
                         ORDER BY s.path, r.line",
                    )?;
                    let rows = stmt.query_map(params![root_prefix, access, arg.replace('\\', "/")], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, u32>(1)?, r.get::<_, String>(2)?))
                    })?;
                    for row in rows {
                        let (path, line, target) = row?;
                        found.entry(path).or_default().snippets.push(Snippet { line: Some(line), text: target });
                    }
                }
                _ => {
                    let db = self.db.lock().unwrap();
                    let mut stmt = db.prepare(
                        "SELECT path, snippet(texts, 2, '«', '»', '…', 10) FROM texts
                         WHERE texts MATCH ?2 AND substr(path, 1, length(?1)) = ?1
                         ORDER BY rank LIMIT 1000",
                    )?;
                    let rows =
                        stmt.query_map(params![root_prefix, fts_term(&arg)], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
                    for row in rows {
                        let (path, text) = row?;
                        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
                        found.entry(path).or_default().snippets.push(Snippet { line: None, text });
                    }
                }
            }
            result = Some(match result {
                None => found,
                Some(mut prev) => {
                    prev.retain(|p, _| found.contains_key(p));
                    for (p, d) in prev.iter_mut() {
                        if let Some(more) = found.remove(p) {
                            d.matches.extend(more.matches);
                            d.snippets.extend(more.snippets);
                        }
                    }
                    prev
                }
            });
        }

        let db = self.db.lock().unwrap();
        let mut out = Vec::new();
        for (path, detail) in result.unwrap_or_default().into_iter().take(limit) {
            let dataset: Option<(Option<String>, Option<u64>, u64)> = db
                .query_row(
                    "SELECT format, nrows, (SELECT count(*) FROM variables WHERE dataset_id = id) FROM datasets WHERE path = ?1",
                    [&path],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            let is_script: bool =
                db.query_row("SELECT count(*) FROM scripts WHERE path = ?1", [&path], |r| r.get::<_, i64>(0))? > 0;
            let paper_title: Option<Option<String>> =
                db.query_row("SELECT title FROM papers WHERE path = ?1", [&path], |r| r.get(0)).optional()?;
            let tags: Option<String> =
                db.query_row("SELECT tags FROM notes WHERE path = ?1", [&path], |r| r.get(0)).optional()?;
            let (kind, format, rows, variable_count) = match dataset {
                Some((f, n, v)) => (HitKind::Dataset, f, n, Some(v)),
                None if is_script => (HitKind::Script, None, None, None),
                None if paper_title.is_some() => (HitKind::Paper, paper_title.clone().flatten(), None, None),
                None => (HitKind::File, None, None, None),
            };
            out.push(FileHit {
                path,
                kind,
                format,
                rows,
                variable_count,
                matches: detail.matches,
                snippets: detail.snippets.into_iter().take(5).collect(),
                tags: tags.map(|t| split_tags(&t)).unwrap_or_default(),
            });
        }
        Ok(out)
    }

    pub fn note(&self, path: &Path) -> Result<Note> {
        let db = self.db.lock().unwrap();
        let row: Option<(String, String)> = db
            .query_row("SELECT tags, note FROM notes WHERE path = ?1", [path.to_string_lossy()], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?;
        Ok(row.map(|(t, n)| Note { tags: split_tags(&t), note: n }).unwrap_or_default())
    }

    /// Save the tags and note of a file. Empty ones are removed.
    pub fn set_note(&self, path: &Path, note: &Note) -> Result<Note> {
        let tags = clean_tags(&note.tags);
        let text = note.note.trim().to_string();
        let path = path.to_string_lossy();
        let mut db = self.db.lock().unwrap();
        let tx = db.transaction()?;
        tx.execute("DELETE FROM texts WHERE path = ?1 AND kind = 'note'", [&path])?;
        if tags.is_empty() && text.is_empty() {
            tx.execute("DELETE FROM notes WHERE path = ?1", [&path])?;
        } else {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() as i64)
                .unwrap_or(0);
            tx.execute(
                "INSERT INTO notes (path, tags, note, updated) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(path) DO UPDATE SET tags = ?2, note = ?3, updated = ?4",
                params![path, tags.join(","), text, now],
            )?;
            if !text.is_empty() {
                tx.execute("INSERT INTO texts (path, kind, body) VALUES (?1, 'note', ?2)", params![path, text])?;
            }
        }
        tx.commit()?;
        Ok(Note { tags, note: text })
    }

    /// Every tag used under `root`, with how many files carry it.
    pub fn tags(&self, root: &Path) -> Result<Vec<(String, u64)>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT tags FROM notes WHERE substr(path, 1, length(?1)) = ?1")?;
        let mut counts: HashMap<String, u64> = HashMap::new();
        for t in stmt.query_map([prefix(root)], |r| r.get::<_, String>(0))? {
            for tag in split_tags(&t?) {
                *counts.entry(tag).or_default() += 1;
            }
        }
        let mut out: Vec<_> = counts.into_iter().collect();
        out.sort();
        Ok(out)
    }

    pub fn smart_folders(&self, root: &Path) -> Result<Vec<SmartFolder>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT id, name, query FROM smart_folders WHERE root = ?1 ORDER BY name")?;
        let rows = stmt.query_map([root.to_string_lossy()], |r| Ok(SmartFolder { id: r.get(0)?, name: r.get(1)?, query: r.get(2)? }))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn add_smart_folder(&self, root: &Path, name: &str, query: &str) -> Result<SmartFolder> {
        let db = self.db.lock().unwrap();
        db.execute(
            "INSERT INTO smart_folders (root, name, query) VALUES (?1, ?2, ?3)",
            params![root.to_string_lossy(), name.trim(), query.trim()],
        )?;
        Ok(SmartFolder { id: db.last_insert_rowid(), name: name.trim().into(), query: query.trim().into() })
    }

    pub fn remove_smart_folder(&self, id: i64) -> Result<()> {
        self.db.lock().unwrap().execute("DELETE FROM smart_folders WHERE id = ?1", [id])?;
        Ok(())
    }
}

/// A line of a script that mentions a variable.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VariableUse {
    pub script: String,
    pub line: u32,
    pub text: String,
    /// Whether the script also reads or writes the dataset asked about.
    pub linked: bool,
}

/// Datasets that look like the same data saved more than once.
#[derive(Debug, Clone, Serialize)]
pub struct DuplicateSet {
    pub reason: String,
    pub paths: Vec<String>,
}

/// One variable under different names in different datasets.
#[derive(Debug, Clone, Serialize)]
pub struct VariableAlias {
    pub reason: String,
    /// (variable name, dataset path)
    pub names: Vec<(String, String)>,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Duplicates {
    pub datasets: Vec<DuplicateSet>,
    pub variables: Vec<VariableAlias>,
}

impl Index {
    /// Lines of scripts under `root` that mention variable `name` as a whole
    /// word. With `dataset`, scripts that read or write it come first.
    pub fn variable_uses(&self, root: &Path, name: &str, dataset: Option<&Path>) -> Result<Vec<VariableUse>> {
        let word = regex::Regex::new(&format!(r"(^|[^A-Za-z0-9_]){}([^A-Za-z0-9_]|$)", regex::escape(name)))
            .map_err(|e| crate::error::Error::Other(e.to_string()))?;
        let linked: std::collections::HashSet<String> = match dataset {
            Some(d) => {
                let l = self.dataset_links(root, d)?;
                l.read_by.into_iter().chain(l.written_by).map(|u| u.script).collect()
            }
            None => Default::default(),
        };
        let scripts: Vec<(String, String)> = {
            let db = self.db.lock().unwrap();
            let mut stmt = db.prepare(
                "SELECT path, body FROM texts WHERE kind = 'script' AND substr(path, 1, length(?1)) = ?1 ORDER BY path",
            )?;
            let rows = stmt.query_map([prefix(root)], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<std::result::Result<_, _>>()?
        };
        let mut out = Vec::new();
        for (script, body) in scripts {
            let is_linked = linked.contains(&script);
            for (i, line) in body.lines().enumerate().filter(|(_, l)| word.is_match(l)).take(20) {
                out.push(VariableUse { script: script.clone(), line: i as u32 + 1, text: line.trim().chars().take(160).collect(), linked: is_linked });
            }
        }
        out.sort_by_key(|u| !u.linked);
        Ok(out)
    }

    /// Datasets saved twice, and variables that appear under different names.
    pub fn duplicates(&self, root: &Path) -> Result<Duplicates> {
        let db = self.db.lock().unwrap();
        let p = prefix(root);
        let mut out = Duplicates::default();

        // Same variables in the same order and the same number of rows.
        let mut stmt = db.prepare(
            "SELECT d.path, d.size, d.nrows, group_concat(v.name, char(31)) FROM datasets d
             JOIN (SELECT dataset_id, name FROM variables ORDER BY dataset_id, position) v ON v.dataset_id = d.id
             WHERE substr(d.path, 1, length(?1)) = ?1 GROUP BY d.id",
        )?;
        let mut groups: BTreeMap<(String, Option<u64>), Vec<(String, u64)>> = BTreeMap::new();
        for row in stmt.query_map([&p], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?, r.get::<_, Option<u64>>(2)?, r.get::<_, String>(3)?)))? {
            let (path, size, rows, vars) = row?;
            groups.entry((vars, rows)).or_default().push((path, size));
        }
        for ((vars, _), files) in groups {
            if files.len() < 2 || vars.is_empty() {
                continue;
            }
            let same_size = files.iter().all(|f| f.1 == files[0].1);
            out.datasets.push(DuplicateSet {
                reason: if same_size {
                    "Same variables, rows and file size; probably the same data saved twice".into()
                } else {
                    "Same variables and number of rows".into()
                },
                paths: files.into_iter().map(|f| f.0).collect(),
            });
        }

        // Variables with the same label, or names that differ only in case or
        // underscores, under different names.
        let mut stmt = db.prepare(
            "SELECT v.name, v.label, d.path FROM variables v JOIN datasets d ON d.id = v.dataset_id
             WHERE substr(d.path, 1, length(?1)) = ?1",
        )?;
        let mut by_label: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        let mut by_shape: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for row in stmt.query_map([&p], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, String>(2)?)))? {
            let (name, label, path) = row?;
            // Excel labels are sheet names, not descriptions.
            let is_excel = path.to_lowercase().ends_with(".xlsx") || path.to_lowercase().ends_with(".xls");
            if let Some(l) = label.filter(|l| !l.trim().is_empty() && !is_excel) {
                by_label.entry(l.trim().to_lowercase()).or_default().push((name.clone(), path.clone()));
            }
            by_shape.entry(name.to_lowercase().replace('_', "")).or_default().push((name, path));
        }
        let mut add = |reason: String, mut names: Vec<(String, String)>| {
            let distinct: std::collections::BTreeSet<&String> = names.iter().map(|n| &n.0).collect();
            if distinct.len() >= 2 {
                names.sort();
                names.dedup();
                out.variables.push(VariableAlias { reason, names });
            }
        };
        for (label, names) in by_label {
            add(format!("Same label: “{label}”"), names);
        }
        for (_, names) in by_shape {
            add("Names that differ only in case or underscores".into(), names);
        }
        out.variables.truncate(200);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn variable_uses_and_duplicates() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, "raw/msf.csv", "permno,ret\n1,0.1\n");
        write(root, "raw/msf_copy.csv", "permno,ret\n2,0.3\n");
        write(root, "clean/other.csv", "PERMNO,total_ret\n1,0.1\n");
        write(root, "a.py", "df = pd.read_csv('raw/msf.csv')\ndf['ret_lag'] = df.ret.shift()\nm = df['ret'].mean()\n");
        write(root, "b.do", "gen excess_ret = ret - rf\n");
        let index = Index::in_memory();
        index.update(root, |_, _| {}).unwrap();

        let uses = index.variable_uses(root, "ret", Some(&root.join("raw").join("msf.csv"))).unwrap();
        let got: Vec<_> = uses.iter().map(|u| (Path::new(&u.script).file_name().unwrap().to_string_lossy().into_owned(), u.line, u.linked)).collect();
        assert_eq!(got, [("a.py".into(), 2, true), ("a.py".into(), 3, true), ("b.do".into(), 1, false)]);
        assert_eq!(names(&index.find(root, "uses:ret", 10).unwrap()), ["a.py", "b.do"]);
        assert!(index.find(root, "uses:RET", 10).unwrap().is_empty(), "names are case-sensitive");

        let d = index.duplicates(root).unwrap();
        assert_eq!(d.datasets.len(), 1);
        assert_eq!(d.datasets[0].paths.len(), 2);
        assert!(d.variables.iter().any(|a| a.names.iter().any(|n| n.0 == "PERMNO") && a.names.iter().any(|n| n.0 == "permno")));
    }

    fn write(root: &Path, rel: &str, text: &str) -> PathBuf {
        let p = root.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, text).unwrap();
        p
    }

    fn names(hits: &[FileHit]) -> Vec<String> {
        hits.iter().map(|h| Path::new(&h.path).file_name().unwrap().to_string_lossy().into_owned()).collect()
    }

    fn project() -> (tempfile::TempDir, Index) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(root, "raw/msf.csv", "permno,ret\n1,0.1\n");
        write(root, "clean/panel.csv", "permno,leverage\n1,0.5\n");
        write(root, "code/clean.py", "# Compute leverage ratios\npd.read_csv('raw/msf.csv').to_csv('clean/panel.csv')\n");
        write(root, "code/plot.py", "pd.read_csv('clean/panel.csv')\nplt.savefig('figs/f.png')\n");
        let index = Index::in_memory();
        index.update(root, |_, _| {}).unwrap();
        (dir, index)
    }

    #[test]
    fn finds_by_operator() {
        let (dir, index) = project();
        let root = dir.path();
        assert_eq!(names(&index.find(root, "permno", 10).unwrap()), ["panel.csv", "msf.csv"]);
        assert_eq!(names(&index.find(root, "writes:clean", 10).unwrap()), ["clean.py"]);
        assert_eq!(names(&index.find(root, "reads:clean/panel", 10).unwrap()), ["plot.py"]);
        let hits = index.find(root, "text:leverag", 10).unwrap();
        assert_eq!(names(&hits), ["clean.py"]);
        assert!(hits[0].snippets[0].text.contains("«leverage»"), "{:?}", hits[0].snippets);
        assert_eq!(hits[0].kind, HitKind::Script);
        // Operators combine.
        assert_eq!(names(&index.find(root, "reads:raw writes:clean", 10).unwrap()), ["clean.py"]);
        assert!(index.find(root, "reads:raw writes:figs", 10).unwrap().is_empty());
    }

    #[test]
    fn tags_and_notes() {
        let (dir, index) = project();
        let root = dir.path();
        let msf = root.join("raw").join("msf.csv");
        let saved = index
            .set_note(&msf, &Note { tags: vec!["CRSP".into(), " licensed, #raw ".into()], note: "Monthly stock file from WRDS".into() })
            .unwrap();
        assert_eq!(saved.tags, ["crsp", "licensed", "raw"]);
        assert_eq!(index.note(&msf).unwrap().note, "Monthly stock file from WRDS");
        assert_eq!(names(&index.find(root, "tag:licensed", 10).unwrap()), ["msf.csv"]);
        assert_eq!(names(&index.find(root, "tag:crsp permno", 10).unwrap()), ["msf.csv"]);
        assert_eq!(names(&index.find(root, "text:wrds", 10).unwrap()), ["msf.csv"]);
        assert_eq!(index.tags(root).unwrap(), [("crsp".to_string(), 1), ("licensed".to_string(), 1), ("raw".to_string(), 1)]);
        // Clearing removes it.
        index.set_note(&msf, &Note::default()).unwrap();
        assert!(index.find(root, "tag:crsp", 10).unwrap().is_empty());
        assert!(index.find(root, "text:wrds", 10).unwrap().is_empty());
    }

    #[test]
    fn smart_folders_are_per_project() {
        let (dir, index) = project();
        let f = index.add_smart_folder(dir.path(), "Writes to clean", "writes:clean").unwrap();
        assert_eq!(index.smart_folders(dir.path()).unwrap().len(), 1);
        assert!(index.smart_folders(Path::new("/elsewhere")).unwrap().is_empty());
        index.remove_smart_folder(f.id).unwrap();
        assert!(index.smart_folders(dir.path()).unwrap().is_empty());
    }

    #[test]
    fn script_text_follows_changes() {
        let (dir, index) = project();
        let root = dir.path();
        std::thread::sleep(std::time::Duration::from_millis(20));
        write(root, "code/clean.py", "# nothing here\n");
        index.update(root, |_, _| {}).unwrap();
        assert!(index.find(root, "text:leverage", 10).unwrap().is_empty());
        std::fs::remove_file(root.join("code").join("plot.py")).unwrap();
        index.update(root, |_, _| {}).unwrap();
        assert!(index.find(root, "reads:panel", 10).unwrap().is_empty());
    }
}
