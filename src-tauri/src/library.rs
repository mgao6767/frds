//! The user's own data: projects and their folders, tags and notes, and
//! smart folders. Kept apart from the index, which can always be rebuilt.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

const VERSION: i64 = 2;

const SCHEMA: &str = "
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    created INTEGER NOT NULL,
    opened INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS project_folders (
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    added INTEGER NOT NULL,
    PRIMARY KEY (project_id, path)
);
CREATE TABLE IF NOT EXISTS notes (
    path TEXT PRIMARY KEY,
    tags TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    updated INTEGER
);
-- Added in version 2: values for the macros and variables scripts build
-- paths from, such as Stata's $root, that frds cannot work out itself.
CREATE TABLE IF NOT EXISTS path_vars (
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (project_id, name)
);
CREATE TABLE IF NOT EXISTS smart_folders (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    query TEXT NOT NULL
);
";

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Project {
    pub id: i64,
    pub name: String,
    pub folders: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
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

pub struct Library {
    db: Mutex<Connection>,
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

/// A folder path as stored: absolute, without Windows' `\\?\` prefix.
pub fn canonical_folder(path: &Path) -> Result<PathBuf> {
    let p = std::fs::canonicalize(path).map_err(|e| Error::Other(format!("cannot open {}: {e}", path.display())))?;
    if !p.is_dir() {
        return Err(Error::Other(format!("{} is not a folder", path.display())));
    }
    Ok(crate::files::strip_verbatim(p))
}

impl Library {
    pub fn open(file: &Path) -> Result<Library> {
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        Self::init(Connection::open(file)?)
    }

    #[cfg(test)]
    pub fn in_memory() -> Library {
        Self::init(Connection::open_in_memory().unwrap()).unwrap()
    }

    fn init(db: Connection) -> Result<Library> {
        let version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version > VERSION {
            return Err(Error::Other("this library was written by a newer frds".into()));
        }
        db.execute_batch(SCHEMA)?;
        db.execute_batch(&format!("PRAGMA user_version = {VERSION}"))?;
        Ok(Library { db: Mutex::new(db) })
    }

    pub fn projects(&self) -> Result<Vec<Project>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT id, name FROM projects ORDER BY opened DESC, name")?;
        let rows: Vec<(i64, String)> = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<std::result::Result<_, _>>()?;
        let mut folders = db.prepare("SELECT path FROM project_folders WHERE project_id = ?1 ORDER BY added, path")?;
        rows.into_iter()
            .map(|(id, name)| {
                let f = folders.query_map([id], |r| r.get(0))?.collect::<std::result::Result<_, _>>()?;
                Ok(Project { id, name, folders: f })
            })
            .collect()
    }

    pub fn project(&self, id: i64) -> Result<Project> {
        self.projects()?
            .into_iter()
            .find(|p| p.id == id)
            .ok_or_else(|| Error::Other(format!("no project {id}")))
    }

    pub fn create_project(&self, name: &str) -> Result<Project> {
        let name = name.trim();
        let name = if name.is_empty() { "Untitled project" } else { name };
        let db = self.db.lock().unwrap();
        db.execute("INSERT INTO projects (name, created, opened) VALUES (?1, ?2, ?2)", params![name, now()])?;
        Ok(Project { id: db.last_insert_rowid(), name: name.into(), folders: Vec::new() })
    }

    pub fn rename_project(&self, id: i64, name: &str) -> Result<()> {
        let name = name.trim();
        if name.is_empty() {
            return Err(Error::Other("a project needs a name".into()));
        }
        self.db.lock().unwrap().execute("UPDATE projects SET name = ?2 WHERE id = ?1", params![id, name])?;
        Ok(())
    }

    /// Delete a project. Its folders and files are untouched.
    pub fn delete_project(&self, id: i64) -> Result<()> {
        self.db.lock().unwrap().execute("DELETE FROM projects WHERE id = ?1", [id])?;
        Ok(())
    }

    /// The path variables set for a project, as (name, value).
    pub fn path_vars(&self, project: i64) -> Result<Vec<(String, String)>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT name, value FROM path_vars WHERE project_id = ?1 ORDER BY name")?;
        let rows = stmt.query_map([project], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Set what a macro or variable such as `root` stands for in a project's paths.
    pub fn set_path_var(&self, project: i64, name: &str, value: &str) -> Result<()> {
        let name = name.trim().trim_start_matches('$').trim_matches(|c| c == '{' || c == '}' || c == '`' || c == '\'');
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return Err(Error::Other("a path variable's name is letters, digits and _ only".into()));
        }
        let value = value.trim().trim_end_matches(['/', '\\']);
        if value.is_empty() {
            return Err(Error::Other("give the folder the variable stands for".into()));
        }
        self.db.lock().unwrap().execute(
            "INSERT INTO path_vars (project_id, name, value) VALUES (?1, ?2, ?3)
             ON CONFLICT (project_id, name) DO UPDATE SET value = excluded.value",
            params![project, name, value],
        )?;
        Ok(())
    }

    pub fn remove_path_var(&self, project: i64, name: &str) -> Result<()> {
        self.db.lock().unwrap().execute("DELETE FROM path_vars WHERE project_id = ?1 AND name = ?2", params![project, name])?;
        Ok(())
    }

    /// Remember that a project was opened, so it is listed first next time.
    pub fn touch_project(&self, id: i64) -> Result<()> {
        self.db.lock().unwrap().execute("UPDATE projects SET opened = ?2 WHERE id = ?1", params![id, now()])?;
        Ok(())
    }

    /// Add a folder to a project. A folder already inside one of the
    /// project's folders adds nothing; one that contains some of them
    /// replaces them.
    pub fn add_folder(&self, project: i64, path: &Path) -> Result<Project> {
        let path = canonical_folder(path)?;
        let current = self.project(project)?;
        let inside = |a: &Path, b: &Path| a.starts_with(b);
        if current.folders.iter().any(|f| inside(&path, Path::new(f))) {
            return Ok(current);
        }
        {
            let db = self.db.lock().unwrap();
            for f in current.folders.iter().filter(|f| inside(Path::new(f), &path)) {
                db.execute("DELETE FROM project_folders WHERE project_id = ?1 AND path = ?2", params![project, f])?;
            }
            db.execute(
                "INSERT INTO project_folders (project_id, path, added) VALUES (?1, ?2, ?3)",
                params![project, path.to_string_lossy(), now()],
            )?;
        }
        self.project(project)
    }

    pub fn remove_folder(&self, project: i64, path: &str) -> Result<Project> {
        self.db.lock().unwrap().execute("DELETE FROM project_folders WHERE project_id = ?1 AND path = ?2", params![project, path])?;
        self.project(project)
    }

    /// Every folder in any project, for deciding what the index keeps.
    pub fn all_folders(&self) -> Result<Vec<String>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT DISTINCT path FROM project_folders")?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    // Notes and tags, keyed by path so they survive reindexing.

    pub fn note(&self, path: &str) -> Result<Note> {
        let db = self.db.lock().unwrap();
        let row: Option<(String, String)> = db
            .query_row("SELECT tags, note FROM notes WHERE path = ?1", [path], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        Ok(row.map(|(t, n)| Note { tags: split_tags(&t), note: n }).unwrap_or_default())
    }

    pub fn set_note(&self, path: &str, note: &Note) -> Result<Note> {
        let tags = clean_tags(&note.tags);
        let text = note.note.trim().to_string();
        let db = self.db.lock().unwrap();
        if tags.is_empty() && text.is_empty() {
            db.execute("DELETE FROM notes WHERE path = ?1", [path])?;
        } else {
            db.execute(
                "INSERT INTO notes (path, tags, note, updated) VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(path) DO UPDATE SET tags = ?2, note = ?3, updated = ?4",
                params![path, tags.join(","), text, now()],
            )?;
        }
        Ok(Note { tags, note: text })
    }

    /// Notes of files under any of `folders`, as (path, note).
    pub fn notes_under(&self, folders: &[String]) -> Result<Vec<(String, Note)>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT path, tags, note FROM notes")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (path, tags, note) = row?;
            if folders.iter().any(|f| Path::new(&path).starts_with(f)) {
                out.push((path, Note { tags: split_tags(&tags), note }));
            }
        }
        Ok(out)
    }

    /// Paths tagged `tag` under any of `folders`.
    pub fn tagged(&self, folders: &[String], tag: &str) -> Result<Vec<String>> {
        let tag = tag.trim_start_matches('#').to_lowercase();
        Ok(self.notes_under(folders)?.into_iter().filter(|(_, n)| n.tags.contains(&tag)).map(|(p, _)| p).collect())
    }

    /// Every tag used under `folders`, with how many files carry it.
    pub fn tags(&self, folders: &[String]) -> Result<Vec<(String, u64)>> {
        let mut counts = std::collections::BTreeMap::new();
        for (_, n) in self.notes_under(folders)? {
            for t in n.tags {
                *counts.entry(t).or_insert(0u64) += 1;
            }
        }
        Ok(counts.into_iter().collect())
    }

    pub fn smart_folders(&self, project: i64) -> Result<Vec<SmartFolder>> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT id, name, query FROM smart_folders WHERE project_id = ?1 ORDER BY name")?;
        let rows = stmt.query_map([project], |r| Ok(SmartFolder { id: r.get(0)?, name: r.get(1)?, query: r.get(2)? }))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn add_smart_folder(&self, project: i64, name: &str, query: &str) -> Result<SmartFolder> {
        let db = self.db.lock().unwrap();
        db.execute(
            "INSERT INTO smart_folders (project_id, name, query) VALUES (?1, ?2, ?3)",
            params![project, name.trim(), query.trim()],
        )?;
        Ok(SmartFolder { id: db.last_insert_rowid(), name: name.trim().into(), query: query.trim().into() })
    }

    pub fn remove_smart_folder(&self, id: i64) -> Result<()> {
        self.db.lock().unwrap().execute("DELETE FROM smart_folders WHERE id = ?1", [id])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_and_overlapping_folders() {
        let t = tempfile::tempdir().unwrap();
        let (a, b) = (t.path().join("a"), t.path().join("b"));
        std::fs::create_dir_all(a.join("sub")).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        let lib = Library::in_memory();
        let p = lib.create_project("Thesis").unwrap();
        lib.add_folder(p.id, &a.join("sub")).unwrap();
        lib.add_folder(p.id, &b).unwrap();
        // Adding a folder that contains an existing one replaces it.
        let got = lib.add_folder(p.id, &a).unwrap();
        assert_eq!(got.folders.len(), 2);
        assert!(got.folders.iter().any(|f| f.ends_with("a")) && !got.folders.iter().any(|f| f.ends_with("sub")));
        // Adding a folder inside an existing one changes nothing.
        assert_eq!(lib.add_folder(p.id, &a.join("sub")).unwrap().folders.len(), 2);
        assert!(lib.add_folder(p.id, &t.path().join("missing")).is_err());

        // The same folder can be in two projects.
        let q = lib.create_project("Paper").unwrap();
        lib.add_folder(q.id, &b).unwrap();
        assert_eq!(lib.all_folders().unwrap().len(), 2);
        lib.delete_project(p.id).unwrap();
        assert_eq!(lib.projects().unwrap().len(), 1);
        assert_eq!(lib.all_folders().unwrap().len(), 1);
    }

    #[test]
    fn notes_tags_and_smart_folders() {
        let lib = Library::in_memory();
        let p = lib.create_project("P").unwrap();
        let path = if cfg!(windows) { r"C:\p\raw\msf.csv" } else { "/p/raw/msf.csv" };
        let root = if cfg!(windows) { r"C:\p" } else { "/p" }.to_string();
        let saved = lib.set_note(path, &Note { tags: vec!["CRSP".into(), " licensed, #raw ".into()], note: "From WRDS".into() }).unwrap();
        assert_eq!(saved.tags, ["crsp", "licensed", "raw"]);
        assert_eq!(lib.tagged(std::slice::from_ref(&root), "crsp").unwrap(), [path]);
        assert!(lib.tagged(&["/elsewhere".into()], "crsp").unwrap().is_empty());
        assert_eq!(lib.tags(std::slice::from_ref(&root)).unwrap().len(), 3);
        lib.set_note(path, &Note::default()).unwrap();
        assert!(lib.tagged(&[root], "crsp").unwrap().is_empty());

        let f = lib.add_smart_folder(p.id, "Clean data", "writes:clean").unwrap();
        assert_eq!(lib.smart_folders(p.id).unwrap().len(), 1);
        lib.remove_smart_folder(f.id).unwrap();
        assert!(lib.smart_folders(p.id).unwrap().is_empty());
    }

    #[test]
    fn path_variables() {
        let lib = Library::in_memory();
        let p = lib.create_project("p").unwrap();
        lib.set_path_var(p.id, "$root", "D:/data/").unwrap();
        lib.set_path_var(p.id, "{base}", "C:\\x").unwrap();
        lib.set_path_var(p.id, "root", "E:/moved").unwrap();
        assert_eq!(lib.path_vars(p.id).unwrap(), [("base".to_string(), "C:\\x".to_string()), ("root".to_string(), "E:/moved".to_string())]);
        assert!(lib.set_path_var(p.id, "a b", "x").is_err());
        lib.remove_path_var(p.id, "base").unwrap();
        assert_eq!(lib.path_vars(p.id).unwrap().len(), 1);
    }

    #[test]
    fn upgrades_a_version_1_library() {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT NOT NULL, created INTEGER NOT NULL, opened INTEGER NOT NULL DEFAULT 0); INSERT INTO projects VALUES (1, 'old', 0, 0); PRAGMA user_version = 1;").unwrap();
        let lib = Library::init(db).unwrap();
        lib.set_path_var(1, "root", "D:/x").unwrap();
        assert_eq!(lib.projects().unwrap()[0].name, "old");
    }

    #[test]
    fn refuses_a_newer_schema() {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("PRAGMA user_version = 99").unwrap();
        assert!(Library::init(db).is_err());
    }
}
