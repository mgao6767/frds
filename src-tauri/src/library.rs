//! The user's own data: projects and their folders, tags and notes, and
//! smart folders. Kept apart from the index, which can always be rebuilt.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::t;

const VERSION: i64 = 5;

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
-- Added in version 3: the tabs each project had open, and which project
-- was open when frds last quit, to pick up from there.
CREATE TABLE IF NOT EXISTS project_tabs (
    project_id INTEGER PRIMARY KEY REFERENCES projects(id) ON DELETE CASCADE,
    tabs TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
-- Added in version 4: what a folder is for, such as literature (the papers
-- frds Pro's Literature reads); any folder of a project, not only its top-level ones.
CREATE TABLE IF NOT EXISTS folder_roles (
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    role TEXT NOT NULL,
    PRIMARY KEY (project_id, path)
);
-- Added in version 4: findings of Literature the user marked wrong, by file and finding. No longer used.
CREATE TABLE IF NOT EXISTS literature_wrong (
    path TEXT NOT NULL,
    finding TEXT NOT NULL,
    PRIMARY KEY (path, finding)
);
CREATE TABLE IF NOT EXISTS smart_folders (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    query TEXT NOT NULL
);
-- Added in version 5: the role the user gave a file (raw, derived, script,
-- output, document, other) in place of the one frds works out, by path key.
CREATE TABLE IF NOT EXISTS file_roles (
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    role TEXT NOT NULL,
    PRIMARY KEY (project_id, path)
);
-- Folders outside every project that frds Pro's Literature reads as well. Added after version 5:
-- an older frds leaves the table alone, so the version stays.
CREATE TABLE IF NOT EXISTS literature_places (
    path TEXT PRIMARY KEY,
    added INTEGER NOT NULL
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
    /// When it was last opened, in seconds since 1970; 0 if never.
    pub opened: i64,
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
    let p = std::fs::canonicalize(path).map_err(|e| Error::Other(t!("error.cannotOpen", path = path.display(), error = e)))?;
    if !p.is_dir() {
        return Err(Error::Other(t!("error.notFolder", path = path.display())));
    }
    Ok(crate::files::strip_verbatim(p))
}

impl Library {
    pub fn open(file: &Path) -> Result<Library> {
        if let Some(dir) = file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        Self::init(Connection::open(crate::own::check(file)?)?)
    }

    #[cfg(test)]
    pub fn in_memory() -> Library {
        Self::init(Connection::open_in_memory().unwrap()).unwrap()
    }

    fn init(db: Connection) -> Result<Library> {
        let version: i64 = db.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version > VERSION {
            return Err(Error::Other(t!("error.newerLibrary")));
        }
        db.execute_batch(SCHEMA)?;
        if version > 0 && version < 3 {
            // Before version 3 frds reopened the project opened last; keep doing
            // so the first time after the update.
            db.execute(
                "INSERT OR IGNORE INTO session (key, value) SELECT 'project', id FROM projects ORDER BY opened DESC LIMIT 1",
                [],
            )?;
        }
        db.execute_batch(&format!("PRAGMA user_version = {VERSION}"))?;
        Ok(Library { db: Mutex::new(db) })
    }

    pub fn projects(&self) -> Result<Vec<Project>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT id, name, opened FROM projects ORDER BY opened DESC, name")?;
        let rows: Vec<(i64, String, i64)> =
            stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<std::result::Result<_, _>>()?;
        let mut folders = db.prepare("SELECT path FROM project_folders WHERE project_id = ?1 ORDER BY added, path")?;
        rows.into_iter()
            .map(|(id, name, opened)| {
                let f = folders.query_map([id], |r| r.get(0))?.collect::<std::result::Result<_, _>>()?;
                Ok(Project { id, name, folders: f, opened })
            })
            .collect()
    }

    pub fn project(&self, id: i64) -> Result<Project> {
        self.projects()?
            .into_iter()
            .find(|p| p.id == id)
            .ok_or_else(|| Error::Other(t!("error.noSuchProject", id = id)))
    }

    pub fn create_project(&self, name: &str) -> Result<Project> {
        let name = name.trim();
        let name = if name.is_empty() { "Untitled project" } else { name };
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let at = now();
        db.execute("INSERT INTO projects (name, created, opened) VALUES (?1, ?2, ?2)", params![name, at])?;
        Ok(Project { id: db.last_insert_rowid(), name: name.into(), folders: Vec::new(), opened: at })
    }

    /// Delete a project. Its folders and files are untouched.
    pub fn delete_project(&self, id: i64) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("DELETE FROM projects WHERE id = ?1", [id])?;
        Ok(())
    }

    /// The path variables set for a project, as (name, value).
    pub fn path_vars(&self, project: i64) -> Result<Vec<(String, String)>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT name, value FROM path_vars WHERE project_id = ?1 ORDER BY name")?;
        let rows = stmt.query_map([project], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Set what a macro or variable such as `root` stands for in a project's paths.
    pub fn set_path_var(&self, project: i64, name: &str, value: &str) -> Result<()> {
        let name = name.trim().trim_start_matches('$').trim_matches(|c| c == '{' || c == '}' || c == '`' || c == '\'');
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return Err(Error::Other(t!("error.variableName")));
        }
        let value = value.trim().trim_end_matches(['/', '\\']);
        if value.is_empty() {
            return Err(Error::Other(t!("error.variableValue")));
        }
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute(
            "INSERT INTO path_vars (project_id, name, value) VALUES (?1, ?2, ?3)
             ON CONFLICT (project_id, name) DO UPDATE SET value = excluded.value",
            params![project, name, value],
        )?;
        Ok(())
    }

    pub fn remove_path_var(&self, project: i64, name: &str) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("DELETE FROM path_vars WHERE project_id = ?1 AND name = ?2", params![project, name])?;
        Ok(())
    }

    /// Remember that a project was opened, so it is listed first next time
    /// and opened again when frds starts.
    pub fn touch_project(&self, id: i64) -> Result<()> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        db.execute("UPDATE projects SET opened = ?2 WHERE id = ?1", params![id, now()])?;
        db.execute("INSERT OR REPLACE INTO session (key, value) VALUES ('project', ?1)", [id.to_string()])?;
        Ok(())
    }

    /// Remember that no project is open, as after Close Project.
    pub fn close_project(&self) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("DELETE FROM session WHERE key = 'project'", [])?;
        Ok(())
    }

    /// The project that was open when frds last quit, if it still exists.
    pub fn open_project_id(&self) -> Result<Option<i64>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let id: Option<String> = db.query_row("SELECT value FROM session WHERE key = 'project'", [], |r| r.get(0)).optional()?;
        let Some(id) = id.and_then(|v| v.parse::<i64>().ok()) else { return Ok(None) };
        let exists: bool = db.query_row("SELECT EXISTS(SELECT 1 FROM projects WHERE id = ?1)", [id], |r| r.get(0))?;
        Ok(exists.then_some(id))
    }

    /// The tabs a project had open, as the window saved them (JSON).
    pub fn tabs(&self, project: i64) -> Result<Option<String>> {
        Ok(self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).query_row("SELECT tabs FROM project_tabs WHERE project_id = ?1", [project], |r| r.get(0)).optional()?)
    }

    pub fn save_tabs(&self, project: i64, tabs: &str) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("INSERT OR REPLACE INTO project_tabs (project_id, tabs) VALUES (?1, ?2)", params![project, tabs])?;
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
            let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("DELETE FROM project_folders WHERE project_id = ?1 AND path = ?2", params![project, path])?;
        self.project(project)
    }

    /// Every folder in any project, for deciding what the index keeps.
    pub fn all_folders(&self) -> Result<Vec<String>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT DISTINCT path FROM project_folders")?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Every folder the index keeps: every project's, and the places outside them whose papers
    /// Literature reads.
    pub fn indexed_folders(&self) -> Result<Vec<String>> {
        let mut all = self.all_folders()?;
        all.extend(self.places()?);
        all.sort();
        all.dedup();
        Ok(all)
    }

    /// The folders outside every project that Literature reads, in order.
    pub fn places(&self) -> Result<Vec<String>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT path FROM literature_places ORDER BY path")?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn add_place(&self, path: &str) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("INSERT OR IGNORE INTO literature_places (path, added) VALUES (?1, ?2)", params![path, now()])?;
        Ok(())
    }

    pub fn remove_place(&self, path: &str) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("DELETE FROM literature_places WHERE path = ?1", [path])?;
        Ok(())
    }

    /// The projects that gave this folder a role, by name.
    pub fn projects_with_role(&self, path: &str, role: &str) -> Result<Vec<(i64, String)>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT p.id, p.name FROM folder_roles r JOIN projects p ON p.id = r.project_id WHERE r.path = ?1 AND r.role = ?2 ORDER BY p.name")?;
        let rows = stmt.query_map(params![path, role], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    // Notes and tags, keyed by path so they survive reindexing.

    pub fn note(&self, path: &str) -> Result<Note> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let row: Option<(String, String)> = db
            .query_row("SELECT tags, note FROM notes WHERE path = ?1", [path], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        Ok(row.map(|(t, n)| Note { tags: split_tags(&t), note: n }).unwrap_or_default())
    }

    pub fn set_note(&self, path: &str, note: &Note) -> Result<Note> {
        let tags = clean_tags(&note.tags);
        let text = note.note.trim().to_string();
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT id, name, query FROM smart_folders WHERE project_id = ?1 ORDER BY name")?;
        let rows = stmt.query_map([project], |r| Ok(SmartFolder { id: r.get(0)?, name: r.get(1)?, query: r.get(2)? }))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn add_smart_folder(&self, project: i64, name: &str, query: &str) -> Result<SmartFolder> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        db.execute(
            "INSERT INTO smart_folders (project_id, name, query) VALUES (?1, ?2, ?3)",
            params![project, name.trim(), query.trim()],
        )?;
        Ok(SmartFolder { id: db.last_insert_rowid(), name: name.trim().into(), query: query.trim().into() })
    }

    pub fn remove_smart_folder(&self, id: i64) -> Result<()> {
        self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner).execute("DELETE FROM smart_folders WHERE id = ?1", [id])?;
        Ok(())
    }

    /// The folders of a project given a role, with it.
    /// Every project's folders with a role, such as all the literature folders.
    pub fn folders_with_role(&self, role: &str) -> Result<Vec<String>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT DISTINCT path FROM folder_roles WHERE role = ?1 ORDER BY path")?;
        let rows = stmt.query_map([role], |r| r.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn folder_roles(&self, project: i64) -> Result<Vec<(String, String)>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT path, role FROM folder_roles WHERE project_id = ?1 ORDER BY path")?;
        let rows = stmt.query_map([project], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Give a folder a role, or take it away (`None`).
    pub fn set_folder_role(&self, project: i64, path: &str, role: Option<&str>) -> Result<()> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match role {
            Some(r) => db.execute("INSERT OR REPLACE INTO folder_roles (project_id, path, role) VALUES (?1, ?2, ?3)", params![project, path, r])?,
            None => db.execute("DELETE FROM folder_roles WHERE project_id = ?1 AND path = ?2", params![project, path])?,
        };
        Ok(())
    }

    /// The roles the user gave a project's files, by path key.
    pub fn file_roles(&self, project: i64) -> Result<std::collections::HashMap<String, String>> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = db.prepare("SELECT path, role FROM file_roles WHERE project_id = ?1")?;
        let rows = stmt.query_map([project], |r| Ok((r.get(0)?, r.get(1)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Give a file a role, or let frds work it out again (`None`).
    pub fn set_file_role(&self, project: i64, path: &str, role: Option<&str>) -> Result<()> {
        let key = crate::store::path_key_of(path);
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match role {
            Some(r) => db.execute("INSERT OR REPLACE INTO file_roles (project_id, path, role) VALUES (?1, ?2, ?3)", params![project, key, r])?,
            None => db.execute("DELETE FROM file_roles WHERE project_id = ?1 AND path = ?2", params![project, key])?,
        };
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
    fn the_open_project_and_its_tabs_are_remembered() {
        let lib = Library::in_memory();
        let p = lib.create_project("P").unwrap();
        let q = lib.create_project("Q").unwrap();
        assert_eq!(lib.open_project_id().unwrap(), None);
        lib.touch_project(p.id).unwrap();
        lib.touch_project(q.id).unwrap();
        assert_eq!(lib.open_project_id().unwrap(), Some(q.id));
        assert!(lib.projects().unwrap()[0].opened > 0);
        lib.close_project().unwrap();
        assert_eq!(lib.open_project_id().unwrap(), None);

        assert_eq!(lib.tabs(p.id).unwrap(), None);
        lib.save_tabs(p.id, "[1]").unwrap();
        lib.save_tabs(p.id, "[2]").unwrap();
        assert_eq!(lib.tabs(p.id).unwrap().as_deref(), Some("[2]"));
        // A deleted project is not reopened, and its tabs go with it.
        lib.touch_project(p.id).unwrap();
        lib.delete_project(p.id).unwrap();
        assert_eq!(lib.open_project_id().unwrap(), None);
        assert_eq!(lib.tabs(p.id).unwrap(), None);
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
        // The project opened last is opened again after the update.
        assert_eq!(lib.open_project_id().unwrap(), Some(1));
    }

    #[test]
    fn refuses_a_newer_schema() {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("PRAGMA user_version = 99").unwrap();
        assert!(Library::init(db).is_err());
    }

    #[test]
    fn places_kept_by_the_index() {
        let lib = Library::in_memory();
        let p = lib.create_project("p").unwrap();
        let dir = std::env::temp_dir().join(format!("frds-places-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let root = lib.add_folder(p.id, &dir).unwrap().folders[0].clone();
        lib.add_place("/elsewhere/papers").unwrap();
        lib.add_place("/elsewhere/papers").unwrap();
        assert_eq!(lib.places().unwrap(), ["/elsewhere/papers"]);
        assert_eq!(lib.indexed_folders().unwrap(), {
            let mut v = vec![root.clone(), "/elsewhere/papers".to_string()];
            v.sort();
            v
        });
        lib.set_folder_role(p.id, &root, Some("literature")).unwrap();
        assert_eq!(lib.projects_with_role(&root, "literature").unwrap(), [(p.id, "p".to_string())]);
        lib.remove_place("/elsewhere/papers").unwrap();
        assert!(lib.places().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn folder_roles() {
        let lib = Library::in_memory();
        let p = lib.create_project("p").unwrap();
        let dir = std::env::temp_dir().join(format!("frds-roles-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("lit")).unwrap();
        let root = lib.add_folder(p.id, &dir).unwrap().folders[0].clone();
        let lit = format!("{root}{}lit", std::path::MAIN_SEPARATOR);
        lib.set_folder_role(p.id, &lit, Some("literature")).unwrap();
        assert_eq!(lib.folder_roles(p.id).unwrap(), [(lit.clone(), "literature".to_string())]);
        // Removing and adding the top-level folder keeps the role of the one inside it.
        lib.remove_folder(p.id, &root).unwrap();
        lib.add_folder(p.id, &dir).unwrap();
        assert_eq!(lib.folder_roles(p.id).unwrap().len(), 1);
        lib.set_folder_role(p.id, &lit, None).unwrap();
        assert!(lib.folder_roles(p.id).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_roles_round_trip() {
        let lib = Library::in_memory();
        let p = lib.create_project("p").unwrap();
        lib.set_file_role(p.id, "C:\\P\\Raw\\A.dta", Some("raw")).unwrap();
        let key = crate::store::path_key_of("c:/p/raw/a.dta");
        if cfg!(windows) {
            assert_eq!(lib.file_roles(p.id).unwrap().get(&key).map(String::as_str), Some("raw"));
            // Another spelling of the same path takes it away.
            lib.set_file_role(p.id, "c:/p/raw/a.dta", None).unwrap();
            assert!(lib.file_roles(p.id).unwrap().is_empty());
        }
    }

    #[test]
    fn upgrades_a_version_4_library() {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("CREATE TABLE projects (id INTEGER PRIMARY KEY, name TEXT NOT NULL, created INTEGER NOT NULL, opened INTEGER NOT NULL DEFAULT 0); INSERT INTO projects VALUES (1, 'old', 0, 0); PRAGMA user_version = 4;").unwrap();
        let lib = Library::init(db).unwrap();
        lib.set_file_role(1, "/x/a.dta", Some("script")).unwrap();
        assert_eq!(lib.file_roles(1).unwrap().len(), 1);
        let v: i64 = lib.db.lock().unwrap().query_row("PRAGMA user_version", [], |r| r.get(0)).unwrap();
        assert_eq!(v, 5);
    }

}
