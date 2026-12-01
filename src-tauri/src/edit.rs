//! Editing datasets in a reversible layer.
//!
//! Edits go to a working copy, never to the file. Every edit can be undone
//! and redone. The file changes only when the user saves, and can instead be
//! exported to a new file.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use duckdb::params;
use serde::{Deserialize, Serialize};

use crate::engine::{describe, ident, literal, DatasetInfo, Engine, Format};
use crate::error::{Error, Result};

/// The hidden column that gives every row a stable identity and order.
const ROW: &str = "__frds_row";

/// An edit as the user asks for it.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum EditRequest {
    /// Set the cell at a visible row position. `None` makes it missing.
    SetCell { row: u64, column: String, value: Option<String> },
    InsertRow,
    DeleteRows { rows: Vec<u64> },
    RenameColumn { from: String, to: String },
}

/// An applied edit, with what is needed to reverse it.
#[derive(Debug, Clone)]
enum Op {
    Set { id: i64, column: String, old: Option<String>, new: Option<String> },
    Insert { id: i64 },
    Delete { rows: Vec<(i64, Vec<Option<String>>)> },
    Rename { from: String, to: String },
}

struct Session {
    source: PathBuf,
    format: Format,
    table: String,
    done: Vec<Op>,
    undone: Vec<Op>,
    next_id: i64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EditState {
    /// Rows are read under `info.path`.
    pub info: DatasetInfo,
    pub edits: usize,
    pub can_undo: bool,
    pub can_redo: bool,
}

#[derive(Default)]
pub struct Editor {
    sessions: Mutex<HashMap<String, Session>>,
}

fn key_of(table: &str) -> String {
    format!("edit:{table}")
}

impl Editor {
    /// Start editing an open file.
    pub fn begin(&self, engine: &Engine, path: &Path) -> Result<EditState> {
        let (relation, info) = engine.relation(path)?;
        if info.format == Format::Query {
            return Err(Error::Other("query results cannot be edited".into()));
        }
        let conn = engine.connection()?;
        let table = engine.fresh_table_name();
        conn.execute_batch(&format!(
            "CREATE TABLE {table} AS SELECT row_number() OVER () AS {ROW}, * FROM {relation}"
        ))?;
        let next_id: i64 = conn.query_row(&format!("SELECT coalesce(max({ROW}), 0) + 1 FROM {table}"), [], |r| r.get(0))?;
        let session = Session {
            source: path.to_path_buf(),
            format: info.format,
            table: table.clone(),
            done: Vec::new(),
            undone: Vec::new(),
            next_id,
        };
        let state = self.publish(engine, &session)?;
        self.sessions.lock().unwrap().insert(key_of(&table), session);
        Ok(state)
    }

    /// Register the working copy for reading and describe it.
    fn publish(&self, engine: &Engine, s: &Session) -> Result<EditState> {
        let conn = engine.connection()?;
        let relation = format!("(SELECT * EXCLUDE ({ROW}) FROM {} ORDER BY {ROW})", s.table);
        let columns = describe(&conn, &relation)?;
        let n: i64 = conn.query_row(&format!("SELECT count(*) FROM {}", s.table), [], |r| r.get(0))?;
        let key = key_of(&s.table);
        let info = DatasetInfo {
            path: key.clone(),
            format: s.format,
            row_count: n as u64,
            columns,
            file_size: 0,
            note: None,
        };
        engine.register(&key, relation, info.clone());
        Ok(EditState { info, edits: s.done.len(), can_undo: !s.done.is_empty(), can_redo: !s.undone.is_empty() })
    }

    fn with_session<T>(&self, key: &str, f: impl FnOnce(&mut Session) -> Result<T>) -> Result<T> {
        let mut sessions = self.sessions.lock().unwrap();
        let s = sessions.get_mut(key).ok_or_else(|| Error::NotOpen(key.to_string()))?;
        f(s)
    }

    pub fn apply(&self, engine: &Engine, key: &str, req: EditRequest) -> Result<EditState> {
        self.with_session(key, |s| {
            let conn = engine.connection()?;
            let id_at = |pos: u64| -> Result<i64> {
                Ok(conn.query_row(
                    &format!("SELECT {ROW} FROM {} ORDER BY {ROW} LIMIT 1 OFFSET {pos}", s.table),
                    [],
                    |r| r.get(0),
                )?)
            };
            let op = match req {
                EditRequest::SetCell { row, column, value } => {
                    let id = id_at(row)?;
                    let old: Option<String> = conn.query_row(
                        &format!("SELECT CAST({} AS VARCHAR) FROM {} WHERE {ROW} = ?", ident(&column), s.table),
                        params![id],
                        |r| r.get(0),
                    )?;
                    Op::Set { id, column, old, new: value }
                }
                EditRequest::InsertRow => {
                    let id = s.next_id;
                    s.next_id += 1;
                    Op::Insert { id }
                }
                EditRequest::DeleteRows { rows } => {
                    let mut saved = Vec::new();
                    for pos in rows {
                        let id = id_at(pos)?;
                        saved.push((id, self.row_values(&conn, s, id)?));
                    }
                    Op::Delete { rows: saved }
                }
                EditRequest::RenameColumn { from, to } => {
                    let to = to.trim().to_string();
                    if to.is_empty() || to == ROW {
                        return Err(Error::Other("choose another column name".into()));
                    }
                    Op::Rename { from, to }
                }
            };
            run(&conn, s, &op, false)?;
            s.done.push(op);
            s.undone.clear();
            self.publish(engine, s)
        })
    }

    fn row_values(&self, conn: &duckdb::Connection, s: &Session, id: i64) -> Result<Vec<Option<String>>> {
        let cols = current_columns(conn, &s.table)?;
        let select = cols.iter().map(|c| format!("CAST({} AS VARCHAR)", ident(c))).collect::<Vec<_>>().join(", ");
        let mut stmt = conn.prepare(&format!("SELECT {select} FROM {} WHERE {ROW} = ?", s.table))?;
        let mut rows = stmt.query(params![id])?;
        let row = rows.next()?.ok_or_else(|| Error::Other("row not found".into()))?;
        (0..cols.len()).map(|i| Ok(row.get::<_, Option<String>>(i)?)).collect()
    }

    pub fn undo(&self, engine: &Engine, key: &str) -> Result<EditState> {
        self.with_session(key, |s| {
            if let Some(op) = s.done.pop() {
                run(&engine.connection()?, s, &op, true)?;
                s.undone.push(op);
            }
            self.publish(engine, s)
        })
    }

    pub fn redo(&self, engine: &Engine, key: &str) -> Result<EditState> {
        self.with_session(key, |s| {
            if let Some(op) = s.undone.pop() {
                run(&engine.connection()?, s, &op, false)?;
                s.done.push(op);
            }
            self.publish(engine, s)
        })
    }

    /// Write the edited data. With no `target`, the original file is replaced.
    /// The new file is written next to its destination first and then moved
    /// into place, so a failed save leaves the old file intact.
    pub fn save(&self, engine: &Engine, key: &str, target: Option<&Path>) -> Result<PathBuf> {
        self.with_session(key, |s| {
            let dest = target.map(Path::to_path_buf).unwrap_or_else(|| s.source.clone());
            let format = Format::from_path(&dest)
                .ok_or_else(|| Error::Other("save as .csv, .tsv, .parquet or .json".into()))?;
            let options = match format {
                Format::Csv => "FORMAT csv, HEADER",
                Format::Tsv => "FORMAT csv, HEADER, DELIMITER '\t'",
                Format::Parquet => "FORMAT parquet",
                Format::Json => "FORMAT json, ARRAY true",
                Format::Query => unreachable!(),
            };
            let name = dest.file_name().ok_or_else(|| Error::Other("not a file name".into()))?;
            let tmp = dest.with_file_name(format!(".{}.frds-saving", name.to_string_lossy()));
            let conn = engine.connection()?;
            conn.execute_batch(&format!(
                "COPY (SELECT * EXCLUDE ({ROW}) FROM {} ORDER BY {ROW}) TO {} ({options})",
                s.table,
                literal(&tmp.to_string_lossy())
            ))?;
            std::fs::rename(&tmp, &dest).inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })?;
            if target.is_none() {
                // The file now matches the working copy.
                s.done.clear();
                s.undone.clear();
            }
            Ok(dest)
        })
    }

    #[cfg(test)]
    pub fn state(&self, engine: &Engine, key: &str) -> Result<EditState> {
        self.with_session(key, |s| self.publish(engine, s))
    }

    /// Throw the working copy away.
    pub fn discard(&self, engine: &Engine, key: &str) -> Result<()> {
        if let Some(s) = self.sessions.lock().unwrap().remove(key) {
            engine.unregister(key);
            let _ = engine.connection()?.execute_batch(&format!("DROP TABLE IF EXISTS {}", s.table));
        }
        Ok(())
    }
}

fn current_columns(conn: &duckdb::Connection, table: &str) -> Result<Vec<String>> {
    Ok(describe(conn, table)?.into_iter().map(|c| c.name).filter(|n| n != ROW).collect())
}

fn column_type(conn: &duckdb::Connection, table: &str, column: &str) -> Result<String> {
    describe(conn, table)?
        .into_iter()
        .find(|c| c.name == column)
        .map(|c| c.dtype)
        .ok_or_else(|| Error::Other(format!("no column named {column}")))
}

/// Apply an operation, or its reverse.
fn run(conn: &duckdb::Connection, s: &Session, op: &Op, reverse: bool) -> Result<()> {
    let t = &s.table;
    match op {
        Op::Set { id, column, old, new } => {
            let value = if reverse { old } else { new };
            let ty = column_type(conn, t, column)?;
            conn.execute(
                &format!("UPDATE {t} SET {c} = TRY_CAST(?::VARCHAR AS {ty}) WHERE {ROW} = ?", c = ident(column)),
                params![value, id],
            )
            .map_err(Error::from)?;
            // TRY_CAST gives NULL for text that does not fit the type; refuse that.
            if !reverse {
                if let Some(v) = value {
                    let ok: bool = conn.query_row(
                        &format!("SELECT {} IS NOT NULL FROM {t} WHERE {ROW} = ?", ident(column)),
                        params![id],
                        |r| r.get(0),
                    )?;
                    if !ok {
                        conn.execute(
                            &format!("UPDATE {t} SET {c} = TRY_CAST(?::VARCHAR AS {ty}) WHERE {ROW} = ?", c = ident(column)),
                            params![old, id],
                        )?;
                        return Err(Error::Other(format!("“{v}” is not a valid {ty}")));
                    }
                }
            }
        }
        Op::Insert { id } => {
            if reverse {
                conn.execute(&format!("DELETE FROM {t} WHERE {ROW} = ?"), params![id])?;
            } else {
                conn.execute(&format!("INSERT INTO {t} ({ROW}) VALUES (?)"), params![id])?;
            }
        }
        Op::Delete { rows } => {
            if reverse {
                let cols = current_columns(conn, t)?;
                let types: Vec<String> = cols.iter().map(|c| column_type(conn, t, c)).collect::<Result<_>>()?;
                for (id, values) in rows {
                    let mut sql = format!("INSERT INTO {t} ({ROW}");
                    for c in &cols {
                        sql.push_str(&format!(", {}", ident(c)));
                    }
                    sql.push_str(&format!(") VALUES ({id}"));
                    for (v, ty) in values.iter().zip(&types) {
                        match v {
                            Some(v) => sql.push_str(&format!(", CAST({} AS {ty})", literal(v))),
                            None => sql.push_str(", NULL"),
                        }
                    }
                    sql.push(')');
                    conn.execute_batch(&sql)?;
                }
            } else {
                for (id, _) in rows {
                    conn.execute(&format!("DELETE FROM {t} WHERE {ROW} = ?"), params![id])?;
                }
            }
        }
        Op::Rename { from, to } => {
            let (a, b) = if reverse { (to, from) } else { (from, to) };
            conn.execute_batch(&format!("ALTER TABLE {t} RENAME COLUMN {} TO {}", ident(a), ident(b)))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> Engine {
        Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap()
    }

    fn csv(dir: &Path) -> PathBuf {
        let p = dir.join("d.csv");
        std::fs::write(&p, "id,name,ret\n1,a,0.5\n2,b,\n3,c,1.25\n").unwrap();
        p
    }

    fn all(e: &Engine, key: &str) -> Vec<Vec<Option<String>>> {
        e.rows(Path::new(key), 0, 100).unwrap()
    }

    fn s(v: &str) -> Option<String> {
        Some(v.to_string())
    }

    #[test]
    fn edits_are_reversible_and_leave_the_file_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = csv(dir.path());
        let before = std::fs::read(&path).unwrap();
        let e = engine();
        e.open(&path).unwrap();
        let ed = Editor::default();
        let st = ed.begin(&e, &path).unwrap();
        let key = st.info.path.clone();
        assert_eq!(st.info.row_count, 3);
        assert_eq!(st.info.columns.len(), 3, "the row id stays hidden");

        ed.apply(&e, &key, EditRequest::SetCell { row: 1, column: "ret".into(), value: s("0.75") }).unwrap();
        ed.apply(&e, &key, EditRequest::DeleteRows { rows: vec![0] }).unwrap();
        ed.apply(&e, &key, EditRequest::InsertRow).unwrap();
        let st = ed.apply(&e, &key, EditRequest::RenameColumn { from: "ret".into(), to: "return".into() }).unwrap();
        assert_eq!(st.edits, 4);
        assert_eq!(st.info.columns[2].name, "return");
        assert_eq!(all(&e, &key), [vec![s("2"), s("b"), s("0.75")], vec![s("3"), s("c"), s("1.25")], vec![None, None, None]]);

        // A value that does not fit the column is refused and changes nothing.
        assert!(ed.apply(&e, &key, EditRequest::SetCell { row: 0, column: "id".into(), value: s("abc") }).is_err());
        assert_eq!(all(&e, &key)[0][0], s("2"));

        for _ in 0..4 {
            ed.undo(&e, &key).unwrap();
        }
        let st = ed.state(&e, &key).unwrap();
        assert!(!st.can_undo && st.can_redo);
        assert_eq!(all(&e, &key), [vec![s("1"), s("a"), s("0.5")], vec![s("2"), s("b"), None], vec![s("3"), s("c"), s("1.25")]]);
        ed.redo(&e, &key).unwrap();
        ed.redo(&e, &key).unwrap();
        assert_eq!(all(&e, &key)[0], [s("2"), s("b"), s("0.75")]);

        assert_eq!(std::fs::read(&path).unwrap(), before, "the file is untouched until saved");
        ed.discard(&e, &key).unwrap();
        assert!(e.rows(Path::new(&key), 0, 1).is_err());
    }

    #[test]
    fn saves_and_exports() {
        let dir = tempfile::tempdir().unwrap();
        let path = csv(dir.path());
        let e = engine();
        e.open(&path).unwrap();
        let ed = Editor::default();
        let key = ed.begin(&e, &path).unwrap().info.path;
        ed.apply(&e, &key, EditRequest::SetCell { row: 0, column: "name".into(), value: s("alpha") }).unwrap();

        let out = dir.path().join("export.parquet");
        ed.save(&e, &key, Some(&out)).unwrap();
        let check = engine();
        let info = check.open(&out).unwrap();
        assert_eq!(info.row_count, 3);
        assert_eq!(check.rows(&out, 0, 1).unwrap()[0][1], s("alpha"));
        assert!(ed.state(&e, &key).unwrap().can_undo, "exporting keeps the edits pending");

        ed.save(&e, &key, None).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("id,name,ret"), "{text}");
        assert!(text.contains("1,alpha,0.5"), "{text}");
        assert!(!ed.state(&e, &key).unwrap().can_undo);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2, "no temporary files left");
        assert!(ed.save(&e, &key, Some(&dir.path().join("x.dta"))).is_err());
    }
}
