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
    /// Whether the source is JSON with one record per line.
    json_lines: bool,
    /// Why saving over the source is not allowed, if it is not.
    overwrite_blocked: Option<String>,
    /// What else changes when saving over the source, besides the edits.
    save_note: Option<String>,
    /// How a delimited source is laid out, so that saving can keep it.
    style: Option<TextStyle>,
    /// For files edited as text, the type detected for each column when the
    /// file was opened. New values must fit it, so the column keeps its type.
    detected: HashMap<String, String>,
}

impl Session {
    /// Keep `detected` in step with a column rename being applied or undone.
    fn track_rename(&mut self, op: &Op, reverse: bool) {
        if let Op::Rename { from, to } = op {
            let (a, b) = if reverse { (to, from) } else { (from, to) };
            if let Some(ty) = self.detected.remove(a) {
                self.detected.insert(b.clone(), ty);
            }
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EditState {
    /// Rows are read under `info.path`.
    pub info: DatasetInfo,
    pub edits: usize,
    pub can_undo: bool,
    pub can_redo: bool,
    /// Set when the edits can only be exported, not saved over the file.
    pub save_blocked: Option<String>,
    /// What else changes when saving over the file, besides the edits.
    pub save_note: Option<String>,
}

/// The layout details of a delimited text file that DuckDB does not keep.
#[derive(Debug, Clone, Copy, Default)]
struct TextStyle {
    bom: bool,
    crlf: bool,
    /// Every field is quoted, judging by the header.
    all_quoted: bool,
    /// Some fields are quoted and some are not.
    mixed_quotes: bool,
}

impl TextStyle {
    fn of(path: &Path) -> TextStyle {
        let mut buf = vec![0u8; 64 * 1024];
        let n = std::fs::File::open(path).and_then(|mut f| std::io::Read::read(&mut f, &mut buf)).unwrap_or(0);
        let head = &buf[..n];
        let bom = head.starts_with(&[0xEF, 0xBB, 0xBF]);
        let body = if bom { &head[3..] } else { head };
        let crlf = body.windows(2).any(|w| w == b"\r\n");
        let all_quoted = body.first() == Some(&b'"');
        let mixed_quotes = !all_quoted && body.contains(&b'"');
        TextStyle { bom, crlf, all_quoted, mixed_quotes }
    }

    /// Put back the byte-order mark and CRLF line endings DuckDB wrote without.
    fn restore(&self, file: &Path) -> Result<()> {
        use std::io::{BufRead, BufReader, BufWriter, Write};
        let fixed = file.with_extension("frds-style");
        {
            let mut r = BufReader::new(std::fs::File::open(file)?);
            let mut w = BufWriter::new(std::fs::File::create(&fixed)?);
            if self.bom {
                w.write_all(&[0xEF, 0xBB, 0xBF])?;
            }
            let mut line = Vec::new();
            loop {
                line.clear();
                if r.read_until(b'\n', &mut line)? == 0 {
                    break;
                }
                if self.crlf && line.ends_with(b"\n") && !line.ends_with(b"\r\n") {
                    line.pop();
                    line.extend_from_slice(b"\r\n");
                }
                w.write_all(&line)?;
            }
            w.flush()?;
        }
        std::fs::rename(&fixed, file).inspect_err(|_| {
            let _ = std::fs::remove_file(&fixed);
        })?;
        Ok(())
    }
}

/// Whether a JSON file holds one record per line rather than an array.
fn json_is_lines(path: &Path) -> bool {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "jsonl" || ext == "ndjson" {
        return true;
    }
    let mut buf = [0u8; 4096];
    let n = std::fs::File::open(path).and_then(|mut f| std::io::Read::read(&mut f, &mut buf)).unwrap_or(0);
    buf[..n].iter().find(|b| !b.is_ascii_whitespace()).is_some_and(|&b| b != b'[')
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
        // A file read with relaxed settings would lose rows or its encoding if
        // written back, so it can only be exported.
        let mut overwrite_blocked = info.note.as_ref().map(|n| {
            format!("{n} Saving over the file would change more than your edits, so export to a new file instead.")
        });
        if matches!(info.format, Format::Stata | Format::Spss | Format::Excel | Format::Feather | Format::Sas) {
            overwrite_blocked = Some(format!(
                "frds cannot write {} files, so export the edits to a CSV, Parquet, TSV or JSON file instead.",
                match info.format {
                    Format::Stata => "Stata",
                    Format::Spss => "SPSS",
                    Format::Feather => "Feather",
                    Format::Sas => "SAS",
                    _ => "Excel",
                }
            ));
        }
        let mut save_note = None;
        let mut style = None;
        let delimited = matches!(info.format, Format::Csv | Format::Tsv);

        // Delimited files are edited as text so that every untouched value is
        // written back exactly as it was (leading zeros, 100.50, 1e3).
        let mut as_text = false;
        if delimited && overwrite_blocked.is_none() {
            let delim = if info.format == Format::Tsv { ", delim='\\t'" } else { "" };
            let source = format!("read_csv({}, all_varchar=true{delim})", literal(&path.to_string_lossy()));
            conn.execute_batch(&format!("CREATE TABLE {table} AS SELECT row_number() OVER () AS {ROW}, * FROM {source}"))?;
            // The text copy must line up with what the grid showed, or saving
            // could shift values between columns or rows.
            let names: Vec<String> = describe(&conn, &table)?.into_iter().map(|c| c.name).filter(|n| n != ROW).collect();
            let rows: i64 = conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))?;
            let expected: Vec<String> = info.columns.iter().map(|c| c.name.clone()).collect();
            if names == expected && rows as u64 == info.row_count {
                as_text = true;
                let s = TextStyle::of(path);
                if s.mixed_quotes {
                    save_note = Some("Quotes will be kept only where a value needs them.".to_string());
                }
                style = Some(s);
            } else {
                conn.execute_batch(&format!("DROP TABLE {table}"))?;
                overwrite_blocked = Some(
                    "frds could not read this file the same way twice, so saving over it could move values. Export to a new file instead."
                        .into(),
                );
            }
        }
        if !as_text {
            conn.execute_batch(&format!("CREATE TABLE {table} AS SELECT row_number() OVER () AS {ROW}, * FROM {relation}"))?;
        }
        match info.format {
            Format::Parquet if overwrite_blocked.is_none() => {
                let pandas: i64 = conn.query_row(
                    &format!(
                        "SELECT count(*) FROM parquet_kv_metadata({}) WHERE decode(key) = 'pandas'",
                        literal(&path.to_string_lossy())
                    ),
                    [],
                    |r| r.get(0),
                )?;
                if pandas > 0 {
                    overwrite_blocked = Some(
                        "This Parquet file was written by pandas. Saving over it would drop details pandas keeps, such as the index and categorical columns, so export to a new file instead."
                            .into(),
                    );
                } else {
                    save_note = Some("The file is rewritten, so its compression and row groups may differ.".into());
                }
            }
            Format::Json => {
                save_note = Some("The file is rewritten, so spacing and number formatting may differ.".into());
            }
            _ => {}
        }
        let next_id: i64 = conn.query_row(&format!("SELECT coalesce(max({ROW}), 0) + 1 FROM {table}"), [], |r| r.get(0))?;
        let session = Session {
            source: path.to_path_buf(),
            format: info.format,
            table: table.clone(),
            done: Vec::new(),
            undone: Vec::new(),
            next_id,
            json_lines: info.format == Format::Json && json_is_lines(path),
            detected: if as_text {
                info.columns.iter().map(|c| (c.name.clone(), c.dtype.clone())).collect()
            } else {
                HashMap::new()
            },
            overwrite_blocked,
            save_note,
            style,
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
        Ok(EditState {
            info,
            edits: s.done.len(),
            can_undo: !s.done.is_empty(),
            can_redo: !s.undone.is_empty(),
            save_blocked: s.overwrite_blocked.clone(),
            save_note: s.save_note.clone(),
        })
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
                    if let (Some(v), Some(ty)) = (&value, s.detected.get(&column)) {
                        if ty != "VARCHAR" {
                            let fits: bool =
                                conn.query_row(&format!("SELECT TRY_CAST(?::VARCHAR AS {ty}) IS NOT NULL"), params![v], |r| r.get(0))?;
                            if !fits {
                                return Err(Error::Other(format!("“{v}” is not a valid {ty}")));
                            }
                        }
                    }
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
            s.track_rename(&op, false);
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
                s.track_rename(&op, true);
                s.undone.push(op);
            }
            self.publish(engine, s)
        })
    }

    pub fn redo(&self, engine: &Engine, key: &str) -> Result<EditState> {
        self.with_session(key, |s| {
            if let Some(op) = s.undone.pop() {
                run(&engine.connection()?, s, &op, false)?;
                s.track_rename(&op, false);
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
            if target.is_none() {
                if let Some(why) = &s.overwrite_blocked {
                    return Err(Error::Other(why.clone()));
                }
            }
            let dest = target.map(Path::to_path_buf).unwrap_or_else(|| s.source.clone());
            let lines = if target.is_none() {
                s.json_lines
            } else {
                let ext = dest.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                ext == "jsonl" || ext == "ndjson"
            };
            let format = Format::from_path(&dest)
                .ok_or_else(|| Error::Other("save as .csv, .tsv, .parquet or .json".into()))?;
            // Saving over a delimited file keeps its byte-order mark, line
            // endings and quoting.
            let style = if target.is_none() { s.style } else { None };
            let mut options = match format {
                Format::Csv => "FORMAT csv, HEADER".to_string(),
                Format::Tsv => "FORMAT csv, HEADER, DELIMITER '\t'".to_string(),
                Format::Parquet => "FORMAT parquet".to_string(),
                Format::Json if lines => "FORMAT json".to_string(),
                Format::Json => "FORMAT json, ARRAY true".to_string(),
                Format::Query | Format::Stata | Format::Spss | Format::Excel | Format::Feather | Format::Sas => unreachable!(),
            };
            if style.is_some_and(|st| st.all_quoted) {
                options.push_str(", FORCE_QUOTE *");
            }
            let name = dest.file_name().ok_or_else(|| Error::Other("not a file name".into()))?;
            let tmp = dest.with_file_name(format!(".{}.frds-saving", name.to_string_lossy()));
            let conn = engine.connection()?;
            let written = conn
                .execute_batch(&format!(
                    "COPY (SELECT * EXCLUDE ({ROW}) FROM {} ORDER BY {ROW}) TO {} ({options})",
                    s.table,
                    literal(&tmp.to_string_lossy())
                ))
                .map_err(Error::from)
                .and_then(|()| match style {
                    Some(st) if st.bom || st.crlf => st.restore(&tmp),
                    _ => Ok(()),
                })
                .and_then(|()| Ok(std::fs::rename(&tmp, &dest)?));
            if let Err(e) = written {
                let _ = std::fs::remove_file(&tmp);
                return Err(e);
            }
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

#[cfg(test)]
mod fidelity {
    use super::*;

    fn engine() -> Engine {
        Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap()
    }

    /// Open, change one cell, save over the file, and return the new text.
    fn edit_one(file: &Path, row: u64, column: &str, value: &str) -> Result<String> {
        let e = engine();
        e.open(file)?;
        let ed = Editor::default();
        let key = ed.begin(&e, file)?.info.path;
        ed.apply(&e, &key, EditRequest::SetCell { row, column: column.into(), value: Some(value.into()) })?;
        ed.save(&e, &key, None)?;
        Ok(String::from_utf8_lossy(&std::fs::read(file)?).into_owned())
    }

    #[test]
    fn keeps_untouched_csv_values_exactly() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("funda.csv");
        let original = "gvkey,fyear,at,datadate\n001004,2019,100.50,20190531\n001045,2020,1e3,20200630\n";
        std::fs::write(&f, original).unwrap();
        let text = edit_one(&f, 1, "fyear", "2021").unwrap();
        assert_eq!(text.replace("\r\n", "\n"), original.replace(",2020,", ",2021,"));
    }

    #[test]
    fn keeps_ndjson_as_lines() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("rows.jsonl");
        std::fs::write(&f, "{\"a\":1,\"b\":\"x\"}\n{\"a\":2,\"b\":\"y\"}\n").unwrap();
        let text = edit_one(&f, 0, "b", "z").unwrap();
        assert!(!text.trim_start().starts_with('['), "{text}");
        assert_eq!(text.lines().count(), 2, "{text}");
        assert!(text.contains("\"z\""));
    }

    #[test]
    fn refuses_to_overwrite_files_read_with_relaxed_settings() {
        let dir = tempfile::tempdir().unwrap();
        let ragged = dir.path().join("ragged.csv");
        std::fs::write(&ragged, "a,b\n1,2\n3,4,5\n6,7\n").unwrap();
        assert!(edit_one(&ragged, 0, "a", "9").is_err());
        assert_eq!(std::fs::read_to_string(&ragged).unwrap(), "a,b\n1,2\n3,4,5\n6,7\n");

        let latin = dir.path().join("latin1.csv");
        std::fs::write(&latin, b"name\nJos\xe9\n").unwrap();
        assert!(edit_one(&latin, 0, "name", "Ana").is_err());
        assert_eq!(std::fs::read(&latin).unwrap(), b"name\nJos\xe9\n");
    }
}

#[cfg(test)]
mod layout {
    use super::*;

    fn engine() -> Engine {
        Engine::new(&std::env::temp_dir().join("frds-test-spill")).unwrap()
    }

    fn edit_and_save(file: &Path, row: u64, column: &str, value: &str) -> (EditState, Result<PathBuf>) {
        let e = engine();
        e.open(file).unwrap();
        let ed = Editor::default();
        let st = ed.begin(&e, file).unwrap();
        let key = st.info.path.clone();
        ed.apply(&e, &key, EditRequest::SetCell { row, column: column.into(), value: Some(value.into()) }).unwrap();
        let saved = ed.save(&e, &key, None);
        (st, saved)
    }

    #[test]
    fn keeps_bom_crlf_and_quotes() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("q.csv");
        let original = b"\xEF\xBB\xBF\"gvkey\",\"name\"\r\n\"001004\",\"AAR, Corp\"\r\n\"001045\",\"American\"\r\n".to_vec();
        std::fs::write(&f, &original).unwrap();
        let (st, saved) = edit_and_save(&f, 1, "name", "AMERICAN");
        saved.unwrap();
        assert!(st.save_note.is_none());
        let expected = String::from_utf8(original).unwrap().replace("\"American\"", "\"AMERICAN\"");
        assert_eq!(String::from_utf8(std::fs::read(&f).unwrap()).unwrap(), expected);
    }

    #[test]
    fn edits_odd_but_regular_files() {
        let dir = tempfile::tempdir().unwrap();
        // Every column text, and a single column.
        for (name, text, col, new, expect) in [
            ("text.csv", "a,b\nx,y\nz,w\n", "b", "Q", "a,b\nx,Q\nz,w\n"),
            ("one.csv", "ticker\nIBM\nGE\n", "ticker", "F", "ticker\nF\nGE\n"),
        ] {
            let f = dir.path().join(name);
            std::fs::write(&f, text).unwrap();
            let row = if name == "one.csv" { 0 } else { 0 };
            let (_, saved) = edit_and_save(&f, row, col, new);
            saved.unwrap();
            assert_eq!(std::fs::read_to_string(&f).unwrap(), expect, "{name}");
        }
        // A file whose types only show up in a full scan.
        let f = dir.path().join("late.csv");
        let mut s = String::from("permno,ret\n");
        for i in 0..30_000 {
            s.push_str(&format!("{i},{}\n", if i == 25_000 { "C".to_string() } else { format!("0.{i}") }));
        }
        std::fs::write(&f, &s).unwrap();
        let (_, saved) = edit_and_save(&f, 0, "ret", "B");
        saved.unwrap();
        assert_eq!(std::fs::read_to_string(&f).unwrap(), s.replacen("0,0.0\n", "0,B\n", 1));
    }

    #[test]
    fn pandas_parquet_is_export_only() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("p.parquet");
        let c = duckdb::Connection::open_in_memory().unwrap();
        c.execute_batch(&format!(
            "COPY (SELECT 1 AS a) TO {} (FORMAT parquet, KV_METADATA {{pandas: '{{\"index_columns\": []}}'}})",
            literal(&f.to_string_lossy())
        ))
        .unwrap();
        let before = std::fs::read(&f).unwrap();
        let (st, saved) = edit_and_save(&f, 0, "a", "2");
        assert!(st.save_blocked.is_some());
        assert!(saved.is_err());
        assert_eq!(std::fs::read(&f).unwrap(), before);
    }

    #[test]
    fn failed_saves_leave_no_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("d.csv");
        std::fs::write(&f, "a\n1\n").unwrap();
        let e = engine();
        e.open(&f).unwrap();
        let ed = Editor::default();
        let key = ed.begin(&e, &f).unwrap().info.path;
        // Writing into a folder that does not exist fails.
        assert!(ed.save(&e, &key, Some(&dir.path().join("missing").join("x.csv"))).is_err());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
