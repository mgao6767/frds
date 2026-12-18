//! The list of a server's schemas, tables and columns, kept on this computer in a file of its own,
//! so that browsing and searching need no connection.

use crate::{CatalogRow, Column, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use std::path::Path;

pub struct Catalog {
    db: Connection,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Schema {
    pub name: String,
    pub tables: usize,
    /// How many of its tables the user may read.
    pub readable: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Table {
    pub schema: String,
    pub name: String,
    pub kind: String,
    pub rows: Option<f64>,
    pub comment: Option<String>,
    pub readable: bool,
    pub columns: usize,
}

/// A table, or a column of one, whose name or description has the words searched for.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Hit {
    pub schema: String,
    pub table: String,
    /// The column found, or none when the table itself was.
    pub column: Option<String>,
    pub dtype: Option<String>,
    pub comment: Option<String>,
    /// Whether the user may read the table.
    pub readable: bool,
}

/// What a search found: tables and columns apart, each at most as many as asked, with how many
/// there are in all.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Found {
    pub tables: Vec<Hit>,
    pub columns: Vec<Hit>,
    pub tables_total: usize,
    pub columns_total: usize,
}

/// What the list holds, and when it was read.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Summary {
    pub schemas: usize,
    pub tables: usize,
    pub columns: usize,
    /// Seconds since 1970 when the list was read from the server; none before it ever was.
    pub read_at: Option<i64>,
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS tables(schema TEXT NOT NULL, name TEXT NOT NULL, kind TEXT NOT NULL, rows REAL, comment TEXT,
  readable INTEGER NOT NULL, PRIMARY KEY(schema, name));
CREATE TABLE IF NOT EXISTS columns(schema TEXT NOT NULL, tbl TEXT NOT NULL, pos INTEGER NOT NULL, name TEXT NOT NULL,
  dtype TEXT NOT NULL, comment TEXT, PRIMARY KEY(schema, tbl, pos));
CREATE INDEX IF NOT EXISTS columns_by_name ON columns(name COLLATE NOCASE);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value);
";

impl Catalog {
    pub fn open(path: &Path) -> Result<Catalog> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let db = Connection::open(path)?;
        db.execute_batch(SCHEMA)?;
        Ok(Catalog { db })
    }

    /// The list read again: what `fill` is given replaces what was kept, all at once, so a reading
    /// that fails part way leaves the last one whole.
    pub fn replace(&mut self, now: i64, fill: impl FnOnce(&mut dyn FnMut(CatalogRow)) -> Result<()>) -> Result<Summary> {
        let tx = self.db.transaction()?;
        tx.execute_batch("DELETE FROM tables; DELETE FROM columns;")?;
        {
            let mut table = tx.prepare("INSERT OR IGNORE INTO tables VALUES (?1, ?2, ?3, ?4, ?5, ?6)")?;
            let mut column = tx.prepare("INSERT OR REPLACE INTO columns VALUES (?1, ?2, ?3, ?4, ?5, ?6)")?;
            let mut failed: Option<rusqlite::Error> = None;
            let mut last: Option<(String, String)> = None;
            let mut pos = 0i64;
            let mut each = |r: CatalogRow| {
                if failed.is_some() {
                    return;
                }
                let key = (r.schema.clone(), r.table.clone());
                if last.as_ref() != Some(&key) {
                    pos = 0;
                    let rows = r.rows.filter(|n| *n >= 0.0);
                    if let Err(e) = table.execute(params![r.schema, r.table, r.kind, rows, r.table_comment, r.readable]) {
                        failed = Some(e);
                        return;
                    }
                    last = Some(key);
                }
                pos += 1;
                if let Err(e) = column.execute(params![r.schema, r.table, pos, r.column.name, r.column.dtype, r.column.comment]) {
                    failed = Some(e);
                }
            };
            fill(&mut each)?;
            if let Some(e) = failed {
                return Err(e.into());
            }
        }
        tx.execute("INSERT OR REPLACE INTO meta VALUES ('read_at', ?1)", params![now])?;
        tx.commit()?;
        self.summary()
    }

    pub fn summary(&self) -> Result<Summary> {
        let count = |sql: &str| -> Result<usize> { Ok(self.db.query_row(sql, [], |r| r.get::<_, i64>(0))? as usize) };
        Ok(Summary {
            schemas: count("SELECT count(DISTINCT schema) FROM tables")?,
            tables: count("SELECT count(*) FROM tables")?,
            columns: count("SELECT count(*) FROM columns")?,
            read_at: self.db.query_row("SELECT value FROM meta WHERE key = 'read_at'", [], |r| r.get(0)).optional()?,
        })
    }

    pub fn schemas(&self) -> Result<Vec<Schema>> {
        let mut st = self.db.prepare("SELECT schema, count(*), coalesce(sum(readable <> 0), 0) FROM tables GROUP BY schema ORDER BY schema")?;
        let rows = st.query_map([], |r| Ok(Schema { name: r.get(0)?, tables: r.get::<_, i64>(1)? as usize, readable: r.get::<_, i64>(2)? as usize }))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn tables(&self, schema: &str) -> Result<Vec<Table>> {
        let mut st = self.db.prepare(
            "SELECT t.schema, t.name, t.kind, t.rows, t.comment, t.readable, (SELECT count(*) FROM columns c WHERE c.schema = t.schema AND c.tbl = t.name)
             FROM tables t WHERE t.schema = ?1 ORDER BY t.name",
        )?;
        let rows = st.query_map([schema], table_of)?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn table(&self, schema: &str, name: &str) -> Result<Option<Table>> {
        Ok(self
            .db
            .query_row(
                "SELECT t.schema, t.name, t.kind, t.rows, t.comment, t.readable, (SELECT count(*) FROM columns c WHERE c.schema = t.schema AND c.tbl = t.name)
                 FROM tables t WHERE t.schema = ?1 AND t.name = ?2",
                [schema, name],
                table_of,
            )
            .optional()?)
    }

    pub fn columns(&self, schema: &str, table: &str) -> Result<Vec<Column>> {
        let mut st = self.db.prepare("SELECT name, dtype, comment FROM columns WHERE schema = ?1 AND tbl = ?2 ORDER BY pos")?;
        let rows = st.query_map([schema, table], |r| Ok(Column { name: r.get(0)?, dtype: r.get(1)?, comment: r.get(2)? }))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Tables, and apart from them columns, whose name or description has every word of `words`,
    /// without regard to case: those the user may read first, then those named exactly so, then by
    /// name; at most `tables` tables and `columns` columns, with how many there are of each.
    pub fn search(&self, words: &str, tables: usize, columns: usize) -> Result<Found> {
        let words: Vec<String> = words.split_whitespace().map(|w| format!("%{}%", w.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_"))).collect();
        if words.is_empty() {
            return Ok(Found::default());
        }
        let exact = words[0].trim_matches('%').replace("\\_", "_").replace("\\%", "%").replace("\\\\", "\\");
        // Every word, its parameters numbered from `first`.
        let all = |fields: &str, first: usize| words.iter().enumerate().map(|(i, _)| format!("({fields}) LIKE ?{} ESCAPE '\\'", i + first)).collect::<Vec<_>>().join(" AND ");
        const TABLE: &str = "t.schema || '.' || t.name || ' ' || coalesce(t.comment, '')";
        const COLUMN: &str = "c.name || ' ' || coalesce(c.comment, '')";
        let (table_where, column_where) = (all(TABLE, 2), all(COLUMN, 2));
        let mut args: Vec<&dyn rusqlite::ToSql> = vec![&exact];
        for w in &words {
            args.push(w);
        }
        let hit = |r: &rusqlite::Row| -> rusqlite::Result<Hit> {
            Ok(Hit { schema: r.get(0)?, table: r.get(1)?, column: r.get(2)?, dtype: r.get(3)?, comment: r.get(4)?, readable: r.get(5)? })
        };
        let found_tables = {
            let sql = format!(
                "SELECT t.schema, t.name, NULL, NULL, t.comment, t.readable FROM tables t WHERE {table_where}
                 ORDER BY t.readable DESC, lower(t.name) = lower(?1) DESC, t.name, t.schema LIMIT {tables}"
            );
            let mut st = self.db.prepare(&sql)?;
            let rows = st.query_map(args.as_slice(), hit)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        let found_columns = {
            let sql = format!(
                "SELECT c.schema, c.tbl, c.name, c.dtype, c.comment, coalesce(t.readable, 0) FROM columns c
                 LEFT JOIN tables t ON t.schema = c.schema AND t.name = c.tbl WHERE {column_where}
                 ORDER BY 6 DESC, lower(c.name) = lower(?1) DESC, c.name, c.schema, c.tbl LIMIT {columns}"
            );
            let mut st = self.db.prepare(&sql)?;
            let rows = st.query_map(args.as_slice(), hit)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        // How many in all, when more than were kept (the words alone, numbered from 1).
        let count = |sql: String| -> Result<usize> {
            let wargs: Vec<&dyn rusqlite::ToSql> = words.iter().map(|w| w as &dyn rusqlite::ToSql).collect();
            Ok(self.db.query_row(&sql, wargs.as_slice(), |r| r.get::<_, i64>(0))? as usize)
        };
        let tables_total = if found_tables.len() < tables { found_tables.len() } else { count(format!("SELECT count(*) FROM tables t WHERE {}", all(TABLE, 1)))? };
        let columns_total = if found_columns.len() < columns { found_columns.len() } else { count(format!("SELECT count(*) FROM columns c WHERE {}", all(COLUMN, 1)))? };
        Ok(Found { tables: found_tables, columns: found_columns, tables_total, columns_total })
    }
}

fn table_of(r: &rusqlite::Row) -> rusqlite::Result<Table> {
    Ok(Table {
        schema: r.get(0)?,
        name: r.get(1)?,
        kind: r.get(2)?,
        rows: r.get(3)?,
        comment: r.get(4)?,
        readable: r.get(5)?,
        columns: r.get::<_, i64>(6)? as usize,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::Fake;
    use crate::Source;

    /// The made-up server's tables and columns.
    const TABLES: usize = 1675;
    const COLUMNS: usize = 14477;

    fn filled() -> (tempfile::TempDir, Catalog) {
        let dir = tempfile::tempdir().unwrap();
        let mut c = Catalog::open(&dir.path().join("c.sqlite")).unwrap();
        let mut f = Fake::new();
        c.replace(100, |each| f.catalog(each)).unwrap();
        (dir, c)
    }

    #[test]
    fn a_catalogue_is_kept_and_listed() {
        let (_d, c) = filled();
        let s = c.summary().unwrap();
        assert_eq!((s.schemas, s.tables, s.columns, s.read_at), (202, TABLES, COLUMNS, Some(100)));
        let schemas = c.schemas().unwrap();
        let of = |n: &str| schemas.iter().find(|s| s.name == n).cloned().unwrap();
        assert_eq!(of("markets"), Schema { name: "markets".into(), tables: 2, readable: 2 });
        assert_eq!(of("private"), Schema { name: "private".into(), tables: 1, readable: 0 });
        assert_eq!((of("comp").tables, of("comp").readable), (43, 38), "a library read only in part");
        assert_eq!(schemas.iter().filter(|s| s.readable > 0).count(), 5, "most may not be read");
        let t = c.tables("markets").unwrap();
        assert_eq!(t.iter().map(|t| (t.name.as_str(), t.columns)).collect::<Vec<_>>(), [("firms", 4), ("prices", 4)]);
        assert_eq!(c.columns("markets", "prices").unwrap()[0].name, "firm_id");
        assert_eq!(c.columns("markets", "prices").unwrap()[2].comment.as_deref(), Some("Closing price"));
        assert!(!c.table("private", "salaries").unwrap().unwrap().readable);
    }

    #[test]
    fn search_finds_tables_and_columns_apart_readable_first() {
        let (_d, c) = filled();
        let found = c.search("price", 50, 200).unwrap();
        assert_eq!((found.tables[0].schema.as_str(), found.tables[0].table.as_str(), found.tables[0].column.as_deref()), ("markets", "prices", None));
        assert!(found.tables.iter().all(|h| h.column.is_none()) && found.columns.iter().all(|h| h.column.is_some()));
        assert!(found.columns.iter().any(|h| h.column.as_deref() == Some("prc")), "a column whose description says it");
        let exact = c.search("date", 50, 200).unwrap();
        assert_eq!(exact.columns[0].column.as_deref(), Some("date"));
        assert!(exact.columns[0].readable);
        assert!(c.search("closing PRICE", 50, 200).unwrap().columns.iter().any(|h| h.column.as_deref() == Some("prc")), "every word, any case");
        let none = c.search("100%", 50, 200).unwrap();
        assert!(none.tables.is_empty() && none.columns.is_empty() && none.columns_total == 0, "a % is a letter, not a wildcard");
        assert_eq!(c.search("g_fund", 50, 200).unwrap().tables.len(), 2, "an _ is a letter too");
        // Capped, with how many there are; those the user may read first.
        let gvkey = c.search("gvkey", 50, 200).unwrap();
        assert_eq!(gvkey.columns.len(), 200);
        assert!(gvkey.columns_total > 200, "{}", gvkey.columns_total);
        assert!(gvkey.columns[0].readable && !gvkey.columns[199].readable);
        let readable = gvkey.columns.iter().take_while(|h| h.readable).count();
        assert!(gvkey.columns[readable..].iter().all(|h| !h.readable), "readable ones first");
        let fund = c.search("fund", 3, 1).unwrap();
        assert_eq!(fund.tables.len(), 3);
        assert!(fund.tables_total > 3);
        assert_eq!((fund.tables[0].table.as_str(), fund.tables[0].readable), ("fund_names", true));
        let tables = c.search("comp", 500, 0).unwrap();
        assert_eq!(tables.tables_total, tables.tables.len(), "a true count when all were kept");
    }

    #[test]
    fn a_reading_that_fails_leaves_the_last_one() {
        let (_d, mut c) = filled();
        let r = c.replace(200, |each| {
            let mut f = Fake::new();
            f.catalog(&mut |row| {
                if row.table == "prices" {
                    each(row)
                }
            })?;
            Err(crate::Error::Stopped)
        });
        assert!(r.is_err());
        assert_eq!(c.summary().unwrap().tables, TABLES);
        assert_eq!(c.summary().unwrap().read_at, Some(100));
    }
}
