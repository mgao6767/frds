//! Pages of a file DuckDB reads as it streams, such as JSON or a compressed
//! CSV, which cannot be entered in the middle. Early pages come quickly;
//! later ones are reached by reading on from the start.

use std::sync::{Arc, Mutex};

use duckdb::{Connection, InterruptHandle};

use super::{OnCounted, Page, Window};
use crate::engine::ident;
use crate::error::Result;

pub struct SqlWindow {
    conn: Mutex<Connection>,
    select: String,
    ncol: usize,
    count: Arc<Mutex<Option<u64>>>,
    counting: Arc<InterruptHandle>,
}

impl SqlWindow {
    /// Pages of `relation`, whose rows are counted on another connection
    /// in the background.
    pub fn new(conn: Connection, relation: &str, columns: &[String], on_counted: OnCounted) -> Result<SqlWindow> {
        let casts: Vec<String> = columns.iter().map(|c| format!("CAST({} AS VARCHAR)", ident(c))).collect();
        let select = format!("SELECT {} FROM {relation}", casts.join(", "));
        let counter = conn.try_clone()?;
        let counting = counter.interrupt_handle();
        let count = Arc::new(Mutex::new(None));
        let sql = format!("SELECT count(*) FROM {relation}");
        let found = count.clone();
        std::thread::spawn(move || {
            if let Ok(n) = counter.query_row(&sql, [], |r| r.get::<_, i64>(0)) {
                *found.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(n as u64);
                on_counted(n as u64);
            }
        });
        Ok(SqlWindow { conn: Mutex::new(conn), select, ncol: columns.len(), count, counting })
    }
}

impl Window for SqlWindow {
    fn rows(&self, offset: u64, limit: u64) -> Result<Page> {
        let conn = self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut stmt = conn.prepare(&format!("{} LIMIT {limit} OFFSET {offset}", self.select))?;
        let n = self.ncol;
        let rows = stmt.query_map([], |r| (0..n).map(|i| r.get::<_, Option<String>>(i)).collect::<duckdb::Result<Vec<_>>>())?;
        Ok(rows.collect::<duckdb::Result<Page>>()?)
    }

    fn count(&self) -> Option<u64> {
        *self.count.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Drop for SqlWindow {
    fn drop(&mut self) {
        self.counting.interrupt();
    }
}
