//! frds Pro's Databases: a remote database read as a person would, never written to. A server's
//! schemas, tables and columns are read once into a list kept on this computer, to browse and
//! search without asking the server again; a query, run in a read-only transaction, comes back
//! as CSV for frds to keep as a dataset. Each kind of server is a [`Source`]; PostgreSQL is the
//! first, and others can follow without touching the rest.

pub mod catalog;
pub mod fake;
pub mod pg;

use serde::{Deserialize, Serialize};
use std::io::Write;
use std::sync::Arc;

/// A server the user added: where it is and who signs in. The password is kept in the system's
/// keychain, never here.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Server {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub kind: Kind,
    pub host: String,
    pub port: u16,
    pub database: String,
    pub user: String,
    #[serde(default)]
    pub tls: Tls,
}

/// The kinds of server frds can read.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Postgres,
}

/// How the connection is encrypted: by default with the server's certificate checked; a server
/// with a certificate of its own making, encrypted without that check; or, chosen for a server
/// only, not at all. Never weakened without the user choosing it.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Tls {
    #[default]
    Verify,
    Unverified,
    Off,
}

/// What went wrong, said so the user can act on it.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The server could not be reached (name, port, network or a firewall).
    #[error("{0}")]
    Unreachable(String),
    /// The server turned the user name or password down.
    #[error("{0}")]
    SignIn(String),
    /// The encrypted connection failed: no encryption offered, or a certificate not trusted.
    #[error("{0}")]
    Tls(String),
    /// The server's own message about a query.
    #[error("{0}")]
    Server(String),
    /// Stopped by the user, or its tab closed.
    #[error("stopped")]
    Stopped,
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Catalog(#[from] rusqlite::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A column of a table or of a query's result, with its type as the server names it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Column {
    pub name: String,
    pub dtype: String,
    pub comment: Option<String>,
}

/// One column of one table, as a server's catalogue lists them.
#[derive(Debug, Clone, PartialEq)]
pub struct CatalogRow {
    pub schema: String,
    pub table: String,
    /// "table" or "view".
    pub kind: String,
    /// About how many rows, when the server knows.
    pub rows: Option<f64>,
    pub table_comment: Option<String>,
    /// Whether the user may read the table.
    pub readable: bool,
    pub column: Column,
}

/// Stops what a [`Source`] is doing, from another thread.
pub type Cancel = Arc<dyn Fn() + Send + Sync>;

/// A connection to a server, read only.
pub trait Source: Send {
    /// The server's name and version, to show that a connection works.
    fn version(&mut self) -> Result<String>;
    /// Every column of every table and view, schema by schema and in each table's order.
    fn catalog(&mut self, each: &mut dyn FnMut(CatalogRow)) -> Result<()>;
    /// A query's columns, without running it.
    fn describe(&mut self, sql: &str) -> Result<Vec<Column>>;
    /// Run one query, read only, and write its rows to `out` as CSV, without a header (a missing
    /// value unquoted and empty, empty text quoted). `stopped` is asked between pieces.
    fn copy_csv(&mut self, sql: &str, out: &mut dyn Write, stopped: &dyn Fn() -> bool) -> Result<()>;
    /// What stops a query this connection is running.
    fn canceller(&self) -> Cancel;
}

/// A query as one statement: without the semicolons and space it may end with.
pub fn one_statement(sql: &str) -> &str {
    sql.trim().trim_end_matches(|c: char| c == ';' || c.is_whitespace())
}

/// A name quoted for SQL, as PostgreSQL and DuckDB both read it.
pub fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_statement_loses_its_ending() {
        assert_eq!(one_statement("  select 1 ;; \n"), "select 1");
        assert_eq!(one_statement("select ';'"), "select ';'");
    }

    #[test]
    fn names_are_quoted() {
        assert_eq!(quoted("a\"b"), "\"a\"\"b\"");
    }

    #[test]
    fn a_server_without_kind_or_tls_reads_with_the_defaults() {
        let s: Server = serde_json::from_str(r#"{"id":"1","name":"n","host":"h","port":5432,"database":"d","user":"u"}"#).unwrap();
        assert_eq!((s.kind, s.tls), (Kind::Postgres, Tls::Verify));
    }
}
