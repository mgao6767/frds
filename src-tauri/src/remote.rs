//! frds Pro's Databases: the servers a person added, each server's list of tables kept in frds's own
//! folder, and the queries run on them kept as datasets (Parquet) for as long as frds runs. A server is
//! reached only when the person asks (reading its tables, a preview, a query), never at start or when a
//! tab comes back; closing a tab stops what it asked for, closes its connection and lets its results go.

use crate::engine::{file_literal, offline_connection};
use crate::own;
use crate::error::{Error, Result};
use crate::t;
use frds_pro_connect::catalog::{Catalog, Found, Schema, Summary, Table};
use frds_pro_connect::{quoted, Cancel, Column, Server, Source};
use serde::Serialize;
use std::collections::HashMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Rows a page is given at once.
pub const FIRST_ROWS: usize = 200;

/// Tables and columns a search gives at most, unless more are asked for (and never more than `MOST_FOUND`).
pub const TABLES_FOUND: usize = 50;
pub const COLUMNS_FOUND: usize = 200;
pub const MOST_FOUND: usize = 2000;

pub struct Remote {
    /// The servers and each one's list of tables (frds's data folder).
    dir: PathBuf,
    /// Query results, cleared each time frds starts (frds's local folder).
    results: PathBuf,
    servers: Mutex<Vec<Server>>,
    sessions: Mutex<HashMap<String, Session>>,
    kept: Mutex<HashMap<u64, Kept>>,
    next: AtomicU64,
}

/// A connection, held while it is used and gone once its tab closes.
type Shared = Arc<Mutex<Option<Box<dyn Source>>>>;

/// A tab's connection to a server: made when first needed, closed with the tab.
struct Session {
    server: String,
    source: Shared,
    cancel: Option<Cancel>,
    stopped: Arc<AtomicBool>,
    /// Bytes the server has sent for the query running, to show it is coming.
    received: Arc<AtomicU64>,
}

struct Kept {
    path: PathBuf,
    token: String,
    /// Opened as a dataset in a tab: kept while frds runs, whatever the page does.
    opened: bool,
}

/// A server as the page lists it: what is known of its tables, offline.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Listed {
    pub server: Server,
    pub summary: Summary,
    /// Whether a password is kept for it.
    pub signed: bool,
}

/// What a query gave: its columns as the server named their types, how many rows, the first of
/// them, and the dataset frds keeps them in.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Ran {
    pub id: u64,
    pub columns: Vec<Column>,
    pub rows: u64,
    pub first: Vec<Vec<Option<String>>>,
    pub path: PathBuf,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One of the connector's errors as one of frds's, said calmly and in the person's language.
fn said(e: frds_pro_connect::Error) -> Error {
    use frds_pro_connect::Error as E;
    match e {
        E::Unreachable(m) => Error::Other(t!("database.unreachable", detail = m)),
        // PAM (WRDS and others): the server's own sign-in, which may also want a phone to approve it.
        E::SignIn(m) if m.contains("PAM authentication failed") => Error::Other(t!("database.signInRefused", detail = m)),
        E::SignIn(m) => Error::Other(t!("database.signIn", detail = m)),
        E::Tls(m) => Error::Other(t!("database.tls", detail = m)),
        E::Server(m) if m.contains("multiple commands") => Error::ManyStatements,
        E::Server(m) => Error::Other(m),
        E::Stopped => Error::Other(t!("database.stopped")),
        E::Io(e) => Error::Io(e),
        E::Catalog(e) => Error::Other(e.to_string()),
    }
}

/// The keychain's name for frds's passwords; a development build's walkthroughs use one of their own.
#[cfg(not(test))]
fn service() -> String {
    #[cfg(debug_assertions)]
    if let Ok(s) = std::env::var("FRDS_KEYRING_SERVICE") {
        return s;
    }
    "frds".into()
}

/// A server's password, kept in the system's keychain (in memory for unit tests, which never touch it).
mod passwords {
    use super::*;

    #[cfg(not(test))]
    fn entry(id: &str) -> Result<keyring::Entry> {
        keyring::Entry::new(&service(), &format!("database-{id}")).map_err(|e| Error::Other(e.to_string()))
    }
    #[cfg(not(test))]
    pub fn set(id: &str, p: &str) -> Result<()> {
        entry(id)?.set_password(p).map_err(|e| Error::Other(e.to_string()))
    }
    #[cfg(not(test))]
    pub fn get(id: &str) -> Option<String> {
        entry(id).ok()?.get_password().ok()
    }
    #[cfg(not(test))]
    pub fn remove(id: &str) {
        if let Ok(e) = entry(id) {
            let _ = e.delete_credential();
        }
    }

    #[cfg(test)]
    static KEPT: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);
    #[cfg(test)]
    pub fn set(id: &str, p: &str) -> Result<()> {
        lock(&KEPT).get_or_insert_with(HashMap::new).insert(id.into(), p.into());
        Ok(())
    }
    #[cfg(test)]
    pub fn get(id: &str) -> Option<String> {
        lock(&KEPT).as_ref()?.get(id).cloned()
    }
    #[cfg(test)]
    pub fn remove(id: &str) {
        if let Some(k) = lock(&KEPT).as_mut() {
            k.remove(id);
        }
    }
}

fn password(id: &str) -> Result<String> {
    passwords::get(id).ok_or_else(|| Error::Other(t!("database.noPassword")))
}

/// The server's own kind of connection; in a development build, with FRDS_FAKE_DATABASE set, a server at
/// `fake.invalid` is the made-up one, for walkthroughs.
fn connect(server: &Server, password: &str) -> Result<Box<dyn Source>> {
    #[cfg(debug_assertions)]
    if server.host == "fake.invalid" && std::env::var_os("FRDS_FAKE_DATABASE").is_some() {
        return Ok(Box::new(frds_pro_connect::fake::Fake::new()));
    }
    match server.kind {
        frds_pro_connect::Kind::Postgres => Ok(Box::new(frds_pro_connect::pg::Pg::connect(server, password).map_err(said)?)),
    }
}

/// The DuckDB type a server's type is kept as: numbers, dates and times as such, the rest as text.
pub fn duck_type(server_type: &str) -> &'static str {
    let t = server_type.to_lowercase();
    let base = t.split('(').next().unwrap_or("").trim();
    if base.starts_with('_') || t.ends_with("[]") {
        return "VARCHAR";
    }
    match base {
        "bool" | "boolean" => "BOOLEAN",
        "int2" | "smallint" => "SMALLINT",
        "int4" | "integer" | "int" => "INTEGER",
        "int8" | "bigint" | "oid" => "BIGINT",
        "float4" | "real" => "FLOAT",
        "float8" | "double precision" | "numeric" | "decimal" => "DOUBLE",
        "date" => "DATE",
        "timestamp" | "timestamp without time zone" => "TIMESTAMP",
        "timestamptz" | "timestamp with time zone" => "TIMESTAMPTZ",
        "time" | "time without time zone" => "TIME",
        _ => "VARCHAR",
    }
}

fn sql_path(p: &Path) -> String {
    p.to_string_lossy().replace('\'', "''")
}

/// Names made one of a kind (a query may give two columns one name): the second `name_2`, and so on.
fn unique(names: &[String]) -> Vec<String> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    names
        .iter()
        .map(|n| {
            let k = n.to_lowercase();
            let c = seen.entry(k).or_insert(0);
            *c += 1;
            if *c == 1 {
                n.clone()
            } else {
                format!("{n}_{c}")
            }
        })
        .collect()
}

/// The CSV a server sent, kept as Parquet with each column of its type; a value that is not one
/// (a date of `infinity`, say) is missing.
pub fn to_parquet(csv: &Path, columns: &[Column], parquet: &Path) -> Result<u64> {
    let conn = offline_connection()?;
    let names = unique(&columns.iter().map(|c| c.name.clone()).collect::<Vec<_>>());
    let empty = std::fs::metadata(csv).map(|m| m.len() == 0).unwrap_or(true);
    let select = if columns.is_empty() {
        "SELECT NULL AS empty LIMIT 0".to_string()
    } else if empty {
        let cols: Vec<String> = columns.iter().zip(&names).map(|(c, n)| format!("CAST(NULL AS {}) AS {}", duck_type(&c.dtype), quoted(n))).collect();
        format!("SELECT {} LIMIT 0", cols.join(", "))
    } else {
        let read: Vec<String> = (0..columns.len()).map(|i| format!("'c{i}': 'VARCHAR'")).collect();
        let cols: Vec<String> = columns.iter().zip(&names).enumerate().map(|(i, (c, n))| format!("TRY_CAST(c{i} AS {}) AS {}", duck_type(&c.dtype), quoted(n))).collect();
        format!(
            "SELECT {} FROM read_csv({}, header = false, delim = ',', quote = '\"', escape = '\"', allow_quoted_nulls = false, \
             max_line_size = 100000000, columns = {{{}}})",
            cols.join(", "),
            file_literal(csv),
            read.join(", ")
        )
    };
    own::check(parquet)?;
    conn.execute_batch(&format!("COPY ({select}) TO '{}' (FORMAT parquet, COMPRESSION zstd)", sql_path(parquet)))?;
    let n: i64 = conn.query_row(&format!("SELECT count(*) FROM read_parquet({})", file_literal(parquet)), [], |r| r.get(0))?;
    Ok(n as u64)
}

/// A writer that counts what passes through it.
struct Counted<W: Write> {
    inner: W,
    received: Arc<AtomicU64>,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.received.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Rows `from`..`to` of a kept result, each value as text (missing as none).
fn read_rows(parquet: &Path, from: usize, to: usize) -> Result<Vec<Vec<Option<String>>>> {
    let conn = offline_connection()?;
    let file = format!("read_parquet({})", file_literal(parquet));
    let names: Vec<String> = conn.prepare(&format!("SELECT column_name FROM (DESCRIBE SELECT * FROM {file})"))?.query_map([], |r| r.get(0))?.collect::<duckdb::Result<_>>()?;
    let cast: Vec<String> = names.iter().map(|n| format!("CAST({} AS VARCHAR)", quoted(n))).collect();
    let mut st = conn.prepare(&format!("SELECT {} FROM {file} LIMIT {} OFFSET {from}", cast.join(", "), to.saturating_sub(from)))?;
    let n = names.len();
    let rows = st.query_map([], |r| (0..n).map(|i| r.get::<_, Option<String>>(i)).collect::<duckdb::Result<Vec<_>>>())?;
    Ok(rows.collect::<duckdb::Result<_>>()?)
}

impl Remote {
    /// The servers kept in `data`, results in `local` (what an earlier run left there let go).
    pub fn open(data: &Path, local: &Path) -> Remote {
        let dir = data.join("databases");
        let results = local.join("database-results");
        let _ = own::remove_dir_all(&results);
        let file = dir.join("servers.json");
        let servers = std::fs::read(&file).map(|b| {
            serde_json::from_slice(&b).unwrap_or_else(|_| {
                // One this version cannot read (a kind a newer one added) loses only itself.
                own::keep_unread(&file);
                serde_json::from_slice::<Vec<serde_json::Value>>(&b).unwrap_or_default().into_iter().filter_map(|s| serde_json::from_value(s).ok()).collect()
            })
        });
        let servers = servers.unwrap_or_default();
        Remote { dir, results, servers: Mutex::new(servers), sessions: Mutex::new(HashMap::new()), kept: Mutex::new(HashMap::new()), next: AtomicU64::new(1) }
    }

    fn catalog_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{}.sqlite", id.replace(|c: char| !c.is_ascii_alphanumeric(), "")))
    }

    fn catalog(&self, id: &str) -> Result<Catalog> {
        Catalog::open(own::check(&self.catalog_path(id))?).map_err(said)
    }

    fn write_servers(&self, servers: &[Server]) -> Result<()> {
        own::create_dir_all(&self.dir)?;
        let tmp = self.dir.join("servers.json.tmp");
        own::write(&tmp, serde_json::to_vec_pretty(servers).map_err(|e| Error::Other(e.to_string()))?)?;
        own::rename(&tmp, self.dir.join("servers.json"))?;
        Ok(())
    }

    fn server(&self, id: &str) -> Result<Server> {
        lock(&self.servers).iter().find(|s| s.id == id).cloned().ok_or_else(|| Error::Other(t!("database.gone")))
    }

    pub fn list(&self) -> Vec<Listed> {
        let servers = lock(&self.servers).clone();
        servers
            .into_iter()
            .map(|s| {
                let summary = if self.catalog_path(&s.id).exists() { self.catalog(&s.id).and_then(|c| c.summary().map_err(said)).unwrap_or_default() } else { Summary::default() };
                let signed = passwords::get(&s.id).is_some();
                Listed { server: s, summary, signed }
            })
            .collect()
    }

    /// A server added or changed; its password, when given, kept in the keychain. A changed server's
    /// open connections close, to be made again as it now says.
    pub fn save(&self, mut server: Server, pass: Option<&str>) -> Result<Server> {
        if server.host.trim().is_empty() || server.user.trim().is_empty() || server.database.trim().is_empty() {
            return Err(Error::Other(t!("database.incomplete")));
        }
        if server.id.is_empty() {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
            server.id = format!("{now:x}");
        }
        if server.name.trim().is_empty() {
            server.name = server.host.clone();
        }
        if let Some(p) = pass.filter(|p| !p.is_empty()) {
            passwords::set(&server.id, p)?;
        }
        let mut servers = lock(&self.servers).clone();
        match servers.iter_mut().find(|s| s.id == server.id) {
            Some(s) => *s = server.clone(),
            None => servers.push(server.clone()),
        }
        self.write_servers(&servers)?;
        *lock(&self.servers) = servers;
        let tokens: Vec<String> = lock(&self.sessions).iter().filter(|(_, s)| s.server == server.id).map(|(t, _)| t.clone()).collect();
        for t in tokens {
            self.disconnect(&t);
        }
        Ok(server)
    }

    /// A server forgotten: its password and its list of tables too.
    pub fn remove(&self, id: &str) -> Result<()> {
        let mut servers = lock(&self.servers).clone();
        servers.retain(|s| s.id != id);
        self.write_servers(&servers)?;
        *lock(&self.servers) = servers;
        passwords::remove(id);
        let _ = own::remove_file(self.catalog_path(id));
        Ok(())
    }

    /// Whether a server, as the form has it, can be reached and signed in to: its name and version.
    pub fn test(&self, server: &Server, pass: Option<&str>) -> Result<String> {
        let pass = match pass.filter(|p| !p.is_empty()) {
            Some(p) => p.to_string(),
            None => password(&server.id)?,
        };
        connect(server, &pass)?.version().map_err(said)
    }

    /// The tab's connection to the server, made now if it has none.
    fn source(&self, token: &str, id: &str) -> Result<(Shared, Arc<AtomicBool>)> {
        {
            let mut sessions = lock(&self.sessions);
            // A tab now on another server: its connection to the last one closes.
            if sessions.get(token).is_some_and(|s| s.server != id) {
                sessions.remove(token);
            }
            if let Some(s) = sessions.get(token) {
                s.stopped.store(false, Ordering::SeqCst);
                if lock(&s.source).is_some() {
                    return Ok((s.source.clone(), s.stopped.clone()));
                }
            }
            sessions.entry(token.to_string()).or_insert_with(|| Session {
                server: id.to_string(),
                source: Arc::new(Mutex::new(None)),
                cancel: None,
                stopped: Arc::new(AtomicBool::new(false)),
                received: Arc::new(AtomicU64::new(0)),
            });
        }
        let server = self.server(id)?;
        let made = connect(&server, &password(id)?)?;
        let cancel = made.canceller();
        let mut sessions = lock(&self.sessions);
        // Closed while connecting: the connection goes with it.
        let Some(s) = sessions.get_mut(token) else { return Err(Error::Other(t!("database.stopped"))) };
        if s.stopped.load(Ordering::SeqCst) {
            return Err(Error::Other(t!("database.stopped")));
        }
        *lock(&s.source) = Some(made);
        s.cancel = Some(cancel);
        Ok((s.source.clone(), s.stopped.clone()))
    }

    /// The tab connected to the server; its list of tables read too when it never was.
    pub fn connect(&self, token: &str, id: &str) -> Result<Summary> {
        let (source, stopped) = self.source(token, id)?;
        let summary = self.catalog(id)?.summary().map_err(said)?;
        if summary.read_at.is_some() {
            return Ok(summary);
        }
        self.read_list(id, &source, &stopped)
    }

    /// The tab's connection closed, what it was doing stopped; its results stay. The next query or
    /// Connect makes it again.
    pub fn disconnect(&self, token: &str) {
        self.stop(token);
        let session = lock(&self.sessions).remove(token);
        if let Some(s) = session {
            // Closed once whatever ran has seen it was stopped, off this thread.
            std::thread::spawn(move || drop(lock(&s.source).take()));
        }
    }

    /// The server's tables and columns read again, into the list kept here.
    pub fn refresh(&self, token: &str, id: &str) -> Result<Summary> {
        let (source, stopped) = self.source(token, id)?;
        self.read_list(id, &source, &stopped)
    }

    fn read_list(&self, id: &str, source: &Shared, stopped: &AtomicBool) -> Result<Summary> {
        if stopped.load(Ordering::SeqCst) {
            return Err(Error::Other(t!("database.stopped")));
        }
        let mut guard = lock(source);
        let src = guard.as_mut().ok_or_else(|| Error::Other(t!("database.stopped")))?;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        let mut catalog = self.catalog(id)?;
        let r = catalog.replace(now, |each| src.catalog(each)).map_err(said);
        if stopped.load(Ordering::SeqCst) {
            return Err(Error::Other(t!("database.stopped")));
        }
        r
    }

    pub fn schemas(&self, id: &str) -> Result<Vec<Schema>> {
        self.catalog(id)?.schemas().map_err(said)
    }
    pub fn tables(&self, id: &str, schema: &str) -> Result<Vec<Table>> {
        self.catalog(id)?.tables(schema).map_err(said)
    }
    pub fn columns(&self, id: &str, schema: &str, table: &str) -> Result<(Option<Table>, Vec<Column>)> {
        let c = self.catalog(id)?;
        Ok((c.table(schema, table).map_err(said)?, c.columns(schema, table).map_err(said)?))
    }
    /// Tables and columns found apart; `limit`, when given, raises how many of each are given.
    pub fn search(&self, id: &str, words: &str, limit: Option<usize>) -> Result<Found> {
        let (tables, columns) = match limit {
            Some(n) => (n.clamp(TABLES_FOUND, MOST_FOUND), n.clamp(COLUMNS_FOUND, MOST_FOUND)),
            None => (TABLES_FOUND, COLUMNS_FOUND),
        };
        self.catalog(id)?.search(words, tables, columns).map_err(said)
    }

    /// A query run on the server, its rows kept as a dataset here.
    pub fn run(&self, token: &str, id: &str, sql: &str) -> Result<Ran> {
        if frds_pro_connect::one_statement(sql).is_empty() {
            return Err(Error::Other(t!("database.noQuery")));
        }
        let (source, stopped) = self.source(token, id)?;
        let n = self.next.fetch_add(1, Ordering::SeqCst);
        own::create_dir_all(&self.results)?;
        let csv = self.results.join(format!("{n}.csv"));
        let parquet = self.results.join(format!("{n}.parquet"));
        // Asked for before the connection is held: `source` takes the two locks in that order.
        let received = lock(&self.sessions).get(token).map(|s| s.received.clone()).unwrap_or_default();
        let fetched = (|| -> Result<Vec<Column>> {
            let mut guard = lock(&source);
            let src = guard.as_mut().ok_or_else(|| Error::Other(t!("database.stopped")))?;
            let columns = src.describe(sql).map_err(said)?;
            received.store(0, Ordering::SeqCst);
            let mut out = Counted { inner: BufWriter::with_capacity(1 << 20, own::create(&csv)?), received };
            let stop = stopped.clone();
            src.copy_csv(sql, &mut out, &move || stop.load(Ordering::SeqCst)).map_err(said)?;
            out.flush()?;
            Ok(columns)
        })();
        let columns = match fetched {
            Ok(c) => c,
            Err(e) => {
                let _ = own::remove_file(&csv);
                return Err(e);
            }
        };
        let rows = to_parquet(&csv, &columns, &parquet);
        let _ = own::remove_file(&csv);
        let rows = rows?;
        // Closed while the rows were being kept: let them go.
        if stopped.load(Ordering::SeqCst) || !lock(&self.sessions).contains_key(token) {
            let _ = own::remove_file(&parquet);
            return Err(Error::Other(t!("database.stopped")));
        }
        let first = read_rows(&parquet, 0, FIRST_ROWS)?;
        lock(&self.kept).insert(n, Kept { path: parquet.clone(), token: token.to_string(), opened: false });
        Ok(Ran { id: n, columns, rows, first, path: parquet })
    }

    pub fn rows(&self, result: u64, from: usize, to: usize) -> Result<Vec<Vec<Option<String>>>> {
        let path = lock(&self.kept).get(&result).map(|k| k.path.clone()).ok_or_else(|| Error::Other(t!("database.resultGone")))?;
        read_rows(&path, from, to)
    }

    /// How many bytes the query a tab is running has received so far.
    pub fn progress(&self, token: &str) -> u64 {
        lock(&self.sessions).get(token).map(|s| s.received.load(Ordering::SeqCst)).unwrap_or(0)
    }

    /// A result opened as a dataset: kept until frds closes, though the page lets it go.
    pub fn open_result(&self, result: u64) -> Result<PathBuf> {
        let mut kept = lock(&self.kept);
        let k = kept.get_mut(&result).ok_or_else(|| Error::Other(t!("database.resultGone")))?;
        k.opened = true;
        Ok(k.path.clone())
    }

    pub fn result_path(&self, result: u64) -> Result<PathBuf> {
        lock(&self.kept).get(&result).map(|k| k.path.clone()).ok_or_else(|| Error::Other(t!("database.resultGone")))
    }

    /// A result saved as a new file in a folder the person picked: Parquet as kept, or CSV.
    pub fn export(&self, result: u64, folder: &own::Picked, name: &str, csv: bool) -> Result<PathBuf> {
        let path = self.result_path(result)?;
        if !csv {
            return Ok(own::copy_new(folder, &format!("{name}.parquet"), &path)?);
        }
        let tmp = path.with_extension("export.csv");
        own::check(&tmp)?;
        let conn = offline_connection()?;
        conn.execute_batch(&format!("COPY (SELECT * FROM read_parquet({})) TO '{}' (FORMAT csv, HEADER)", file_literal(&path), sql_path(&tmp)))?;
        let out = own::copy_new(folder, &format!("{name}.csv"), &tmp);
        let _ = own::remove_file(&tmp);
        Ok(out?)
    }

    /// Stop what a tab asked of its server: a query, or reading its tables.
    pub fn stop(&self, token: &str) {
        let cancel = {
            let sessions = lock(&self.sessions);
            let Some(s) = sessions.get(token) else { return };
            s.stopped.store(true, Ordering::SeqCst);
            s.cancel.clone()
        };
        if let Some(c) = cancel {
            c();
        }
    }

    /// A tab closed: what it asked for stopped, its connection closed and its results let go.
    pub fn close(&self, token: &str) {
        self.disconnect(token);
        let gone: Vec<PathBuf> = {
            let mut kept = lock(&self.kept);
            let ids: Vec<u64> = kept.iter().filter(|(_, k)| k.token == token).map(|(id, _)| *id).collect();
            ids.into_iter().filter_map(|id| kept.remove(&id)).filter(|k| !k.opened).map(|k| k.path).collect()
        };
        for p in gone {
            let _ = own::remove_file(p);
        }
    }

    /// The page loads again: every tab's work stopped, its connection closed and its results let
    /// go, which the tabs of that page will not get to ask for.
    pub fn close_all(&self) {
        let tokens: Vec<String> = lock(&self.sessions).keys().cloned().collect();
        for t in tokens {
            self.disconnect(&t);
        }
        let gone: Vec<PathBuf> = lock(&self.kept).drain().map(|(_, k)| k).filter(|k| !k.opened).map(|k| k.path).collect();
        for p in gone {
            let _ = own::remove_file(p);
        }
    }

    /// A result the page no longer shows, let go.
    pub fn forget(&self, result: u64) {
        if let Some(k) = lock(&self.kept).remove(&result).filter(|k| !k.opened) {
            let _ = own::remove_file(k.path);
        }
    }

    #[cfg(test)]
    fn sessions(&self) -> usize {
        lock(&self.sessions).len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frds_pro_connect::{Kind, Tls};

    fn fake() -> Server {
        Server { id: String::new(), name: "Made up".into(), kind: Kind::Postgres, host: "fake.invalid".into(), port: 5432, database: "d".into(), user: "u".into(), tls: Tls::Verify }
    }

    fn remote() -> (tempfile::TempDir, Remote, String) {
        std::env::set_var("FRDS_FAKE_DATABASE", "1");
        let dir = tempfile::tempdir().unwrap();
        own::claim(dir.path());
        let r = Remote::open(&dir.path().join("data"), &dir.path().join("local"));
        // The password goes to the keychain; a made-up server takes any.
        let s = r.save(fake(), None).unwrap();
        (dir, r, s.id)
    }

    /// The made-up server needs a password kept to be reached, as a real one would.
    fn with_password(r: &Remote, id: &str) {
        r.save(r.server(id).unwrap(), Some("test-only")).unwrap();
        assert_eq!(password(id).unwrap(), "test-only");
    }

    #[test]
    fn types_are_kept_as_their_kind() {
        assert_eq!(duck_type("int4"), "INTEGER");
        assert_eq!(duck_type("numeric(12,4)"), "DOUBLE");
        assert_eq!(duck_type("timestamp with time zone"), "TIMESTAMPTZ");
        assert_eq!(duck_type("_int4"), "VARCHAR");
        assert_eq!(duck_type("text[]"), "VARCHAR");
        assert_eq!(duck_type("jsonb"), "VARCHAR");
        assert_eq!(unique(&["a".into(), "A".into(), "b".into()]), ["a", "A_2", "b"]);
    }

    #[test]
    fn csv_from_a_server_is_kept_as_a_typed_dataset() {
        let dir = tempfile::tempdir().unwrap();
        own::claim(dir.path());
        let csv = dir.path().join("r.csv");
        std::fs::write(&csv, "1,\"a,b\",,2020-01-02,t,infinity\n2,\"\",3.5,2020-01-03,f,2020-01-01\n").unwrap();
        let col = |n: &str, t: &str| Column { name: n.into(), dtype: t.into(), comment: None };
        let cols = [col("id", "int4"), col("name", "text"), col("x", "numeric"), col("d", "date"), col("ok", "bool"), col("id", "date")];
        let pq = dir.path().join("r.parquet");
        assert_eq!(to_parquet(&csv, &cols, &pq).unwrap(), 2);
        let rows = read_rows(&pq, 0, 10).unwrap();
        assert_eq!(rows[0][1].as_deref(), Some("a,b"));
        assert_eq!(rows[0][2], None, "missing stays missing");
        assert_eq!(rows[1][1].as_deref(), Some(""), "empty text stays text");
        assert_eq!(rows[1][2].as_deref(), Some("3.5"));
        assert_eq!(rows[0][4].as_deref(), Some("true"));
        let conn = offline_connection().unwrap();
        let types: Vec<String> = conn
            .prepare(&format!("SELECT column_type FROM (DESCRIBE SELECT * FROM read_parquet({}))", file_literal(&pq)))
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<duckdb::Result<_>>()
            .unwrap();
        assert_eq!(types, ["INTEGER", "VARCHAR", "DOUBLE", "DATE", "BOOLEAN", "DATE"]);
        // No rows at all: the columns still.
        std::fs::write(&csv, "").unwrap();
        assert_eq!(to_parquet(&csv, &cols, &pq).unwrap(), 0);
    }

    #[test]
    fn a_server_is_listed_read_browsed_and_queried() {
        let (_d, r, id) = remote();
        with_password(&r, &id);
        assert_eq!(r.list()[0].summary.tables, 0, "nothing read before asked");
        let s = r.refresh("tab", &id).unwrap();
        assert_eq!(s.tables, 1675);
        let schemas = r.schemas(&id).unwrap();
        assert_eq!(schemas.len(), 202);
        assert_eq!(schemas.iter().filter(|s| s.readable > 0).count(), 5);
        assert_eq!(r.columns(&id, "markets", "prices").unwrap().1.len(), 4);
        assert!(r.search(&id, "closing", None).unwrap().columns.iter().any(|h| h.column.as_deref() == Some("prc")));
        let gvkey = r.search(&id, "gvkey", None).unwrap();
        assert_eq!(gvkey.columns.len(), COLUMNS_FOUND);
        assert!(gvkey.columns_total > COLUMNS_FOUND);
        assert_eq!(r.search(&id, "gvkey", Some(gvkey.columns_total)).unwrap().columns.len(), gvkey.columns_total.min(MOST_FOUND));
        let ran = r.run("tab", &id, "select * from markets.prices;").unwrap();
        assert_eq!((ran.rows, ran.first.len()), (6, 6));
        assert_eq!(ran.first[4][2], None);
        assert_eq!(r.rows(ran.id, 5, 10).unwrap()[0][2].as_deref(), Some("99.125"));
        let picked = own::tests::picked_for_test(_d.path());
        let out = r.export(ran.id, &picked, "prices", true).unwrap();
        assert!(std::fs::read_to_string(&out).unwrap().starts_with("firm_id,date,prc,vol"));
        let again = r.export(ran.id, &picked, "prices", true).unwrap();
        assert_ne!(out, again, "a file already there is left alone");
        assert!(r.export(ran.id, &picked, "prices", false).unwrap().ends_with("prices.parquet"));
        assert!(r.run("tab", &id, "select * from private.salaries").unwrap_err().to_string().contains("permission denied"));
        // A result opened as a dataset outlives the page; the rest go with it.
        let opened = r.run("tab", &id, "select * from markets.firms").unwrap();
        let opened_path = r.open_result(opened.id).unwrap();
        r.forget(opened.id);
        assert!(opened_path.exists(), "opened, it stays though the page lets it go");
        // Closing the tab closes its connection and lets its results go.
        let path = ran.path.clone();
        r.close("tab");
        assert_eq!(r.sessions(), 0);
        assert!(!path.exists());
        assert!(opened_path.exists());
        assert!(r.rows(ran.id, 0, 1).is_err());
        // The page loading again does the same for every tab, none of which gets to ask.
        let one = r.run("one", &id, "select * from markets.firms").unwrap();
        let two = r.run("two", &id, "select * from markets.firms").unwrap();
        r.disconnect("two");
        assert_eq!(r.sessions(), 1);
        r.close_all();
        assert_eq!(r.sessions(), 0);
        assert!(!one.path.exists() && !two.path.exists(), "the results of a tab disconnected go too");
        assert!(r.rows(one.id, 0, 1).is_err());
        assert!(opened_path.exists());
        r.remove(&id).unwrap();
        assert!(r.list().is_empty());
        assert!(password(&id).is_err(), "its password goes too");
    }

    #[test]
    fn connecting_reads_the_list_once_and_disconnecting_keeps_the_results() {
        let (_d, r, id) = remote();
        with_password(&r, &id);
        let s = r.connect("tab", &id).unwrap();
        assert_eq!(s.tables, 1675, "the list read, never having been");
        assert_eq!(r.sessions(), 1);
        let read_at = s.read_at;
        assert_eq!(r.connect("tab", &id).unwrap().read_at, read_at, "not read again");
        let ran = r.run("tab", &id, "select * from markets.prices").unwrap();
        r.disconnect("tab");
        assert_eq!(r.sessions(), 0);
        assert!(ran.path.exists(), "its results stay");
        assert_eq!(r.rows(ran.id, 0, 1).unwrap().len(), 1);
        // The next query connects again.
        assert_eq!(r.run("tab", &id, "select * from markets.firms").unwrap().rows, 3);
        assert_eq!(r.sessions(), 1);
        r.close("tab");
        assert!(!ran.path.exists());
        r.remove(&id).unwrap();
    }

    #[test]
    fn a_refused_pam_sign_in_is_said_calmly() {
        let e = said(frds_pro_connect::Error::SignIn("PAM authentication failed for user \"someone\"".into())).to_string();
        assert_eq!(e, t!("database.signInRefused", detail = "PAM authentication failed for user \"someone\""));
        assert_ne!(e, said(frds_pro_connect::Error::SignIn("password authentication failed".into())).to_string());
    }

    #[test]
    fn a_query_is_stopped_part_way_and_keeps_nothing() {
        let (_d, r, id) = remote();
        with_password(&r, &id);
        let r = Arc::new(r);
        let (r2, id2) = (r.clone(), id.clone());
        let t = std::thread::spawn(move || r2.run("tab", &id2, "select * from markets.prices -- slow"));
        // Closed once the rows have begun to come.
        let start = std::time::Instant::now();
        while r.progress("tab") == 0 && start.elapsed().as_secs() < 30 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(r.progress("tab") > 0, "the rows were coming");
        r.close("tab");
        let e = t.join().unwrap().unwrap_err();
        assert!(e.to_string().contains(&t!("database.stopped")), "{e}");
        assert!(std::fs::read_dir(_d.path().join("local").join("database-results")).map(|d| d.count()).unwrap_or(0) == 0, "nothing kept");
        r.remove(&id).unwrap();
    }

    /// The app's own path (reading the tables, a query kept as Parquet, stopping, closing) against a real
    /// server named by FRDS_PG_TEST as `host port database user password tls`, with the tables
    /// `markets.firms` and `markets.prices` of e2e's test server: run by hand, never by default.
    #[test]
    #[ignore]
    fn a_real_server_through_the_app() {
        let Ok(v) = std::env::var("FRDS_PG_TEST") else { return };
        let p: Vec<&str> = v.split_whitespace().collect();
        let dir = tempfile::tempdir().unwrap();
        own::claim(dir.path());
        let r = Arc::new(Remote::open(&dir.path().join("data"), &dir.path().join("local")));
        let tls = match p.get(5).copied() {
            Some("off") => Tls::Off,
            Some("unverified") => Tls::Unverified,
            _ => Tls::Verify,
        };
        let server = Server { id: String::new(), name: "real".into(), kind: Kind::Postgres, host: p[0].into(), port: p[1].parse().unwrap(), database: p[2].into(), user: p[3].into(), tls };
        let id = r.save(server, Some(p[4])).unwrap().id;
        assert!(r.refresh("tab", &id).unwrap().tables >= 3);
        assert_eq!(r.columns(&id, "markets", "prices").unwrap().1.len(), 8);
        let t = std::time::Instant::now();
        let ran = r.run("tab", &id, "select * from markets.prices").unwrap();
        eprintln!("{} rows kept in {:?}", ran.rows, t.elapsed());
        assert_eq!(ran.rows, 200_001);
        let conn = offline_connection().unwrap();
        let file = format!("read_parquet({})", file_literal(&ran.path));
        let types: Vec<String> = conn.prepare(&format!("SELECT column_type FROM (DESCRIBE SELECT * FROM {file})")).unwrap().query_map([], |r| r.get(0)).unwrap().collect::<duckdb::Result<_>>().unwrap();
        assert_eq!(types, ["INTEGER", "DATE", "DOUBLE", "BIGINT", "TIMESTAMP WITH TIME ZONE", "BOOLEAN", "DOUBLE", "VARCHAR"]);
        // No value lost on the way: as many present in each column as the server has.
        let cols = ["firm_id", "date", "prc", "vol", "at", "flag", "x", "tags"];
        let theirs = r.run("tab", &id, &format!("select {} from markets.prices", cols.map(|c| format!("count({c})")).join(", "))).unwrap().first[0].clone();
        let ours: Vec<Option<String>> = conn
            .query_row(&format!("SELECT {} FROM {file}", cols.map(|c| format!("CAST(count({}) AS VARCHAR)", quoted(c))).join(", ")), [], |row| (0..8).map(|i| row.get(i)).collect())
            .unwrap();
        assert_eq!(ours, theirs);
        // A time with its zone reads as text; the first row is 2020-01-01 13:00 in UTC.
        let first = r.rows(ran.id, 0, 1).unwrap();
        assert!(first[0][4].as_deref().is_some_and(|v| v.starts_with("2020-01-01 05:00:00") || v.starts_with("2020-01-01 13:00")), "{:?}", first[0][4]);
        // A large query stopped part way, and the tab goes on.
        let (r2, id2) = (r.clone(), id.clone());
        let big = std::thread::spawn(move || r2.run("tab", &id2, "select * from markets.prices a, generate_series(1, 40) g"));
        while r.progress("tab") == 0 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        r.stop("tab");
        assert!(big.join().unwrap().unwrap_err().to_string().contains(&t!("database.stopped")));
        assert_eq!(r.run("tab", &id, "select 1 as one").unwrap().rows, 1);
        // A tab closed during a query leaves no connection on the server.
        let (r3, id3) = (r.clone(), id.clone());
        let big = std::thread::spawn(move || r3.run("other", &id3, "select * from markets.prices a, generate_series(1, 40) g"));
        while r.progress("other") == 0 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        r.close("other");
        assert!(big.join().unwrap().is_err());
        let left = || r.run("tab", &id, "select count(*) from pg_stat_activity where application_name = 'frds' and pid <> pg_backend_pid()").unwrap().first[0][0].clone();
        let start = std::time::Instant::now();
        while left().as_deref() != Some("0") && start.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        assert_eq!(left().as_deref(), Some("0"));
        r.close("tab");
    }

    #[test]
    fn a_server_without_its_details_is_refused() {
        let (_d, r, id) = remote();
        let mut s = fake();
        s.host = " ".into();
        assert!(r.save(s, None).is_err());
        r.remove(&id).unwrap();
    }
}
