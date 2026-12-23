//! frds Pro's Blueprint, for agents: an MCP endpoint at
//! `http://127.0.0.1:<port>/mcp` while frds is open (Settings ▸ Plugins, off
//! until turned on), and the DuckDB the Blueprint engine checks steps in.
//!
//! The tools themselves are the Blueprint plugin's (its engine runs in a Web
//! Worker of the window): each MCP request is handed to the plugin as an
//! event, and its answer comes back with `pro_blueprint_reply`. The engine
//! reaches data through `pro_blueprint_db`, which reads files of the open
//! project only, and runs only statements that read: a query, a table or view
//! made from one, a drop, a delete from a table of its own. Nothing is written
//! to the project; DuckDB spills to a folder of frds's own.
//!
//! Nothing here runs at start unless the endpoint is turned on, and then only
//! a thread that waits for connections; the DuckDB connection is made on the
//! first request that needs it.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Mutex;
use std::time::Duration;

use duckdb::Connection;
use serde_json::{json, Value};

use crate::*;

/// How long an MCP call may take: a whole blueprint's first check on large data takes a while.
const CALL_LIMIT: Duration = Duration::from_secs(30 * 60);
/// How long a request waits for the plugin to be ready (frds just started, say).
const READY_WAIT: Duration = Duration::from_secs(10);
/// How long frds's own answers wait for Blueprint to add its part: not long, as frds answers without it.
const PLUGIN_WAIT: Duration = Duration::from_secs(2);
/// How long the plugin has to say it has a request.
const ACK_WAIT: Duration = Duration::from_secs(5);
const BODY_LIMIT: usize = 16 << 20;
/// Whether frds offers Blueprint. It is held back for now: its plugin is not built into frds
/// (scripts/build-plugins.mjs), and the endpoint serves frds's own tools only, without waiting for it.
/// Its code stays, here and in pro/plugins/blueprint, for when it comes back.
const OFFERED: bool = false;

pub(crate) struct Blueprint {
    app: tauri::AppHandle,
    /// The plugin is listening for requests.
    ready: AtomicBool,
    next: AtomicU64,
    waiting: Mutex<HashMap<u64, SyncSender<Value>>>,
    /// One call at a time: the engine's DuckDB and its drafts are one.
    one: Mutex<()>,
    server: Mutex<Option<Running>>,
    status: Mutex<Status>,
    db: Mutex<Option<Db>>,
    spill: PathBuf,
}

struct Running {
    port: u16,
    stop: Arc<AtomicBool>,
}

#[derive(Clone, serde::Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Status {
    /// The address agents connect to, while frds listens.
    address: Option<String>,
    /// Why frds is not listening, when it was asked to.
    problem: Option<String>,
}

impl Blueprint {
    pub(crate) fn new(app: tauri::AppHandle, spill: PathBuf) -> Blueprint {
        Blueprint { app, ready: AtomicBool::new(false), next: AtomicU64::new(1), waiting: Mutex::default(), one: Mutex::default(), server: Mutex::default(), status: Mutex::default(), db: Mutex::default(), spill }
    }

    /// Listen on `port`, or stop listening; a thread of its own, so a start never waits for it.
    pub(crate) fn serve(self: &Arc<Self>, on: bool, port: u16) {
        let mut server = self.server.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(r) = server.as_ref() {
            if on && r.port == port {
                return;
            }
            r.stop.store(true, Ordering::SeqCst);
            // Wake the accepting thread so it sees the stop.
            let _ = TcpStream::connect_timeout(&([127, 0, 0, 1], r.port).into(), Duration::from_millis(200));
            *server = None;
        }
        *self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Status::default();
        if !on {
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        *server = Some(Running { port, stop: stop.clone() });
        let me = self.clone();
        std::thread::spawn(move || me.listen(port, stop));
    }

    pub(crate) fn status(&self) -> Status {
        self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    fn listen(self: Arc<Self>, port: u16, stop: Arc<AtomicBool>) {
        let listener = match TcpListener::bind(("127.0.0.1", port)) {
            Ok(l) => l,
            Err(e) => {
                *self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Status { address: None, problem: Some(e.to_string()) };
                return;
            }
        };
        *self.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Status { address: Some(format!("http://127.0.0.1:{port}/mcp")), problem: None };
        for conn in listener.incoming() {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            let Ok(conn) = conn else { continue };
            let me = self.clone();
            let stop = stop.clone();
            std::thread::spawn(move || me.connection(conn, port, &stop));
        }
    }

    /// One HTTP connection: requests until it closes (or is idle a minute), or agents are turned off.
    fn connection(&self, conn: TcpStream, port: u16, stop: &AtomicBool) {
        let _ = conn.set_read_timeout(Some(Duration::from_secs(60)));
        let Ok(mut out) = conn.try_clone() else { return };
        let mut input = BufReader::new(conn);
        while let Some(req) = read_request(&mut input) {
            if stop.load(Ordering::SeqCst) {
                return;
            }
            let (status, body) = self.respond(&req, port);
            let head = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\n\r\n",
                body.len()
            );
            if out.write_all(head.as_bytes()).and_then(|()| out.write_all(body.as_bytes())).is_err() {
                return;
            }
        }
    }

    /// The HTTP status and body for one request (MCP's Streamable HTTP, answering each POST with JSON).
    fn respond(&self, req: &Request, port: u16) -> (&'static str, String) {
        let error = |code: i64, message: &str| json!({ "jsonrpc": "2.0", "id": null, "error": { "code": code, "message": message } }).to_string();
        // Only programs on this computer, never a web page: a browser sends an Origin, and a page
        // that reached here by another name (DNS rebinding) a foreign Host.
        let host = req.header("host").unwrap_or("");
        if req.header("origin").is_some() || !(host == format!("127.0.0.1:{port}") || host == format!("localhost:{port}")) {
            return ("403 Forbidden", error(-32600, "requests from web pages are refused"));
        }
        if req.path.split('?').next() != Some("/mcp") {
            return ("404 Not Found", error(-32600, "the endpoint is /mcp"));
        }
        if req.method != "POST" {
            return ("405 Method Not Allowed", error(-32600, "send requests with POST"));
        }
        if !req.header("content-type").is_some_and(|t| t.to_ascii_lowercase().starts_with("application/json")) {
            return ("415 Unsupported Media Type", error(-32700, "send JSON"));
        }
        let Ok(msg) = serde_json::from_slice::<Value>(&req.body) else {
            return ("400 Bad Request", error(-32700, "not JSON"));
        };
        if !msg.is_object() {
            return ("400 Bad Request", error(-32600, "one JSON-RPC message a request"));
        }
        // Notifications and responses need no answer.
        if msg.get("id").is_none_or(Value::is_null) || msg.get("method").is_none() {
            return ("202 Accepted", String::new());
        }
        let id = msg["id"].clone();
        let fail = |code: i64, message: String| ("200 OK", json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } }).to_string());
        if msg["method"] == "ping" {
            return ("200 OK", json!({ "jsonrpc": "2.0", "id": id, "result": {} }).to_string());
        }
        let ok = |result: Value| ("200 OK", json!({ "jsonrpc": "2.0", "id": msg["id"], "result": result }).to_string());
        let licensed = crate::commands::data::licensed(&self.app.state::<PluginState>()).is_ok();
        // frds's own tools (agents.rs) need no licence and no plugin, and never wait behind a Blueprint call.
        match msg["method"].as_str() {
            Some("initialize") => {
                let s = self.app.state::<Arc<App>>();
                // The project as it is when an agent comes, to show later what it changed (unless the last mark's
                // changes are still to be looked at).
                if let (Ok(id), true) = (s.current(), s.settings.get().mark_on_connect) {
                    let who = msg["params"]["clientInfo"]["name"].as_str().map(agent_name).unwrap_or_else(|| "an AI agent".into());
                    crate::commands::index::mark_in_background(self.app.clone(), s.inner().clone(), id, who, true);
                }
                let mut said = crate::agents::instructions(&s.folders());
                let mut answer = json!({
                    "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "frds", "version": self.app.package_info().version.to_string() },
                });
                if let Some(bp) = licensed.then(|| self.plugin(&msg)).flatten() {
                    if let Some(theirs) = bp["result"]["instructions"].as_str() {
                        said = format!("{said}\n\n{theirs}");
                    }
                }
                answer["instructions"] = json!(said);
                return ok(answer);
            }
            Some("tools/list") => {
                let mut tools = crate::agents::tools();
                if let Some(bp) = licensed.then(|| self.plugin(&msg)).flatten() {
                    tools.extend(bp["result"]["tools"].as_array().cloned().unwrap_or_default().into_iter().filter(|t| !t["name"].as_str().is_some_and(crate::agents::is_ours)));
                }
                return ok(json!({ "tools": tools }));
            }
            Some("tools/call") if msg["params"]["name"].as_str().is_some_and(crate::agents::is_ours) => {
                let s = self.app.state::<Arc<App>>();
                return ok(crate::agents::call(&s, msg["params"]["name"].as_str().unwrap_or(""), &msg["params"]["arguments"], licensed));
            }
            _ => {}
        }
        if !OFFERED {
            return match msg["method"].as_str() {
                Some("tools/call") => fail(-32602, format!("frds has no tool named {}", msg["params"]["name"].as_str().unwrap_or("that"))),
                _ => fail(-32601, "frds does not answer that".into()),
            };
        }
        if !licensed {
            return fail(-32001, "Blueprint needs frds Pro: enter a licence key in Settings ▸ frds Pro".into());
        }
        match self.forward(&msg, READY_WAIT) {
            Ok(answer) => ("200 OK", answer.to_string()),
            Err(e) => fail(-32002, e),
        }
    }

    /// Blueprint's own answer to a request, if it is running (waiting a moment for it after a start), else None.
    fn plugin(&self, msg: &Value) -> Option<Value> {
        if !OFFERED {
            return None;
        }
        self.forward(msg, PLUGIN_WAIT).ok().filter(|a| a.get("result").is_some())
    }

    /// Hand a request to the plugin and wait for its answer.
    fn forward(&self, msg: &Value, wait: Duration) -> std::result::Result<Value, String> {
        let waited = std::time::Instant::now();
        while !self.ready.load(Ordering::SeqCst) {
            if waited.elapsed() > wait {
                return Err("Blueprint is not running in frds: turn it on in Settings ▸ Plugins".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _one = self.one.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let n = self.next.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = sync_channel(2);
        self.waiting.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(n, tx);
        let sent = self.app.emit("pro-blueprint-mcp", json!({ "n": n, "message": msg }));
        // The plugin says at once that it has the request; without that, it is not there (the window
        // reloaded with Blueprint turned off, say), and the next request waits for it to be ready again.
        let answer = sent.map_err(|e| e.to_string()).and_then(|()| match rx.recv_timeout(ACK_WAIT) {
            Ok(v) if v == json!({ "ack": true }) => rx.recv_timeout(CALL_LIMIT).map_err(|_| "frds did not answer in time".to_string()),
            Ok(v) => Ok(v),
            Err(_) => {
                self.ready.store(false, Ordering::SeqCst);
                Err("Blueprint is not running in frds: turn it on in Settings ▸ Plugins".into())
            }
        });
        self.waiting.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&n);
        answer
    }

    fn reply(&self, n: u64, answer: Value) {
        if let Some(tx) = self.waiting.lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(&n) {
            let _ = tx.try_send(answer);
        }
    }

    /// The engine's DuckDB, made on first use.
    fn with_db<T>(&self, f: impl FnOnce(&mut Db) -> Result<T>) -> Result<T> {
        let mut db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if db.is_none() {
            // The memory set aside for data (Settings ▸ Datasets), as the data engine has it.
            let memory = self.app.state::<Arc<App>>().settings.get().memory_bytes();
            *db = Some(Db::open(&self.spill, memory)?);
        }
        f(db.as_mut().expect("made above"))
    }
}

// --- HTTP -------------------------------------------------------------------------

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

/// The next request on a connection, or None at its end (or one too large to take).
/// An agent's name as people know it, from the name its client gives (`claude-code`, `codex-mcp-client`…).
fn agent_name(client: &str) -> String {
    let c = client.to_lowercase();
    let known = [("claude-code", "Claude Code"), ("claude", "Claude"), ("codex", "Codex"), ("cursor", "Cursor"), ("gemini", "Gemini CLI"), ("copilot", "GitHub Copilot"), ("windsurf", "Windsurf"), ("cline", "Cline"), ("zed", "Zed")];
    match known.iter().find(|(k, _)| c.starts_with(k)) {
        Some((_, name)) => name.to_string(),
        None => client.chars().filter(|ch| !ch.is_control()).take(40).collect::<String>().trim().to_string(),
    }
}

fn read_request(input: &mut BufReader<TcpStream>) -> Option<Request> {
    let mut line = String::new();
    if input.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next()?.to_string(), parts.next()?.to_string());
    let mut headers = Vec::new();
    loop {
        let mut h = String::new();
        if input.read_line(&mut h).ok()? == 0 || headers.len() > 100 {
            return None;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        let (k, v) = h.split_once(':')?;
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    let len: usize = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
    if len > BODY_LIMIT {
        return None;
    }
    let mut body = vec![0; len];
    input.read_exact(&mut body).ok()?;
    Some(Request { method, path, headers, body })
}

// --- The engine's DuckDB -----------------------------------------------------------

struct Db {
    conn: Connection,
    /// Files read, by their path, size and time changed, as the table they were read into.
    files: HashMap<PathBuf, ((u64, Option<std::time::SystemTime>), String)>,
    next: u64,
}

impl Db {
    fn open(spill: &Path, memory: u64) -> Result<Db> {
        let conn = engine::offline_connection()?;
        conn.execute_batch(&format!("SET memory_limit = '{}MB';", memory >> 20))?;
        crate::own::check(spill)?;
        // A spill folder left by a run that did not end well goes first.
        let _ = crate::own::remove_dir_all(spill);
        crate::own::create_dir_all(spill)?;
        conn.execute_batch(&format!("SET temp_directory = {};", engine::literal(&spill.to_string_lossy())))?;
        Ok(Db { conn, files: HashMap::new(), next: 0 })
    }

    /// Make view `name` of a file of the project.
    fn load(&mut self, name: &str, path: &Path) -> Result<()> {
        let meta = std::fs::metadata(path)?;
        let stamp = (meta.len(), meta.modified().ok());
        let lower = path.to_string_lossy().to_ascii_lowercase();
        let source = if lower.ends_with(".csv") || lower.ends_with(".csv.gz") {
            // As pandas and Stata read a CSV: "..." quotes a field, "" is a quote inside one; types from every row, not a sample.
            format!("read_csv({}, quote='\"', escape='\"', sample_size=-1)", engine::file_literal(path))
        } else if lower.ends_with(".parquet") {
            format!("read_parquet({})", engine::file_literal(path))
        } else if crate::rows::loadable(path).is_some() {
            // Stata and the other formats DuckDB has no reader for: read once by frds's own readers, kept while unchanged.
            let table = match self.files.get(path) {
                Some((s, t)) if *s == stamp => t.clone(),
                _ => {
                    self.next += 1;
                    let table = format!("_file_{}", self.next);
                    if let Some((_, old)) = self.files.remove(path) {
                        let _ = self.conn.execute_batch(&format!("DROP TABLE IF EXISTS {}", engine::ident(&old)));
                    }
                    crate::rows::load(&self.conn, &table, path)?;
                    self.files.insert(path.to_path_buf(), (stamp, table.clone()));
                    table
                }
            };
            engine::ident(&table)
        } else {
            return Err(Error::Other(format!("frds cannot read {} in a blueprint", path.display())));
        };
        self.conn.execute_batch(&format!("CREATE OR REPLACE VIEW {} AS SELECT * FROM {source}", engine::ident(name)))?;
        Ok(())
    }

    fn exec(&self, sql: &str) -> Result<()> {
        reading_statement(&self.conn, sql)?;
        self.conn.execute_batch(sql)?;
        Ok(())
    }

    fn rows(&self, sql: &str) -> Result<Vec<Vec<Value>>> {
        only_reads(&self.conn, sql)?;
        let mut stmt = self.conn.prepare(sql)?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let n = row.as_ref().column_count();
            out.push((0..n).map(|i| value(row.get_ref(i).map(|v| v.to_owned()).unwrap_or(duckdb::types::Value::Null))).collect());
        }
        Ok(out)
    }

    fn describe(&self, name: &str) -> Result<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare(&format!("DESCRIBE {}", engine::ident(name)))?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Drop every view (the tables, each step's stored data and the files read, stay).
    fn reset(&self) -> Result<()> {
        let views: Vec<String> = self.conn.prepare("SELECT view_name FROM duckdb_views() WHERE NOT internal")?.query_map([], |r| r.get(0))?.collect::<std::result::Result<_, _>>()?;
        for v in views {
            self.conn.execute_batch(&format!("DROP VIEW IF EXISTS {}", engine::ident(&v)))?;
        }
        Ok(())
    }
}

/// A DuckDB value as JSON: numbers as numbers, dates and times as text (as Python's json writes them), text as text.
fn value(v: duckdb::types::Value) -> Value {
    use duckdb::types::Value as V;
    match v {
        V::Null => Value::Null,
        V::Boolean(b) => json!(b),
        V::TinyInt(x) => json!(x),
        V::SmallInt(x) => json!(x),
        V::Int(x) => json!(x),
        V::BigInt(x) => json!(x),
        V::HugeInt(x) => json!(x as f64),
        V::UTinyInt(x) => json!(x),
        V::USmallInt(x) => json!(x),
        V::UInt(x) => json!(x),
        V::UBigInt(x) => json!(x),
        V::Float(x) => json!(x),
        V::Double(x) => json!(x),
        V::Decimal(d) => d.to_string().parse::<f64>().map(|f| json!(f)).unwrap_or(Value::Null),
        V::Text(s) | V::Enum(s) => json!(s),
        V::Date32(days) => json!(ymd(i64::from(days))),
        V::Timestamp(unit, t) => {
            let micros = match unit {
                duckdb::types::TimeUnit::Second => t * 1_000_000,
                duckdb::types::TimeUnit::Millisecond => t * 1000,
                duckdb::types::TimeUnit::Microsecond => t,
                duckdb::types::TimeUnit::Nanosecond => t / 1000,
            };
            let (days, rest) = (micros.div_euclid(86_400_000_000), micros.rem_euclid(86_400_000_000) / 1_000_000);
            json!(format!("{} {:02}:{:02}:{:02}", ymd(days), rest / 3600, rest / 60 % 60, rest % 60))
        }
        // Nothing the engine asks for; text rather than nothing.
        other => json!(format!("{other:?}")),
    }
}

/// A day counted from 1970-01-01 as YYYY-MM-DD (Howard Hinnant's civil_from_days).
pub(crate) fn ymd(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

/// A statement the engine may run: a query, a table or view made from one, a drop of a table or view, a delete from a table.
fn reading_statement(conn: &Connection, sql: &str) -> Result<()> {
    let s = sql.trim().trim_end_matches(';').trim();
    let lower = s.to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    let refuse = || Error::Other(format!("Blueprint runs only statements that read: {}", s.chars().take(80).collect::<String>()));
    if let Some(rest) = lower.strip_prefix("create or replace ") {
        let rest = rest.trim_start();
        let kind_len = if rest.starts_with("table ") { 6 } else if rest.starts_with("view ") { 5 } else { return Err(refuse()) };
        let after = &s[s.len() - rest.len() + kind_len..];
        let (_, query) = split_name(after).ok_or_else(refuse)?;
        let query = query.trim_start();
        let query = query.get(..3).filter(|w| w.eq_ignore_ascii_case("as ")).map(|_| &query[3..]).ok_or_else(refuse)?;
        return only_reads(conn, query);
    }
    if words.len() >= 5 && words[0] == "drop" && (words[1] == "table" || words[1] == "view") && words[2] == "if" && words[3] == "exists" {
        // One name, and nothing after it.
        let at = lower.find(" exists").map(|i| i + " exists".len()).ok_or_else(refuse)?;
        let (_, rest) = split_name(&s[at..]).ok_or_else(refuse)?;
        return if rest.trim().is_empty() { Ok(()) } else { Err(refuse()) };
    }
    if words.first() == Some(&"delete") && words.get(1) == Some(&"from") {
        let after = &s[s.len() - lower.trim_start_matches("delete").trim_start().trim_start_matches("from").len()..];
        let (name, rest) = split_name(after).ok_or_else(refuse)?;
        return only_reads(conn, &format!("SELECT * FROM {name} {rest}"));
    }
    Err(refuse())
}

/// The first name of `s` (quoted or not), and what follows it.
fn split_name(s: &str) -> Option<(&str, &str)> {
    let s = s.trim_start();
    if let Some(rest) = s.strip_prefix('"') {
        let mut i = 0;
        let b = rest.as_bytes();
        while i < b.len() {
            if b[i] == b'"' {
                if b.get(i + 1) == Some(&b'"') {
                    i += 2;
                    continue;
                }
                return Some((&s[..i + 2], &rest[i + 1..]));
            }
            i += 1;
        }
        None
    } else {
        let end = s.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(s.len());
        (end > 0).then(|| (&s[..end], &s[end..]))
    }
}

/// A single query that reads only tables and views already made, not files.
fn only_reads(conn: &Connection, sql: &str) -> Result<()> {
    let json: String = conn.query_row("SELECT json_serialize_sql(?::VARCHAR)", [sql], |r| r.get(0))?;
    let v: Value = serde_json::from_str(&json).map_err(|e| Error::Other(e.to_string()))?;
    if v["error"].as_bool() == Some(true) || v["statements"].as_array().map_or(0, Vec::len) != 1 {
        return Err(Error::Other(format!("Blueprint runs only single queries that read: {}", v["error_message"].as_str().unwrap_or("more than one statement"))));
    }
    if has_table_function(&v["statements"]) {
        return Err(Error::Other("Blueprint's queries read tables, not files".into()));
    }
    Ok(())
}

/// A file read by a query: a table function, or a name DuckDB would read as a file ('a.csv', data.csv).
fn has_table_function(v: &Value) -> bool {
    match v {
        Value::Object(o) => {
            let kind = o.get("type").and_then(Value::as_str);
            let file_name = kind == Some("BASE_TABLE")
                && (["catalog_name", "schema_name"].iter().any(|k| o.get(*k).and_then(Value::as_str).is_some_and(|x| !x.is_empty()))
                    || o.get("table_name").and_then(Value::as_str).is_some_and(|n| n.contains(['.', '/', '\\'])));
            // DuckDB's own catalog (duckdb_tables() and the like) reads no file.
            let catalog = o.get("function").and_then(|f| f.get("function_name")).and_then(Value::as_str).is_some_and(|n| n.starts_with("duckdb_"));
            (kind == Some("TABLE_FUNCTION") && !catalog) || file_name || o.values().any(has_table_function)
        }
        Value::Array(a) => a.iter().any(has_table_function),
        _ => false,
    }
}

// --- Commands --------------------------------------------------------------------

/// The Blueprint plugin is listening for requests.
#[tauri::command]
pub(crate) fn pro_blueprint_ready(plugins: tauri::State<'_, PluginState>, bp: tauri::State<'_, Arc<Blueprint>>) -> Result<()> {
    crate::commands::data::licensed(&plugins)?;
    if !OFFERED {
        return Ok(());
    }
    // A plugin starting afresh (the window reloaded) has none of the requests sent before: they end now.
    for (_, tx) in bp.waiting.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain() {
        let _ = tx.try_send(json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32002, "message": "frds reloaded while answering: ask again" } }));
    }
    bp.ready.store(true, Ordering::SeqCst);
    Ok(())
}

/// The plugin has request `n` and is working on it.
#[tauri::command]
pub(crate) fn pro_blueprint_ack(bp: tauri::State<'_, Arc<Blueprint>>, n: u64) {
    if let Some(tx) = bp.waiting.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&n) {
        let _ = tx.try_send(json!({ "ack": true }));
    }
}

/// The plugin's answer to request `n`.
#[tauri::command]
pub(crate) fn pro_blueprint_reply(bp: tauri::State<'_, Arc<Blueprint>>, n: u64, answer: Value) {
    bp.reply(n, answer);
}

/// Whether agents can connect, and where.
#[tauri::command]
pub(crate) fn blueprint_status(bp: tauri::State<'_, Arc<Blueprint>>) -> Status {
    bp.status()
}

/// A path of a file in the open project's first folder, given relative to it.
fn project_file(state: &App, file: &str) -> Result<(PathBuf, PathBuf)> {
    let folders = state.folders();
    let root = PathBuf::from(folders.first().ok_or_else(|| Error::Other("open a project in frds first".into()))?);
    let rel = Path::new(file);
    if file.is_empty() || rel.is_absolute() || file.starts_with(['/', '\\']) || rel.components().any(|c| !matches!(c, std::path::Component::Normal(_))) {
        return Err(Error::Other(format!("{file} is outside the project: name files relative to {}", root.display())));
    }
    Ok((root.join(rel), root))
}

/// The engine's host: DuckDB, and the open project's files, only read.
#[tauri::command]
pub(crate) async fn pro_blueprint_db(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, bp: tauri::State<'_, Arc<Blueprint>>, request: Value) -> Result<Value> {
    crate::commands::data::licensed(&plugins)?;
    let s = state.inner().clone();
    let bp = bp.inner().clone();
    blocking(move || {
        let str_of = |k: &str| request[k].as_str().map(str::to_string).ok_or_else(|| Error::Other(format!("no {k}")));
        match request["op"].as_str().unwrap_or("") {
            "root" => {
                let folders = s.folders();
                Ok(json!(folders.first().ok_or_else(|| Error::Other("open a project in frds first".into()))?))
            }
            "load" => {
                let (path, _) = project_file(&s, &str_of("file")?)?;
                if !path.is_file() {
                    return Err(Error::Other(format!("no file {} in the project", str_of("file")?)));
                }
                s.gate(&path, false)?;
                bp.with_db(|db| db.load(&str_of("name")?, &path))?;
                Ok(Value::Null)
            }
            "stat" => {
                let (path, _) = project_file(&s, &str_of("file")?)?;
                Ok(match std::fs::metadata(&path) {
                    Ok(m) if m.is_file() => json!([m.len(), m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_millis() as f64)]),
                    _ => Value::Null,
                })
            }
            "read" => {
                let (path, _) = project_file(&s, &str_of("file")?)?;
                if !path.is_file() {
                    return Ok(Value::Null);
                }
                s.gate(&path, false)?;
                Ok(json!(std::fs::read_to_string(&path)?))
            }
            "datasets" => {
                let (_, root) = project_file(&s, "x")?;
                let settings = s.settings.get();
                let mut out = Vec::new();
                // Folders the cloud keeps as names alone are listed too.
                let found: Vec<walkdir::DirEntry> = crate::cloud::fetching(|| {
                    walkdir::WalkDir::new(&root).into_iter().filter_entry(|e| e.depth() == 0 || !settings.skips(&e.file_name().to_string_lossy())).flatten().collect()
                });
                for e in found {
                    let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                    if e.file_type().is_file() && [".dta", ".csv", ".csv.gz", ".parquet"].iter().any(|x| name.ends_with(x)) && !crate::cloud::is_online_only(e.path()) {
                        if let Ok(rel) = e.path().strip_prefix(&root) {
                            out.push(rel.to_string_lossy().replace('\\', "/"));
                        }
                    }
                }
                out.sort();
                Ok(json!(out))
            }
            "exec" => bp.with_db(|db| db.exec(&str_of("sql")?)).map(|()| Value::Null),
            "rows" => bp.with_db(|db| db.rows(&str_of("sql")?)).map(|r| json!(r)),
            "describe" => bp.with_db(|db| db.describe(&str_of("name")?)).map(|c| json!(c)),
            "reset" => bp.with_db(|db| db.reset()).map(|()| Value::Null),
            // Another project: its data start afresh.
            "clear" => {
                *bp.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                Ok(Value::Null)
            }
            op => Err(Error::Other(format!("no operation {op}"))),
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db() -> Connection {
        let c = engine::offline_connection().unwrap();
        c.execute_batch("CREATE TABLE t AS SELECT 1 AS a; CREATE VIEW v AS SELECT * FROM t;").unwrap();
        c
    }

    #[test]
    fn the_engine_statements_are_allowed() {
        let c = db();
        for sql in [
            "create or replace view \"s_x\" as select a from t",
            "create or replace table \"_m_1\" as select * from \"v\" where a > 0",
            "drop table if exists \"_m_1\"",
            "delete from t where a = 2",
            "select count(*) from (select 1 from v group by a having count(*) > 1)",
            "select table_name from duckdb_tables() where starts_with(table_name, 's_x__')",
        ] {
            assert!(reading_statement(&c, sql).is_ok() || only_reads(&c, sql).is_ok(), "{sql}");
        }
    }

    #[test]
    fn writes_and_files_are_refused() {
        let c = db();
        for sql in [
            "copy t to 'x.csv'",
            "create or replace table x as select * from read_csv('a.csv')",
            "create or replace view x as select 1; copy t to 'x.csv'",
            "attach 'x.duckdb'",
            "set temp_directory = 'C:/'",
            "install httpfs",
            "export database 'x'",
            "create table x (a int)",
            "delete from t; copy t to 'y.csv'",
            "drop table if exists t;copy(select(1))to'x.csv'",
            "drop table if exists t;attach'x.db'",
            "drop table if exists \"t\"; copy t to 'z.csv'",
        ] {
            assert!(reading_statement(&c, sql).is_err(), "{sql}");
        }
        for sql in ["select * from 'a.csv'", "select * from data.csv", "select * from read_parquet('x.parquet')", "select * from t, 'b.parquet'"] {
            assert!(only_reads(&c, sql).is_err(), "{sql}");
        }
        assert_eq!(ymd(0), "1970-01-01");
        assert_eq!(ymd(-3653), "1960-01-01");
        assert_eq!(ymd(19_783), "2024-03-01");
    }
}
