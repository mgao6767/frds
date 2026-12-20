//! What a query may read: one statement that only reads, the files it names
//! found before it runs (so each can be asked about), and CSV files read with
//! the care the viewer takes.

use std::path::{Path, PathBuf};

use duckdb::Connection;

use crate::error::{Error, Result};
use crate::t;

/// Table functions that never read a file, whatever their arguments.
pub(super) const NO_FILES: &[&str] = &["range", "generate_series", "unnest", "repeat", "repeat_row"];

/// The file names a single query reads: quoted names in `FROM` and the
/// file arguments of table functions such as `read_csv`.
///
/// DuckDB's own parser finds them, so comments, dollar quoting and double
/// quotes cannot hide one, and a second statement is refused here. A table
/// function whose file name is computed, as in `read_csv('a' || '.csv')`,
/// is refused, since the file it reads cannot be known before it runs.
pub(crate) fn query_sources(conn: &Connection, sql: &str) -> Result<Vec<String>> {
    let json: String = conn.query_row("SELECT json_serialize_sql(?::VARCHAR)", [sql], |r| r.get(0))?;
    let v: serde_json::Value = serde_json::from_str(&json).map_err(|e| Error::Other(e.to_string()))?;
    if v["error"].as_bool() == Some(true) {
        let unreadable = t!("error.query.unreadable");
        let m = v["error_message"].as_str().unwrap_or(&unreadable);
        let pivot = sql.trim_start().get(..5).is_some_and(|w| w.eq_ignore_ascii_case("pivot"));
        return Err(Error::Other(if m.contains("Only SELECT") && pivot {
            t!("error.query.pivot")
        } else if m.contains("Only SELECT") {
            t!("error.query.readOnly")
        } else {
            m.to_string()
        }));
    }
    if v["statements"].as_array().map_or(0, Vec::len) != 1 {
        return Err(Error::ManyStatements);
    }
    let mut out = Vec::new();
    collect_sources(&v["statements"], &mut out)?;
    out.sort();
    out.dedup();
    Ok(out)
}

pub(super) fn collect_sources(v: &serde_json::Value, out: &mut Vec<String>) -> Result<()> {
    use serde_json::Value;
    match v {
        Value::Object(o) => {
            match o.get("type").and_then(Value::as_str) {
                Some("BASE_TABLE") => {
                    // `FROM data.csv` without quotes parses as table `csv` in
                    // schema `data`, and DuckDB reads the file `data.csv`.
                    let parts: Vec<&str> = ["catalog_name", "schema_name", "table_name"]
                        .iter()
                        .filter_map(|k| o.get(*k).and_then(Value::as_str))
                        .filter(|p| !p.is_empty())
                        .collect();
                    if let Some(n) = parts.last() {
                        out.push(n.to_string());
                    }
                    if parts.len() > 1 {
                        out.push(parts.join("."));
                    }
                    // DuckDB 2 also gives the name as a path, which is what
                    // it runs: a name found only there is a source too.
                    let path: Vec<&str> = o.get("qualified_name").and_then(|q| q["path"].as_array()).into_iter().flatten().filter_map(Value::as_str).filter(|p| !p.is_empty()).collect();
                    if let Some(n) = path.last() {
                        out.push(n.to_string());
                    }
                    if path.len() > 1 {
                        out.push(path.join("."));
                    }
                }
                Some("TABLE_FUNCTION") => {
                    let f = &o["function"];
                    let name = f["function_name"].as_str().unwrap_or("").to_ascii_lowercase();
                    if matches!(name.as_str(), "query" | "query_table") {
                        return Err(Error::Other(t!("error.query.noQueryFunction", name = name)));
                    }
                    // A function whose arguments are not where DuckDB 2 puts
                    // them is refused, not taken to read nothing.
                    let Some(args) = f["arguments"].as_array() else {
                        return Err(Error::Other(t!("error.query.plainNames", name = name)));
                    };
                    if let Some(first) = args.first() {
                        if !constant_strings(&first["expression"], out) && !NO_FILES.contains(&name.as_str()) {
                            return Err(Error::Other(t!("error.query.plainNames", name = name)));
                        }
                    }
                }
                _ => {}
            }
            for x in o.values() {
                collect_sources(x, out)?;
            }
        }
        Value::Array(a) => {
            for x in a {
                collect_sources(x, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// The query with each file named in `map` (as `query_sources` gives the
/// name) read from the table it maps to instead: `ds_3`, or `ds_4.t` for a
/// table in an attached database. The change is made to DuckDB's own syntax
/// tree, so quoting and comments cannot hide or fake a name.
pub(super) fn replace_sources(conn: &Connection, sql: &str, map: &std::collections::HashMap<String, String>) -> Result<String> {
    let json: String = conn.query_row("SELECT json_serialize_sql(?::VARCHAR)", [sql], |r| r.get(0))?;
    let mut v: serde_json::Value = serde_json::from_str(&json).map_err(|e| Error::Other(e.to_string()))?;
    replace_in(&mut v, map);
    let out: String = conn.query_row("SELECT json_deserialize_sql(?::JSON)", [v.to_string()], |r| r.get(0))?;
    Ok(out)
}

fn replace_in(v: &mut serde_json::Value, map: &std::collections::HashMap<String, String>) {
    use serde_json::Value;
    match v {
        Value::Object(o) => {
            if o.get("type").and_then(Value::as_str) == Some("BASE_TABLE") {
                let parts: Vec<String> = ["catalog_name", "schema_name", "table_name"]
                    .iter()
                    .filter_map(|k| o.get(*k).and_then(Value::as_str))
                    .filter(|p| !p.is_empty())
                    .map(str::to_string)
                    .collect();
                let joined = parts.join(".");
                let relation = map.get(&joined).or_else(|| parts.last().and_then(|n| map.get(n)));
                if let Some(rel) = relation {
                    // A file's whole path is one name, whatever dots it has.
                    let (schema, table) = if rel.contains(['/', '\\']) { ("", rel.as_str()) } else { rel.split_once('.').unwrap_or(("", rel)) };
                    o.insert("catalog_name".into(), Value::String(String::new()));
                    o.insert("schema_name".into(), Value::String(schema.to_string()));
                    o.insert("table_name".into(), Value::String(table.to_string()));
                    // DuckDB 2 writes the query back from the name's path.
                    let path: Vec<Value> = [schema, table].iter().filter(|p| !p.is_empty()).map(|p| Value::String(p.to_string())).collect();
                    o.insert("qualified_name".into(), serde_json::json!({ "path": path }));
                }
            }
            for x in o.values_mut() {
                replace_in(x, map);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| replace_in(x, map)),
        _ => {}
    }
}

/// Whether `v` is a constant or a list of constants; text ones go to `out`.
pub(super) fn constant_strings(v: &serde_json::Value, out: &mut Vec<String>) -> bool {
    match v["class"].as_str() {
        Some("CONSTANT") => {
            // A constant DuckDB writes some other way is not taken as one.
            let Some(kind) = v["literal"]["kind"].as_str() else { return false };
            if kind == "STRING" {
                match v["literal"]["text"].as_str() {
                    Some(s) => out.push(s.to_string()),
                    None => return false,
                }
            }
            true
        }
        Some("FUNCTION") if v["function_name"] == "list_value" => {
            v["arguments"].as_array().is_some_and(|c| c.iter().all(|x| constant_strings(&x["expression"], out)))
        }
        _ => false,
    }
}

/// Whether `name` is on another computer: a URL or a network share. Reading
/// one would reach the network, or send this computer's sign-in to a share.
pub(super) fn is_remote(name: &str) -> bool {
    let n = name.replace('\\', "/").to_lowercase();
    // `\\?\C:\...` is a local path written the long way.
    let local_long = n.starts_with("//?/") && !n.starts_with("//?/unc/");
    n.contains("://") || (n.starts_with("//") && !local_long)
}

/// A network path, `\\server\share\...`, written the way a project folder
/// on a share is stored (`\\?\UNC\server\share\...`) or plainly.
pub(super) fn share_key(p: &str) -> String {
    let n = p.replace('\\', "/").to_lowercase();
    let n = n.strip_prefix("//?/unc/").map(|r| format!("//{r}")).unwrap_or(n);
    n.trim_end_matches('/').to_string()
}

/// The files on disk a source name stands for: every match of a glob, or
/// the first folder in `search` that has a relative name, as DuckDB does.
pub(super) fn source_files(conn: &Connection, name: &str, search: &[String]) -> Result<Vec<PathBuf>> {
    if is_remote(name) {
        // A share inside the project (the project itself lives there) is fine.
        let key = share_key(name);
        let inside = search.iter().any(|f| {
            let f = share_key(f);
            key == f || key.starts_with(&format!("{f}/"))
        });
        if !inside {
            return Err(Error::Other(t!("error.query.outside", name = name)));
        }
    }
    let p = Path::new(name);
    let bases: Vec<PathBuf> = if p.is_absolute() || is_remote(name) {
        vec![p.to_path_buf()]
    } else {
        search.iter().map(|f| Path::new(f).join(name)).collect()
    };
    if name.contains(['*', '?', '[']) {
        let mut out = Vec::new();
        for b in bases {
            let mut stmt = conn.prepare("SELECT file FROM glob(?::VARCHAR)")?;
            let files = stmt.query_map([b.to_string_lossy()], |r| r.get::<_, String>(0))?;
            for f in files {
                out.push(PathBuf::from(f?));
            }
        }
        return Ok(out);
    }
    Ok(bases.into_iter().find(|b| b.is_file()).into_iter().collect())
}

pub(super) fn is_csv_conversion_error(e: &Error) -> bool {
    let m = e.to_string();
    m.contains("CSV Error") && m.contains("convert")
}

/// Make every CSV read in `sql` guess column types from the whole file.
///
/// Otherwise a CSV value that does not fit the type guessed from a sample
/// stops the whole query. Plain file names such as `'raw/a.csv'` become `read_csv('raw/a.csv', sample_size=-1)`,
/// and `read_csv(...)` calls without a `sample_size` get one.
pub(super) fn protect_csv_scans(sql: &str) -> String {
    static NAMED: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static CALL: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let named = NAMED.get_or_init(|| {
        regex::Regex::new(r"(?i)\b(FROM|JOIN)(\s+)'([^']+\.(?:csv|tsv|txt|tab)(?:\.gz)?)'").unwrap()
    });
    let call = CALL.get_or_init(|| regex::Regex::new(r"(?i)\bread_csv(?:_auto)?\s*\(").unwrap());
    let sql = named.replace_all(sql, "${1}${2}read_csv('${3}', sample_size=-1)").into_owned();

    let mut out = String::with_capacity(sql.len());
    let mut last = 0;
    for m in call.find_iter(&sql) {
        let open = m.end() - 1;
        let Some(args) = crate::links::balanced(&sql, open) else { continue };
        let close = open + 1 + args.len();
        out.push_str(&sql[last..close]);
        if !args.to_ascii_lowercase().contains("sample_size") {
            out.push_str(", sample_size=-1");
        }
        last = close;
    }
    out.push_str(&sql[last..]);
    out
}

/// A single query, without a trailing semicolon.
pub(super) fn single_query(sql: &str) -> Result<String> {
    let sql = sql.trim().trim_end_matches(';').trim();
    if sql.is_empty() {
        return Err(Error::Other(t!("error.query.empty")));
    }
    // Comments before the query, such as a line saying what it checks, are skipped.
    let mut rest = sql;
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("--") {
            rest = after.split_once('\n').map_or("", |(_, r)| r);
        } else if let Some(after) = rest.strip_prefix("/*") {
            rest = after.split_once("*/").map_or("", |(_, r)| r);
        } else {
            break;
        }
    }
    let first = rest.trim_start_matches('(').split_whitespace().next().unwrap_or("").to_ascii_uppercase();
    if !matches!(first.as_str(), "SELECT" | "WITH" | "FROM" | "VALUES" | "PIVOT" | "UNPIVOT" | "TABLE") {
        return Err(Error::Other(t!("error.query.readOnly")));
    }
    Ok(sql.to_string())
}
