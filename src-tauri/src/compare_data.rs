//! frds Pro's Compare for two datasets, run on DuckDB: what the columns are
//! on each side, how many rows only one side has and how many changed, and
//! which values. The SQL comes from `frds_pro_compare::data`.
//!
//! Rows are paired by a key found or chosen; the rows that differ are kept
//! in tables, a few comparisons at a time, and sent to the page a page at a
//! time, so a large dataset costs the page only what it shows.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use duckdb::{Connection, InterruptHandle};
use frds_pro_compare::data::{ident, key_candidates, key_sql, key_tries, pair_columns, same_sql, shown_sql, whole_sql, Col, DataOptions, Pairing};
#[cfg(test)]
use frds_pro_compare::data::ColChange;
use serde::Serialize;

use crate::engine::{DatasetInfo, Engine};
use crate::error::{Error, Result};
use crate::t;

/// Rows of each kind kept to be shown: only on the left, only on the right, changed.
const MOST_KEPT: u64 = 100_000;
/// Rows sent with the comparison, of each kind.
const FIRST_ROWS: u64 = 200;
/// Comparisons kept for their rows to be asked for.
const KEPT: usize = 4;
/// Sets of columns tried as a key at most.
const MOST_TRIES: usize = 12;

/// What one side's column holds.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Summary {
    pub missing: u64,
    pub mean: Option<f64>,
    pub min: Option<String>,
    pub max: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ColumnReport {
    #[serde(flatten)]
    pub pairing: Pairing,
    /// Paired rows whose values differ; None when rows are not paired, or for the key.
    pub changed: Option<u64>,
    pub left_summary: Option<Summary>,
    pub right_summary: Option<Summary>,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct DataCounts {
    pub only_left: u64,
    pub only_right: u64,
    pub changed: u64,
    pub same: u64,
}

/// Rows of one kind: the columns' names and a page of values as text.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Rows {
    pub total: u64,
    /// Rows kept, at most `MOST_KEPT`.
    pub kept: u64,
    pub rows: Vec<Vec<Option<String>>>,
}

/// Why rows are compared as they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Note {
    /// No columns pick out one row on both sides: whole rows compared.
    NoKey,
    /// The columns chosen do not pick out one row on both sides: whole rows compared.
    KeyRepeats,
    /// A key was found but no row of one side met a row of the other.
    NothingPaired,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DataPair {
    pub id: u64,
    pub left_path: String,
    pub right_path: String,
    pub left_modified: i64,
    pub right_modified: i64,
    pub left_rows: u64,
    pub right_rows: u64,
    /// For a workbook, the sheet compared: the one shown of it, which may not be its first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub left_sheet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub right_sheet: Option<String>,
    pub columns: Vec<ColumnReport>,
    /// The columns pairing rows, or None when whole rows were compared.
    pub key: Option<Vec<String>>,
    /// Whether the key is the one chosen, not found.
    pub key_chosen: bool,
    /// Shared columns, which a key can be chosen from.
    pub shared: Vec<String>,
    pub counts: DataCounts,
    pub tolerance: Option<f64>,
    pub notes: Vec<Note>,
    /// The columns of changed rows: the key's, then those with a change, each as left, right, and whether it differs.
    pub changed_columns: Vec<String>,
    pub left_columns: Vec<String>,
    pub right_columns: Vec<String>,
    pub changed: Rows,
    pub only_left: Rows,
    pub only_right: Rows,
}

/// The tables a comparison keeps, by kind.
struct Tables {
    changed: String,
    left: String,
    right: String,
    totals: [u64; 3],
}

#[derive(Default)]
pub struct Kept {
    next: u64,
    list: VecDeque<(u64, Tables)>,
    /// Comparisons running, by the page's token, to stop when it closes.
    running: HashMap<String, Running>,
}

/// A comparison running: its query to interrupt, whether it was stopped, and the two files it opens.
struct Running {
    handle: Arc<InterruptHandle>,
    stopped: Arc<AtomicBool>,
    files: [PathBuf; 2],
}

pub type Cache = Mutex<Kept>;

/// A cache of its own, for comparisons no tab shows (an agent's): numbered far from the tabs', so their tables never meet,
/// and kept apart, so one never pushes a tab's rows out.
pub fn apart() -> Cache {
    Mutex::new(Kept { next: 1 << 40, ..Default::default() })
}

fn lock(c: &Cache) -> std::sync::MutexGuard<'_, Kept> {
    c.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Stop the comparison the page started under `token`: its query, and the
/// reading of a file it opened, which is let go (unless a tab has it open).
pub fn stop(engine: &Engine, cache: &Cache, token: &str) {
    let Some(r) = lock(cache).running.remove(token) else { return };
    r.stopped.store(true, Ordering::Relaxed);
    r.handle.interrupt();
    for f in &r.files {
        engine.release(f);
    }
}

/// Let go of comparisons a page no longer shows: the rows they kept.
pub fn forget(engine: &Engine, cache: &Cache, ids: &[u64]) {
    let gone: Vec<Tables> = {
        let mut k = lock(cache);
        let (keep, gone): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut k.list).into_iter().partition(|(i, _)| !ids.contains(i));
        k.list = keep;
        gone.into_iter().map(|(_, t)| t).collect()
    };
    if gone.is_empty() {
        return;
    }
    if let Ok(conn) = engine.connection() {
        for t in gone {
            for name in [t.changed, t.left, t.right] {
                let _ = conn.execute_batch(&format!("DROP TABLE IF EXISTS {name}"));
            }
        }
    }
}

fn cols(info: &DatasetInfo) -> Vec<Col> {
    info.columns.iter().map(|c| Col { name: c.name.clone(), dtype: c.dtype.clone(), label: c.label.clone() }).collect()
}

fn count(conn: &Connection, sql: &str) -> Result<u64> {
    Ok(conn.query_row(sql, [], |r| r.get::<_, i64>(0))?.max(0) as u64)
}

/// Each column's missing values, mean, least and greatest; and, for `distinct`, its distinct values (roughly).
fn summaries(conn: &Connection, relation: &str, cs: &[Col], distinct: &[&str]) -> Result<(Vec<Summary>, HashMap<String, u64>)> {
    if cs.is_empty() {
        return Ok((Vec::new(), HashMap::new()));
    }
    let mut parts = Vec::new();
    for c in cs {
        let q = ident(&c.name);
        parts.push(format!("count(*) - count({q})"));
        if frds_pro_compare::data::is_number(&c.dtype) {
            parts.push(format!("avg(TRY_CAST({q} AS DOUBLE))"));
            parts.push(format!("CAST(min({q}) AS VARCHAR)"));
            parts.push(format!("CAST(max({q}) AS VARCHAR)"));
        } else if frds_pro_compare::data::is_time(&c.dtype) {
            parts.push("NULL::DOUBLE".into());
            parts.push(format!("CAST(min({q}) AS VARCHAR)"));
            parts.push(format!("CAST(max({q}) AS VARCHAR)"));
        } else {
            parts.extend(["NULL::DOUBLE".to_string(), "NULL::VARCHAR".into(), "NULL::VARCHAR".into()]);
        }
    }
    for d in distinct {
        parts.push(format!("approx_count_distinct({})", ident(d)));
    }
    let sql = format!("SELECT {} FROM {relation}", parts.join(", "));
    let mut out = Vec::with_capacity(cs.len());
    let mut seen = HashMap::new();
    conn.query_row(&sql, [], |r| {
        for i in 0..cs.len() {
            out.push(Summary {
                missing: r.get::<_, Option<i64>>(i * 4)?.unwrap_or(0).max(0) as u64,
                mean: r.get::<_, Option<f64>>(i * 4 + 1)?.filter(|x| x.is_finite()),
                min: r.get(i * 4 + 2)?,
                max: r.get(i * 4 + 3)?,
            });
        }
        for (j, d) in distinct.iter().enumerate() {
            seen.insert(d.to_string(), r.get::<_, Option<i64>>(cs.len() * 4 + j)?.unwrap_or(0).max(0) as u64);
        }
        Ok(())
    })?;
    Ok((out, seen))
}

/// Whether these columns pick out one row of a side, none of them missing.
fn picks_out(conn: &Connection, relation: &str, key: &[&Pairing], left: bool, o: &DataOptions) -> Result<bool> {
    let t = "a";
    let ks: Vec<String> = key.iter().map(|p| key_sql(t, p, left, o)).collect();
    let missing = ks.iter().map(|k| format!("({k}) IS NULL")).collect::<Vec<_>>().join(" OR ");
    let sql = format!("SELECT count(*) - count(DISTINCT ({})), count(*) FILTER (WHERE {missing}) FROM {relation} AS {t}", ks.join(", "));
    let (repeats, nulls): (i64, i64) = conn.query_row(&sql, [], |r| Ok((r.get(0)?, r.get(1)?)))?;
    Ok(repeats == 0 && nulls == 0)
}

fn picks_out_both(conn: &Connection, ra: &str, rb: &str, key: &[&Pairing], o: &DataOptions) -> Result<bool> {
    Ok(picks_out(conn, ra, key, true, o)? && picks_out(conn, rb, key, false, o)?)
}

/// Rows `[from, to)` of a kept table, every value as text.
fn read_rows(conn: &Connection, table: &str, from: u64, to: u64) -> Result<Vec<Vec<Option<String>>>> {
    let limit = to.saturating_sub(from);
    let mut stmt = conn.prepare(&format!("SELECT * FROM {table} LIMIT {limit} OFFSET {from}"))?;
    let mut rows = stmt.query([])?;
    let n = rows.as_ref().map_or(0, |s| s.column_count());
    let mut out = Vec::new();
    while let Some(r) = rows.next()? {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(r.get::<_, Option<String>>(i)?);
        }
        out.push(v);
    }
    Ok(out)
}

fn as_text(t: &str, c: &str) -> String {
    format!("CAST({t}.{} AS VARCHAR)", ident(c))
}

/// Two datasets compared, `a` on the left. `token` names the run, to stop it by.
pub fn pair(engine: &Engine, a: &Path, b: &Path, o: &DataOptions, cache: &Cache, token: Option<&str>) -> Result<DataPair> {
    let conn = engine.connection()?;
    let stopped = Arc::new(AtomicBool::new(false));
    if let Some(tk) = token {
        let running = Running { handle: conn.interrupt_handle(), stopped: stopped.clone(), files: [crate::engine::named(a), crate::engine::named(b)] };
        lock(cache).running.insert(tk.to_string(), running);
    }
    let id = {
        let mut k = lock(cache);
        k.next += 1;
        k.next
    };
    let result = engine.with_two(a, b, &|| stopped.load(Ordering::Relaxed), |[(ra, ia), (rb, ib)]| compare(&conn, id, ra, ia, rb, ib, o));
    if let Some(tk) = token {
        lock(cache).running.remove(tk);
    }
    // Stopped after it was done: what it found is not wanted.
    let result = if stopped.load(Ordering::Relaxed) { result.and(Err(Error::Other("Interrupted".into()))) } else { result };
    let (mut p, tables) = match result {
        Ok(x) => x,
        Err(e) => {
            // What a comparison that failed or was stopped made is let go.
            for k in ["changed", "left", "right"] {
                let _ = conn.execute_batch(&format!("DROP TABLE IF EXISTS frds_cmp_{id}_{k}"));
            }
            return Err(match e {
                e if e.to_string().contains("INTERRUPT") || e.to_string().contains("Interrupted") => Error::Other(t!("compare.stopped")),
                e => e,
            });
        }
    };
    p.left_path = a.to_string_lossy().into_owned();
    p.right_path = b.to_string_lossy().into_owned();
    p.left_modified = crate::compare::modified(a);
    p.right_modified = crate::compare::modified(b);
    let mut k = lock(cache);
    k.list.push_back((id, tables));
    while k.list.len() > KEPT {
        if let Some((_, old)) = k.list.pop_front() {
            for t in [old.changed, old.left, old.right] {
                let _ = conn.execute_batch(&format!("DROP TABLE IF EXISTS {t}"));
            }
        }
    }
    Ok(p)
}

/// Rows `[from, to)` of one kind (`changed`, `left` or `right`) of a comparison kept; None once it is not.
pub fn rows(engine: &Engine, cache: &Cache, id: u64, kind: &str, from: u64, to: u64) -> Result<Option<Rows>> {
    let (table, total) = {
        let k = lock(cache);
        let Some((_, t)) = k.list.iter().find(|(i, _)| *i == id) else { return Ok(None) };
        match kind {
            "changed" => (t.changed.clone(), t.totals[0]),
            "left" => (t.left.clone(), t.totals[1]),
            _ => (t.right.clone(), t.totals[2]),
        }
    };
    let conn = engine.connection()?;
    let rows = read_rows(&conn, &table, from, to)?;
    Ok(Some(Rows { total, kept: total.min(MOST_KEPT), rows }))
}

fn compare(conn: &Connection, id: u64, ra: &str, ia: &DatasetInfo, rb: &str, ib: &DatasetInfo, o: &DataOptions) -> Result<(DataPair, Tables)> {
    let (lc, rc) = (cols(ia), cols(ib));
    let pairings = pair_columns(&lc, &rc);
    let shared: Vec<&Pairing> = pairings.iter().filter(|p| p.left.is_some() && p.right.is_some()).collect();
    let (left_rows, right_rows) = (count(conn, &format!("SELECT count(*) FROM {ra}"))?, count(conn, &format!("SELECT count(*) FROM {rb}"))?);
    let shared_names: Vec<&str> = shared.iter().map(|p| p.left.as_ref().unwrap().name.as_str()).collect();
    let (ls, distinct) = summaries(conn, ra, &lc, if o.key.is_some() { &[] } else { &shared_names })?;
    let (rs, _) = summaries(conn, rb, &rc, &[])?;
    let by_left: HashMap<&str, &Summary> = lc.iter().map(|c| c.name.as_str()).zip(ls.iter()).collect();
    let by_right: HashMap<&str, &Summary> = rc.iter().map(|c| c.name.as_str()).zip(rs.iter()).collect();

    // The key: the columns chosen, if they pick out one row on both sides; else the fewest found that do.
    let mut notes = Vec::new();
    let named = |n: &str| shared.iter().copied().find(|p| p.name == n || p.left.as_ref().is_some_and(|l| l.name == n));
    let mut key: Option<Vec<&Pairing>> = None;
    let chosen = o.key.as_ref().filter(|k| !k.is_empty());
    if let Some(k) = chosen {
        let ps: Option<Vec<&Pairing>> = k.iter().map(|n| named(n)).collect();
        match ps {
            Some(ps) if picks_out_both(conn, ra, rb, &ps, o)? => key = Some(ps),
            _ => notes.push(Note::KeyRepeats),
        }
    } else if left_rows > 0 && right_rows > 0 {
        let d = |c: &str| distinct.get(c).copied().unwrap_or(0);
        let cands = key_candidates(&pairings, &d, left_rows);
        for t in key_tries(&cands, &d, left_rows).into_iter().take(MOST_TRIES) {
            let ps: Vec<&Pairing> = t.iter().filter_map(|n| named(n)).collect();
            if ps.len() == t.len() && picks_out_both(conn, ra, rb, &ps, o)? {
                key = Some(ps);
                break;
            }
        }
        if key.is_none() {
            notes.push(Note::NoKey);
        }
    }

    let tables = Tables { changed: format!("frds_cmp_{id}_changed"), left: format!("frds_cmp_{id}_left"), right: format!("frds_cmp_{id}_right"), totals: [0; 3] };
    let (lnames, rnames): (Vec<String>, Vec<String>) = (lc.iter().map(|c| c.name.clone()).collect(), rc.iter().map(|c| c.name.clone()).collect());
    let left_all = lnames.iter().map(|c| as_text("a", c)).collect::<Vec<_>>().join(", ");
    let right_all = rnames.iter().map(|c| as_text("b", c)).collect::<Vec<_>>().join(", ");
    let none = |cols: &str| if cols.is_empty() { "NULL AS none".to_string() } else { cols.to_string() };
    let mut changed_per: HashMap<String, u64> = HashMap::new();
    let mut changed_columns: Vec<String> = Vec::new();
    let counts;
    match &key {
        Some(k) => {
            let on = k.iter().map(|p| format!("({}) = ({})", key_sql("a", p, true, o), key_sql("b", p, false, o))).collect::<Vec<_>>().join(" AND ");
            let join = format!("(SELECT *, true AS \"__frds_l\" FROM {ra}) AS a FULL OUTER JOIN (SELECT *, true AS \"__frds_r\" FROM {rb}) AS b ON {on}");
            let paired = "(a.\"__frds_l\" AND b.\"__frds_r\")";
            let in_key = |p: &Pairing| k.iter().any(|q| q.name == p.name);
            let compared: Vec<&Pairing> = shared.iter().copied().filter(|p| !in_key(p)).collect();
            let sames: Vec<String> = compared.iter().map(|p| same_sql(p, o)).collect();
            let all_same = if sames.is_empty() { "true".to_string() } else { sames.join(" AND ") };
            let mut aggs = vec![
                "count(*) FILTER (WHERE b.\"__frds_r\" IS NULL)".to_string(),
                "count(*) FILTER (WHERE a.\"__frds_l\" IS NULL)".to_string(),
                format!("count(*) FILTER (WHERE {paired} AND NOT ({all_same}))"),
                format!("count(*) FILTER (WHERE {paired})"),
            ];
            aggs.extend(sames.iter().map(|s| format!("count(*) FILTER (WHERE {paired} AND NOT {s})")));
            let (mut only_left, mut only_right, mut changed, mut paired_n) = (0, 0, 0, 0);
            conn.query_row(&format!("SELECT {} FROM {join}", aggs.join(", ")), [], |r| {
                let n = |i: usize| -> duckdb::Result<u64> { Ok(r.get::<_, i64>(i)?.max(0) as u64) };
                (only_left, only_right, changed, paired_n) = (n(0)?, n(1)?, n(2)?, n(3)?);
                for (i, p) in compared.iter().enumerate() {
                    changed_per.insert(p.name.clone(), n(4 + i)?);
                }
                Ok(())
            })?;
            if paired_n == 0 && left_rows > 0 && right_rows > 0 {
                notes.push(Note::NothingPaired);
            }
            counts = DataCounts { only_left, only_right, changed, same: paired_n - changed };
            let order = k.iter().map(|p| format!("coalesce(({}), ({}))", key_sql("a", p, true, o), key_sql("b", p, false, o))).collect::<Vec<_>>().join(", ");
            let keys = k.iter().map(|p| format!("CAST(coalesce({}, {}) AS VARCHAR)", as_text("a", &p.left.as_ref().unwrap().name), as_text("b", &p.right.as_ref().unwrap().name))).collect::<Vec<_>>();
            changed_columns = k.iter().map(|p| p.name.clone()).collect();
            let mut select = keys;
            for (p, s) in compared.iter().zip(&sames) {
                if changed_per.get(&p.name).copied().unwrap_or(0) == 0 {
                    continue;
                }
                changed_columns.push(p.name.clone());
                select.push(as_text("a", &p.left.as_ref().unwrap().name));
                select.push(as_text("b", &p.right.as_ref().unwrap().name));
                select.push(format!("CASE WHEN {s} THEN NULL ELSE '1' END"));
            }
            conn.execute_batch(&format!(
                "CREATE OR REPLACE TABLE {} AS SELECT {} FROM {join} WHERE {paired} AND NOT ({all_same}) ORDER BY {order} LIMIT {MOST_KEPT};
                 CREATE OR REPLACE TABLE {} AS SELECT {} FROM {join} WHERE b.\"__frds_r\" IS NULL ORDER BY {order} LIMIT {MOST_KEPT};
                 CREATE OR REPLACE TABLE {} AS SELECT {} FROM {join} WHERE a.\"__frds_l\" IS NULL ORDER BY {order} LIMIT {MOST_KEPT};",
                tables.changed,
                select.join(", "),
                tables.left,
                none(&left_all),
                tables.right,
                none(&right_all),
            ))?;
        }
        None => {
            // Whole rows of the shared columns, each counted as often as it is there: numbers exactly as stored, text with the options.
            let la = shared.iter().enumerate().map(|(i, p)| format!("{} AS c{i}", whole_sql("a", p, true, o))).collect::<Vec<_>>().join(", ");
            let lb = shared.iter().enumerate().map(|(i, p)| format!("{} AS c{i}", whole_sql("b", p, false, o))).collect::<Vec<_>>().join(", ");
            let (la, lb) = (none(&la), none(&lb));
            let text = if shared.is_empty() { "NULL AS none".to_string() } else { shared.iter().enumerate().map(|(i, p)| shown_sql(&format!("c{i}"), p)).collect::<Vec<_>>().join(", ") };
            let left_only = format!("SELECT {la} FROM {ra} AS a EXCEPT ALL SELECT {lb} FROM {rb} AS b");
            let right_only = format!("SELECT {lb} FROM {rb} AS b EXCEPT ALL SELECT {la} FROM {ra} AS a");
            conn.execute_batch(&format!(
                "CREATE OR REPLACE TABLE {l} AS SELECT {text} FROM ({left_only}) LIMIT {MOST_KEPT};
                 CREATE OR REPLACE TABLE {r} AS SELECT {text} FROM ({right_only}) LIMIT {MOST_KEPT};
                 CREATE OR REPLACE TABLE {c} AS SELECT NULL::VARCHAR AS none WHERE false;",
                l = tables.left,
                r = tables.right,
                c = tables.changed,
            ))?;
            let (ol, or) = (count(conn, &format!("SELECT count(*) FROM ({left_only})"))?, count(conn, &format!("SELECT count(*) FROM ({right_only})"))?);
            counts = DataCounts { only_left: ol, only_right: or, changed: 0, same: left_rows.saturating_sub(ol) };
        }
    }
    let mut tables = tables;
    tables.totals = [counts.changed, counts.only_left, counts.only_right];
    // Without a key, rows only on one side hold only the shared columns.
    let (left_columns, right_columns) = if key.is_some() { (lnames, rnames) } else { (shared.iter().map(|p| p.name.clone()).collect(), shared.iter().map(|p| p.name.clone()).collect()) };
    let page = |t: &str, total: u64| -> Result<Rows> { Ok(Rows { total, kept: total.min(MOST_KEPT), rows: read_rows(conn, t, 0, FIRST_ROWS)? }) };
    let columns = pairings
        .iter()
        .map(|p| ColumnReport {
            changed: if key.as_ref().is_some_and(|k| k.iter().any(|q| q.name == p.name)) { None } else { changed_per.get(&p.name).copied() },
            left_summary: p.left.as_ref().and_then(|c| by_left.get(c.name.as_str()).map(|s| (*s).clone())),
            right_summary: p.right.as_ref().and_then(|c| by_right.get(c.name.as_str()).map(|s| (*s).clone())),
            pairing: p.clone(),
        })
        .collect();
    let pair = DataPair {
        id,
        left_path: String::new(),
        right_path: String::new(),
        left_modified: 0,
        right_modified: 0,
        left_rows,
        right_rows,
        left_sheet: ia.sheet.clone(),
        right_sheet: ib.sheet.clone(),
        columns,
        key: key.as_ref().map(|k| k.iter().map(|p| p.name.clone()).collect()),
        key_chosen: chosen.is_some() && key.is_some(),
        shared: shared.iter().map(|p| p.name.clone()).collect(),
        counts: counts.clone(),
        tolerance: o.tolerance,
        notes,
        changed_columns,
        left_columns,
        right_columns,
        changed: page(&tables.changed, counts.changed)?,
        only_left: page(&tables.left, counts.only_left)?,
        only_right: page(&tables.right, counts.only_right)?,
    };
    Ok((pair, tables))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> (Engine, std::path::PathBuf) {
        let d = std::env::temp_dir().join(format!("frds-cmpdata-{}-{}", std::process::id(), rand_id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        (Engine::new(&d.join("spill")).unwrap(), d)
    }

    fn rand_id() -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        N.fetch_add(1, Ordering::Relaxed)
    }

    /// A file written by DuckDB from a query.
    fn write(dir: &Path, name: &str, sql: &str) -> std::path::PathBuf {
        let p = dir.join(name);
        let conn = crate::engine::offline_connection().unwrap();
        let fmt = if name.ends_with(".parquet") { "(FORMAT parquet)" } else { "(HEADER, DELIMITER ',')" };
        conn.execute_batch(&format!("COPY ({sql}) TO {} {fmt}", crate::engine::literal(&p.to_string_lossy()))).unwrap();
        p
    }

    #[test]
    fn rows_paired_by_a_key_found() {
        let (e, d) = engine();
        let a = write(&d, "a.csv", "SELECT * FROM (VALUES (1, DATE '2020-01-31', 0.5, 'x'), (1, DATE '2020-02-29', 0.25, 'y'), (2, DATE '2020-01-31', 1.0, 'z'), (3, DATE '2020-01-31', 2.0, 'w')) t(permno, date, ret, tag)");
        let b = write(&d, "b.parquet", "SELECT * FROM (VALUES (1, DATE '2020-01-31', 0.5, 'x', 7), (1, DATE '2020-02-29', 0.2500001, 'Y', NULL), (2, DATE '2020-01-31', 1.5, 'z', 7), (4, DATE '2020-01-31', 3.0, 'v', 7)) t(permno, date, ret, tag, extra)");
        let cache = Cache::default();
        let p = pair(&e, &a, &b, &DataOptions { tolerance: Some(1e-6), ..Default::default() }, &cache, Some("t1")).unwrap();
        assert_eq!(p.key.as_deref(), Some(&["permno".to_string(), "date".to_string()][..]));
        assert_eq!(p.counts, DataCounts { only_left: 1, only_right: 1, changed: 2, same: 1 });
        let ret = p.columns.iter().find(|c| c.pairing.name == "ret").unwrap();
        // 0.25 against 0.2500001 is within one millionth; 1.0 against 1.5 is not.
        assert_eq!(ret.changed, Some(1));
        let tag = p.columns.iter().find(|c| c.pairing.name == "tag").unwrap();
        assert_eq!(tag.changed, Some(1));
        assert_eq!(p.columns.iter().find(|c| c.pairing.name == "extra").unwrap().pairing.change, ColChange::Added);
        assert_eq!(p.changed_columns, ["permno", "date", "ret", "tag"]);
        assert_eq!(p.changed.rows.len(), 2);
        // The key's values, then each changed column's left, right and whether it differs.
        assert_eq!(p.changed.rows[0][0].as_deref(), Some("1"));
        assert_eq!(p.changed.rows[0][4], None, "the return is within the tolerance");
        assert_eq!(p.changed.rows[0][5].as_deref(), Some("y"));
        assert_eq!(p.changed.rows[0][6].as_deref(), Some("Y"));
        assert_eq!(p.changed.rows[0][7].as_deref(), Some("1"));
        assert_eq!(p.only_left.rows[0][0].as_deref(), Some("3"));
        assert_eq!(p.only_right.rows[0][0].as_deref(), Some("4"));
        // Within a wider tolerance and regardless of case, only 1.0 against 1.5 changed.
        let p = pair(&e, &a, &b, &DataOptions { tolerance: Some(1e-3), ignore_case: true, ..Default::default() }, &cache, None).unwrap();
        assert_eq!(p.counts.changed, 1);
        // Exactly: both.
        let p = pair(&e, &a, &b, &DataOptions::default(), &cache, None).unwrap();
        assert_eq!(p.counts.changed, 2);
        // Rows asked for later; an old comparison is let go.
        assert_eq!(rows(&e, &cache, p.id, "changed", 1, 2).unwrap().unwrap().rows.len(), 1);
        for _ in 0..KEPT {
            pair(&e, &a, &b, &DataOptions::default(), &cache, None).unwrap();
        }
        assert!(rows(&e, &cache, p.id, "changed", 0, 1).unwrap().is_none());
        // Nothing is left open.
        assert!(!e.is_open(&std::fs::canonicalize(&a).map(crate::files::strip_verbatim).unwrap()));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_key_chosen_that_repeats_and_no_key_at_all() {
        let (e, d) = engine();
        let a = write(&d, "a.csv", "SELECT * FROM (VALUES (1, 'a'), (1, 'b'), (2, 'c')) t(g, v)");
        let b = write(&d, "b.csv", "SELECT * FROM (VALUES (1, 'a'), (2, 'c'), (2, 'd')) t(g, v)");
        let cache = Cache::default();
        let p = pair(&e, &a, &b, &DataOptions { key: Some(vec!["g".into()]), ..Default::default() }, &cache, None).unwrap();
        assert_eq!(p.notes, [Note::KeyRepeats]);
        assert_eq!(p.key, None);
        assert_eq!(p.counts, DataCounts { only_left: 1, only_right: 1, changed: 0, same: 2 });
        assert_eq!(p.only_left.rows, [vec![Some("1".into()), Some("b".into())]]);
        let p = pair(&e, &a, &b, &DataOptions::default(), &cache, None).unwrap();
        assert!(p.key.is_none() || p.notes.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn ids_kept_as_numbers_and_as_text_pair() {
        let (e, d) = engine();
        let a = write(&d, "a.parquet", "SELECT * FROM (VALUES (10107, 1.0), (1690, 2.0)) t(gvkey, assets)");
        let b = write(&d, "b.parquet", "SELECT * FROM (VALUES ('10107', 1.0), ('1690', 3.0)) t(gvkey, assets)");
        let cache = Cache::default();
        let p = pair(&e, &a, &b, &DataOptions { key: Some(vec!["gvkey".into()]), ..Default::default() }, &cache, None).unwrap();
        assert_eq!(p.key.as_deref(), Some(&["gvkey".to_string()][..]));
        assert!(p.key_chosen);
        assert_eq!(p.counts, DataCounts { only_left: 0, only_right: 0, changed: 1, same: 1 });
        assert_eq!(p.columns[0].pairing.change, ColChange::Retyped);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn one_dataset_in_other_formats() {
        let (e, d) = engine();
        let dta = crate::meta::tests::fixture("funda_v118.dta");
        let cache = Cache::default();
        // The same rows saved by SPSS, where every number is a double, and by an older Stata.
        for other in ["funda_v117.dta", "funda.sav"] {
            let p = pair(&e, &dta, &crate::meta::tests::fixture(other), &DataOptions::default(), &cache, None).unwrap();
            assert_eq!(p.counts, DataCounts { only_left: 0, only_right: 0, changed: 0, same: 5 }, "{other}");
            assert!(p.columns.iter().all(|c| c.pairing.change != ColChange::Retyped), "{other}: whole numbers kept as doubles are not a change of type");
            if other == "funda_v117.dta" {
                // Its label for assets lacks the currency.
                let relabelled: Vec<&str> = p.columns.iter().filter(|c| c.pairing.change == ColChange::Relabelled).map(|c| c.pairing.name.as_str()).collect();
                assert_eq!(relabelled, ["at"]);
            }
        }
        // Saved again as Parquet with a column as a 32-bit float: the same, exactly as stored.
        let out = d.join("funda.parquet");
        let conn = e.connection().unwrap();
        e.with_two(&dta, &dta, &|| false, |[(r, _), _]| {
            conn.execute_batch(&format!("COPY (SELECT * REPLACE (CAST(\"at\" AS FLOAT) AS \"at\") FROM {r}) TO {} (FORMAT parquet)", crate::engine::literal(&out.to_string_lossy())))?;
            Ok(())
        })
        .unwrap();
        let p = pair(&e, &dta, &out, &DataOptions::default(), &cache, None).unwrap();
        assert_eq!(p.counts.changed, 0);
        // The SAS file of the example holds three of the five firms, other columns, and one total changed.
        let p = pair(&e, &dta, &crate::meta::tests::fixture("funda.sas7bdat"), &DataOptions::default(), &cache, None).unwrap();
        assert_eq!(p.key.as_deref(), Some(&["gvkey".to_string()][..]));
        assert_eq!(p.counts, DataCounts { only_left: 2, only_right: 0, changed: 1, same: 2 });
        let changes: Vec<(&str, ColChange)> = p.columns.iter().map(|c| (c.pairing.name.as_str(), c.pairing.change)).filter(|c| c.1 != ColChange::Same).collect();
        assert_eq!(changes, [("at", ColChange::Relabelled), ("lt", ColChange::Dropped), ("sic", ColChange::Dropped), ("flag", ColChange::Dropped), ("datadate", ColChange::Added)]);
        assert_eq!(p.changed.rows, [vec![Some("001045".into()), Some("200.25".into()), None, Some("1".into())]]);
        // Within a tolerance too: a value against a missing one is a change.
        let p = pair(&e, &dta, &crate::meta::tests::fixture("funda.sas7bdat"), &DataOptions { tolerance: Some(1e-6), ..Default::default() }, &cache, None).unwrap();
        assert_eq!(p.counts.changed, 1);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn whole_rows_as_stored_and_values_that_do_not_cast() {
        let (e, d) = engine();
        // No key (g repeats): a float saved as a double, and text in other case, are the same rows.
        let a = write(&d, "a.parquet", "SELECT * FROM (VALUES (1, CAST(0.1 AS FLOAT), 'Firm'), (1, CAST(0.2 AS FLOAT), 'Firm')) t(g, x, name)");
        let b = write(&d, "b.parquet", "SELECT g, CAST(x AS DOUBLE) AS x, upper(name) AS name FROM read_parquet('a.parquet')".replace("a.parquet", &d.join("a.parquet").to_string_lossy().replace('\\', "/")).as_str());
        let cache = Cache::default();
        let p = pair(&e, &a, &b, &DataOptions { ignore_case: true, ..Default::default() }, &cache, None).unwrap();
        assert_eq!(p.notes, [Note::NoKey]);
        assert_eq!((p.counts.only_left, p.counts.only_right, p.counts.same), (0, 0, 2));
        // A time of day, and a double too large for the other side's float: compared, not failed.
        let a = write(&d, "t1.parquet", "SELECT * FROM (VALUES (1, TIME '09:30:00', CAST(1.5 AS FLOAT)), (2, TIME '16:00:00', CAST(2.5 AS FLOAT))) t(id, at_time, v)");
        let b = write(&d, "t2.parquet", "SELECT * FROM (VALUES (1, TIME '09:30:00', 1.5::DOUBLE), (2, TIME '16:00:01', 1e300::DOUBLE)) t(id, at_time, v)");
        let p = pair(&e, &a, &b, &DataOptions::default(), &cache, None).unwrap();
        assert_eq!(p.key.as_deref(), Some(&["id".to_string()][..]));
        assert_eq!(p.counts.changed, 1);
        let changed: Vec<(&str, u64)> = p.columns.iter().filter_map(|c| c.changed.map(|n| (c.pairing.name.as_str(), n))).collect();
        assert_eq!(changed, [("at_time", 1), ("v", 1)]);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_comparison_stopped_or_forgotten_gives_back_what_it_held() {
        let (e, d) = engine();
        // Loaded whole, as a smaller CSV would be: long enough to stop partway.
        e.set_large_bytes(u64::MAX);
        let many = "SELECT i AS id, i * 2 AS x, 'name ' || i AS name FROM range(3000000) t(i)";
        let a = write(&d, "a.csv", many);
        let b = write(&d, "b.csv", many);
        let cache = Arc::new(Cache::default());
        let e = Arc::new(e);
        let t = std::time::Instant::now();
        let full = pair(&e, &a, &b, &DataOptions::default(), &cache, None).unwrap();
        let whole = t.elapsed();
        assert!(!e.is_open(&crate::engine::named(&a)) && !e.is_open(&crate::engine::named(&b)));
        // Forgotten: its rows' tables are dropped.
        let tables = |e: &Engine| -> i64 { e.connection().unwrap().query_row("SELECT count(*) FROM duckdb_tables() WHERE table_name LIKE 'frds_cmp_%'", [], |r| r.get(0)).unwrap() };
        assert_eq!(tables(&e), 3);
        forget(&e, &cache, &[full.id]);
        assert_eq!(tables(&e), 0);
        assert!(rows(&e, &cache, full.id, "left", 0, 1).unwrap().is_none());
        // Stopped while the first file loads: it ends at once, nothing open, nothing kept.
        let (e2, c2, a2, b2) = (e.clone(), cache.clone(), a.clone(), b.clone());
        let t = std::time::Instant::now();
        let run = std::thread::spawn(move || pair(&e2, &a2, &b2, &DataOptions::default(), &c2, Some("tab")));
        std::thread::sleep(whole / 10);
        stop(&e, &cache, "tab");
        let r = run.join().unwrap();
        let took = t.elapsed();
        assert!(r.is_err(), "stopped");
        assert!(took < whole, "stopping ends it early: {took:?} against {whole:?}");
        assert!(!e.is_open(&crate::engine::named(&a)) && !e.is_open(&crate::engine::named(&b)));
        assert_eq!(tables(&e), 0);
        let loaded: i64 = e.connection().unwrap().query_row("SELECT count(*) FROM duckdb_tables() WHERE table_name LIKE 'ds_%'", [], |r| r.get(0)).unwrap();
        assert_eq!(loaded, 0, "no file's rows left in memory");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// How long two large datasets take: `cargo test --lib large_datasets_timed -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn large_datasets_timed() {
        let (e, d) = engine();
        let n = std::env::var("FRDS_COMPARE_ROWS").ok().and_then(|x| x.parse().ok()).unwrap_or(2_000_000u64);
        let firms = n / 240;
        let rows = format!("SELECT (i % {firms}) AS permno, DATE '2000-01-31' + INTERVAL (i // {firms}) MONTH AS date, (i * 7919 % 10007) / 1e5 AS ret, (i * 31 % 97) AS shrcd, 'n' || (i % 1000) AS tag FROM range({n}) t(i)");
        let a = write(&d, "a.parquet", &rows);
        // One row in a thousand changed, a hundred dropped, a hundred added.
        let b = write(&d, "b.parquet", &format!("SELECT permno, date, CASE WHEN hash(permno, date) % 1000 = 0 THEN ret + 0.01 ELSE ret END AS ret, shrcd, tag FROM ({rows}) WHERE NOT (permno = 0 AND date < DATE '2008-06-01') UNION ALL SELECT {firms} + i, DATE '2000-01-31', 0.0, 10, 'new' FROM range(100) t(i)"));
        let cache = Cache::default();
        let t = std::time::Instant::now();
        let p = pair(&e, &a, &b, &DataOptions { tolerance: Some(1e-6), ..Default::default() }, &cache, None).unwrap();
        println!("{n} rows: key {:?}, {:?} in {:.1} s", p.key, p.counts, t.elapsed().as_secs_f64());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_firm_and_a_year_pair_rows_whose_values_changed() {
        let (e, d) = engine();
        let rows = |edit: bool| -> String {
            let mut s = String::from("gvkey,fyear,at,ib\n");
            for f in 1..=40u32 {
                for y in 2001..=2010u32 {
                    if edit && f == 3 {
                        continue;
                    }
                    let (at, ib) = if edit && f == 5 && y == 2004 { (99, 1) } else { (10 + f + y % 7, (f * y) % 5) };
                    s.push_str(&format!("{f:06},{y},{at},{ib}\n"));
                }
            }
            s
        };
        let (a, b) = (d.join("firms.csv"), d.join("clean.csv"));
        std::fs::write(&a, rows(false)).unwrap();
        std::fs::write(&b, rows(true)).unwrap();
        let cache = Cache::default();
        let p = pair(&e, &a, &b, &DataOptions::default(), &cache, None).unwrap();
        assert_eq!(p.key.as_deref(), Some(&["gvkey".to_string(), "fyear".to_string()][..]));
        assert_eq!(p.counts, DataCounts { only_left: 10, only_right: 0, changed: 1, same: 389 });
    }
}
