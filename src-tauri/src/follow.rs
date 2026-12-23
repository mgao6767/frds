//! Follow: where one value of a column (a firm, a fund) goes through the project's datasets, from the raw files to what
//! is made from them. The plan is worked out from the index alone. A dataset is looked in when asked: every row is read
//! once, only its matching rows are counted, and nothing of it is kept.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use duckdb::Connection;
use serde::Serialize;

use crate::conditions::{is_number, same_value};
use crate::engine::{describe, drop_relation, ident, Engine};
use crate::error::{Error, Result};
use crate::overview::{time_name, Form};
use crate::roles::FileRole;
use crate::rows::ColType;
use crate::store::{path_key_of, Index, Scope};
use crate::{blocking, cloud, links, meta, t, App, AppState};

// --- The plan ---------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct FollowPlan {
    /// In lineage order: inputs before what is made from them.
    pub datasets: Vec<FollowDataset>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FollowDataset {
    pub path: String,
    /// The folder it is in, from the project folder (whose name comes first when the project has several).
    pub folder: String,
    /// `raw` or `derived`.
    pub role: FileRole,
    pub rows: Option<u64>,
    pub size: u64,
    pub cloud: bool,
    pub large: bool,
    /// Its column of the name asked for, ignoring case.
    pub column: Option<String>,
    pub columns: Vec<String>,
    /// Datasets it is made from, through one script.
    pub from: Vec<String>,
    pub made_by: Vec<MadeBy>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct MadeBy {
    pub script: String,
    pub line: u32,
}

/// The project's datasets in lineage order. `fixes`: the roles the person gave files themselves.
fn plan(index: &Index, scope: &Scope, fixes: &HashMap<String, String>, column: &str, large_bytes: u64) -> Result<FollowPlan> {
    let files = index.data_files(scope)?;
    let keys: Vec<String> = files.iter().map(|f| path_key_of(&f.path)).collect();
    let at: HashMap<&str, usize> = keys.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
    let g = index.graph(scope)?;
    let script_path: HashMap<&str, &str> = g.nodes.iter().map(|n| (n.id.as_str(), n.path.as_str())).collect();
    // Each script's datasets, with the line it reads or writes them at.
    let mut scripts: std::collections::BTreeMap<&str, [Vec<(usize, u32)>; 2]> = Default::default();
    for e in &g.edges {
        let (script, file) = if e.write { (&e.from, &e.to) } else { (&e.to, &e.from) };
        if let Some(&d) = at.get(file.as_str()) {
            scripts.entry(script).or_default()[usize::from(e.write)].push((d, e.line));
        }
    }
    let mut from: Vec<Vec<usize>> = vec![Vec::new(); files.len()];
    let mut made_by: Vec<Vec<MadeBy>> = (0..files.len()).map(|_| Vec::new()).collect();
    for (script, [reads, writes]) in &scripts {
        for &(d, line) in writes {
            made_by[d].push(MadeBy { script: script_path.get(script).unwrap_or(script).to_string(), line });
            for &(x, read) in reads {
                // A file the script makes and reads back is an input only of what it makes after it.
                let made = writes.iter().find(|w| w.0 == x).map(|w| w.1);
                if x != d && made.is_none_or(|made| made < line || read < made) && !from[d].contains(&x) {
                    from[d].push(x);
                }
            }
        }
    }
    let order = lineage_order(&from);
    let mut out: Vec<Option<FollowDataset>> = files
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let role = match fixes.get(&keys[i]).and_then(|r| FileRole::parse(r)) {
                Some(r @ (FileRole::Raw | FileRole::Derived)) => r,
                _ if made_by[i].is_empty() => FileRole::Raw,
                _ => FileRole::Derived,
            };
            let mut from: Vec<String> = from[i].iter().map(|&x| files[x].path.clone()).collect();
            from.sort();
            Some(FollowDataset {
                path: f.path.clone(),
                folder: shown_folder(scope, f.folder, &f.path),
                role,
                rows: f.rows,
                size: f.size,
                // Downloaded since it was indexed, it is no longer only in the cloud.
                cloud: f.cloud && cloud::is_online_only(Path::new(&f.path)),
                large: f.size >= large_bytes,
                column: f.columns.iter().find(|c| *c == column).or_else(|| f.columns.iter().find(|c| c.to_lowercase() == column.to_lowercase())).cloned(),
                columns: f.columns.clone(),
                from,
                made_by: std::mem::take(&mut made_by[i]),
            })
        })
        .collect();
    Ok(FollowPlan { datasets: order.into_iter().filter_map(|i| out[i].take()).collect() })
}

/// The datasets, given what each is made from, by how many steps they are from the raw files, in the order given
/// within a step. Among datasets made from each other in a circle some must come first; everything else still comes
/// after its inputs.
fn lineage_order(from: &[Vec<usize>]) -> Vec<usize> {
    let mut step: Vec<Option<usize>> = vec![None; from.len()];
    let mut entered = vec![false; from.len()];
    // Inputs first, depth first; one already entered and not finished is part of a circle, and is passed over.
    for start in 0..from.len() {
        let mut path = vec![(start, 0)];
        while let Some((d, next)) = path.pop() {
            if next == 0 && std::mem::replace(&mut entered[d], true) {
                continue;
            }
            if let Some(&x) = from[d].get(next) {
                path.push((d, next + 1));
                path.push((x, 0));
            } else {
                step[d] = Some(from[d].iter().filter_map(|&x| step[x]).max().map_or(0, |s| s + 1));
            }
        }
    }
    let mut order: Vec<usize> = (0..from.len()).collect();
    order.sort_by_key(|&d| step[d]);
    order
}

fn shown_folder(scope: &Scope, folder: i64, path: &str) -> String {
    let dir = Path::new(path).parent().unwrap_or(Path::new(""));
    let Some((_, root)) = scope.folders.iter().find(|f| f.0 == folder) else { return String::new() };
    let inside = dir.strip_prefix(root).unwrap_or(dir);
    let shown = match root.file_name() {
        Some(name) if scope.folders.len() > 1 => Path::new(name).join(inside),
        _ => inside.to_path_buf(),
    };
    shown.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/")
}

// --- Stopping ----------------------------------------------------------------

/// Tells one look to stop.
#[derive(Default)]
pub struct Stop {
    /// Asked to stop; and how many queries have ended, so that who watches one knows.
    state: Mutex<(bool, u64)>,
    bell: Condvar,
}

impl Stop {
    fn stop(&self) {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).0 = true;
        self.bell.notify_all();
    }

    fn stopped(&self) -> bool {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).0
    }

    fn check(&self) -> Result<()> {
        if self.stopped() { Err(Error::Other("Interrupted".into())) } else { Ok(()) }
    }

    /// Run `work`, whose queries on `conn` are interrupted once this is stopped: again and again until it ends, since
    /// an interrupt that comes just before a query starts is not heard by it.
    fn watch<T>(&self, conn: &Connection, work: impl FnOnce() -> Result<T>) -> Result<T> {
        struct Ended<'a>(&'a Stop);
        impl Drop for Ended<'_> {
            fn drop(&mut self) {
                self.0.state.lock().unwrap_or_else(PoisonError::into_inner).1 += 1;
                self.0.bell.notify_all();
            }
        }
        self.check()?;
        let handle = conn.interrupt_handle();
        let before = self.state.lock().unwrap_or_else(PoisonError::into_inner).1;
        let result = std::thread::scope(|s| {
            s.spawn(move || {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                while state.1 == before {
                    if state.0 {
                        handle.interrupt();
                        state = self.bell.wait_timeout(state, Duration::from_millis(20)).unwrap_or_else(PoisonError::into_inner).0;
                    } else {
                        state = self.bell.wait(state).unwrap_or_else(PoisonError::into_inner);
                    }
                }
            });
            let _ended = Ended(self);
            work()
        });
        self.check()?;
        result
    }
}

/// How many stopped numbers are remembered.
const STOPPED_KEPT: usize = 1_000;

/// The looks running, by the number the page gave them.
#[derive(Default)]
pub struct Looks(Mutex<Running>);

#[derive(Default)]
struct Running {
    looks: Vec<(u64, Arc<Stop>)>,
    /// Numbers stopped before: a look asked for just before its stop, but begun after it, does not run.
    stopped: VecDeque<u64>,
}

impl Looks {
    fn begin(self: &Arc<Self>, id: u64) -> Result<Look> {
        let mut r = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if r.stopped.contains(&id) {
            return Err(Error::Other("Interrupted".into()));
        }
        let stop = Arc::new(Stop::default());
        r.looks.push((id, stop.clone()));
        Ok(Look { looks: self.clone(), stop })
    }

    fn stop(&self, id: u64) {
        let mut r = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        r.looks.iter().filter(|l| l.0 == id).for_each(|l| l.1.stop());
        if !r.stopped.contains(&id) {
            if r.stopped.len() == STOPPED_KEPT {
                r.stopped.pop_front();
            }
            r.stopped.push_back(id);
        }
    }

    /// The page is about to load again, and counts its looks from the start.
    pub(crate) fn clear(&self) {
        let mut r = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        r.looks.iter().for_each(|l| l.1.stop());
        r.stopped.clear();
    }
}

/// A look running, forgotten when it ends.
struct Look {
    looks: Arc<Looks>,
    stop: Arc<Stop>,
}

impl Drop for Look {
    fn drop(&mut self) {
        self.looks.0.lock().unwrap_or_else(PoisonError::into_inner).looks.retain(|l| !Arc::ptr_eq(&l.1, &self.stop));
    }
}

// --- Looking in a dataset ------------------------------------------------------

#[derive(Debug, Serialize, PartialEq)]
pub struct FollowFound {
    pub rows: u64,
    /// The dataset's date column.
    pub time: Option<String>,
    pub first: Option<String>,
    pub last: Option<String>,
    /// Picks the same rows in the dataset's filter box.
    pub condition: String,
}

/// Rows taken from frds's own readers before they are looked at together (in tests each batch is, so that there are several).
const BLOCK_ROWS: usize = if cfg!(test) { 1 } else { 1_000_000 };

/// Columns named like a time that are tried, when none is a date.
const MOST_TIMES: usize = 8;

/// What is asked of a dataset: the condition, and its columns that may say when.
struct Question {
    condition: String,
    /// Each with its type.
    times: Vec<(String, String)>,
}

fn is_date(dtype: &str) -> bool {
    dtype == "DATE" || dtype.starts_with("TIMESTAMP")
}

/// The place of the column of that name, ignoring case if there is none just so.
fn place(columns: &[(String, String)], name: &str) -> Result<usize> {
    let lower = name.to_lowercase();
    columns.iter().position(|c| c.0 == name).or_else(|| columns.iter().position(|c| c.0.to_lowercase() == lower)).ok_or_else(|| Error::Other(t!("error.follow.noColumn", column = name)))
}

impl Question {
    fn new(columns: &[(String, String)], column: &str, value: &str, numeric: bool) -> Result<Question> {
        let (name, dtype) = &columns[place(columns, column)?];
        // A date, one named as such before another; else numbers whose name says a time, and whose values are then seen to be one.
        let date = columns.iter().find(|c| is_date(&c.1) && time_name(&c.0)).or_else(|| columns.iter().find(|c| is_date(&c.1)));
        let times = match date {
            Some(d) => vec![d.clone()],
            None => columns.iter().filter(|c| is_number(&c.1) && time_name(&c.0)).take(MOST_TIMES).cloned().collect(),
        };
        Ok(Question { condition: same_value(name, dtype, value, numeric), times })
    }

    /// The matching rows of `relation` in one row: how many, and the first and last of each time.
    fn sums(&self, relation: &str) -> String {
        let times: String = self.times.iter().enumerate().map(|(i, (c, _))| format!(", min({0}) AS a{i}, max({0}) AS b{i}", ident(c))).collect();
        format!("SELECT count(*) AS n{times} FROM {relation} WHERE ({})", self.condition)
    }

    /// The answer, from one or more such rows.
    fn answer(self, conn: &Connection, sums: &str) -> Result<FollowFound> {
        let times: String = self
            .times
            .iter()
            .enumerate()
            .map(|(i, (_, dtype))| {
                let ty = if is_date(dtype) { "VARCHAR" } else { "DOUBLE" };
                format!(", CAST(min(a{i}) AS {ty}), CAST(max(b{i}) AS {ty})")
            })
            .collect();
        conn.query_row(&format!("SELECT CAST(coalesce(sum(n), 0) AS BIGINT){times} FROM {sums}"), [], |r| {
            let mut found = FollowFound { rows: r.get::<_, i64>(0)?.max(0) as u64, time: None, first: None, last: None, condition: self.condition.clone() };
            for (i, (name, dtype)) in self.times.iter().enumerate() {
                let (a, b) = (1 + 2 * i, 2 + 2 * i);
                if is_date(dtype) {
                    // A day kept as a time is shown as the day.
                    let day = |s: Option<String>| s.map(|s| s.strip_suffix(" 00:00:00").map(str::to_string).unwrap_or(s));
                    (found.time, found.first, found.last) = (Some(name.clone()), day(r.get(a)?), day(r.get(b)?));
                    break;
                }
                let (Some(lo), Some(hi)) = (r.get::<_, Option<f64>>(a)?, r.get::<_, Option<f64>>(b)?) else { continue };
                if let Some(form) = Form::of(name, dtype, &[lo, hi]) {
                    (found.time, found.first, found.last) = (Some(name.clone()), Some(form.say(lo)), Some(form.say(hi)));
                    break;
                }
            }
            Ok(found)
        })
        .map_err(Error::from)
    }
}

/// Look in one dataset for the rows whose `column` is `value`.
pub fn look(engine: &Engine, path: &Path, column: &str, value: &str, numeric: bool, stop: &Stop) -> Result<FollowFound> {
    let conn = engine.connection()?;
    loop {
        stop.check()?;
        let gone = engine.let_go_count(path);
        let found = stop.watch(&conn, || {
            let Some(lent) = engine.lend(&conn, path, &|| stop.stopped())? else { return Ok(None) };
            let ask = |relation: &str| -> Result<FollowFound> {
                let columns: Vec<(String, String)> = describe(&conn, relation)?.into_iter().map(|c| (c.name, c.dtype)).collect();
                let q = Question::new(&columns, column, value, numeric)?;
                let sums = format!("({})", q.sums(relation));
                q.answer(&conn, &sums)
            };
            match (ask(&lent.relation), &lent.exact) {
                // A value late in a large CSV file does not fit the type its first rows have, as when it is filtered (`Engine::whole`).
                (Err(e), Some(exact)) if !stop.stopped() && e.to_string().contains("Conversion Error") => ask(exact).map(Some),
                (found, _) => found.map(Some),
            }
        });
        match found {
            Ok(Some(found)) => return Ok(found),
            Ok(None) => return look_through(engine, &conn, path, column, value, numeric, stop),
            // Its tab closed it, or read it again, while its rows were read: they are read again.
            Err(_) if !stop.stopped() && engine.let_go_count(path) != gone => {}
            Err(e) => return Err(crate::engine::plain_read_error(e, path)),
        }
    }
}

/// What the reading thread sends.
enum Sent {
    Columns(Vec<(String, ColType)>),
    Rows(arrow_array::RecordBatch),
    End(Result<()>),
}

/// The same for a file only frds's readers read: its rows go by a block at a time, only the columns asked about.
fn look_through(engine: &Engine, conn: &Connection, path: &Path, column: &str, value: &str, numeric: bool, stop: &Stop) -> Result<FollowFound> {
    let typed = |c: &[(String, ColType)]| -> Vec<(String, String)> { c.iter().map(|c| (c.0.clone(), c.1.sql().to_string())).collect() };
    // Read on a thread of its own, which ends at its next batch once nobody listens: a workbook gives its first row only
    // when all of it is read, and a stop does not wait for that.
    let (tx, rx) = std::sync::mpsc::sync_channel::<Sent>(4);
    let (file, name, sought) = (path.to_path_buf(), column.to_string(), value.to_string());
    std::thread::spawn(move || {
        let gone = |_| Error::Other("stopped".into());
        let mut pick = |all: &[(String, ColType)]| -> Result<Vec<usize>> {
            let columns = typed(all);
            let q = Question::new(&columns, &name, &sought, numeric)?;
            let mut at = vec![place(&columns, &name)?];
            at.extend(columns.iter().enumerate().filter(|(i, c)| *i != at[0] && q.times.iter().any(|t| t.0 == c.0)).map(|(i, _)| i).collect::<Vec<_>>());
            tx.send(Sent::Columns(at.iter().map(|&i| all[i].clone()).collect())).map_err(gone)?;
            Ok(at)
        };
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crate::rows::read_some(&file, &mut pick, &mut |b| tx.send(Sent::Rows(b)).map_err(gone))));
        let _ = tx.send(Sent::End(read.unwrap_or_else(|_| Err(Error::Other(t!("error.scanStopped"))))));
    });

    /// Tables of this look alone, dropped however it ends.
    struct Tables<'a>(&'a Connection, [String; 2]);
    impl Drop for Tables<'_> {
        fn drop(&mut self) {
            self.1.iter().for_each(|t| drop_relation(self.0, t));
        }
    }
    let tables = Tables(conn, [engine.fresh_table_name(), engine.fresh_table_name()]);
    let [block, sums] = &tables.1;
    let mut asked: Option<(Question, Vec<(String, ColType)>)> = None;
    let mut waiting: Vec<arrow_array::RecordBatch> = Vec::new();
    let mut summed = false;
    loop {
        stop.check()?;
        let sent = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(s) => s,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => return Err(Error::Other(t!("error.scanStopped"))),
        };
        let ended = match sent {
            Sent::Columns(c) => {
                asked = Some((Question::new(&typed(&c), column, value, numeric)?, c));
                continue;
            }
            Sent::Rows(b) => {
                waiting.push(b);
                false
            }
            Sent::End(read) => {
                read?;
                true
            }
        };
        let (q, columns) = asked.as_ref().ok_or_else(|| Error::Other(t!("error.scanStopped")))?;
        if !ended && waiting.iter().map(|b| b.num_rows()).sum::<usize>() < BLOCK_ROWS {
            continue;
        }
        // An empty file still says that it has no such row.
        if !waiting.is_empty() || !summed {
            stop.watch(conn, || {
                let schema = arrow_schema::Schema::new(columns.iter().map(|(n, ty)| arrow_schema::Field::new(n, crate::rows::data_type(*ty), true)).collect::<Vec<_>>());
                drop_relation(conn, block);
                crate::rows::table_of(conn, block, columns, arrow_array::RecordBatch::new_empty(Arc::new(schema)))?;
                let mut rows = conn.appender(block)?;
                for b in waiting.drain(..) {
                    rows.append_record_batch(b)?;
                }
                rows.flush()?;
                drop(rows);
                conn.execute_batch(&format!("{} {}", if summed { format!("INSERT INTO {sums}") } else { format!("CREATE TABLE {sums} AS") }, q.sums(block)))?;
                Ok(())
            })?;
            summed = true;
        }
        if ended {
            break;
        }
    }
    let (q, _) = asked.ok_or_else(|| Error::Other(t!("error.scanStopped")))?;
    q.answer(conn, sums)
}

/// The file to look in: a dataset in one of the project's folders, under the name a tab has it open by, which is not only
/// in the cloud unless the person agreed to download it.
fn may_look(engine: &Engine, scope: &Scope, path: &Path, gate: impl Fn(&Path) -> Result<()>) -> Result<PathBuf> {
    let path = links::normalize(path);
    if !scope.folders.iter().any(|f| links::is_under(&path, &f.1)) || !meta::is_dataset(&path) {
        return Err(Error::Other(t!("error.notInProject")));
    }
    // Rows already in memory need no file.
    if !engine.holds_rows(&path) {
        gate(&path)?;
    }
    Ok(path)
}

// --- Commands --------------------------------------------------------------------

/// The project's datasets in lineage order, and which have a column of this name. Reads only the index.
#[tauri::command]
pub(crate) async fn follow_plan(state: AppState<'_>, column: String) -> Result<FollowPlan> {
    let s = state.inner().clone();
    blocking(move || {
        s.current()?;
        plan(&s.index, &s.indexer.scope(), &crate::commands::index::fixes(&s), column.trim(), large_bytes(&s))
    })
    .await
}

fn large_bytes(s: &App) -> u64 {
    s.settings.get().large_file_mb.saturating_mul(1 << 20)
}

/// Look in one dataset for a value. `id` is the page's number for what it asks, by which `follow_stop` ends it: once
/// stopped, a number is not used again. A look that was stopped ends as "Interrupted".
#[tauri::command]
pub(crate) async fn follow_look(state: AppState<'_>, id: u64, path: PathBuf, column: String, value: String, numeric: bool) -> Result<FollowFound> {
    let s = state.inner().clone();
    let running = s.looks.begin(id)?;
    blocking(move || {
        running.stop.check()?;
        s.current()?;
        let path = may_look(&s.engine, &s.indexer.scope(), &path, |p| s.gate(p, s.agreed(p)))?;
        s.engine.set_large_bytes(large_bytes(&s));
        look(&s.engine, &path, &column, &value, numeric, &running.stop)
    })
    .await
}

/// Stop every look of this number, one about to start too.
#[tauri::command]
pub(crate) fn follow_stop(state: AppState<'_>, id: u64) {
    state.looks.stop(id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::store::tests::{indexed, write};

    fn engine() -> Engine {
        Engine::new(&std::env::temp_dir().join("frds-tests")).unwrap()
    }

    fn found(e: &Engine, path: &Path, column: &str, value: &str, numeric: bool) -> FollowFound {
        look(e, path, column, value, numeric, &Stop::default()).unwrap_or_else(|x| panic!("{} {column} {value}: {x}", path.display()))
    }

    fn names(root: &Path, p: &FollowPlan) -> Vec<String> {
        p.datasets.iter().map(|d| Path::new(&d.path).strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/")).collect()
    }

    #[test]
    fn a_plan_lists_inputs_before_what_is_made_from_them() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        for f in ["zz/raw.csv", "a/links.csv"] {
            write(r, f, b"PERMNO,ret\n1,2\n");
        }
        for f in ["b/clean.csv", "a/final.csv"] {
            write(r, f, b"lpermno,ret\n1,2\n");
        }
        write(r, "clean.py", b"d = pd.read_csv('zz/raw.csv')\nd.to_csv('b/clean.csv')\n");
        write(r, "merge.py", b"d = pd.read_csv('b/clean.csv')\nl = pd.read_csv('a/links.csv')\nd.to_csv('a/final.csv')\n");
        let (index, scope) = indexed(&[r]);
        let p = plan(&index, &scope, &HashMap::new(), "permno", 1 << 30).unwrap();
        assert_eq!(names(r, &p), ["a/links.csv", "zz/raw.csv", "b/clean.csv", "a/final.csv"]);
        let last = &p.datasets[3];
        assert_eq!((last.role, last.folder.as_str(), last.column.as_deref(), last.large, last.cloud), (FileRole::Derived, "a", None, false, false));
        assert_eq!(last.columns, ["lpermno", "ret"]);
        assert_eq!(last.from, [p.datasets[0].path.clone(), p.datasets[2].path.clone()]);
        assert_eq!(last.made_by, [MadeBy { script: r.join("merge.py").to_string_lossy().into_owned(), line: 3 }]);
        assert_eq!((p.datasets[1].role, p.datasets[1].column.as_deref()), (FileRole::Raw, Some("PERMNO")));
        // What the page reads.
        let json = serde_json::to_value(last).unwrap();
        assert_eq!(json["role"], "derived");
        assert_eq!(json["madeBy"][0]["line"], 3);
        // A role the person gave is kept, and a file as large as the setting is said to be.
        let fixes = HashMap::from([(path_key_of(&p.datasets[1].path), "derived".to_string())]);
        let p = plan(&index, &scope, &fixes, "ret", 1).unwrap();
        assert!(p.datasets.iter().find(|d| d.path.ends_with("raw.csv")).is_some_and(|d| d.role == FileRole::Derived && d.large));
    }

    #[test]
    fn datasets_made_from_each_other_still_have_an_order() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        for f in ["0.csv", "x.csv", "y.csv", "a.csv"] {
            write(r, f, b"permno\n1\n");
        }
        write(r, "one.py", b"a = pd.read_csv('0.csv')\nb = pd.read_csv('y.csv')\nb.to_csv('x.csv')\n");
        write(r, "two.py", b"a = pd.read_csv('x.csv')\na.to_csv('y.csv')\n");
        write(r, "end.py", b"a = pd.read_csv('x.csv')\na.to_csv('a.csv')\n");
        let (index, scope) = indexed(&[r]);
        let p = plan(&index, &scope, &HashMap::new(), "permno", 1 << 30).unwrap();
        let n = names(r, &p);
        assert_eq!(n.len(), 4);
        assert_eq!((n[0].as_str(), n[3].as_str()), ("0.csv", "a.csv"), "{n:?}");
        // A chain as long as any, a circle and a file made from itself all end.
        let long: Vec<Vec<usize>> = (0..50_000).map(|i| if i == 0 { vec![0] } else { vec![i - 1] }).collect();
        assert_eq!(lineage_order(&long), (0..50_000).collect::<Vec<_>>());
        assert_eq!(lineage_order(&[vec![1], vec![2], vec![0]]).len(), 3);
    }

    #[test]
    fn a_file_a_script_makes_and_reads_back_is_an_input_of_what_comes_after() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        for f in ["raw.csv", "mid.csv", "end.csv"] {
            write(r, f, b"permno\n1\n");
        }
        write(r, "all.py", b"a = pd.read_csv('raw.csv')\na.to_csv('mid.csv')\nb = pd.read_csv('mid.csv')\nb.to_csv('end.csv')\n");
        let (index, scope) = indexed(&[r]);
        let p = plan(&index, &scope, &HashMap::new(), "permno", 1 << 30).unwrap();
        assert_eq!(names(r, &p), ["raw.csv", "mid.csv", "end.csv"]);
        assert_eq!(p.datasets[1].from.len(), 1);
        assert_eq!(p.datasets[2].from.len(), 2);
    }

    /// In every format, loaded, read where it is or not open at all, what is counted is what is there, the condition
    /// picks the same rows in the filter box, and nothing is opened or closed by looking.
    #[test]
    fn every_format_is_looked_in_and_its_condition_picks_the_same_rows() {
        let dir = tempfile::tempdir().unwrap();
        let csv = write(dir.path(), "m.csv", b"permno,date,code,ret,flag\n10107,1999-12-31,001004,0.1,true\n10107,2000-01-31,1004,-0.25,false\n14593,2000-01-31,ABC,,true\n");
        let gz = dir.path().join("m.csv.gz");
        let mut z = flate2::write::GzEncoder::new(std::fs::File::create(&gz).unwrap(), flate2::Compression::fast());
        std::io::Write::write_all(&mut z, &std::fs::read(&csv).unwrap()).unwrap();
        z.finish().unwrap();
        let semicolons = write(dir.path(), "s.csv", b"permno;ret\n1;3,5\n2;4,25\n");
        let lines = write(dir.path(), "l.jsonl", b"{\"permno\":1,\"d\":\"1999-12-31\"}\n{\"permno\":2,\"d\":null}\n");
        let parquet = dir.path().join("m.parquet");
        let c = crate::engine::offline_connection().unwrap();
        c.execute_batch(&format!("COPY (SELECT *, CAST(ret AS FLOAT) AS r4, CAST(ret AS DECIMAL(9,3)) AS d9, CAST(date AS TIMESTAMP) AS at FROM '{}') TO '{}' (FORMAT parquet)", csv.display(), parquet.display())).unwrap();
        let mut files = vec![csv, gz, semicolons, lines, parquet];
        files.extend(["crsp.xlsx", "funda_v118.dta", "dates_strl_v118.dta", "funda.sas7bdat", "funda.xpt", "funda.sav", "funda_compressed.zsav", "prices.feather", "kinds.rds"].map(fixture));
        for path in &files {
            for large in [false, true] {
                let e = engine();
                if large {
                    e.set_large_bytes(1);
                }
                // A large delimited file is read with fewer of its numbers told from text, in its tab as here.
                let show = engine();
                if large {
                    show.set_large_bytes(1);
                }
                let info = show.open(path).unwrap();
                let rows = show.rows(path, 0, 10_000).unwrap();
                for open in [false, true] {
                    if open {
                        e.open_held(path).unwrap();
                    }
                    let held = e.holds_rows(path);
                    let mut tried = 0;
                    for (i, c) in info.columns.iter().enumerate().take(12) {
                        let mut values: Vec<&String> = rows.iter().filter_map(|r| r[i].as_ref()).collect();
                        values.sort();
                        values.dedup();
                        for v in values.into_iter().take(3) {
                            let want = rows.iter().filter(|r| r[i].as_ref() == Some(v)).count() as u64;
                            // Compared as the same type: a number's text may hold others written another way.
                            let f = found(&e, path, &c.name, v, is_number(&c.dtype));
                            assert_eq!(f.rows, want, "{} {} {v} large {large} open {open}: {}", path.display(), c.name, f.condition);
                            assert_eq!(show.view(path, Some(&f.condition), None).unwrap().row_count, want, "{} {}", path.display(), f.condition);
                            tried += 1;
                        }
                    }
                    assert!(tried > 2, "{}", path.display());
                    assert_eq!(e.is_open(path), open, "{}", path.display());
                    if open {
                        assert_eq!(e.rows(path, 0, 10_000).unwrap().len(), rows.len(), "{}: still shown", path.display());
                        assert_eq!(e.holds_rows(path), held, "{}: not loaded by a look", path.display());
                        if !held {
                            // Its filter box, on the file read where it is.
                            let f = found(&e, path, &info.columns[0].name, rows[0][0].as_deref().unwrap_or("x"), is_number(&info.columns[0].dtype));
                            let view = e.view(path, Some(&f.condition), None).unwrap();
                            assert_eq!(view.row_count, f.rows, "{}", path.display());
                            e.close(Path::new(&view.path)).unwrap();
                        }
                    }
                }
                // What a look loaded is freed with it.
                e.close(path).unwrap();
                let left: i64 = e.connection().unwrap().query_row("SELECT count(*) FROM duckdb_tables() WHERE table_name LIKE 'ds_%'", [], |r| r.get(0)).unwrap();
                assert_eq!(left, 0, "{}: tables left", path.display());
            }
        }
    }

    /// A file long enough to be read in blocks, and its rows looked at in several goes.
    #[test]
    fn a_long_file_is_looked_in_a_block_at_a_time() {
        use crate::meta::spss::tests::{write_sav, Cell, TestVar};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("long.sav");
        let rows: Vec<Vec<Cell>> = (0..700_000).map(|k| vec![Cell::N(0.0), Cell::N((k % 7) as f64), Cell::N(1900.0 + (k / 7_000) as f64)]).collect();
        write_sav(&path, b"", &[TestVar::number("x"), TestVar::number("permno"), TestVar::number("year")], &rows, None);
        assert!(crate::profile::blocks_of(&path).unwrap().is_some());
        let mut batches = 0;
        crate::rows::read_some(&path, &mut |_| Ok(vec![1]), &mut |_| {
            batches += 1;
            Ok(())
        })
        .unwrap();
        assert!(batches > 1);
        let f = found(&engine(), &path, "PERMNO", "3", true);
        assert_eq!((f.rows, f.time.as_deref(), f.first.as_deref(), f.last.as_deref()), (100_000, Some("year"), Some("1900"), Some("1999")));
    }

    #[test]
    fn the_first_and_last_date_of_the_matching_rows_are_found() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let of = |name: &str, text: &str, value: &str| {
            let f = found(&e, &write(dir.path(), name, text.as_bytes()), "k", value, true);
            (f.rows, f.time, f.first, f.last)
        };
        let s = |x: &str| Some(x.to_string());
        let dated = "k,year,listed,date\n1,1,1990-01-01,1999-12-31\n1,2,1990-01-01,2001-06-30\n2,3,1990-01-01,2005-01-31\n";
        assert_eq!(of("a.csv", dated, "1"), (2, s("date"), s("1999-12-31"), s("2001-06-30")));
        assert_eq!(of("a.csv", dated, "9"), (0, s("date"), None, None));
        // Told by its name and by its values: a sentiment is no time.
        assert_eq!(of("b.csv", "k,sentiment,fyear\n1,0.5,1999\n1,0.7,2003\n2,0.1,2020\n", "1"), (2, s("fyear"), s("1999"), s("2003")));
        assert_eq!(of("c.csv", "k,yyyymm\n1,199912\n1,200103\n", "1"), (2, s("yyyymm"), s("1999-12"), s("2001-03")));
        assert_eq!(of("d.csv", "k,x\n1,5\n", "1"), (1, None, None, None));
        assert_eq!(of("e.csv", "k,at\n1,1999-12-31 00:00:00\n1,2000-01-01 09:30:00\n", "1"), (2, s("at"), s("1999-12-31"), s("2000-01-01 09:30:00")));
    }

    #[test]
    fn a_firm_is_found_whether_its_code_is_text_or_a_number() {
        let dir = tempfile::tempdir().unwrap();
        let e = engine();
        let text = write(dir.path(), "t.csv", b"gvkey,x\n001004,1\n001004,2\n001005,3\nA1004,4\n");
        let number = write(dir.path(), "n.csv", b"GVKEY,x\n1004,1\n1005,2\n");
        assert_eq!(found(&e, &text, "gvkey", "1004", true).rows, 2);
        assert_eq!(found(&e, &number, "gvkey", "001004", false).rows, 1);
        assert_eq!(found(&e, &text, "gvkey", "1004", false).rows, 0);
        assert_eq!(found(&e, &number, "gvkey", "A1004", false).rows, 0);
        let none = look(&e, &number, "permno", "1", true, &Stop::default()).unwrap_err().to_string();
        assert!(none.contains("permno"), "{none}");
    }

    /// A large CSV file whose column turns out to be text late in it is looked in as its filter reads it.
    #[test]
    fn a_large_csv_whose_type_changes_late_is_looked_in() {
        let dir = tempfile::tempdir().unwrap();
        let mut text = String::from("i,code\n");
        for i in 0..60_000 {
            text.push_str(&format!("{i},{}\n", if i < 59_000 { "7".to_string() } else { "B".to_string() }));
        }
        let path = write(dir.path(), "late.csv", text.as_bytes());
        let e = engine();
        e.set_large_bytes(1);
        for value in [("7", true, 59_000), ("B", false, 1_000)] {
            let f = found(&e, &path, "code", value.0, value.1);
            assert_eq!(f.rows, value.2);
            e.open(&path).unwrap();
            assert_eq!(e.view(&path, Some(&f.condition), None).unwrap().row_count, value.2, "{}", f.condition);
            e.close(&path).unwrap();
        }
    }

    #[test]
    fn a_look_stops_at_once_even_before_it_starts() {
        let looks = Arc::new(Looks::default());
        looks.stop(4);
        assert!(looks.begin(4).is_err());
        let (a, b, other) = (looks.begin(5).unwrap(), looks.begin(5).unwrap(), looks.begin(6).unwrap());
        looks.stop(5);
        assert!(a.stop.stopped() && b.stop.stopped() && !other.stop.stopped());
        drop((a, b, other));
        assert!(looks.0.lock().unwrap().looks.is_empty());
        looks.clear();
        assert!(looks.begin(4).is_ok());

        // Stopped while it reads: a query that would take minutes, and a file read by frds's readers.
        let e = engine();
        let conn = e.connection().unwrap();
        let stop = Arc::new(Stop::default());
        let later = stop.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            later.stop();
        });
        let start = std::time::Instant::now();
        let r = stop.watch(&conn, || Ok(conn.query_row("SELECT count(*) FROM range(100000000) a, range(100000) b WHERE a.range % 7 = b.range % 5", [], |r| r.get::<_, i64>(0))?));
        assert_eq!(r.unwrap_err().to_string(), "Interrupted");
        assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        t.join().unwrap();
        let path = fixture("funda_v118.dta");
        assert_eq!(look_through(&e, &conn, &path, "gvkey", "1", true, &stop).unwrap_err().to_string(), "Interrupted");
        // The connection is as good as before.
        assert_eq!(conn.query_row("SELECT 1", [], |r| r.get::<_, i64>(0)).unwrap(), 1);
    }

    #[test]
    fn only_datasets_in_the_project_are_looked_in() {
        let (dir, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let inside = write(dir.path(), "raw/a.csv", b"k\n1\n");
        let outside = write(other.path(), "a.csv", b"k\n1\n");
        let (_, scope) = indexed(&[dir.path()]);
        let e = engine();
        let free = |_: &Path| Ok(());
        assert_eq!(may_look(&e, &scope, &inside, free).unwrap(), inside);
        let climbs = dir.path().join("..").join(other.path().file_name().unwrap()).join("a.csv");
        for p in [&outside, &climbs, &dir.path().join("x.py")] {
            assert!(may_look(&e, &scope, p, free).is_err(), "{}", p.display());
        }
        assert!(may_look(&e, &Scope::default(), &inside, free).is_err());
    }

    /// A file only in the cloud is not read, unless its rows are in memory already.
    #[cfg(windows)]
    #[test]
    fn a_cloud_only_dataset_is_refused_until_agreed_to() {
        use crate::settings::CloudFiles;
        use std::os::windows::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let f = write(dir.path(), "a.csv", b"k\n1\n");
        let mark = |attrs| {
            let wide: Vec<u16> = f.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
            unsafe { windows_sys::Win32::Storage::FileSystem::SetFileAttributesW(wide.as_ptr(), attrs) };
        };
        mark(0x20 | 0x1000);
        let (index, scope) = indexed(&[dir.path()]);
        assert!(plan(&index, &scope, &HashMap::new(), "k", 1 << 30).unwrap().datasets[0].cloud);
        let e = engine();
        let gate = |agreed: bool| move |p: &Path| cloud::check_read(p, CloudFiles::Ask, agreed);
        assert!(matches!(may_look(&e, &scope, &f, gate(false)), Err(Error::CloudOnly(_))));
        assert!(may_look(&e, &scope, &f, gate(true)).is_ok());
        e.open_held(&f).unwrap();
        assert!(may_look(&e, &scope, &f, gate(false)).is_ok());
        mark(0x20);
        assert!(!plan(&index, &scope, &HashMap::new(), "k", 1 << 30).unwrap().datasets[0].cloud);
    }

    /// A tab that closes a file while it is looked in, or opens and closes one meanwhile, changes nothing for either.
    #[test]
    fn a_tab_may_open_and_close_the_file_meanwhile() {
        let dir = tempfile::tempdir().unwrap();
        let mut text = String::from("k,x\n");
        for i in 0..200_000 {
            text.push_str(&format!("{},{i}\n", i % 10));
        }
        let path = write(dir.path(), "a.csv", text.as_bytes());
        let e = engine();
        e.open_held(&path).unwrap();
        std::thread::scope(|s| {
            let looks: Vec<_> = (0..2).map(|_| s.spawn(|| (0..8).map(|_| found(&e, &path, "k", "3", true).rows).collect::<Vec<_>>())).collect();
            for _ in 0..6 {
                e.close(&path).unwrap();
                e.open_held(&path).unwrap();
            }
            for l in looks {
                assert_eq!(l.join().unwrap(), [20_000; 8]);
            }
        });
        assert_eq!(e.rows(&path, 199_999, 1).unwrap().len(), 1);
    }
}
