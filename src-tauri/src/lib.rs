// Many threads allocate at once while a file is read and checked; the system allocator on Windows serializes them.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod app_menu;
mod cloud;
mod columns;
mod disk;
mod engine;
mod error;
mod files;
mod i18n;
mod indexer;
mod jobs;
mod library;
mod licence;
mod links;
mod meta;
mod native_theme;
mod papers;
mod plugins;
mod pro;
mod profile;
mod rows;
mod settings;
mod stats;
mod store;
mod syntax;
mod window;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine::{ColumnStats, DatasetInfo, Engine};
use error::{Error, Result};
use files::{Entry, TextPreview};
use library::{Library, Note, Project, SmartFolder};
use meta::DataMeta;
use settings::Settings;
use store::{ColumnLineage, DatasetLinks, DefSite, Duplicates, Index, ProjectGraph, ScriptLinks, SearchResult, Summary, UnresolvedVar, VariableUse};
use tauri::{Emitter, Manager};

/// Everything the commands share.
struct App {
    engine: Arc<Engine>,
    index: Arc<Index>,
    library: Arc<Library>,
    settings: Arc<settings::Store>,
    indexer: Arc<indexer::Indexer>,
    /// The project that is open, if any.
    project: std::sync::Mutex<Option<i64>>,
    /// Cloud files the user agreed to download when opening them. Parquet is
    /// read again on each scroll, sort or filter, which must not ask again.
    agreed: std::sync::Mutex<std::collections::HashSet<PathBuf>>,
    usage: std::sync::Mutex<jobs::UsageMonitor>,
    /// Files being read through for plugins, by the number given out for each.
    scans: std::sync::Mutex<Scans>,
}

#[derive(Default)]
struct Scans {
    next: u64,
    open: std::collections::HashMap<u64, Arc<std::sync::Mutex<engine::Scan>>>,
}

type AppState<'a> = tauri::State<'a, Arc<App>>;

/// Run blocking work off the main thread so the window stays responsive.
async fn blocking<T, F>(f: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| Error::Other(e.to_string()))?
}

/// Whether the window may go to `url`. Only the app's own pages qualify, so
/// a link in a document can never take the window to a website.
fn stays_in_app(url: &tauri::Url) -> bool {
    match url.scheme() {
        "tauri" | "frds-plugin" | "about" | "data" | "blob" => true,
        // Windows serves the app from http://tauri.localhost; development
        // builds from the Vite server on localhost.
        "http" | "https" => match url.host_str() {
            Some(h) => h == "tauri.localhost" || h == "frds-plugin.localhost" || (cfg!(debug_assertions) && h == "localhost"),
            None => false,
        },
        _ => false,
    }
}

impl App {
    fn gate(&self, path: &Path, allow: bool) -> Result<()> {
        cloud::check_read(path, self.settings.get().cloud_files, allow)
    }

    /// Parquet files are read in place each time, not loaded once, so one
    /// that went back to the cloud after it was opened must not be fetched
    /// again without asking.
    fn gate_in_place(&self, path: &Path) -> Result<()> {
        match engine::Format::from_path(path) {
            Some(engine::Format::Parquet) => self.gate(path, self.agreed(path)),
            _ => Ok(()),
        }
    }

    fn agreed(&self, path: &Path) -> bool {
        self.agreed.lock().is_ok_and(|a| a.contains(path))
    }

    fn folders(&self) -> Vec<String> {
        self.indexer.scope().paths()
    }

    fn current(&self) -> Result<i64> {
        self.project.lock().unwrap().ok_or_else(|| Error::Other(t!("error.noProject")))
    }

    /// Point the indexer, job monitor and index at a project's folders.
    fn activate(&self, app: &tauri::AppHandle, project: &Project) -> Result<()> {
        let mut scope = self.index.scope(&project.folders)?;
        scope.vars = self.library.path_vars(project.id)?;
        *self.project.lock().unwrap() = Some(project.id);
        *app.state::<JobRoot>().0.lock().unwrap() = scope.folders.iter().map(|f| f.1.clone()).collect();
        self.indexer.set_scope(scope);
        Ok(())
    }
}

// --- Projects --------------------------------------------------------------

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct OpenedProject {
    project: Project,
    summary: Summary,
    /// The tabs it had open last time, as the window saved them.
    tabs: Option<String>,
}

#[tauri::command]
fn list_projects(state: AppState<'_>) -> Result<Vec<Project>> {
    state.library.projects()
}

#[tauri::command]
fn create_project(app: tauri::AppHandle, state: AppState<'_>, name: String) -> Result<Project> {
    let p = state.library.create_project(&name)?;
    app_menu::refresh(&app, &state.library);
    Ok(p)
}

#[tauri::command]
fn rename_project(app: tauri::AppHandle, state: AppState<'_>, id: i64, name: String) -> Result<()> {
    state.library.rename_project(id, &name)?;
    app_menu::refresh(&app, &state.library);
    Ok(())
}

#[tauri::command]
fn delete_project(app: tauri::AppHandle, state: AppState<'_>, id: i64) -> Result<()> {
    state.library.delete_project(id)?;
    state.index.prune(&state.library.all_folders()?)?;
    app_menu::refresh(&app, &state.library);
    Ok(())
}

/// Open a project: its folders are watched and indexed in the background.
#[tauri::command]
async fn open_project(app: tauri::AppHandle, state: AppState<'_>, id: i64) -> Result<OpenedProject> {
    let s = state.inner().clone();
    blocking(move || {
        let project = s.library.project(id)?;
        s.library.touch_project(id)?;
        s.activate(&app, &project)?;
        app_menu::refresh(&app, &s.library);
        let summary = s.index.summary(&s.indexer.scope())?;
        let tabs = s.library.tabs(id)?;
        Ok(OpenedProject { project, summary, tabs })
    })
    .await
}

/// Close the open project: its folders are no longer watched or indexed,
/// and frds starts on the welcome screen next time.
#[tauri::command]
fn close_project(app: tauri::AppHandle, state: AppState<'_>) -> Result<()> {
    state.library.close_project()?;
    *state.project.lock().unwrap() = None;
    app.state::<JobRoot>().0.lock().unwrap().clear();
    state.indexer.set_scope(state.index.scope(&[])?);
    app_menu::refresh(&app, &state.library);
    Ok(())
}

/// The project that was open when frds last quit.
#[tauri::command]
fn last_project(state: AppState<'_>) -> Result<Option<i64>> {
    state.library.open_project_id()
}

/// Keep a project's open tabs, to open them again next time.
#[tauri::command]
fn save_tabs(state: AppState<'_>, project: i64, tabs: String) -> Result<()> {
    state.library.save_tabs(project, &tabs)
}

#[tauri::command]
async fn add_folder(app: tauri::AppHandle, state: AppState<'_>, project: i64, path: PathBuf) -> Result<Project> {
    let s = state.inner().clone();
    blocking(move || {
        let p = s.library.add_folder(project, &path)?;
        s.index.prune(&s.library.all_folders()?)?;
        if *s.project.lock().unwrap() == Some(project) {
            s.activate(&app, &p)?;
        }
        Ok(p)
    })
    .await
}

#[tauri::command]
async fn remove_folder(app: tauri::AppHandle, state: AppState<'_>, project: i64, path: String) -> Result<Project> {
    let s = state.inner().clone();
    blocking(move || {
        let p = s.library.remove_folder(project, &path)?;
        s.index.prune(&s.library.all_folders()?)?;
        if *s.project.lock().unwrap() == Some(project) {
            s.activate(&app, &p)?;
        }
        Ok(p)
    })
    .await
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct LaunchTarget {
    project: Project,
    file: Option<String>,
}

/// Files the system hands to frds. Windows passes them on the command line;
/// macOS sends them as events, also to a running frds.
#[derive(Default)]
struct Launches(std::sync::Mutex<std::collections::VecDeque<PathBuf>>);

/// A file opened from the Finder, else a folder or file passed on the
/// command line (e.g. "Open with frds"): opens the project that contains it,
/// or makes one for its folder.
#[tauri::command]
fn launch_target(state: AppState<'_>, launches: tauri::State<'_, Launches>) -> Result<Option<LaunchTarget>> {
    let opened = launches.0.lock().unwrap().pop_front();
    let arg = match opened {
        Some(p) => p,
        None => {
            let Some(arg) = std::env::args_os().skip(1).find(|a| !a.to_string_lossy().starts_with('-')) else { return Ok(None) };
            PathBuf::from(arg)
        }
    };
    let Ok(path) = std::fs::canonicalize(arg) else { return Ok(None) };
    let path = files::strip_verbatim(path);
    let (dir, file) = if path.is_dir() { (path.clone(), None) } else { (path.parent().unwrap_or(&path).to_path_buf(), Some(path.clone())) };
    if let Some(p) = state.library.projects()?.into_iter().find(|p| p.folders.iter().any(|f| path.starts_with(f))) {
        return Ok(Some(LaunchTarget { project: p, file: file.map(|f| f.to_string_lossy().into_owned()) }));
    }
    let root = files::project_root(&dir).unwrap_or(&dir).to_path_buf();
    let name = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Project".into());
    let p = state.library.create_project(&name)?;
    let p = state.library.add_folder(p.id, &root)?;
    Ok(Some(LaunchTarget { project: p, file: file.map(|f| f.to_string_lossy().into_owned()) }))
}

// --- Files -----------------------------------------------------------------

#[tauri::command]
async fn list_dir(state: AppState<'_>, path: PathBuf) -> Result<Vec<Entry>> {
    let show_hidden = state.settings.get().show_hidden_files;
    blocking(move || files::list_dir(&path, show_hidden)).await
}

#[tauri::command]
async fn read_text(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<TextPreview> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate(&path, allow_download.unwrap_or(false))?;
        files::read_text(&path, 512 * 1024)
    })
    .await
}

/// A file's bytes, for viewers that render them (PDF, images).
#[tauri::command]
async fn read_file_bytes(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<tauri::ipc::Response> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate(&path, allow_download.unwrap_or(false))?;
        Ok(tauri::ipc::Response::new(std::fs::read(&path)?))
    })
    .await
}

/// Only files inside the open project may be shown or opened from frds.
fn in_project(s: &App, path: &Path) -> Result<PathBuf> {
    let p = files::strip_verbatim(std::fs::canonicalize(path)?);
    if s.folders().iter().any(|f| p.starts_with(f)) {
        Ok(p)
    } else {
        Err(Error::Other(t!("error.notInProject")))
    }
}

/// Show a file or folder in the system's file manager.
#[tauri::command]
fn reveal_in_folder(state: AppState<'_>, path: PathBuf) -> Result<()> {
    let p = in_project(&state, &path)?;
    files::reveal(&p)
}

/// Open a file in the program the system uses for it (Stata, Excel, a PDF
/// reader…). Only data, documents and images are opened; programs, scripts
/// and other types whose program could run code are refused.
#[tauri::command]
fn open_with_default(state: AppState<'_>, path: PathBuf) -> Result<()> {
    let p = in_project(&state, &path)?;
    if !files::may_open(&p) {
        return Err(Error::Other(t!("error.mayNotOpen")));
    }
    files::open_default(&p)
}

/// Whether a file is only in the cloud, from its metadata alone.
#[tauri::command]
fn is_cloud_only(path: PathBuf) -> bool {
    cloud::is_online_only(&path)
}

// --- Data ------------------------------------------------------------------

#[tauri::command]
async fn open_dataset(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<DatasetInfo> {
    let s = state.inner().clone();
    blocking(move || {
        let allow = allow_download.unwrap_or(false);
        s.gate(&path, allow)?;
        s.engine.set_large_bytes(s.settings.get().large_file_mb.saturating_mul(1 << 20));
        let info = s.engine.open(&path)?;
        if allow {
            s.agreed.lock().map_err(|e| Error::Other(e.to_string()))?.insert(path);
        }
        Ok(info)
    })
    .await
}

#[tauri::command]
async fn read_rows(state: AppState<'_>, path: PathBuf, offset: u64, limit: u64) -> Result<Vec<Vec<Option<String>>>> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        let e = &s.engine;
        e.rows(&path, offset, limit.min(10_000))
    })
    .await
}

#[tauri::command]
async fn column_stats(state: AppState<'_>, path: PathBuf) -> Result<Option<Vec<ColumnStats>>> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        s.engine.background_stats(&path)
    })
    .await
}

#[tauri::command]
async fn value_counts(state: AppState<'_>, path: PathBuf, column: String, kept_only: Option<bool>) -> Result<Option<stats::Counts>> {
    let s = state.inner().clone();
    blocking(move || {
        if kept_only.unwrap_or(false) {
            return Ok(s.engine.kept_value_counts(&path, &column));
        }
        s.gate_in_place(&path)?;
        s.engine.value_counts(&path, &column, 20).map(Some)
    })
    .await
}

/// Columns of an open dataset for a plugin, as one binary message (see
/// `columns`).
#[tauri::command]
async fn dataset_columns(
    state: AppState<'_>,
    path: PathBuf,
    columns: Vec<String>,
    offset: Option<u64>,
    limit: Option<u64>,
    direct: Option<bool>,
) -> Result<tauri::ipc::Response> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        let c = s.engine.read_columns(&path, &columns, offset.unwrap_or(0), limit.unwrap_or(u64::MAX), direct.unwrap_or(false))?;
        Ok(tauri::ipc::Response::new(c.encode()))
    })
    .await
}

/// Start reading some columns of an open dataset through, a chunk at a
/// time, for a plugin checking the whole file (see `Engine::scan_columns`).
#[tauri::command]
async fn dataset_scan(
    state: AppState<'_>,
    path: PathBuf,
    columns: Vec<String>,
    chunk: u64,
) -> Result<u64> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        let scan = s.engine.scan_columns(&path, &columns, chunk, false)?;
        let mut scans = s.scans.lock().unwrap();
        scans.next += 1;
        let id = scans.next;
        scans.open.insert(id, Arc::new(std::sync::Mutex::new(scan)));
        Ok(id)
    })
    .await
}

/// The scan's next chunk, as `dataset_columns` sends columns; no rows once
/// the file is read through, when the scan is forgotten.
#[tauri::command]
async fn dataset_scan_next(state: AppState<'_>, id: u64) -> Result<tauri::ipc::Response> {
    let s = state.inner().clone();
    blocking(move || {
        let scan = s
            .scans
            .lock()
            .unwrap()
            .open
            .get(&id)
            .cloned()
            .ok_or_else(|| Error::Other("no such scan".into()))?;
        let next = scan.lock().unwrap().next();
        let chunk = match next {
            Ok(Some(c)) => c,
            other => {
                s.scans.lock().unwrap().open.remove(&id);
                match other {
                    Err(e) => return Err(e),
                    _ => columns::Columns {
                        rows: 0,
                        columns: Vec::new(),
                    },
                }
            }
        };
        Ok(tauri::ipc::Response::new(chunk.encode()))
    })
    .await
}

/// Stop a scan before it is through; its reader stops at its next chunk.
#[tauri::command]
fn dataset_scan_close(state: AppState<'_>, id: u64) {
    state.scans.lock().unwrap().open.remove(&id);
}

/// Whether a frds Pro licence key is in place; the Pro commands ask first.
fn licensed(plugins: &PluginState) -> Result<()> {
    match plugins.licence() {
        Some(Ok(_)) => Ok(()),
        _ => Err(Error::Other(t!("plugin.needsPro"))),
    }
}

/// About how long a Data check of a dataset would take (frds Pro).
#[tauri::command]
async fn pro_estimate(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, path: PathBuf) -> Result<pro::Estimate> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        pro::estimate(&s.engine, &path)
    })
    .await
}

/// Start a Data check of a dataset (frds Pro); what it finds comes as `pro-check` events.
#[tauri::command]
fn pro_check(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, checks: tauri::State<'_, Arc<pro::Checks>>, path: PathBuf, request: pro::Request, whole: bool) -> Result<u64> {
    licensed(&plugins)?;
    state.gate_in_place(&path)?;
    Ok(checks.start(app, state.engine.clone(), path, request, whole, state.settings.get().memory_bytes()))
}

/// Check the rows read again with other settings (frds Pro).
#[tauri::command]
fn pro_recheck(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, checks: tauri::State<'_, Arc<pro::Checks>>, id: u64, request: pro::Request, level_only: bool) -> Result<()> {
    licensed(&plugins)?;
    checks.again(app, id, request, level_only)
}

/// Stop a Data check of every row.
#[tauri::command]
fn pro_check_stop(checks: tauri::State<'_, Arc<pro::Checks>>, id: u64) {
    checks.stop(id);
}

/// Forget a Data check and what it read.
#[tauri::command]
fn pro_check_close(checks: tauri::State<'_, Arc<pro::Checks>>, id: u64) {
    checks.close(id);
}

/// Stop a filter or sort, or a count of values, running on an open file.
#[tauri::command]
async fn stop_work(state: AppState<'_>, path: PathBuf, task: engine::Task) -> Result<()> {
    state.engine.stop(&path, task);
    Ok(())
}

#[tauri::command]
async fn close_dataset(state: AppState<'_>, checks: tauri::State<'_, Arc<pro::Checks>>, path: PathBuf) -> Result<()> {
    // A Data check reading the file stops with it.
    checks.close_path(&path);
    let s = state.inner().clone();
    blocking(move || {
        s.agreed.lock().map_err(|e| Error::Other(e.to_string()))?.remove(&path);
        s.engine.close(&path)
    })
    .await
}

#[tauri::command]
async fn view_dataset(state: AppState<'_>, path: PathBuf, filter: Option<String>, sort: Option<String>, descending: bool) -> Result<DatasetInfo> {
    let s = state.inner().clone();
    blocking(move || s.engine.view_with(&path, filter.as_deref(), sort.as_deref().map(|c| (c, descending)), &|f| s.gate(f, s.agreed(f)))).await
}

/// Run a SQL query over the project's files.
#[tauri::command]
async fn run_query(state: AppState<'_>, sql: String) -> Result<DatasetInfo> {
    let s = state.inner().clone();
    blocking(move || {
        let folders = s.folders();
        let first = folders.first().ok_or_else(|| Error::Other(t!("error.openProjectFirst")))?;
        // DuckDB would read a cloud-only file and so make it download.
        s.engine.query_with(Path::new(first), &folders, &sql, &|f| s.gate(f, false))
    })
    .await
}

/// A dataset's variables, from the file or else from the index.
#[tauri::command]
async fn dataset_meta(state: AppState<'_>, path: PathBuf) -> Result<DataMeta> {
    let s = state.inner().clone();
    blocking(move || {
        if s.gate(&path, false).is_ok() {
            if let Ok(m) = meta::read(&path, &engine::offline_connection()?) {
                return Ok(m);
            }
        }
        s.index.dataset(&path)?.map(|(m, _)| m).ok_or_else(|| Error::Other(t!("error.unreadable")))
    })
    .await
}

#[tauri::command]
async fn paper_info(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<papers::Paper> {
    let s = state.inner().clone();
    blocking(move || match s.index.paper(&path)? {
        Some(p) => Ok(p),
        None => {
            s.gate(&path, allow_download.unwrap_or(false))?;
            papers::read(&path)
        }
    })
    .await
}

// --- Index, search and links --------------------------------------------

#[tauri::command]
async fn index_summary(state: AppState<'_>) -> Result<Summary> {
    let s = state.inner().clone();
    blocking(move || s.index.summary(&s.indexer.scope())).await
}

#[tauri::command]
fn rescan(state: AppState<'_>) {
    state.indexer.rescan();
}

#[tauri::command]
fn pause_indexing(state: AppState<'_>, paused: bool) {
    state.indexer.set_paused(paused);
}

#[tauri::command]
async fn search(state: AppState<'_>, query: String, refine: Option<String>, limit: Option<usize>) -> Result<SearchResult> {
    let s = state.inner().clone();
    blocking(move || {
        let scope = s.indexer.scope();
        let folders = scope.paths();
        let lib = s.library.clone();
        let tagged = move |t: &str| lib.tagged(&folders, t).unwrap_or_default();
        s.index.search_all(&scope, &query, refine.as_deref().unwrap_or(""), &tagged, s.settings.get().search_comments, limit.unwrap_or(200))
    })
    .await
}

#[tauri::command]
async fn dataset_links(state: AppState<'_>, path: PathBuf) -> Result<DatasetLinks> {
    let s = state.inner().clone();
    blocking(move || s.index.dataset_links(&s.indexer.scope(), &path)).await
}

#[tauri::command]
async fn script_links(state: AppState<'_>, path: PathBuf) -> Result<ScriptLinks> {
    let s = state.inner().clone();
    blocking(move || s.index.script_links(&s.indexer.scope(), &path)).await
}

#[tauri::command]
async fn project_graph(state: AppState<'_>) -> Result<ProjectGraph> {
    let s = state.inner().clone();
    blocking(move || s.index.graph(&s.indexer.scope())).await
}

#[tauri::command]
async fn column_lineage(state: AppState<'_>, name: String) -> Result<ColumnLineage> {
    let s = state.inner().clone();
    blocking(move || s.index.column_lineage(&s.indexer.scope(), &name)).await
}

#[tauri::command]
async fn definitions(state: AppState<'_>, name: String, from: Option<PathBuf>, line: Option<u32>) -> Result<Vec<DefSite>> {
    let s = state.inner().clone();
    blocking(move || s.index.definitions(&s.indexer.scope(), &name, from.as_deref(), line)).await
}

#[tauri::command]
async fn column_names(state: AppState<'_>, prefix: String) -> Result<Vec<String>> {
    let s = state.inner().clone();
    blocking(move || s.index.column_names(&s.indexer.scope(), &prefix, 20)).await
}

#[tauri::command]
async fn variable_uses(state: AppState<'_>, name: String, dataset: Option<PathBuf>) -> Result<Vec<VariableUse>> {
    let s = state.inner().clone();
    blocking(move || s.index.variable_uses(&s.indexer.scope(), &name, dataset.as_deref())).await
}

#[tauri::command]
async fn project_duplicates(state: AppState<'_>) -> Result<Duplicates> {
    let s = state.inner().clone();
    blocking(move || s.index.duplicates(&s.indexer.scope())).await
}

// --- Path variables --------------------------------------------------------

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct PathVariables {
    /// The values set for this project, as (name, value).
    set: Vec<(String, String)>,
    /// Macros and variables paths still depend on.
    unresolved: Vec<UnresolvedVar>,
}

/// Path variables let links like `"$root/raw/x.dta"` resolve without frds
/// ever running the script that sets `$root`.
#[tauri::command]
async fn path_variables(state: AppState<'_>) -> Result<PathVariables> {
    let s = state.inner().clone();
    blocking(move || {
        let id = s.current()?;
        Ok(PathVariables { set: s.library.path_vars(id)?, unresolved: s.index.unresolved_vars(&s.indexer.scope())? })
    })
    .await
}

#[tauri::command]
fn set_path_variable(app: tauri::AppHandle, state: AppState<'_>, name: String, value: Option<String>) -> Result<()> {
    let id = state.current()?;
    match value {
        Some(v) => state.library.set_path_var(id, &name, &v)?,
        None => state.library.remove_path_var(id, &name)?,
    }
    state.indexer.set_vars(state.library.path_vars(id)?);
    // Links change, so views that show them reload as after indexing.
    let summary = state.index.summary(&state.indexer.scope())?;
    let _ = app.emit("index-done", indexer::Done { summary, changed: Vec::new() });
    Ok(())
}

// --- Notes, tags, smart folders ----------------------------------------

#[tauri::command]
fn get_note(state: AppState<'_>, path: String) -> Result<Note> {
    state.library.note(&path)
}

#[tauri::command]
fn set_note(state: AppState<'_>, path: String, note: Note) -> Result<Note> {
    let saved = state.library.set_note(&path, &note)?;
    state.index.set_note_text(&path, &format!("{} {}", saved.tags.join(" "), saved.note))?;
    Ok(saved)
}

#[tauri::command]
fn list_tags(state: AppState<'_>) -> Result<Vec<(String, u64)>> {
    state.library.tags(&state.folders())
}

#[tauri::command]
fn list_smart_folders(state: AppState<'_>) -> Result<Vec<SmartFolder>> {
    state.library.smart_folders(state.current()?)
}

#[tauri::command]
fn add_smart_folder(state: AppState<'_>, name: String, query: String) -> Result<SmartFolder> {
    state.library.add_smart_folder(state.current()?, &name, &query)
}

#[tauri::command]
fn remove_smart_folder(state: AppState<'_>, id: i64) -> Result<()> {
    state.library.remove_smart_folder(id)
}

// --- Settings ------------------------------------------------------------

/// The computer's language as frds would show it: "en" or "zh-CN".
#[tauri::command]
fn system_language() -> &'static str {
    i18n::Lang::system().code()
}

#[tauri::command]
fn get_settings(state: AppState<'_>) -> Settings {
    state.settings.get()
}

#[tauri::command]
fn set_settings(app: tauri::AppHandle, state: AppState<'_>, settings: Settings) -> Result<Settings> {
    let before = state.settings.get();
    let saved = state.settings.set(settings)?;
    if before.language != saved.language {
        i18n::set_current(saved.language.resolve());
        app_menu::refresh(&app, &state.library);
        if let (Some(tray), Ok(menu)) = (app.tray_by_id("main"), tray_menu(&app)) {
            let _ = tray.set_menu(Some(menu));
        }
        // Messages about files that could not be read were stored in the old language.
        state.index.mark_stale_errors()?;
        state.indexer.rescan();
    }
    if before.theme != saved.theme {
        native_theme::apply(&app, native_theme::parse(saved.theme));
    }
    if before.watch_folders != saved.watch_folders {
        state.indexer.rewatch();
    }
    if before.memory_mb != saved.memory_mb {
        state.engine.set_memory(saved.memory_bytes())?;
    }
    // Settings that change what is read from files: read them all again.
    let reading = |s: &Settings| (s.index_contents, s.max_index_mb, s.resolve_with_computer);
    let walking = |s: &Settings| (s.skip_folders.clone(), s.show_hidden_files);
    if reading(&before) != reading(&saved) {
        state.index.mark_stale()?;
    }
    if reading(&before) != reading(&saved) || walking(&before) != walking(&saved) {
        state.indexer.rescan();
    }
    let _ = app.emit("settings-changed", &saved);
    Ok(saved)
}

// --- Jobs ----------------------------------------------------------------

/// The folders whose jobs are tracked.
#[derive(Default)]
struct JobRoot(std::sync::Mutex<Vec<PathBuf>>);

/// What frds itself uses of the computer.
#[tauri::command]
async fn app_usage(state: AppState<'_>) -> Result<jobs::Usage> {
    let s = state.inner().clone();
    blocking(move || Ok(s.usage.lock().map_err(|e| Error::Other(e.to_string()))?.sample())).await
}

/// Free space on the drive of the project's first folder.
#[tauri::command]
async fn disk_space(state: AppState<'_>) -> Result<Option<jobs::DiskSpace>> {
    let folders = state.folders();
    blocking(move || Ok(folders.first().and_then(|f| jobs::disk_space(Path::new(f))))).await
}

fn describe_job(j: &jobs::Job) -> String {
    match &j.script {
        Some(s) => format!("{} {}", j.program, Path::new(s).file_name().unwrap_or_default().to_string_lossy()),
        None => j.program.clone(),
    }
}

/// Check for jobs every two seconds, sending `jobs` with the running ones and
/// a notification when one finishes.
fn track_jobs(app: tauri::AppHandle) {
    use tauri_plugin_notification::NotificationExt;
    std::thread::spawn(move || {
        let mut monitor = jobs::Monitor::default();
        let mut running: Vec<jobs::Job> = Vec::new();
        let mut last: Vec<PathBuf> = Vec::new();
        loop {
            let roots = app.state::<JobRoot>().0.lock().unwrap().clone();
            if roots != last {
                running.clear();
                last = roots.clone();
            }
            let mut now: Vec<jobs::Job> = roots.iter().flat_map(|r| monitor.jobs(r)).collect();
            now.sort_by_key(|j| j.pid);
            now.dedup_by_key(|j| j.pid);
            for j in jobs::finished(&running, &now) {
                let secs = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)
                    .saturating_sub(j.started);
                let body = t!("jobs.finished", job = describe_job(&j), minutes = secs / 60, seconds = secs % 60);
                let _ = app.emit("job-finished", (&j, &body));
                let _ = app.notification().builder().title("frds").body(&body).show();
            }
            if now != running {
                let _ = app.emit("jobs", &now);
                if let Some(tray) = app.tray_by_id("main") {
                    let tip = match now.len() {
                        0 => "frds".to_string(),
                        1 => t!("tray.runningOne", job = describe_job(&now[0])),
                        n => t!("tray.runningMany", count = n),
                    };
                    let _ = tray.set_tooltip(Some(tip));
                }
            }
            running = now;
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
    });
}

/// The tray icon's menu, in the current language.
fn tray_menu<R: tauri::Runtime, M: tauri::Manager<R>>(app: &M) -> tauri::Result<tauri::menu::Menu<R>> {
    use tauri::menu::{Menu, MenuItem};
    let show = MenuItem::with_id(app, "tray-show", t!("tray.show"), true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "tray-quit", t!("menu.quit"), true, None::<&str>)?;
    Menu::with_items(app, &[&show, &quit])
}

fn add_tray(app: &tauri::App) -> tauri::Result<()> {
    use tauri::tray::TrayIconBuilder;
    let menu = tray_menu(app)?;
    let mut tray = TrayIconBuilder::with_id("main").tooltip("frds").menu(&menu).on_menu_event(|app, event| match event.id.as_ref() {
        "tray-show" => {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.unminimize();
                let _ = w.show();
                let _ = w.set_focus();
            }
        }
        "tray-quit" => app.exit(0),
        _ => {}
    });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}

// --- Plugins ---------------------------------------------------------------

/// Where plugins come from, and the plugins found there.
struct PluginState {
    builtin: PathBuf,
    user: PathBuf,
    disabled_file: PathBuf,
    /// The frds Pro licence key, as entered.
    licence_file: PathBuf,
    found: std::sync::RwLock<Vec<plugins::Plugin>>,
}

impl PluginState {
    fn disabled(&self) -> std::collections::HashSet<String> {
        std::fs::read_to_string(&self.disabled_file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    /// The licence the saved key grants, or why it grants none; None without a key.
    fn licence(&self) -> Option<std::result::Result<licence::Licence, licence::Invalid>> {
        let text = std::fs::read_to_string(&self.licence_file).ok()?;
        Some(licence::verify(&text, &licence::accepted_keys(), licence::today()))
    }

    fn refresh(&self, app_version: &str) -> Vec<plugins::Plugin> {
        let pro = matches!(self.licence(), Some(Ok(_)));
        let found = plugins::discover(&self.builtin, &self.user, &self.disabled(), app_version, pro);
        *self.found.write().unwrap() = found.clone();
        found
    }
}

#[tauri::command]
fn list_plugins(app: tauri::AppHandle, state: tauri::State<'_, PluginState>) -> Vec<plugins::Plugin> {
    state.refresh(&app.package_info().version.to_string())
}

#[tauri::command]
fn set_plugin_enabled(state: tauri::State<'_, PluginState>, id: String, enabled: bool) -> Result<()> {
    let mut disabled = state.disabled();
    if enabled {
        disabled.remove(&id);
    } else {
        disabled.insert(id);
    }
    if let Some(dir) = state.disabled_file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&state.disabled_file, serde_json::to_string(&disabled).unwrap_or_default())?;
    Ok(())
}

#[tauri::command]
fn install_plugin(state: tauri::State<'_, PluginState>, from: PathBuf) -> Result<plugins::Manifest> {
    plugins::install(&from, &state.user)
}

#[tauri::command]
fn uninstall_plugin(state: tauri::State<'_, PluginState>, id: String) -> Result<()> {
    plugins::uninstall(&id, &state.user)
}

/// The frds Pro licence, as Settings shows it.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct LicenceStatus {
    licence: Option<licence::Licence>,
    /// Why the saved key grants no licence.
    problem: Option<String>,
}

fn licence_problem(e: licence::Invalid) -> String {
    match e {
        licence::Invalid::Malformed => t!("error.licence.malformed"),
        licence::Invalid::Signature => t!("error.licence.signature"),
        licence::Invalid::Expired(date) => t!("error.licence.expired", date = date),
    }
}

#[tauri::command]
fn licence_status(state: tauri::State<'_, PluginState>) -> LicenceStatus {
    match state.licence() {
        None => LicenceStatus { licence: None, problem: None },
        Some(Ok(l)) => LicenceStatus { licence: Some(l), problem: None },
        Some(Err(e)) => LicenceStatus { licence: None, problem: Some(licence_problem(e)) },
    }
}

/// Check a licence key and, if it is good, keep it.
#[tauri::command]
fn set_licence(app: tauri::AppHandle, state: tauri::State<'_, PluginState>, key: String) -> Result<licence::Licence> {
    let l = licence::verify(&key, &licence::accepted_keys(), licence::today()).map_err(|e| Error::Other(licence_problem(e)))?;
    if let Some(dir) = state.licence_file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&state.licence_file, key.trim())?;
    state.refresh(&app.package_info().version.to_string());
    Ok(l)
}

#[tauri::command]
fn remove_licence(app: tauri::AppHandle, state: tauri::State<'_, PluginState>) -> Result<()> {
    match std::fs::remove_file(&state.licence_file) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    state.refresh(&app.package_info().version.to_string());
    Ok(())
}

/// The folder user plugins go in, to show people where to put them.
#[tauri::command]
fn plugin_folder(state: tauri::State<'_, PluginState>) -> String {
    state.user.to_string_lossy().into_owned()
}

/// Serve plugin files at frds-plugin://localhost/<id>/<path>.
fn serve_plugin(app: &tauri::AppHandle, request: &tauri::http::Request<Vec<u8>>) -> tauri::http::Response<Vec<u8>> {
    let state = app.state::<PluginState>();
    let found = state.found.read().unwrap();
    let response = tauri::http::Response::builder().header("Access-Control-Allow-Origin", "*");
    match plugins::resolve(&found, request.uri().path()).and_then(|f| std::fs::read(&f).ok().map(|b| (f, b))) {
        Some((file, bytes)) => response.header("Content-Type", plugins::mime_of(&file)).body(bytes).unwrap_or_default(),
        None => response.status(404).body(Vec::new()).unwrap_or_default(),
    }
}

// --- Indexing reports -----------------------------------------------------

struct WindowReport(tauri::AppHandle);

impl indexer::Report for WindowReport {
    fn progress(&self, p: indexer::Progress) {
        let _ = self.0.emit("index-progress", p);
    }
    fn done(&self, d: indexer::Done) {
        let _ = self.0.emit("index-done", d);
    }
}

pub fn run() {
    let spill_dir = std::env::temp_dir().join("frds").join("duckdb");
    let engine = Arc::new(Engine::new(&spill_dir).expect("failed to start DuckDB"));
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri::plugin::Builder::<tauri::Wry>::new("stay-in-app").on_navigation(|_, url| stays_in_app(url)).build())
        .register_uri_scheme_protocol("frds-plugin", |ctx, request| serve_plugin(ctx.app_handle(), &request))
        .setup(move |app| {
            // FRDS_DATA_DIR keeps test runs away from a user's real data.
            let (data, local) = match std::env::var_os("FRDS_DATA_DIR") {
                Some(d) => (PathBuf::from(&d), PathBuf::from(d).join("local")),
                None => (app.path().app_data_dir()?, app.path().app_local_data_dir()?),
            };
            let library = Arc::new(Library::open(&data.join("library.sqlite"))?);
            let settings = Arc::new(settings::Store::open(&data.join("settings.json")));
            // The memory the person set aside for data, if not the quarter DuckDB starts with.
            if settings.get().memory_mb > 0 {
                let _ = engine.set_memory(settings.get().memory_bytes());
            }
            i18n::set_current(settings.get().language.resolve());
            let settings_theme = settings.get().theme;
            let index = Arc::new(Index::open(&local.join("index.sqlite"))?);
            index.prune(&library.all_folders()?)?;
            let notes = library.clone();
            let note_of = Box::new(move |p: &str| {
                notes.note(p).map(|n| format!("{} {}", n.tags.join(" "), n.note)).unwrap_or_default()
            });
            let indexer = indexer::Indexer::start(index.clone(), settings.clone(), note_of, Arc::new(WindowReport(app.handle().clone())));
            let ready = app.handle().clone();
            engine.stats_jobs.on_ready(Arc::new(move |path: &Path| {
                let _ = ready.emit("stats-ready", serde_json::json!({ "path": path }));
            }));
            let counted = app.handle().clone();
            engine.on_counted(Arc::new(move |path: &Path, rows: u64| {
                let _ = counted.emit("dataset-counted", serde_json::json!({ "path": path, "rows": rows }));
            }));
            let state = Arc::new(App { engine: engine.clone(), index, library: library.clone(), settings, indexer, project: Default::default(), agreed: Default::default(), usage: Default::default(), scans: Default::default() });
            app.manage(state);

            // Shipped plugins are app resources. Development builds read them
            // from the source tree, where `npm run build:plugins` puts them.
            let builtin = match std::env::var_os("FRDS_BUILTIN_PLUGINS") {
                Some(d) => PathBuf::from(d),
                None if cfg!(debug_assertions) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("plugins"),
                None => app.path().resource_dir()?.join("plugins"),
            };
            let plugins = PluginState { builtin, user: data.join("plugins"), disabled_file: data.join("plugins-disabled.json"), licence_file: data.join("licence.txt"), found: Default::default() };
            plugins.refresh(&app.package_info().version.to_string());
            app.manage(plugins);
            app.manage(Arc::new(pro::Checks::default()));

            app.manage(native_theme::Chosen::default());
            app_menu::install(app.handle(), &library)?;
            native_theme::apply(app.handle(), native_theme::parse(settings_theme));
            add_tray(app)?;
            track_jobs(app.handle().clone());
            Ok(())
        })
        .manage(JobRoot::default())
        .manage(Launches::default())
        .on_menu_event(|app, event| app_menu::handle(app, event.id.as_ref()))
        .invoke_handler(tauri::generate_handler![
            list_projects,
            create_project,
            rename_project,
            delete_project,
            open_project,
            close_project,
            last_project,
            save_tabs,
            add_folder,
            remove_folder,
            launch_target,
            list_dir,
            read_text,
            read_file_bytes,
            is_cloud_only,
            reveal_in_folder,
            open_with_default,
            open_dataset,
            read_rows,
            column_stats,
            value_counts,
            stop_work,
            dataset_columns,
            dataset_scan,
            dataset_scan_next,
            dataset_scan_close,
            pro_estimate,
            pro_check,
            pro_recheck,
            pro_check_stop,
            pro_check_close,
            close_dataset,
            view_dataset,
            run_query,
            dataset_meta,
            paper_info,
            index_summary,
            rescan,
            pause_indexing,
            search,
            dataset_links,
            script_links,
            project_graph,
            column_lineage,
            column_names,
            definitions,
            variable_uses,
            project_duplicates,
            path_variables,
            set_path_variable,
            get_note,
            set_note,
            list_tags,
            list_smart_folders,
            add_smart_folder,
            remove_smart_folder,
            get_settings,
            system_language,
            set_settings,
            disk_space,
            app_usage,
            list_plugins,
            set_plugin_enabled,
            install_plugin,
            uninstall_plugin,
            plugin_folder,
            licence_status,
            set_licence,
            remove_licence,
        ])
        .build(tauri::generate_context!())
        .expect("error while running frds")
        .run(on_run_event);
}

/// macOS sends files opened with frds (double-clicked in the Finder, or
/// dropped on its icon) as an event. The window asks for them with
/// `launch_target`, at start and on each `launch` event.
#[cfg(target_os = "macos")]
fn on_run_event(app: &tauri::AppHandle, event: tauri::RunEvent) {
    if let tauri::RunEvent::Opened { urls } = event {
        let paths: Vec<PathBuf> = urls.iter().filter_map(|u| u.to_file_path().ok()).collect();
        let n = paths.len();
        app.state::<Launches>().0.lock().unwrap().extend(paths);
        for _ in 0..n {
            let _ = app.emit("launch", ());
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn on_run_event(_: &tauri::AppHandle, _: tauri::RunEvent) {}

#[cfg(test)]
mod version_tests {
    /// The app's version lives in package.json (which tauri.conf.json reads);
    /// Cargo.toml must say the same.
    #[test]
    fn versions_agree() {
        let pkg = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../package.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&pkg).unwrap();
        assert_eq!(v["version"].as_str(), Some(env!("CARGO_PKG_VERSION")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_stays_in_the_app() {
        let ok = |u: &str| stays_in_app(&tauri::Url::parse(u).unwrap());
        assert!(ok("http://tauri.localhost/index.html"));
        assert!(ok("tauri://localhost/"));
        assert!(ok("http://frds-plugin.localhost/pdf/index.js"));
        assert!(!ok("https://example.com/"));
        assert!(!ok("http://tauri.localhost.example.com/"));
        assert!(!ok("file:///C:/Windows/"));
    }
}
