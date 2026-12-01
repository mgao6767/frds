mod engine;
mod error;
mod files;
mod find;
mod index;
mod jobs;
mod links;
mod meta;
mod papers;
mod plugins;
mod rows;
mod watch;

use std::path::PathBuf;
use std::sync::Arc;

use engine::{ColumnStats, DatasetInfo, Engine};
use error::{Error, Result};
use files::{Entry, TextPreview};
use index::{DatasetHit, DatasetLinks, Index, IndexSummary, ProjectGraph, ScriptLinks};
use meta::DataMeta;
use tauri::{Emitter, Manager};

type State<'a> = tauri::State<'a, Arc<Engine>>;
type IndexState<'a> = tauri::State<'a, Arc<Index>>;

/// Run blocking work off the main thread so the window stays responsive.
async fn blocking<T, F>(f: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(f)
        .await
        .map_err(|e| Error::Other(e.to_string()))?
}

#[derive(serde::Serialize)]
struct LaunchTarget {
    root: String,
    file: Option<Entry>,
}

/// A folder or file passed on the command line, e.g. `frds ~/projects/thesis`.
#[tauri::command]
fn launch_target() -> Option<LaunchTarget> {
    let arg = std::env::args_os().skip(1).find(|a| !a.to_string_lossy().starts_with('-'))?;
    let path = std::fs::canonicalize(PathBuf::from(arg)).ok()?;
    let path = files::strip_verbatim(path);
    if path.is_dir() {
        return Some(LaunchTarget { root: path.to_string_lossy().into_owned(), file: None });
    }
    let parent = path.parent()?;
    let file = files::list_dir(parent).ok()?.into_iter().find(|e| PathBuf::from(&e.path) == path);
    let root = files::project_root(parent).unwrap_or(parent);
    Some(LaunchTarget { root: root.to_string_lossy().into_owned(), file })
}

#[tauri::command]
async fn list_dir(path: PathBuf) -> Result<Vec<Entry>> {
    blocking(move || files::list_dir(&path)).await
}

#[tauri::command]
async fn read_text(path: PathBuf, max_bytes: Option<usize>) -> Result<TextPreview> {
    blocking(move || files::read_text(&path, max_bytes.unwrap_or(512 * 1024))).await
}

#[tauri::command]
async fn open_dataset(state: State<'_>, path: PathBuf) -> Result<DatasetInfo> {
    let engine = state.inner().clone();
    blocking(move || engine.open(&path)).await
}

#[tauri::command]
async fn read_rows(state: State<'_>, path: PathBuf, offset: u64, limit: u64) -> Result<Vec<Vec<Option<String>>>> {
    let engine = state.inner().clone();
    blocking(move || engine.rows(&path, offset, limit.min(10_000))).await
}

#[tauri::command]
async fn column_stats(state: State<'_>, path: PathBuf) -> Result<Vec<ColumnStats>> {
    let engine = state.inner().clone();
    blocking(move || engine.stats(&path)).await
}

#[derive(Clone, serde::Serialize)]
struct IndexProgress {
    root: String,
    done: u64,
    total: u64,
}

/// Index every dataset under `root`, reading only files that changed since last time.
#[tauri::command]
async fn index_folder(app: tauri::AppHandle, index: IndexState<'_>, root: PathBuf) -> Result<IndexSummary> {
    let index = index.inner().clone();
    blocking(move || {
        let name = root.to_string_lossy().into_owned();
        index.update(&root, |done, total| {
            let _ = app.emit("index-progress", IndexProgress { root: name.clone(), done, total });
        })
    })
    .await
}

#[tauri::command]
async fn search_variables(index: IndexState<'_>, root: PathBuf, query: String) -> Result<Vec<DatasetHit>> {
    let index = index.inner().clone();
    blocking(move || index.search(&root, &query, 500)).await
}

/// The scripts that read and write a dataset.
#[tauri::command]
async fn dataset_links(index: IndexState<'_>, root: PathBuf, path: PathBuf) -> Result<DatasetLinks> {
    let index = index.inner().clone();
    blocking(move || index.dataset_links(&root, &path)).await
}

#[derive(Clone, serde::Serialize)]
struct FolderChanged {
    root: String,
    changed: Vec<String>,
    summary: IndexSummary,
}

/// Keep the index of `root` current as files change, sending `folder-changed`
/// after each update. Watching a new folder stops watching the last one.
#[tauri::command]
async fn watch_folder(
    app: tauri::AppHandle,
    index: IndexState<'_>,
    watcher: tauri::State<'_, watch::FolderWatch>,
    root: PathBuf,
) -> Result<()> {
    let index = index.inner().clone();
    *app.state::<JobRoot>().0.lock().unwrap() = Some(root.clone());
    watcher.watch(root, index, move |root, changed, summary| {
        let root = root.to_string_lossy().into_owned();
        let _ = app.emit("folder-changed", FolderChanged { root, changed, summary });
    })
}

/// Files matching a query of variable names and `tag:`, `reads:`, `writes:`
/// and `text:` terms.
#[tauri::command]
async fn find_files(index: IndexState<'_>, root: PathBuf, query: String) -> Result<Vec<find::FileHit>> {
    let index = index.inner().clone();
    blocking(move || index.find(&root, &query, 500)).await
}

/// Script lines that mention a variable.
#[tauri::command]
async fn variable_uses(
    index: IndexState<'_>,
    root: PathBuf,
    name: String,
    dataset: Option<PathBuf>,
) -> Result<Vec<find::VariableUse>> {
    let index = index.inner().clone();
    blocking(move || index.variable_uses(&root, &name, dataset.as_deref())).await
}

/// A paper's title, authors, journal, year and DOI.
#[tauri::command]
async fn paper_info(index: IndexState<'_>, path: PathBuf) -> Result<papers::Paper> {
    let index = index.inner().clone();
    blocking(move || match index.paper(&path)? {
        Some(p) => Ok(p),
        None => papers::read(&path),
    })
    .await
}

/// Datasets saved twice and variables under different names.
#[tauri::command]
async fn project_duplicates(index: IndexState<'_>, root: PathBuf) -> Result<find::Duplicates> {
    let index = index.inner().clone();
    blocking(move || index.duplicates(&root)).await
}

#[tauri::command]
async fn get_note(index: IndexState<'_>, path: PathBuf) -> Result<find::Note> {
    let index = index.inner().clone();
    blocking(move || index.note(&path)).await
}

#[tauri::command]
async fn set_note(index: IndexState<'_>, path: PathBuf, note: find::Note) -> Result<find::Note> {
    let index = index.inner().clone();
    blocking(move || index.set_note(&path, &note)).await
}

#[tauri::command]
async fn list_tags(index: IndexState<'_>, root: PathBuf) -> Result<Vec<(String, u64)>> {
    let index = index.inner().clone();
    blocking(move || index.tags(&root)).await
}

#[tauri::command]
async fn list_smart_folders(index: IndexState<'_>, root: PathBuf) -> Result<Vec<find::SmartFolder>> {
    let index = index.inner().clone();
    blocking(move || index.smart_folders(&root)).await
}

#[tauri::command]
async fn add_smart_folder(index: IndexState<'_>, root: PathBuf, name: String, query: String) -> Result<find::SmartFolder> {
    let index = index.inner().clone();
    blocking(move || index.add_smart_folder(&root, &name, &query)).await
}

#[tauri::command]
async fn remove_smart_folder(index: IndexState<'_>, id: i64) -> Result<()> {
    let index = index.inner().clone();
    blocking(move || index.remove_smart_folder(id)).await
}

/// Run a SQL query over the files of a project.
#[tauri::command]
async fn run_query(state: State<'_>, root: PathBuf, sql: String) -> Result<DatasetInfo> {
    let engine = state.inner().clone();
    blocking(move || engine.query(&root, &sql)).await
}

/// The rows of an open file that match a filter, optionally sorted.
#[tauri::command]
async fn view_dataset(
    state: State<'_>,
    path: PathBuf,
    filter: Option<String>,
    sort: Option<String>,
    descending: bool,
) -> Result<DatasetInfo> {
    let engine = state.inner().clone();
    blocking(move || engine.view(&path, filter.as_deref(), sort.as_deref().map(|c| (c, descending)))).await
}

/// How data flows between the scripts and files of a project.
#[tauri::command]
async fn project_graph(index: IndexState<'_>, root: PathBuf) -> Result<ProjectGraph> {
    let index = index.inner().clone();
    blocking(move || index.graph(&root)).await
}

/// The files a script reads and writes.
#[tauri::command]
async fn script_links(index: IndexState<'_>, root: PathBuf, path: PathBuf) -> Result<ScriptLinks> {
    let index = index.inner().clone();
    blocking(move || index.script_links(&root, &path)).await
}

#[derive(serde::Serialize)]
struct DatasetMeta {
    #[serde(flatten)]
    meta: DataMeta,
    error: Option<String>,
}

/// A dataset's variables, from the index when it is current or else from the file.
#[tauri::command]
async fn dataset_meta(index: IndexState<'_>, path: PathBuf) -> Result<DatasetMeta> {
    let index = index.inner().clone();
    blocking(move || match meta::read(&path, &engine::offline_connection()?) {
        Ok(meta) => Ok(DatasetMeta { meta, error: None }),
        Err(e) => match index.dataset(&path)? {
            Some((meta, _)) if !meta.variables.is_empty() => Ok(DatasetMeta { meta, error: Some(e.to_string()) }),
            _ => Err(e),
        },
    })
    .await
}

/// The most common values of a column, with counts.
#[tauri::command]
async fn value_counts(state: State<'_>, path: PathBuf, column: String) -> Result<Vec<(Option<String>, u64)>> {
    let engine = state.inner().clone();
    blocking(move || engine.value_counts(&path, &column, 20)).await
}

#[tauri::command]
async fn close_dataset(state: State<'_>, path: PathBuf) -> Result<()> {
    let engine = state.inner().clone();
    blocking(move || engine.close(&path)).await
}

/// The folder whose jobs are being tracked.
#[derive(Default)]
struct JobRoot(std::sync::Mutex<Option<PathBuf>>);

#[tauri::command]
async fn disk_space(root: PathBuf) -> Result<Option<jobs::DiskSpace>> {
    blocking(move || Ok(jobs::disk_space(&root))).await
}

fn describe_job(j: &jobs::Job) -> String {
    match &j.script {
        Some(s) => format!("{} {}", j.program, std::path::Path::new(s).file_name().unwrap_or_default().to_string_lossy()),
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
        let mut last_root: Option<PathBuf> = None;
        loop {
            let root = app.state::<JobRoot>().0.lock().unwrap().clone();
            if root != last_root {
                running.clear();
                last_root = root.clone();
            }
            if let Some(root) = root {
                let now = monitor.jobs(&root);
                for j in jobs::finished(&running, &now) {
                    let secs = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0)
                        .saturating_sub(j.started);
                    let body = format!("{} finished after {}m {}s", describe_job(&j), secs / 60, secs % 60);
                    let _ = app.emit("job-finished", (&j, &body));
                    let _ = app.notification().builder().title("frds").body(&body).show();
                }
                if now != running {
                    let _ = app.emit("jobs", &now);
                    if let Some(tray) = app.tray_by_id("main") {
                        let tip = match now.len() {
                            0 => "frds".to_string(),
                            1 => format!("frds: {} running", describe_job(&now[0])),
                            n => format!("frds: {n} jobs running"),
                        };
                        let _ = tray.set_tooltip(Some(tip));
                    }
                }
                running = now;
            }
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
    });
}

fn add_tray(app: &tauri::App) -> tauri::Result<()> {
    use tauri::menu::{Menu, MenuItem};
    use tauri::tray::TrayIconBuilder;
    let show = MenuItem::with_id(app, "show", "Show frds", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &quit])?;
    let mut tray = TrayIconBuilder::with_id("main").tooltip("frds").menu(&menu).on_menu_event(|app, event| {
        match event.id.as_ref() {
            "show" => {
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.unminimize();
                    let _ = w.show();
                    let _ = w.set_focus();
                }
            }
            "quit" => app.exit(0),
            _ => {}
        }
    });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}

/// Where plugins come from, and the plugins found there.
struct PluginState {
    builtin: PathBuf,
    user: PathBuf,
    disabled_file: PathBuf,
    found: std::sync::RwLock<Vec<plugins::Plugin>>,
}

impl PluginState {
    fn disabled(&self) -> std::collections::HashSet<String> {
        std::fs::read_to_string(&self.disabled_file)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    fn refresh(&self, app_version: &str) -> Vec<plugins::Plugin> {
        let found = plugins::discover(&self.builtin, &self.user, &self.disabled(), app_version);
        *self.found.write().unwrap() = found.clone();
        found
    }
}

/// Every plugin, shipped and user-installed, with the copy that is used.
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

/// Install a plugin by copying its folder into the user plugin folder.
#[tauri::command]
fn install_plugin(state: tauri::State<'_, PluginState>, from: PathBuf) -> Result<plugins::Manifest> {
    plugins::install(&from, &state.user)
}

#[tauri::command]
fn uninstall_plugin(state: tauri::State<'_, PluginState>, id: String) -> Result<()> {
    plugins::uninstall(&id, &state.user)
}

/// A file's bytes, for viewers that render them (PDF, images).
#[tauri::command]
async fn read_file_bytes(path: PathBuf) -> Result<tauri::ipc::Response> {
    blocking(move || Ok(tauri::ipc::Response::new(std::fs::read(&path)?))).await
}

/// Serve plugin files at frds-plugin://localhost/<id>/<path>.
fn serve_plugin(app: &tauri::AppHandle, request: &tauri::http::Request<Vec<u8>>) -> tauri::http::Response<Vec<u8>> {
    let state = app.state::<PluginState>();
    let found = state.found.read().unwrap();
    let response = tauri::http::Response::builder().header("Access-Control-Allow-Origin", "*");
    match plugins::resolve(&found, request.uri().path()).and_then(|f| std::fs::read(&f).ok().map(|b| (f, b))) {
        Some((file, bytes)) => response
            .header("Content-Type", plugins::mime_of(&file))
            .body(bytes)
            .unwrap_or_default(),
        None => response.status(404).body(Vec::new()).unwrap_or_default(),
    }
}

pub fn run() {
    let spill_dir = std::env::temp_dir().join("frds").join("duckdb");
    let engine = Arc::new(Engine::new(&spill_dir).expect("failed to start DuckDB"));
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .register_uri_scheme_protocol("frds-plugin", |ctx, request| serve_plugin(ctx.app_handle(), &request))
        .setup(|app| {
            // FRDS_DATA_DIR keeps test runs away from a user's real data.
            let dir = match std::env::var_os("FRDS_DATA_DIR") {
                Some(d) => PathBuf::from(d),
                None => app.path().app_data_dir()?,
            };
            let index = Index::open(&dir.join("index.sqlite"))?;
            app.manage(Arc::new(index));
            // Shipped plugins are app resources. Development builds read them
            // from the source tree, where `npm run build:plugins` puts them.
            let builtin = match std::env::var_os("FRDS_BUILTIN_PLUGINS") {
                Some(d) => PathBuf::from(d),
                None if cfg!(debug_assertions) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("plugins"),
                None => app.path().resource_dir()?.join("plugins"),
            };
            let plugins = PluginState {
                builtin,
                user: dir.join("plugins"),
                disabled_file: dir.join("plugins-disabled.json"),
                found: Default::default(),
            };
            plugins.refresh(&app.package_info().version.to_string());
            app.manage(plugins);
            add_tray(app)?;
            track_jobs(app.handle().clone());
            Ok(())
        })
        .manage(JobRoot::default())
        .manage(engine)
        .manage(watch::FolderWatch::default())
        .invoke_handler(tauri::generate_handler![
            launch_target,
            list_plugins,
            set_plugin_enabled,
            install_plugin,
            uninstall_plugin,
            read_file_bytes,
            list_dir,
            read_text,
            open_dataset,
            read_rows,
            column_stats,
            value_counts,
            close_dataset,
            index_folder,
            search_variables,
            dataset_meta,
            dataset_links,
            script_links,
            project_graph,
            run_query,
            view_dataset,
            watch_folder,
            find_files,
            get_note,
            set_note,
            list_tags,
            list_smart_folders,
            add_smart_folder,
            remove_smart_folder,
            disk_space,
            variable_uses,
            project_duplicates,
            paper_info
        ])
        .run(tauri::generate_context!())
        .expect("error while running frds");
}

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
