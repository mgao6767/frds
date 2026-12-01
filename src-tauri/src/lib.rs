mod edit;
mod engine;
mod error;
mod files;
mod find;
mod index;
mod jobs;
mod links;
mod meta;
mod papers;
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

type EditorState<'a> = tauri::State<'a, Arc<edit::Editor>>;

/// Start editing an open file in a working copy.
#[tauri::command]
async fn begin_edit(state: State<'_>, editor: EditorState<'_>, path: PathBuf) -> Result<edit::EditState> {
    let (engine, editor) = (state.inner().clone(), editor.inner().clone());
    blocking(move || editor.begin(&engine, &path)).await
}

#[tauri::command]
async fn apply_edit(state: State<'_>, editor: EditorState<'_>, key: String, edit: edit::EditRequest) -> Result<edit::EditState> {
    let (engine, editor) = (state.inner().clone(), editor.inner().clone());
    blocking(move || editor.apply(&engine, &key, edit)).await
}

#[tauri::command]
async fn undo_edit(state: State<'_>, editor: EditorState<'_>, key: String) -> Result<edit::EditState> {
    let (engine, editor) = (state.inner().clone(), editor.inner().clone());
    blocking(move || editor.undo(&engine, &key)).await
}

#[tauri::command]
async fn redo_edit(state: State<'_>, editor: EditorState<'_>, key: String) -> Result<edit::EditState> {
    let (engine, editor) = (state.inner().clone(), editor.inner().clone());
    blocking(move || editor.redo(&engine, &key)).await
}

/// Write the edits to the original file, or to `target` to export them.
#[tauri::command]
async fn save_edit(state: State<'_>, editor: EditorState<'_>, key: String, target: Option<PathBuf>) -> Result<String> {
    let (engine, editor) = (state.inner().clone(), editor.inner().clone());
    blocking(move || editor.save(&engine, &key, target.as_deref()).map(|p| p.to_string_lossy().into_owned())).await
}

#[tauri::command]
async fn discard_edit(state: State<'_>, editor: EditorState<'_>, key: String) -> Result<()> {
    let (engine, editor) = (state.inner().clone(), editor.inner().clone());
    blocking(move || editor.discard(&engine, &key)).await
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

pub fn run() {
    let spill_dir = std::env::temp_dir().join("frds").join("duckdb");
    let engine = Arc::new(Engine::new(&spill_dir).expect("failed to start DuckDB"));
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .setup(|app| {
            let dir = app.path().app_data_dir()?;
            let index = Index::open(&dir.join("index.sqlite"))?;
            app.manage(Arc::new(index));
            add_tray(app)?;
            track_jobs(app.handle().clone());
            Ok(())
        })
        .manage(JobRoot::default())
        .manage(Arc::new(edit::Editor::default()))
        .manage(engine)
        .manage(watch::FolderWatch::default())
        .invoke_handler(tauri::generate_handler![
            launch_target,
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
            begin_edit,
            apply_edit,
            undo_edit,
            redo_edit,
            save_edit,
            discard_edit,
            variable_uses,
            project_duplicates,
            paper_info
        ])
        .run(tauri::generate_context!())
        .expect("error while running frds");
}
