mod engine;
mod error;
mod files;

use std::path::PathBuf;
use std::sync::Arc;

use engine::{ColumnStats, DatasetInfo, Engine};
use error::{Error, Result};
use files::{Entry, TextPreview};

type State<'a> = tauri::State<'a, Arc<Engine>>;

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
    Some(LaunchTarget { root: parent.to_string_lossy().into_owned(), file })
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

#[tauri::command]
async fn close_dataset(state: State<'_>, path: PathBuf) -> Result<()> {
    let engine = state.inner().clone();
    blocking(move || engine.close(&path)).await
}

pub fn run() {
    let spill_dir = std::env::temp_dir().join("frds").join("duckdb");
    let engine = Arc::new(Engine::new(&spill_dir).expect("failed to start DuckDB"));
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(engine)
        .invoke_handler(tauri::generate_handler![
            launch_target,
            list_dir,
            read_text,
            open_dataset,
            read_rows,
            column_stats,
            close_dataset
        ])
        .run(tauri::generate_context!())
        .expect("error while running frds");
}
