//! The index: scanning, search, and how scripts and data link.

use crate::*;

#[tauri::command]
pub(crate) fn rescan(state: AppState<'_>) {
    // A repository made or removed since is found again.
    state.git.forget();
    state.indexer.rescan();
}

#[tauri::command]
pub(crate) fn pause_indexing(state: AppState<'_>, paused: bool) {
    state.indexer.set_paused(paused);
}

#[tauri::command]
pub(crate) async fn search(state: AppState<'_>, query: String, refine: Option<String>, limit: Option<usize>) -> Result<SearchResult> {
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
pub(crate) async fn dataset_links(state: AppState<'_>, path: PathBuf) -> Result<DatasetLinks> {
    let s = state.inner().clone();
    blocking(move || s.index.dataset_links(&s.indexer.scope(), &path)).await
}

#[tauri::command]
pub(crate) async fn script_links(state: AppState<'_>, path: PathBuf) -> Result<ScriptLinks> {
    let s = state.inner().clone();
    blocking(move || s.index.script_links(&s.indexer.scope(), &path)).await
}

#[tauri::command]
pub(crate) async fn project_graph(state: AppState<'_>) -> Result<ProjectGraph> {
    let s = state.inner().clone();
    blocking(move || s.index.graph(&s.indexer.scope())).await
}

#[tauri::command]
pub(crate) async fn column_lineage(state: AppState<'_>, name: String) -> Result<ColumnLineage> {
    let s = state.inner().clone();
    blocking(move || s.index.column_lineage(&s.indexer.scope(), &name)).await
}

#[tauri::command]
pub(crate) async fn definitions(state: AppState<'_>, name: String, from: Option<PathBuf>, line: Option<u32>) -> Result<Vec<DefSite>> {
    let s = state.inner().clone();
    blocking(move || s.index.definitions(&s.indexer.scope(), &name, from.as_deref(), line)).await
}

#[tauri::command]
pub(crate) async fn column_names(state: AppState<'_>, prefix: String) -> Result<Vec<String>> {
    let s = state.inner().clone();
    blocking(move || s.index.column_names(&s.indexer.scope(), &prefix, 20)).await
}

#[tauri::command]
pub(crate) async fn variable_uses(state: AppState<'_>, name: String, dataset: Option<PathBuf>) -> Result<Vec<VariableUse>> {
    let s = state.inner().clone();
    blocking(move || s.index.variable_uses(&s.indexer.scope(), &name, dataset.as_deref())).await
}

#[tauri::command]
pub(crate) async fn project_duplicates(state: AppState<'_>) -> Result<Duplicates> {
    let s = state.inner().clone();
    blocking(move || s.index.duplicates(&s.indexer.scope())).await
}

/// The project as a replication manifest, in Markdown. With a frds Pro
/// licence, each dataset's source database is named where Literature's
/// catalogue can tell it from the path and columns.
#[tauri::command]
pub(crate) async fn replication_manifest(state: AppState<'_>, plugins: tauri::State<'_, PluginState>) -> Result<String> {
    let pro = crate::commands::data::licensed(&plugins).is_ok();
    let s = state.inner().clone();
    blocking(move || {
        let source = move |path: &str, columns: &[String]| -> Option<String> {
            if !pro {
                return None;
            }
            frds_pro_literature::datasets::identify(path, columns).into_iter().next().map(|i| match i.table_name {
                Some(t) => format!("{} ({t})", i.name),
                None => i.name,
            })
        };
        crate::manifest::render(&s.index, &s.indexer.scope(), &source)
    })
    .await
}

/// Read the contents of a bulk folder's files too, or stop: its files are read again, on
/// every core, by the scan this starts.
#[tauri::command]
pub(crate) async fn index_bulk_folder(state: AppState<'_>, path: String, contents: bool) -> Result<()> {
    let s = state.inner().clone();
    blocking(move || {
        let mut settings = s.settings.get();
        let key = crate::store::path_key_of(&path);
        settings.bulk_indexed.retain(|b| crate::store::path_key_of(b) != key);
        if contents {
            settings.bulk_indexed.push(path.clone());
        }
        s.settings.set(settings)?;
        s.index.forget_under(std::path::Path::new(&path))?;
        s.indexer.rescan();
        Ok(())
    })
    .await
}
