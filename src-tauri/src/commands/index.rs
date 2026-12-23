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
    blocking(move || s.index.graph_as(&s.indexer.scope(), &s.current().map(|id| s.marks.taken_back(id)).unwrap_or_default())).await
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

/// Files of the Timeline at most; the newest are kept.
const TIMELINE_FILES: usize = 50_000;
/// Commits of each repository on the Timeline at most.
const TIMELINE_COMMITS: usize = 300;

/// A commit on the Timeline, with the folder of its repository.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RepoCommit {
    repo: String,
    #[serde(flatten)]
    commit: crate::git::Commit,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Timeline {
    files: Vec<crate::store::TimedFile>,
    /// Files in bulk folders, or beyond the most shown.
    left_out: u64,
    commits: Vec<RepoCommit>,
}

/// The project's files by when they last changed, and its repositories' recent commits.
#[tauri::command]
pub(crate) async fn timeline(state: AppState<'_>) -> Result<Timeline> {
    let s = state.inner().clone();
    blocking(move || {
        let scope = s.indexer.scope();
        let (mut files, left_out) = s.index.timed_files(&scope, TIMELINE_FILES)?;
        let roles = s.roles.get(&s.index, &scope)?;
        let fixes = fixes(&s);
        for f in &mut files {
            f.role = roles.role_of(&f.path, &fixes);
        }
        let paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
        let mut commits = Vec::new();
        for repo in s.git.of_project(&s.folders(), &paths) {
            let name = repo.work.to_string_lossy().to_string();
            for c in crate::git::recent_commits(&repo, TIMELINE_COMMITS).unwrap_or_default() {
                commits.push(RepoCommit { repo: name.clone(), commit: c });
            }
        }
        Ok(Timeline { files, left_out, commits })
    })
    .await
}

/// The roles the user gave the open project's files.
pub(crate) fn fixes(s: &App) -> std::collections::HashMap<String, String> {
    s.current().and_then(|p| s.library.file_roles(p)).unwrap_or_default()
}

/// How many of the project's files have each role.
#[tauri::command]
pub(crate) async fn file_role_counts(state: AppState<'_>) -> Result<crate::roles::RoleCounts> {
    let s = state.inner().clone();
    blocking(move || {
        let roles = s.roles.get(&s.index, &s.indexer.scope())?;
        Ok(crate::roles::counts(&roles, &fixes(&s)))
    })
    .await
}

/// One page of the files with a role, of one type if asked, sorted and filtered.
#[tauri::command]
pub(crate) async fn file_role_page(state: AppState<'_>, query: crate::roles::PageQuery) -> Result<crate::roles::RolePage> {
    let s = state.inner().clone();
    blocking(move || {
        let roles = s.roles.get(&s.index, &s.indexer.scope())?;
        Ok(crate::roles::page(&roles, &fixes(&s), &query))
    })
    .await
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
pub(crate) async fn index_bulk_folder(app: tauri::AppHandle, state: AppState<'_>, path: String, contents: bool) -> Result<()> {
    use tauri::Emitter;
    let s = state.inner().clone();
    blocking(move || {
        let mut settings = s.settings.get();
        let key = crate::store::path_key_of(&path);
        settings.bulk_indexed.retain(|b| crate::store::path_key_of(b) != key);
        if contents {
            settings.bulk_indexed.push(path.clone());
        }
        // The window keeps the settings it read and saves them whole: told of this one, its next save keeps it.
        let saved = s.settings.set(settings)?;
        let _ = app.emit("settings-changed", &saved);
        s.index.forget_under(std::path::Path::new(&path))?;
        s.indexer.rescan();
        Ok(())
    })
    .await
}

/// The open project's mark and what changed since, and whether a mark is being taken now.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct MarkState {
    marking: bool,
    changes: Option<crate::marks::Changes>,
}

#[tauri::command]
pub(crate) async fn mark_changes(state: AppState<'_>) -> Result<MarkState> {
    let s = state.inner().clone();
    blocking(move || {
        let id = s.current()?;
        let changes = changes_by_role(&s, id)?;
        Ok(MarkState { marking: s.marks.busy(id), changes })
    })
    .await
}

/// Mark the open project as it is now, replacing its last mark; `mark-done` says when it is taken.
#[tauri::command]
pub(crate) fn mark_now(app: tauri::AppHandle, state: AppState<'_>) -> Result<()> {
    let id = state.current()?;
    mark_in_background(app, state.inner().clone(), id, String::new(), false);
    Ok(())
}

/// Stop reading the open project's datasets for its mark; those not read yet are left.
#[tauri::command]
pub(crate) async fn mark_stop(state: AppState<'_>) -> Result<()> {
    let s = state.inner().clone();
    blocking(move || s.marks.stop_reading(s.current()?)).await
}

/// Take a mark of a project once its folders have been read, off the window's thread. `only_if_still`: only if
/// it has no mark or nothing has changed since its mark (an agent connecting must not replace a mark whose changes
/// the person has not looked at).
pub(crate) fn mark_in_background(app: tauri::AppHandle, s: Arc<App>, id: i64, why: String, only_if_still: bool) {
    std::thread::spawn(move || {
        // A mark of a project not yet read whole would take most files as added later.
        let start = std::time::Instant::now();
        while !(s.indexer.idle() && s.index.scanned(&s.indexer.scope()).unwrap_or(false)) {
            if start.elapsed() > std::time::Duration::from_secs(30 * 60) || s.current().ok() != Some(id) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
        }
        if s.current().ok() != Some(id) {
            return;
        }
        let scope = s.indexer.scope();
        if only_if_still {
            match s.marks.changes(id, &s.index, &scope, false) {
                Ok(Some(c)) if !c.changes.is_empty() => return,
                Err(_) => return,
                // Nothing changed since the mark: it is the project as it is, said to be taken now.
                Ok(Some(_)) => {
                    let error = s.marks.touch(id, &why).err().map(|e| e.to_string());
                    let _ = app.emit("mark-done", serde_json::json!({ "project": id, "error": error }));
                    return;
                }
                Ok(None) => {}
            }
        }
        let _ = app.emit("mark-started", serde_json::json!({ "project": id }));
        let done = s.marks.take(id, &s.index, &scope, &scope.paths(), &why);
        let error = done.err().map(|e| e.to_string());
        let _ = app.emit("mark-done", serde_json::json!({ "project": id, "error": error }));
    });
}

/// The changes since the project's mark, each file in the group its role gives it, as the Timeline's lanes: scripts,
/// data, outputs, documents (a file the index no longer has, as its name says).
pub(crate) fn changes_by_role(s: &App, project: i64) -> Result<Option<crate::marks::Changes>> {
    let scope = s.indexer.scope();
    let Some(mut ch) = s.marks.changes(project, &s.index, &scope, true)? else { return Ok(None) };
    let roles = s.roles.get(&s.index, &scope)?;
    let fixes = fixes(s);
    use crate::roles::FileRole;
    for c in ch.changes.iter_mut().filter(|c| c.group != "stale") {
        c.group = match roles.role_of(&c.path, &fixes) {
            Some(FileRole::Script) => "scripts",
            Some(FileRole::Raw | FileRole::Derived) => "data",
            Some(FileRole::Output) => "outputs",
            Some(FileRole::Document) => "documents",
            Some(FileRole::Other) => "other",
            None => c.group,
        };
    }
    Ok(Some(ch))
}
