//! Projects: listing, making, opening and closing them, their tabs, and what the app was started with.

use crate::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct OpenedProject {
    project: Project,
    summary: Summary,
    /// The tabs it had open last time, as the window saved them.
    tabs: Option<String>,
}

#[tauri::command]
pub(crate) fn list_projects(state: AppState<'_>) -> Result<Vec<Project>> {
    state.library.projects()
}

#[tauri::command]
pub(crate) fn create_project(app: tauri::AppHandle, state: AppState<'_>, name: String) -> Result<Project> {
    let p = state.library.create_project(&name)?;
    app_menu::refresh(&app, &state.library);
    Ok(p)
}

#[tauri::command]
pub(crate) fn delete_project(app: tauri::AppHandle, state: AppState<'_>, id: i64) -> Result<()> {
    state.library.delete_project(id)?;
    state.index.prune(&state.library.all_folders()?)?;
    app_menu::refresh(&app, &state.library);
    Ok(())
}

/// Open a project: its folders are watched and indexed in the background.
#[tauri::command]
pub(crate) async fn open_project(app: tauri::AppHandle, state: AppState<'_>, id: i64) -> Result<OpenedProject> {
    let s = state.inner().clone();
    blocking(move || {
        // Other folders, other repositories.
        s.git.forget();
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
pub(crate) fn close_project(app: tauri::AppHandle, state: AppState<'_>) -> Result<()> {
    state.library.close_project()?;
    *state.project.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    app.state::<JobRoot>().0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    state.indexer.set_scope(state.index.scope(&[])?);
    app_menu::refresh(&app, &state.library);
    // What the project's work held, let go: datasets loaded, repositories opened, comparisons kept, and
    // Literature's reading and its model (the model's server stops; the choice is kept for next time).
    state.engine.close_all();
    state.git.close_all();
    if let Some(c) = app.try_state::<std::sync::Arc<crate::compare::Cache>>() {
        *c.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = crate::compare::Kept::default();
    }
    if let Some(r) = app.try_state::<std::sync::Arc<crate::literature::Reader>>() {
        r.set_model(None);
        if let Ok(k) = r.kept() {
            k.forget_rows();
        }
    }
    // Hand the freed memory back to the system now, not when the allocator gets round to it.
    // SAFETY: mi_collect only returns free pages to the system; it is safe to call at any time.
    unsafe { libmimalloc_sys::mi_collect(true) };
    Ok(())
}

/// The project that was open when frds last quit.
#[tauri::command]
pub(crate) fn last_project(state: AppState<'_>) -> Result<Option<i64>> {
    state.library.open_project_id()
}

/// Keep a project's open tabs, to open them again next time.
#[tauri::command]
pub(crate) fn save_tabs(state: AppState<'_>, project: i64, tabs: String) -> Result<()> {
    state.library.save_tabs(project, &tabs)
}

#[tauri::command]
pub(crate) async fn add_folder(app: tauri::AppHandle, state: AppState<'_>, project: i64, path: PathBuf) -> Result<Project> {
    let s = state.inner().clone();
    blocking(move || {
        // Other folders, other repositories.
        s.git.forget();
        let p = s.library.add_folder(project, &path)?;
        s.index.prune(&s.library.all_folders()?)?;
        if *s.project.lock().unwrap_or_else(std::sync::PoisonError::into_inner) == Some(project) {
            s.activate(&app, &p)?;
        }
        Ok(p)
    })
    .await
}

#[tauri::command]
pub(crate) async fn remove_folder(app: tauri::AppHandle, state: AppState<'_>, project: i64, path: String) -> Result<Project> {
    let s = state.inner().clone();
    blocking(move || {
        // Other folders, other repositories.
        s.git.forget();
        let p = s.library.remove_folder(project, &path)?;
        s.index.prune(&s.library.all_folders()?)?;
        if *s.project.lock().unwrap_or_else(std::sync::PoisonError::into_inner) == Some(project) {
            s.activate(&app, &p)?;
        }
        Ok(p)
    })
    .await
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LaunchTarget {
    project: Project,
    file: Option<String>,
}

/// Files the system hands to frds. Windows passes them on the command line;
/// macOS sends them as events, also to a running frds.
#[derive(Default)]
pub(crate) struct Launches(pub(crate) std::sync::Mutex<std::collections::VecDeque<PathBuf>>);

/// A file opened from the Finder, else a folder or file passed on the
/// command line (e.g. "Open with frds"): opens the project that contains it,
/// or makes one for its folder.
#[tauri::command]
pub(crate) fn launch_target(state: AppState<'_>, launches: tauri::State<'_, Launches>) -> Result<Option<LaunchTarget>> {
    let opened = launches.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front();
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
