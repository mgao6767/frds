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
pub(crate) async fn delete_project(app: tauri::AppHandle, state: AppState<'_>, id: i64) -> Result<()> {
    let state = state.inner().clone();
    // Off the window's thread: the index may be busy taking in a folder.
    blocking(move || {
        state.library.delete_project(id)?;
        state.marks.forget(id);
        state.index.prune(&state.library.indexed_folders()?)?;
        app_menu::refresh(&app, &state.library);
        Ok(())
    })
    .await
}

/// Open a project: its folders are watched and indexed in the background.
#[tauri::command]
pub(crate) async fn open_project(app: tauri::AppHandle, state: AppState<'_>, id: i64) -> Result<OpenedProject> {
    let s = state.inner().clone();
    blocking(move || {
        // Other folders, other repositories.
        crate::trace::mark("open_project begins");
        s.git.forget();
        let project = s.library.project(id)?;
        s.library.touch_project(id)?;
        s.activate(&app, &project)?;
        crate::trace::mark("open_project: activated");
        // The menu's recent projects follow, off the way of the answer (rebuilding the menu takes a while).
        let (menu_app, library) = (app.clone(), s.library.clone());
        std::thread::spawn(move || app_menu::refresh(&menu_app, &library));
        let summary = s.index.summary(&s.indexer.scope())?;
        let tabs = s.library.tabs(id)?;
        crate::trace::mark("open_project ends");
        Ok(OpenedProject { project, summary, tabs })
    })
    .await
}

/// Close the open project: its folders are no longer watched or indexed,
/// and frds starts on the welcome screen next time.
#[tauri::command]
pub(crate) async fn close_project(app: tauri::AppHandle, state: AppState<'_>) -> Result<()> {
    let state = state.inner().clone();
    // Off the window's thread: the index may be busy taking in a folder.
    blocking(move || {
        state.library.close_project()?;
        *state.project.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *state.alone.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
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
    })
    .await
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
        s.index.prune(&s.library.indexed_folders()?)?;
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
        s.index.prune(&s.library.indexed_folders()?)?;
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
    /// The project to open: the one holding the file, or one for a folder. None for a file
    /// outside every project, which opens on its own.
    project: Option<Project>,
    file: Option<String>,
}

/// Files the system hands to frds. Windows passes them on the command line;
/// macOS sends them as events, also to a running frds.
#[derive(Default)]
pub(crate) struct Launches(pub(crate) std::sync::Mutex<std::collections::VecDeque<PathBuf>>);

/// A path given on frds's command line, from the folder `cwd` it was given in: to this frds, or to one
/// started while this one runs, whose folder is not this one's.
pub(crate) fn launch_path(arg: &std::ffi::OsStr, cwd: &std::path::Path) -> PathBuf {
    // Explorer's "Open with frds" in a drive's root passes "C:\", whose \" Windows
    // reads as a quote: C:".
    let root = arg.to_string_lossy().strip_suffix('"').map(|a| format!("{a}\\"));
    cwd.join(root.map_or_else(|| PathBuf::from(arg), PathBuf::from))
}

/// A file opened from the Finder, else a folder or file passed on the
/// command line (e.g. "Open with frds"). A file in a project opens that
/// project; a file outside every project opens on its own, with no project
/// made or indexed for it; a folder opens the project that holds it, or one
/// made for it. A path that cannot be read still opens on its own, to say
/// so, rather than frds falling back on the last project.
#[tauri::command]
pub(crate) fn launch_target(state: AppState<'_>, launches: tauri::State<'_, Launches>) -> Result<Option<LaunchTarget>> {
    let opened = launches.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).pop_front();
    let arg = match opened {
        Some(p) => p,
        None => {
            let Some(arg) = std::env::args_os().skip(1).find(|a| !a.to_string_lossy().starts_with('-')) else { return Ok(None) };
            launch_path(&arg, &std::env::current_dir().unwrap_or_default())
        }
    };
    let Ok(path) = std::fs::canonicalize(&arg) else {
        return Ok(Some(LaunchTarget { project: None, file: Some(arg.to_string_lossy().into_owned()) }));
    };
    let path = files::strip_verbatim(path);
    if let Some(p) = state.library.projects()?.into_iter().find(|p| p.folders.iter().any(|f| path.starts_with(f))) {
        let file = (!path.is_dir()).then(|| path.to_string_lossy().into_owned());
        return Ok(Some(LaunchTarget { project: Some(p), file }));
    }
    if !path.is_dir() {
        return Ok(Some(LaunchTarget { project: None, file: Some(path.to_string_lossy().into_owned()) }));
    }
    Ok(Some(LaunchTarget { project: Some(project_for(&state, &path)?), file: None }))
}

/// The project for a folder: the one that holds it, or a new one for the folder (or the
/// repository or R project it is in).
fn project_for(state: &crate::App, dir: &std::path::Path) -> Result<Project> {
    if let Some(p) = state.library.projects()?.into_iter().find(|p| p.folders.iter().any(|f| dir.starts_with(f))) {
        return Ok(p);
    }
    let root = files::project_root(dir).unwrap_or(dir).to_path_buf();
    let name = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Project".into());
    let p = state.library.create_project(&name)?;
    state.library.add_folder(p.id, &root)
}

/// A file opened on its own: no project is open, and Query looks for files in the file's folder.
/// What frds records as the project to start with next time is left as it is.
#[tauri::command]
pub(crate) fn open_alone(state: AppState<'_>, path: String) -> Result<()> {
    let file = PathBuf::from(&path);
    *state.project.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    *state.alone.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = file.parent().map(|d| d.to_path_buf());
    Ok(())
}

/// A file opened on its own, made part of a project at the person's asking: the project of
/// its folder, found or made.
#[tauri::command]
pub(crate) fn project_for_file(state: AppState<'_>, path: String) -> Result<Project> {
    let file = files::strip_verbatim(std::fs::canonicalize(&path)?);
    let dir = if file.is_dir() { file.clone() } else { file.parent().unwrap_or(&file).to_path_buf() };
    project_for(&state, &dir)
}
