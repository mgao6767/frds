//! Path variables a project sets for the paths its scripts build.

use crate::*;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PathVariables {
    /// The values set for this project, as (name, value).
    set: Vec<(String, String)>,
    /// Macros and variables paths still depend on.
    unresolved: Vec<UnresolvedVar>,
}

/// Path variables let links like `"$root/raw/x.dta"` resolve without frds
/// ever running the script that sets `$root`.
#[tauri::command]
pub(crate) async fn path_variables(state: AppState<'_>) -> Result<PathVariables> {
    let s = state.inner().clone();
    blocking(move || {
        let id = s.current()?;
        Ok(PathVariables { set: s.library.path_vars(id)?, unresolved: s.index.unresolved_vars(&s.indexer.scope())? })
    })
    .await
}

#[tauri::command]
pub(crate) async fn set_path_variable(app: tauri::AppHandle, state: AppState<'_>, name: String, value: Option<String>) -> Result<()> {
    let state = state.inner().clone();
    // Off the window's thread: the index may be busy taking in a folder.
    blocking(move || {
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
    })
    .await
}
