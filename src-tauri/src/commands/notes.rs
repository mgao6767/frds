//! Notes, tags and smart folders.

use crate::*;

#[tauri::command]
pub(crate) fn get_note(state: AppState<'_>, path: String) -> Result<Note> {
    state.library.note(&path)
}

#[tauri::command]
pub(crate) fn set_note(state: AppState<'_>, path: String, note: Note) -> Result<Note> {
    let saved = state.library.set_note(&path, &note)?;
    state.index.set_note_text(&path, &format!("{} {}", saved.tags.join(" "), saved.note))?;
    Ok(saved)
}

#[tauri::command]
pub(crate) fn list_tags(state: AppState<'_>) -> Result<Vec<(String, u64)>> {
    state.library.tags(&state.folders())
}

/// The open project's folders given a role, as path → role.
#[tauri::command]
pub(crate) fn folder_roles(state: AppState<'_>) -> Result<std::collections::HashMap<String, String>> {
    Ok(state.library.folder_roles(state.current()?)?.into_iter().collect())
}

/// Give one of the open project's folders a role, or take it away (`role` null).
#[tauri::command]
pub(crate) fn set_folder_role(app: tauri::AppHandle, state: AppState<'_>, path: String, role: Option<String>) -> Result<()> {
    let project = state.current()?;
    // The folder as the index names its files (a Windows short name such as ADRIAN~1 spelt out),
    // or roles would not match them; a folder no longer there keeps the spelling it was given.
    let folder = crate::library::canonical_folder(std::path::Path::new(&path)).map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| path.clone());
    if folder != path {
        // A role kept under another spelling of the same folder goes.
        state.library.set_folder_role(project, &path, None)?;
    }
    state.library.set_folder_role(project, &folder, role.as_deref())?;
    let _ = app.emit("folder-roles", ());
    crate::commands::literature::kick(&app);
    crate::commands::library::watch_literature(&state);
    Ok(())
}

/// Give one of the open project's files a role, or let frds work it out again (`role` null).
#[tauri::command]
pub(crate) fn set_file_role(app: tauri::AppHandle, state: AppState<'_>, path: String, role: Option<String>) -> Result<()> {
    if let Some(r) = &role {
        if crate::roles::FileRole::parse(r).is_none() {
            return Err(Error::Other(format!("unknown role: {r}")));
        }
    }
    state.library.set_file_role(state.current()?, &path, role.as_deref())?;
    let _ = app.emit("file-roles", ());
    Ok(())
}

#[tauri::command]
pub(crate) fn list_smart_folders(state: AppState<'_>) -> Result<Vec<SmartFolder>> {
    state.library.smart_folders(state.current()?)
}

#[tauri::command]
pub(crate) fn add_smart_folder(state: AppState<'_>, name: String, query: String) -> Result<SmartFolder> {
    state.library.add_smart_folder(state.current()?, &name, &query)
}

#[tauri::command]
pub(crate) fn remove_smart_folder(state: AppState<'_>, id: i64) -> Result<()> {
    state.library.remove_smart_folder(id)
}
