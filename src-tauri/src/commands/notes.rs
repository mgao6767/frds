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
