//! Settings and the system language.

use crate::*;

/// The computer's language as frds would show it: "en" or "zh-CN".
#[tauri::command]
pub(crate) fn system_language() -> &'static str {
    i18n::Lang::system().code()
}

#[tauri::command]
pub(crate) fn get_settings(state: AppState<'_>) -> Settings {
    state.settings.get()
}

#[tauri::command]
pub(crate) fn set_settings(app: tauri::AppHandle, state: AppState<'_>, settings: Settings) -> Result<Settings> {
    let before = state.settings.get();
    let saved = state.settings.set(settings)?;
    if before.language != saved.language {
        i18n::set_current(saved.language.resolve());
        app_menu::refresh(&app, &state.library);
        if let (Some(tray), Ok(menu)) = (app.tray_by_id("main"), tray_menu(&app)) {
            let _ = tray.set_menu(Some(menu));
        }
        // Messages about files that could not be read were stored in the old language.
        state.index.mark_stale_errors()?;
        state.indexer.rescan();
    }
    if before.theme != saved.theme {
        native_theme::apply(&app, native_theme::parse(saved.theme));
    }
    if before.watch_folders != saved.watch_folders {
        state.indexer.rewatch();
    }
    if before.memory_mb != saved.memory_mb {
        state.engine.set_memory(saved.memory_bytes())?;
    }
    // Settings that change what is read from files: read them all again.
    let reading = |s: &Settings| (s.index_contents, s.max_index_mb, s.resolve_with_computer);
    let walking = |s: &Settings| (s.skip_folders.clone(), s.show_hidden_files);
    if reading(&before) != reading(&saved) {
        state.index.mark_stale()?;
    }
    if reading(&before) != reading(&saved) || walking(&before) != walking(&saved) {
        state.indexer.rescan();
    }
    let _ = app.emit("settings-changed", &saved);
    Ok(saved)
}
