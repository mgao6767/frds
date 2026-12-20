//! Settings and the system language.

use crate::*;

/// The computer's language as frds would show it: "en" or "zh-CN".
#[tauri::command]
pub(crate) fn system_language() -> &'static str {
    i18n::Lang::system().code()
}

/// The newer frds that is out, if there is one and the person has frds look
/// (Settings). The website is asked each time frds starts (`fresh`), and otherwise
/// at most once a day; nothing is said when it cannot be reached.
#[tauri::command]
pub(crate) async fn check_update(app: tauri::AppHandle, state: AppState<'_>, fresh: Option<bool>) -> Result<Option<String>> {
    if !state.settings.get().check_updates {
        return Ok(None);
    }
    let data = match std::env::var_os("FRDS_DATA_DIR") {
        Some(d) => std::path::PathBuf::from(d),
        None => app.path().app_data_dir().map_err(|e| Error::Other(e.to_string()))?,
    };
    blocking(move || Ok(update::check(&data, env!("CARGO_PKG_VERSION"), fresh.unwrap_or(false)))).await
}

/// The answer to what closing the window does this time: keep frds running in the system tray, or quit. Kept for
/// the next times only when the person ticked to remember it.
#[tauri::command]
pub(crate) fn close_window_as(app: tauri::AppHandle, state: AppState<'_>, keep: bool, remember: bool) -> Result<()> {
    if remember {
        let mut s = state.settings.get();
        s.on_close = if keep { crate::settings::OnClose::Tray } else { crate::settings::OnClose::Quit };
        let saved = state.settings.set(s)?;
        let _ = app.emit("settings-changed", &saved);
    }
    if keep {
        if let Some(w) = app.get_webview_window("main") {
            let _ = w.hide();
        }
    } else {
        app.exit(0);
    }
    Ok(())
}

/// What is new in the newer release, in a line, when the site said (asks nothing itself).
#[tauri::command]
pub(crate) async fn update_note(app: tauri::AppHandle, state: AppState<'_>) -> Result<Option<String>> {
    if !state.settings.get().check_updates {
        return Ok(None);
    }
    let data = match std::env::var_os("FRDS_DATA_DIR") {
        Some(d) => std::path::PathBuf::from(d),
        None => app.path().app_data_dir().map_err(|e| Error::Other(e.to_string()))?,
    };
    blocking(move || Ok(update::note(&data, env!("CARGO_PKG_VERSION")))).await
}

/// Open frds's download page in the system's browser.
#[tauri::command]
pub(crate) fn open_download_page() -> Result<()> {
    files::open_web(update::DOWNLOAD)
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
        // The menu bar's icons, in the ink for the menus' new ground (the menu applies the theme again).
        app_menu::refresh(&app, &state.library);
    }
    if before.watch_folders != saved.watch_folders {
        state.indexer.rewatch();
    }
    if (before.agents, before.agents_port) != (saved.agents, saved.agents_port) {
        app.state::<Arc<crate::blueprint::Blueprint>>().serve(saved.agents, saved.agents_port);
    }
    if before.mark_options() != saved.mark_options() {
        state.marks.set_options(saved.mark_options());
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
