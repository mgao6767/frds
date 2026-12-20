//! Light and dark for the parts of the window the page cannot style: the
//! title bar, the menu bar and the menus that drop down from it.

use std::sync::Mutex;

use tauri::{AppHandle, Manager, Theme};

/// The theme chosen in settings; `None` follows the system.
#[derive(Default)]
pub struct Chosen(pub Mutex<Option<Theme>>);

pub fn parse(theme: crate::settings::Theme) -> Option<Theme> {
    match theme {
        crate::settings::Theme::Light => Some(Theme::Light),
        crate::settings::Theme::Dark => Some(Theme::Dark),
        crate::settings::Theme::System => None,
    }
}

/// Apply a theme to the windows, the menu bar and drop-down menus.
pub fn apply(app: &AppHandle, theme: Option<Theme>) {
    *app.state::<Chosen>().0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = theme;
    app.set_theme(theme);
    // `set_theme` also themes the menu bar of each window that has one;
    // the drop-down menus need Windows told separately.
    #[cfg(windows)]
    if let Some(window) = app.get_webview_window("main") {
        if let Ok(hwnd) = window.hwnd() {
            let raw = hwnd.0 as isize;
            let _ = app.run_on_main_thread(move || {
                windows::drop_down_menus(theme);
                unsafe { windows_sys::Win32::UI::WindowsAndMessaging::DrawMenuBar(raw as _) };
            });
        }
    }
}

/// Whether the menus are dark now: as chosen in settings, or else as the system is.
pub fn menus_dark<R: tauri::Runtime>(app: &AppHandle<R>) -> bool {
    let chosen = app.try_state::<Chosen>().and_then(|c| *c.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
    match chosen {
        Some(t) => t == Theme::Dark,
        None => app.get_webview_window("main").and_then(|w| w.theme().ok()) == Some(Theme::Dark),
    }
}

/// When the system turns light or dark and frds follows it, the menu bar's icons are drawn again in the
/// ink for the menus' new ground.
pub fn on_window_event(window: &tauri::Window, event: &tauri::WindowEvent) {
    if !matches!(event, tauri::WindowEvent::ThemeChanged(_)) || window.label() != "main" {
        return;
    }
    let app = window.app_handle();
    let follows = app.try_state::<Chosen>().is_some_and(|c| c.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_none());
    if let (true, Some(state)) = (follows, app.try_state::<std::sync::Arc<crate::App>>()) {
        crate::app_menu::refresh(app, &state.library);
    }
}

/// Re-apply the chosen theme, e.g. after the menu is rebuilt.
pub fn reapply(app: &AppHandle) {
    let theme = *app.state::<Chosen>().0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    apply(app, theme);
}

#[cfg(windows)]
mod windows {
    use tauri::Theme;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    /// Windows draws drop-down menus dark only for apps that opt in, through
    /// two functions uxtheme.dll exports by number only (135 and 136). They
    /// have been stable since Windows 10 1903; if they are missing, menus
    /// simply stay light.
    pub fn drop_down_menus(theme: Option<Theme>) {
        // 1 = follow the system, 2 = always dark, 3 = always light.
        let mode: i32 = match theme {
            Some(Theme::Dark) => 2,
            Some(Theme::Light) => 3,
            _ => 1,
        };
        unsafe {
            let name: Vec<u16> = "uxtheme.dll\0".encode_utf16().collect();
            let lib = LoadLibraryW(name.as_ptr());
            if lib.is_null() {
                return;
            }
            if let Some(set_mode) = GetProcAddress(lib, 135 as *const u8) {
                let set_mode: extern "system" fn(i32) -> i32 = std::mem::transmute(set_mode);
                set_mode(mode);
            }
            if let Some(flush) = GetProcAddress(lib, 136 as *const u8) {
                let flush: extern "system" fn() = std::mem::transmute(flush);
                flush();
            }
        }
    }
}
