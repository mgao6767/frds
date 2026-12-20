//! The native menu bar. Choosing an item sends a `menu` event with its id to
//! the window, which runs the same action as the toolbar or shortcut.
//!
//! On macOS the menu bar belongs to the app, not the window, and its first
//! menu is the app menu: About, Settings and Quit live there, and Edit needs
//! Cut, Paste, Undo and Redo for those keys to work in text fields.

use tauri::image::Image;
use tauri::menu::{IconMenuItemBuilder, Menu, MenuBuilder, MenuItemBuilder, PredefinedMenuItem, SubmenuBuilder, HELP_SUBMENU_ID};
use tauri::{AppHandle, Emitter, Manager, Runtime};

use crate::library::Library;
use crate::t;

/// The menu bar's icons: frds's own, drawn as pictures by scripts/menu-icons.py in an ink for light menus and
/// one for dark, at 16 px and (for macOS, at 16 points) 32 px.
macro_rules! icons {
    ($($name:literal),* $(,)?) => {
        fn icon_bytes(name: &str, dark: bool) -> Option<&'static [u8]> {
            match (name, dark, cfg!(target_os = "macos")) {
                $(
                    ($name, false, false) => Some(include_bytes!(concat!("../icons/menu/", $name, "-light.png"))),
                    ($name, true, false) => Some(include_bytes!(concat!("../icons/menu/", $name, "-dark.png"))),
                    ($name, false, true) => Some(include_bytes!(concat!("../icons/menu/", $name, "-light@2x.png"))),
                    ($name, true, true) => Some(include_bytes!(concat!("../icons/menu/", $name, "-dark@2x.png"))),
                )*
                _ => None,
            }
        }
    };
}
icons!(
    "plus", "folder", "folder-plus", "close", "reopen", "gear", "copy", "search", "file", "palette", "monitor", "sun", "moon", "sidebar",
    "columns", "focus", "split", "lineage", "query", "timeline", "list", "zoom-in", "zoom-out", "zoom-reset", "arrow-left", "arrow-right",
    "tab-next", "tab-prev", "refresh", "pause", "play", "variable", "key", "puzzle", "keyboard", "info",
);

fn build<R: Runtime>(app: &AppHandle<R>, library: &Library) -> tauri::Result<Menu<R>> {
    let dark = crate::native_theme::menus_dark(app);
    // An item with its icon, and its shortcut if it has one.
    let item = |id: &str, text: &str, icon: &str, accel: Option<&str>| -> tauri::Result<tauri::menu::IconMenuItem<R>> {
        let mut b = IconMenuItemBuilder::with_id(id, text);
        if let Some(img) = icon_bytes(icon, dark).and_then(|bytes| Image::from_bytes(bytes).ok()) {
            b = b.icon(img);
        }
        if let Some(a) = accel {
            b = b.accelerator(a);
        }
        b.build(app)
    };

    let mut projects = SubmenuBuilder::new(app, t!("menu.open-project"));
    let list = library.projects().unwrap_or_default();
    if list.is_empty() {
        projects = projects.item(&MenuItemBuilder::with_id("no-projects", t!("menu.no-projects")).enabled(false).build(app)?);
    }
    for p in list {
        projects = projects.item(&item(&format!("open-project-{}", p.id), &p.name, "folder", None)?);
    }

    #[cfg(target_os = "macos")]
    let app_menu = SubmenuBuilder::new(app, "frds")
        .item(&item("about", &t!("menu.about"), "info", None)?)
        .separator()
        .item(&item("settings", &t!("menu.settings"), "gear", Some("CmdOrCtrl+,"))?)
        .separator()
        .services_with_text(t!("menu.services"))
        .separator()
        .hide_with_text(t!("menu.hide"))
        .hide_others_with_text(t!("menu.hide-others"))
        .show_all_with_text(t!("menu.show-all"))
        .separator()
        .quit_with_text(t!("menu.quit-app"))
        .build()?;

    // File: the project (new, open, a folder added, closed); tabs (closed, one opened again); settings; quitting.
    let file = SubmenuBuilder::new(app, t!("menu.file"))
        .item(&item("new-project", &t!("menu.new-project"), "plus", Some("CmdOrCtrl+Shift+N"))?)
        .item(&projects.build()?)
        .item(&item("add-folder", &t!("menu.add-folder"), "folder-plus", None)?)
        .item(&item("close-project", &t!("menu.close-project"), "close", None)?)
        .separator()
        .item(&item("close-tab", &t!("menu.close-tab"), "close", Some("CmdOrCtrl+W"))?)
        .item(&item("reopen-tab", &t!("menu.reopen-tab"), "reopen", Some("CmdOrCtrl+Shift+T"))?);
    #[cfg(not(target_os = "macos"))]
    let file = file
        .separator()
        .item(&item("settings", &t!("menu.settings"), "gear", Some("CmdOrCtrl+,"))?)
        .separator()
        .item(&PredefinedMenuItem::quit(app, Some(&t!("menu.quit")))?);
    let file = file.build()?;

    // Edit: what text fields need (the system's own items); a file's path copied; finding in the project.
    let edit = SubmenuBuilder::new(app, t!("menu.edit"));
    #[cfg(target_os = "macos")]
    let edit = edit.undo_with_text(t!("menu.undo")).redo_with_text(t!("menu.redo")).separator().cut_with_text(t!("menu.cut"));
    let edit = edit.item(&PredefinedMenuItem::copy(app, Some(&t!("menu.copy")))?);
    #[cfg(target_os = "macos")]
    let edit = edit.paste_with_text(t!("menu.paste"));
    let edit = edit
        .item(&PredefinedMenuItem::select_all(app, Some(&t!("menu.select-all")))?)
        .separator()
        .item(&item("copy-path", &t!("menu.copy-path"), "copy", Some("CmdOrCtrl+Shift+C"))?)
        .separator()
        .item(&item("find", &t!("menu.find"), "search", Some("CmdOrCtrl+Shift+F"))?)
        .item(&item("go-to-file", &t!("menu.go-to-file"), "file", Some("CmdOrCtrl+P"))?)
        .build()?;
    let theme = SubmenuBuilder::new(app, t!("menu.theme"))
        .item(&item("theme-system", &t!("menu.theme-system"), "monitor", None)?)
        .item(&item("theme-light", &t!("menu.theme-light"), "sun", None)?)
        .item(&item("theme-dark", &t!("menu.theme-dark"), "moon", None)?)
        .build()?;
    // View: the project's pages; the window's parts and layout; this tab; how it looks; text size.
    let view = SubmenuBuilder::new(app, t!("menu.view"))
        .item(&item("open-search", &t!("menu.open-search"), "search", None)?)
        .item(&item("open-lineage", &t!("menu.open-lineage"), "lineage", Some("CmdOrCtrl+Shift+L"))?)
        .item(&item("open-query", &t!("menu.open-query"), "query", Some("CmdOrCtrl+Shift+Q"))?)
        .item(&item("open-timeline", &t!("menu.open-timeline"), "timeline", None)?)
        .item(&item("open-manifest", &t!("menu.open-manifest"), "list", None)?)
        .separator()
        .item(&item("toggle-sidebar", &t!("menu.toggle-sidebar"), "sidebar", Some("CmdOrCtrl+B"))?)
        .item(&item("toggle-schema", &t!("menu.toggle-schema"), "columns", None)?)
        .item(&item("split-right", &t!("menu.split-right"), "split", Some("CmdOrCtrl+\\"))?)
        .item(&item("focus-mode", &t!("menu.focus-mode"), "focus", Some("F11"))?)
        .separator()
        .item(&item("tab-settings", &t!("menu.tab-settings"), "gear", None)?)
        .item(&theme)
        .separator()
        .item(&item("zoom-in", &t!("menu.zoom-in"), "zoom-in", Some("CmdOrCtrl+="))?)
        .item(&item("zoom-out", &t!("menu.zoom-out"), "zoom-out", Some("CmdOrCtrl+-"))?)
        .item(&item("zoom-reset", &t!("menu.zoom-reset"), "zoom-reset", Some("CmdOrCtrl+0"))?)
        .build()?;
    // Option+Left and Option+Right move by word in macOS text fields, so
    // the Mac uses Cmd+[ and Cmd+], as browsers and the Finder do.
    #[cfg(target_os = "macos")]
    let (back, forward) = ("Cmd+[", "Cmd+]");
    #[cfg(not(target_os = "macos"))]
    let (back, forward) = ("Alt+Left", "Alt+Right");
    let go = SubmenuBuilder::new(app, t!("menu.go"))
        .item(&item("back", &t!("menu.back"), "arrow-left", Some(back))?)
        .item(&item("forward", &t!("menu.forward"), "arrow-right", Some(forward))?)
        .separator()
        .item(&item("next-tab", &t!("menu.next-tab"), "tab-next", Some("Ctrl+Tab"))?)
        .item(&item("prev-tab", &t!("menu.prev-tab"), "tab-prev", Some("Ctrl+Shift+Tab"))?)
        .build()?;
    // Index: reading the project again; pausing and resuming; how paths in scripts are worked out.
    let index = SubmenuBuilder::new(app, t!("menu.index"))
        .item(&item("rescan", &t!("menu.rescan"), "refresh", Some("F5"))?)
        .separator()
        .item(&item("pause-indexing", &t!("menu.pause-indexing"), "pause", None)?)
        .item(&item("resume-indexing", &t!("menu.resume-indexing"), "play", None)?)
        .separator()
        .item(&item("path-variables", &t!("menu.path-variables"), "variable", None)?)
        .build()?;
    // Help: how to use frds; what extends it; about it.
    let help = SubmenuBuilder::with_id(app, HELP_SUBMENU_ID, t!("menu.help"))
        .item(&item("shortcuts", &t!("menu.shortcuts"), "keyboard", None)?)
        .separator()
        .item(&item("plugins", &t!("menu.plugins"), "puzzle", None)?)
        .item(&item("licence", &t!("menu.licence"), "key", None)?);
    #[cfg(not(target_os = "macos"))]
    let help = help.separator().item(&item("about", &t!("menu.about"), "info", None)?);
    let help = help.build()?;

    #[cfg(target_os = "macos")]
    {
        let window = SubmenuBuilder::with_id(app, tauri::menu::WINDOW_SUBMENU_ID, t!("menu.window"))
            .minimize_with_text(t!("menu.minimize"))
            .maximize_with_text(t!("menu.zoom-window"))
            .build()?;
        MenuBuilder::new(app).items(&[&app_menu, &file, &edit, &view, &go, &index, &window, &help]).build()
    }
    #[cfg(not(target_os = "macos"))]
    MenuBuilder::new(app).items(&[&file, &edit, &view, &go, &index, &help]).build()
}

/// The menu belongs to the main window, so that the window's theme (light
/// or dark) applies to its menu bar too. macOS has one menu bar for the app.
pub fn install<R: Runtime>(app: &AppHandle<R>, library: &Library) -> tauri::Result<()> {
    let menu = build(app, library)?;
    let window = if cfg!(target_os = "macos") { None } else { app.get_webview_window("main") };
    match window {
        Some(w) => {
            w.set_menu(menu)?;
        }
        None => {
            app.set_menu(menu)?;
        }
    }
    Ok(())
}

/// Rebuild the menu, e.g. after the list of projects changes.
pub fn refresh(app: &AppHandle, library: &Library) {
    let _ = install(app, library);
    crate::native_theme::reapply(app);
}

pub fn handle<R: Runtime>(app: &AppHandle<R>, id: &str) {
    if id.starts_with("tray-") {
        return;
    }
    let _ = app.emit("menu", id);
}
