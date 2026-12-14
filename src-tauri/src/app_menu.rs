//! The native menu bar. Choosing an item sends a `menu` event with its id to
//! the window, which runs the same action as the toolbar or shortcut.
//!
//! On macOS the menu bar belongs to the app, not the window, and its first
//! menu is the app menu: About, Settings and Quit live there, and Edit needs
//! Cut, Paste, Undo and Redo for those keys to work in text fields.

use tauri::menu::{Menu, MenuBuilder, MenuItemBuilder, PredefinedMenuItem, SubmenuBuilder, HELP_SUBMENU_ID};
use tauri::{AppHandle, Emitter, Manager, Runtime};

use crate::library::Library;
use crate::t;

fn build<R: Runtime>(app: &AppHandle<R>, library: &Library) -> tauri::Result<Menu<R>> {
    let item = |id: &str, text: &str, accel: Option<&str>| {
        let mut b = MenuItemBuilder::with_id(id, text);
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
        projects = projects.item(&MenuItemBuilder::with_id(format!("open-project-{}", p.id), &p.name).build(app)?);
    }

    #[cfg(target_os = "macos")]
    let app_menu = SubmenuBuilder::new(app, "frds")
        .item(&item("about", &t!("menu.about"), None)?)
        .separator()
        .item(&item("settings", &t!("menu.settings"), Some("CmdOrCtrl+,"))?)
        .separator()
        .services_with_text(t!("menu.services"))
        .separator()
        .hide_with_text(t!("menu.hide"))
        .hide_others_with_text(t!("menu.hide-others"))
        .show_all_with_text(t!("menu.show-all"))
        .separator()
        .quit_with_text(t!("menu.quit-app"))
        .build()?;

    let file = SubmenuBuilder::new(app, t!("menu.file"))
        .item(&item("new-project", &t!("menu.new-project"), Some("CmdOrCtrl+Shift+N"))?)
        .item(&projects.build()?)
        .item(&item("add-folder", &t!("menu.add-folder"), None)?)
        .item(&item("close-project", &t!("menu.close-project"), None)?)
        .separator()
        .item(&item("close-tab", &t!("menu.close-tab"), Some("CmdOrCtrl+W"))?)
        .item(&item("reopen-tab", &t!("menu.reopen-tab"), Some("CmdOrCtrl+Shift+T"))?);
    #[cfg(not(target_os = "macos"))]
    let file = file
        .separator()
        .item(&item("settings", &t!("menu.settings"), Some("CmdOrCtrl+,"))?)
        .separator()
        .item(&PredefinedMenuItem::quit(app, Some(&t!("menu.quit")))?);
    let file = file.build()?;

    let edit = SubmenuBuilder::new(app, t!("menu.edit"));
    #[cfg(target_os = "macos")]
    let edit = edit.undo_with_text(t!("menu.undo")).redo_with_text(t!("menu.redo")).separator().cut_with_text(t!("menu.cut"));
    let edit = edit.item(&PredefinedMenuItem::copy(app, Some(&t!("menu.copy")))?);
    #[cfg(target_os = "macos")]
    let edit = edit.paste_with_text(t!("menu.paste"));
    let edit = edit
        .item(&PredefinedMenuItem::select_all(app, Some(&t!("menu.select-all")))?)
        .separator()
        .item(&item("copy-path", &t!("menu.copy-path"), Some("CmdOrCtrl+Shift+C"))?)
        .item(&item("find", &t!("menu.find"), Some("CmdOrCtrl+Shift+F"))?)
        .item(&item("go-to-file", &t!("menu.go-to-file"), Some("CmdOrCtrl+P"))?)
        .build()?;
    let theme = SubmenuBuilder::new(app, t!("menu.theme"))
        .item(&item("theme-system", &t!("menu.theme-system"), None)?)
        .item(&item("theme-light", &t!("menu.theme-light"), None)?)
        .item(&item("theme-dark", &t!("menu.theme-dark"), None)?)
        .build()?;
    let view = SubmenuBuilder::new(app, t!("menu.view"))
        .item(&theme)
        .separator()
        .item(&item("toggle-sidebar", &t!("menu.toggle-sidebar"), Some("CmdOrCtrl+B"))?)
        .item(&item("focus-mode", &t!("menu.focus-mode"), Some("F11"))?)
        .item(&item("tab-settings", &t!("menu.tab-settings"), None)?)
        .item(&item("toggle-schema", &t!("menu.toggle-schema"), None)?)
        .item(&item("split-right", &t!("menu.split-right"), Some("CmdOrCtrl+\\"))?)
        .separator()
        .item(&item("open-search", &t!("menu.open-search"), None)?)
        .item(&item("open-lineage", &t!("menu.open-lineage"), Some("CmdOrCtrl+Shift+L"))?)
        .item(&item("open-query", &t!("menu.open-query"), Some("CmdOrCtrl+Shift+Q"))?)
        .separator()
        .item(&item("zoom-in", &t!("menu.zoom-in"), Some("CmdOrCtrl+="))?)
        .item(&item("zoom-out", &t!("menu.zoom-out"), Some("CmdOrCtrl+-"))?)
        .item(&item("zoom-reset", &t!("menu.zoom-reset"), Some("CmdOrCtrl+0"))?)
        .build()?;
    // Option+Left and Option+Right move by word in macOS text fields, so
    // the Mac uses Cmd+[ and Cmd+], as browsers and the Finder do.
    #[cfg(target_os = "macos")]
    let (back, forward) = ("Cmd+[", "Cmd+]");
    #[cfg(not(target_os = "macos"))]
    let (back, forward) = ("Alt+Left", "Alt+Right");
    let go = SubmenuBuilder::new(app, t!("menu.go"))
        .item(&item("back", &t!("menu.back"), Some(back))?)
        .item(&item("forward", &t!("menu.forward"), Some(forward))?)
        .separator()
        .item(&item("next-tab", &t!("menu.next-tab"), Some("Ctrl+Tab"))?)
        .item(&item("prev-tab", &t!("menu.prev-tab"), Some("Ctrl+Shift+Tab"))?)
        .build()?;
    let index = SubmenuBuilder::new(app, t!("menu.index"))
        .item(&item("rescan", &t!("menu.rescan"), Some("F5"))?)
        .item(&item("pause-indexing", &t!("menu.pause-indexing"), None)?)
        .item(&item("resume-indexing", &t!("menu.resume-indexing"), None)?)
        .separator()
        .item(&item("path-variables", &t!("menu.path-variables"), None)?)
        .separator()
        .item(&item("open-manifest", &t!("menu.open-manifest"), None)?)
        .item(&item("open-timeline", &t!("menu.open-timeline"), None)?)
        .build()?;
    let help = SubmenuBuilder::with_id(app, HELP_SUBMENU_ID, t!("menu.help"))
        .item(&item("licence", &t!("menu.licence"), None)?)
        .item(&item("plugins", &t!("menu.plugins"), None)?)
        .item(&item("shortcuts", &t!("menu.shortcuts"), None)?);
    #[cfg(not(target_os = "macos"))]
    let help = help.separator().item(&item("about", &t!("menu.about"), None)?);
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
