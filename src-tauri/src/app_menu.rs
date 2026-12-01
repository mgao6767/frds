//! The native menu bar. Choosing an item sends a `menu` event with its id to
//! the window, which runs the same action as the toolbar or shortcut.

use tauri::menu::{Menu, MenuBuilder, MenuItemBuilder, PredefinedMenuItem, SubmenuBuilder};
use tauri::{AppHandle, Emitter, Manager, Runtime};

use crate::library::Library;

fn build<R: Runtime>(app: &AppHandle<R>, library: &Library) -> tauri::Result<Menu<R>> {
    let item = |id: &str, text: &str, accel: Option<&str>| {
        let mut b = MenuItemBuilder::with_id(id, text);
        if let Some(a) = accel {
            b = b.accelerator(a);
        }
        b.build(app)
    };

    let mut projects = SubmenuBuilder::new(app, "Open Project");
    let list = library.projects().unwrap_or_default();
    if list.is_empty() {
        projects = projects.item(&MenuItemBuilder::with_id("no-projects", "No projects yet").enabled(false).build(app)?);
    }
    for p in list {
        projects = projects.item(&MenuItemBuilder::with_id(format!("open-project-{}", p.id), &p.name).build(app)?);
    }

    let file = SubmenuBuilder::new(app, "File")
        .item(&item("new-project", "New Project…", Some("CmdOrCtrl+Shift+N"))?)
        .item(&projects.build()?)
        .item(&item("add-folder", "Add Folder to Project…", None)?)
        .separator()
        .item(&item("close-tab", "Close Tab", Some("CmdOrCtrl+W"))?)
        .item(&item("reopen-tab", "Reopen Closed Tab", Some("CmdOrCtrl+Shift+T"))?)
        .separator()
        .item(&item("settings", "Settings…", Some("CmdOrCtrl+,"))?)
        .separator()
        .item(&PredefinedMenuItem::quit(app, Some("Quit"))?)
        .build()?;
    let edit = SubmenuBuilder::new(app, "Edit")
        .item(&PredefinedMenuItem::copy(app, None)?)
        .item(&PredefinedMenuItem::select_all(app, None)?)
        .separator()
        .item(&item("copy-path", "Copy Path", Some("CmdOrCtrl+Shift+C"))?)
        .item(&item("find", "Find in Files", Some("CmdOrCtrl+Shift+F"))?)
        .item(&item("go-to-file", "Go to File…", Some("CmdOrCtrl+P"))?)
        .build()?;
    let theme = SubmenuBuilder::new(app, "Theme")
        .item(&item("theme-system", "Follow System", None)?)
        .item(&item("theme-light", "Light", None)?)
        .item(&item("theme-dark", "Dark", None)?)
        .build()?;
    let view = SubmenuBuilder::new(app, "View")
        .item(&theme)
        .separator()
        .item(&item("toggle-sidebar", "Toggle Sidebar", Some("CmdOrCtrl+B"))?)
        .item(&item("toggle-schema", "Toggle Schema Panel", None)?)
        .item(&item("split-right", "Split Right", Some("CmdOrCtrl+\\"))?)
        .separator()
        .item(&item("open-search", "Search", None)?)
        .item(&item("open-lineage", "Lineage", Some("CmdOrCtrl+Shift+L"))?)
        .item(&item("open-query", "Query", Some("CmdOrCtrl+Shift+Q"))?)
        .separator()
        .item(&item("zoom-in", "Larger Text", Some("CmdOrCtrl+="))?)
        .item(&item("zoom-out", "Smaller Text", Some("CmdOrCtrl+-"))?)
        .item(&item("zoom-reset", "Actual Size", Some("CmdOrCtrl+0"))?)
        .build()?;
    let go = SubmenuBuilder::new(app, "Go")
        .item(&item("back", "Back", Some("Alt+Left"))?)
        .item(&item("forward", "Forward", Some("Alt+Right"))?)
        .separator()
        .item(&item("next-tab", "Next Tab", Some("Ctrl+Tab"))?)
        .item(&item("prev-tab", "Previous Tab", Some("Ctrl+Shift+Tab"))?)
        .build()?;
    let index = SubmenuBuilder::new(app, "Index")
        .item(&item("rescan", "Rescan Project", Some("F5"))?)
        .item(&item("pause-indexing", "Pause Indexing", None)?)
        .item(&item("resume-indexing", "Resume Indexing", None)?)
        .separator()
        .item(&item("path-variables", "Path Variables…", None)?)
        .build()?;
    let help = SubmenuBuilder::new(app, "Help")
        .item(&item("plugins", "Plugins…", None)?)
        .item(&item("shortcuts", "Keyboard Shortcuts", None)?)
        .separator()
        .item(&item("about", "About frds", None)?)
        .build()?;
    MenuBuilder::new(app).items(&[&file, &edit, &view, &go, &index, &help]).build()
}

/// The menu belongs to the main window, so that the window's theme (light
/// or dark) applies to its menu bar too.
pub fn install<R: Runtime>(app: &AppHandle<R>, library: &Library) -> tauri::Result<()> {
    let menu = build(app, library)?;
    match app.get_webview_window("main") {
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
