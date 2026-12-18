//! Jobs running in the project folders, usage, and the tray.

use crate::*;

/// The folders whose jobs are tracked.
#[derive(Default)]
pub(crate) struct JobRoot(pub(crate) std::sync::Mutex<Vec<PathBuf>>);

/// What frds itself uses of the computer.
#[tauri::command]
pub(crate) async fn app_usage(state: AppState<'_>) -> Result<jobs::Usage> {
    let s = state.inner().clone();
    blocking(move || Ok(s.usage.lock().map_err(|e| Error::Other(e.to_string()))?.sample())).await
}

/// Free space on the drive of the project's first folder.
#[tauri::command]
pub(crate) async fn disk_space(state: AppState<'_>) -> Result<Option<jobs::DiskSpace>> {
    let folders = state.folders();
    blocking(move || Ok(folders.first().and_then(|f| jobs::disk_space(Path::new(f))))).await
}

pub(crate) fn describe_job(j: &jobs::Job) -> String {
    match &j.script {
        Some(s) => format!("{} {}", j.program, Path::new(s).file_name().unwrap_or_default().to_string_lossy()),
        None => j.program.clone(),
    }
}

/// Check for jobs every two seconds, sending `jobs` with the running ones and
/// a notification when one finishes.
pub(crate) fn track_jobs(app: tauri::AppHandle) {
    use tauri_plugin_notification::NotificationExt;
    std::thread::spawn(move || {
        let mut monitor = jobs::Monitor::default();
        let mut running: Vec<jobs::Job> = Vec::new();
        let mut last: Vec<PathBuf> = Vec::new();
        loop {
            let roots = app.state::<JobRoot>().0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            if roots != last {
                running.clear();
                last = roots.clone();
            }
            let mut now: Vec<jobs::Job> = roots.iter().flat_map(|r| monitor.jobs(r)).collect();
            now.sort_by_key(|j| j.pid);
            now.dedup_by_key(|j| j.pid);
            for j in jobs::finished(&running, &now) {
                let secs = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0)
                    .saturating_sub(j.started);
                let body = t!("jobs.finished", job = describe_job(&j), minutes = secs / 60, seconds = secs % 60);
                let _ = app.emit("job-finished", (&j, &body));
                if !crate::background() {
                    let _ = app.notification().builder().title("frds").body(&body).show();
                }
            }
            if now != running {
                let _ = app.emit("jobs", &now);
                if let Some(tray) = app.tray_by_id("main") {
                    let tip = match now.len() {
                        0 => "frds".to_string(),
                        1 => t!("tray.runningOne", job = describe_job(&now[0])),
                        n => t!("tray.runningMany", count = n),
                    };
                    let _ = tray.set_tooltip(Some(tip));
                }
            }
            running = now;
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
    });
}

/// The tray icon's menu, in the current language.
pub(crate) fn tray_menu<R: tauri::Runtime, M: tauri::Manager<R>>(app: &M) -> tauri::Result<tauri::menu::Menu<R>> {
    use tauri::menu::{Menu, MenuItem};
    let show = MenuItem::with_id(app, "tray-show", t!("tray.show"), true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "tray-quit", t!("menu.quit"), true, None::<&str>)?;
    Menu::with_items(app, &[&show, &quit])
}

pub(crate) fn add_tray(app: &tauri::AppHandle) -> tauri::Result<()> {
    use tauri::tray::TrayIconBuilder;
    let menu = tray_menu(app)?;
    let show = |app: &tauri::AppHandle| {
        if let Some(w) = app.get_webview_window("main") {
            let _ = w.unminimize();
            let _ = w.show();
            let _ = w.set_focus();
        }
    };
    // A click on the icon shows frds; the menu (Show frds, Quit) is on the other button.
    let mut tray = TrayIconBuilder::with_id("main").tooltip("frds").menu(&menu).show_menu_on_left_click(false).on_tray_icon_event(move |tray, event| {
        use tauri::tray::{MouseButton, MouseButtonState, TrayIconEvent};
        if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
            show(tray.app_handle());
        }
    }).on_menu_event(|app, event| match event.id.as_ref() {
        "tray-show" => {
            if let Some(w) = app.get_webview_window("main") {
                let _ = w.unminimize();
                let _ = w.show();
                let _ = w.set_focus();
            }
        }
        "tray-quit" => app.exit(0),
        _ => {}
    });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}
