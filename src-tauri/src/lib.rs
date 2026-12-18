// Many threads allocate at once while a file is read and checked; the system allocator on Windows serializes them.
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod agents;
mod marks;
mod prints;
mod app_menu;
mod blueprint;
mod cloud;
mod columns;
mod commands;
mod disk;
mod docx;
mod engine;
mod fetch;
mod error;
mod files;
mod git;
mod i18n;
mod compare;
mod compare_data;
mod matching;
#[cfg(test)]
mod compare_audit;
mod indexer;
mod jobs;
mod library;
mod records;
mod lit_index;
mod lookup;
mod meaning;
mod brief;
mod shelf;
mod licence;
mod links;
mod literature;
mod manifest;
mod model;
mod runtime;
mod meta;
mod native_theme;
mod own;
mod papers;
mod plugins;
mod polar;
mod overview;
mod pro;
mod profile;
mod remote;
mod roles;
mod rows;
mod settings;
mod update;
mod stats;
mod store;
mod syntax;
mod window;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine::{ColumnStats, DatasetInfo, Engine};
use error::{Error, Result};
use files::{Entry, TextPreview};
use library::{Library, Note, Project, SmartFolder};
use meta::DataMeta;
use settings::Settings;
use store::{ColumnLineage, DatasetLinks, DefSite, Duplicates, Index, ProjectGraph, ScriptLinks, SearchResult, Summary, UnresolvedVar, VariableUse};
use tauri::{Emitter, Manager};

use commands::{data::*, files::*, git::*, index::*, jobs::*, notes::*, paths::*, plugins::*, projects::*, settings::*};

/// Everything the commands share.
struct App {
    engine: Arc<Engine>,
    index: Arc<Index>,
    library: Arc<Library>,
    settings: Arc<settings::Store>,
    indexer: Arc<indexer::Indexer>,
    /// The project that is open, if any.
    project: std::sync::Mutex<Option<i64>>,
    /// Cloud files the user agreed to download when opening them. Parquet is
    /// read again on each scroll, sort or filter, which must not ask again.
    agreed: std::sync::Mutex<std::collections::HashSet<PathBuf>>,
    usage: std::sync::Mutex<jobs::UsageMonitor>,
    /// Files being read through for plugins, by the number given out for each.
    scans: std::sync::Mutex<Scans>,
    /// The project's Git repositories, read only.
    git: git::Repos,
    /// Each file's role, worked out once until the index changes.
    roles: roles::RoleCache,
    /// The folder of a file open on its own, outside every project: where Query looks for
    /// the files it names, as it looks in a project's folders. Nothing in it is indexed.
    alone: std::sync::Mutex<Option<PathBuf>>,
    /// Each project as it was at a moment, to show what changed since.
    marks: Arc<marks::Marks>,
}

#[derive(Default)]
struct Scans {
    next: u64,
    open: std::collections::HashMap<u64, Arc<std::sync::Mutex<engine::Scan>>>,
}

type AppState<'a> = tauri::State<'a, Arc<App>>;

/// Run blocking work off the main thread so the window stays responsive.
async fn blocking<T, F>(f: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| Error::Other(e.to_string()))?
}

/// Whether the window may go to `url`. Only the app's own pages qualify, so
/// a link in a document can never take the window to a website.
fn stays_in_app(url: &tauri::Url) -> bool {
    match url.scheme() {
        "tauri" | "frds-plugin" | "about" | "data" | "blob" => true,
        // Windows serves the app from http://tauri.localhost; development
        // builds from the Vite server on localhost.
        "http" | "https" => match url.host_str() {
            Some(h) => h == "tauri.localhost" || h == "frds-plugin.localhost" || (cfg!(debug_assertions) && h == "localhost"),
            None => false,
        },
        _ => false,
    }
}

impl App {
    fn gate(&self, path: &Path, allow: bool) -> Result<()> {
        cloud::check_read(path, self.settings.get().cloud_files, allow)
    }

    /// Files read in place each time (Parquet, and large CSV, Stata, SAS, SPSS and Feather files), or opened anew
    /// for an overview or a check, may have gone back to the cloud since they were opened: one is not fetched
    /// again without asking, unless the user already agreed to it. Rows already in memory need no file.
    fn gate_in_place(&self, path: &Path) -> Result<()> {
        if self.engine.reads_in_place(path) {
            self.gate(path, self.agreed(path))
        } else {
            Ok(())
        }
    }

    fn agreed(&self, path: &Path) -> bool {
        self.agreed.lock().is_ok_and(|a| a.contains(path))
    }

    fn folders(&self) -> Vec<String> {
        let folders = self.indexer.scope().paths();
        match self.alone.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
            Some(dir) if folders.is_empty() => vec![dir.to_string_lossy().into_owned()],
            _ => folders,
        }
    }

    fn current(&self) -> Result<i64> {
        self.project.lock().unwrap_or_else(std::sync::PoisonError::into_inner).ok_or_else(|| Error::Other(t!("error.noProject")))
    }

    /// Point the indexer, job monitor and index at a project's folders.
    fn activate(&self, app: &tauri::AppHandle, project: &Project) -> Result<()> {
        let mut scope = self.index.scope(&project.folders)?;
        scope.vars = self.library.path_vars(project.id)?;
        *self.project.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(project.id);
        *self.alone.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        // Literature's model, chosen before, is used again (a local one starts only when asked).
        if let Some(r) = app.try_state::<Arc<literature::Reader>>() {
            commands::literature::use_choice(&r);
        }
        *app.state::<JobRoot>().0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = scope.folders.iter().map(|f| f.1.clone()).collect();
        self.indexer.set_scope(scope);
        commands::library::watch_literature(self);
        Ok(())
    }
}

// --- Indexing reports -----------------------------------------------------

struct WindowReport(tauri::AppHandle);

impl WindowReport {
    /// Files' roles are worked out again when next asked.
    fn forget_roles(&self) {
        if let Some(s) = self.0.try_state::<Arc<App>>() {
            s.roles.clear();
        }
    }
}

impl indexer::Report for WindowReport {
    fn progress(&self, p: indexer::Progress) {
        let _ = self.0.emit("index-progress", p);
    }
    fn linked(&self, summary: store::Summary) {
        self.forget_roles();
        let _ = self.0.emit("index-linked", summary);
    }
    fn done(&self, d: indexer::Done) {
        self.forget_roles();
        let _ = self.0.emit("index-done", d);
        // New or changed papers in literature folders are read next (frds Pro).
        commands::literature::kick(&self.0);
        commands::library::refresh(&self.0);
    }
}

/// What frds does as its window opens: its folders, library, settings, index
/// and workers. An error here is told to the person (`cannot_start`).
fn start(app: &mut tauri::App, engine: Arc<Engine>) -> std::result::Result<(), Box<dyn std::error::Error>> {
    // FRDS_DATA_DIR keeps test runs away from a user's real data.
    let (data, local) = match std::env::var_os("FRDS_DATA_DIR") {
        Some(d) => {
            let d = std::path::absolute(PathBuf::from(d))?;
            (d.clone(), d.join("local"))
        }
        None => (app.path().app_data_dir()?, app.path().app_local_data_dir()?),
    };
    // Everything frds keeps is in these two folders, and it writes nowhere else.
    own::claim(&data);
    own::claim(&local);
    trace::file(data.join("startup-trace.txt"));
    let library = Arc::new(Library::open(&data.join("library.sqlite"))?);
    let settings = Arc::new(settings::Store::open(&data.join("settings.json")));
    // The memory the person set aside for data, if not the quarter DuckDB starts with.
    if settings.get().memory_mb > 0 {
        let _ = engine.set_memory(settings.get().memory_bytes());
    }
    i18n::set_current(settings.get().language.resolve());
    let settings_theme = settings.get().theme;
    let settings_agents = (settings.get().agents, settings.get().agents_port);
    trace::mark("library and settings");
    let index = Arc::new(Index::open(&local.join("index.sqlite"))?);
    trace::mark("index opened");
    index.prune(&library.indexed_folders()?)?;
    let notes = library.clone();
    let note_of = Box::new(move |p: &str| {
        notes.note(p).map(|n| format!("{} {}", n.tags.join(" "), n.note)).unwrap_or_default()
    });
    trace::mark("index pruned");
    let indexer = indexer::Indexer::start(index.clone(), settings.clone(), note_of, Arc::new(WindowReport(app.handle().clone())));
    let ready = app.handle().clone();
    engine.stats_jobs.on_ready(Arc::new(move |path: &Path| {
        let _ = ready.emit("stats-ready", serde_json::json!({ "path": path }));
    }));
    let counted = app.handle().clone();
    engine.on_counted(Arc::new(move |path: &Path, rows: u64| {
        let _ = counted.emit("dataset-counted", serde_json::json!({ "path": path, "rows": rows }));
    }));
    let sorted = app.handle().clone();
    engine.on_sorted(Arc::new(move |path: &Path| {
        let _ = sorted.emit("dataset-sorted", serde_json::json!({ "path": path }));
    }));
    // Marks: datasets read quietly after a mark is taken, on a worker of their own; the page is told when more is known.
    let marks = Arc::new(marks::Marks::new(local.join("marks")));
    marks.set_options(settings.get().mark_options());
    let told = app.handle().clone();
    marks.start(Arc::new(move |project: i64| {
        let _ = told.emit("mark-progress", serde_json::json!({ "project": project }));
    }));
    let state = Arc::new(App { engine: engine.clone(), index, library: library.clone(), settings, indexer, project: Default::default(), agreed: Default::default(), usage: Default::default(), scans: Default::default(), git: Default::default(), alone: Default::default(), roles: Default::default(), marks: marks.clone() });
    app.manage(state);

    // Shipped plugins are app resources. Development builds read them
    // from the source tree, where `npm run build:plugins` puts them.
    let builtin = match std::env::var_os("FRDS_BUILTIN_PLUGINS") {
        Some(d) => PathBuf::from(d),
        None if cfg!(debug_assertions) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("plugins"),
        None => app.path().resource_dir()?.join("plugins"),
    };
    trace::mark("indexer started");
    let plugins = PluginState::new(builtin, &data);
    plugins.refresh(&app.package_info().version.to_string());
    app.manage(plugins);
    trace::mark("plugins listed");
    app.manage(Arc::new(pro::Checks::default()));
    // frds Pro's Blueprint for agents: a thread that waits for connections, and only when turned on.
    let bp = Arc::new(blueprint::Blueprint::new(app.handle().clone(), local.join("blueprint")));
    if settings_agents.0 {
        bp.serve(true, settings_agents.1);
    }
    app.manage(bp);
    app.manage(Arc::new(compare::Cache::default()));
    app.manage(Arc::new(compare_data::Cache::default()));
    app.manage(Arc::new(remote::Remote::open(&data, &local)));
    app.manage(Arc::new(matching::Matches::new(data.join("match").join("packs"))));
    let reader = Arc::new(literature::Reader::default());
    let told = app.handle().clone();
    let _ = reader.on_change.set(Box::new(move || {
        let _ = told.emit("literature-changed", ());
        // Papers read: their text goes to the library's search.
        commands::library::refresh(&told);
    }));
    // What Literature read and the library's vectors are made again from the PDFs and papers if they cannot be opened.
    let _ = reader.kept.set(own::anew(&local.join("literature.sqlite"), literature::Kept::open)?);
    // The literature library: the user's papers (theirs, in the data folder) and its search (made from them).
    // Their file is never made anew: if it cannot be opened, frds starts and the library says why.
    let papers = data.join("papers.sqlite");
    let (records, broken) = match records::Records::open(&papers) {
        Ok(r) => {
            if let Err(e) = r.back_up(None) {
                eprintln!("library backup: {e}");
            }
            (r, None)
        }
        Err(e) => (records::Records::stand_in(), Some(commands::library::broken(&papers, e))),
    };
    let shelf = Arc::new(shelf::Shelf::new(records, lit_index::LitIndex::new(local.join("literature-index"))));
    *shelf.broken.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = broken;
    let heard = shelf.clone();
    let _ = reader.on_read.set(Box::new(move |pdf, read, text| heard.read(pdf, read, text)));
    app.manage(shelf);
    let _ = reader.local.set(local.clone());
    // A model chosen before (stage 2) is used again; a local one starts only when asked.
    commands::literature::use_choice(&reader);
    app.manage(reader);
    // Search by meaning: its papers' vectors, made from the library, in the local folder.
    app.manage(Arc::new(own::anew(&local.join("literature-vectors.sqlite"), meaning::Meaning::open)?));
    app.manage(Arc::new(brief::Briefer::default()));
    // Briefs, search by meaning and lookups resume once frds has started and settled.
    commands::library::settle(app.handle().clone());

    trace::mark("literature");
    app.manage(native_theme::Chosen::default());
    app_menu::install(app.handle(), &library)?;
    trace::mark("menu");
    native_theme::apply(app.handle(), native_theme::parse(settings_theme));
    trace::mark("theme");
    // The tray icon waits until the window's page has loaded (on_page_load): it is not needed to start.
    track_jobs(app.handle().clone());
    trace::mark("start done");
    Ok(())
}

/// frds cannot start: say why in a message of the system's own, since there
/// is no window yet to say it in, and stop. Without this a release build
/// (which has no console) would close without a word.
fn cannot_start(why: &str) -> ! {
    eprintln!("frds cannot start: {why}");
    let _ = rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("frds")
        .set_description(t!("error.cannotStart", error = why))
        .set_buttons(rfd::MessageButtons::Ok)
        .show();
    std::process::exit(1)
}

/// Startup timings, kept only when FRDS_STARTUP_TRACE is set: what happened, and how long after
/// `run` began, written to the data folder's `startup-trace.txt` when the window says it is done.
pub(crate) mod trace {
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    static MARKS: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());
    static FILE: OnceLock<std::path::PathBuf> = OnceLock::new();
    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FRDS_STARTUP_TRACE").is_some())
    }
    pub fn begin() {
        START.get_or_init(Instant::now);
    }
    pub fn mark(name: &str) {
        if on() {
            let ms = START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0;
            MARKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push((name.to_string(), ms));
        }
    }
    pub fn file(path: std::path::PathBuf) {
        let _ = FILE.set(path);
    }
    pub fn write() {
        if let (true, Some(f)) = (on(), FILE.get()) {
            let text: String = MARKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter().map(|(n, ms)| format!("{ms:9.1} {n}
")).collect();
            let _ = crate::own::write(f, text);
        }
    }
}

/// A moment of the window's start, for the startup trace (FRDS_STARTUP_TRACE).
/// Whether the trace is on, so the window stops marking at once when it is not.
#[tauri::command]
fn startup_mark(name: String) -> bool {
    trace::mark(&format!("window: {name}"));
    if name == "done" {
        trace::write();
    }
    trace::on()
}

/// Tests run in the background (FRDS_E2E_BACKGROUND, development builds only): the window
/// opens off-screen without taking focus or a place on the taskbar, there is no tray icon or
/// notification, and what would be handed to another program is noted instead (files.rs).
pub(crate) fn background() -> bool {
    cfg!(debug_assertions) && std::env::var_os("FRDS_E2E_BACKGROUND").is_some()
}

/// The main window, as tauri.conf.json describes it; in the background, out of the way.
fn make_window(app: &tauri::App) -> tauri::Result<()> {
    let Some(mut config) = app.config().app.windows.first().cloned() else { return Ok(()) };
    config.create = true;
    if background() {
        config.focus = false;
        config.skip_taskbar = true;
        config.center = false;
        // Shown only once off-screen (a position given at creation is not kept on Windows).
        config.visible = false;
    }
    let w = tauri::WebviewWindowBuilder::from_config(app, &config)?.build()?;
    if background() {
        w.set_position(tauri::PhysicalPosition::new(-30_000, -30_000))?;
        show_without_focus(&w)?;
    }
    Ok(())
}

/// Shows a test's window without making it the active one: on Windows it is marked never
/// to take focus, so keys typed into another program stay there however the test drives it.
#[cfg(windows)]
fn show_without_focus(w: &tauri::WebviewWindow) -> tauri::Result<()> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowLongPtrW, SetWindowLongPtrW, ShowWindow, GWL_EXSTYLE, SW_SHOWNOACTIVATE, WS_EX_NOACTIVATE};
    let h = w.hwnd()?.0 as windows_sys::Win32::Foundation::HWND;
    unsafe {
        let style = GetWindowLongPtrW(h, GWL_EXSTYLE);
        SetWindowLongPtrW(h, GWL_EXSTYLE, style | WS_EX_NOACTIVATE as isize);
        ShowWindow(h, SW_SHOWNOACTIVATE);
    }
    Ok(())
}

#[cfg(not(windows))]
fn show_without_focus(w: &tauri::WebviewWindow) -> tauri::Result<()> {
    w.show()
}

pub fn run() {
    trace::begin();
    // Nothing frds reads downloads a cloud-only file without the user's word (macOS; see cloud.rs).
    cloud::hold_downloads();
    // frds's temporary files (the data engine's, a local model's log): the first of its own folders (see own.rs).
    let temporary = std::env::temp_dir().join("frds");
    own::claim(&temporary);
    let spill_dir = temporary.join("duckdb");
    trace::mark("run");
    let engine = match Engine::new(&spill_dir) {
        Ok(e) => Arc::new(e),
        Err(e) => cannot_start(&e.to_string()),
    };
    trace::mark("data engine made");
    let mut builder = tauri::Builder::default();
    // One frds at a time: started again (from the Start menu, or by opening a file with it) while it runs, even
    // hidden in the tray, the one running shows its window and opens what the other was given. Not for a frds given
    // a data folder of its own (tests, screenshots): that one is another frds, beside the person's.
    if !background() && std::env::var_os("FRDS_DATA_DIR").is_none() {
        builder = builder.plugin(tauri_plugin_single_instance::init(|app, args, _cwd| {
            let paths: Vec<PathBuf> = args.iter().skip(1).filter(|a| !a.starts_with('-')).map(PathBuf::from).collect();
            let n = paths.len();
            app.state::<Launches>().0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).extend(paths);
            for _ in 0..n {
                let _ = app.emit("launch", ());
            }
            show_main(app);
        }));
    }
    builder
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri::plugin::Builder::<tauri::Wry>::new("stay-in-app").on_navigation(|_, url| stays_in_app(url)).build())
        // Then Tauri makes the window and its WebView2, the longest part of the start (about 250 ms).
        .plugin(tauri::plugin::Builder::<tauri::Wry>::new("trace").setup(|_, _| {
            trace::mark("plugins ready, the window next");
            Ok(())
        }).build())
        .register_uri_scheme_protocol("frds-plugin", |ctx, request| serve_plugin(ctx.app_handle(), &request))
        .setup(move |app| {
            trace::mark("setup");
            if let Err(e) = make_window(app) {
                cannot_start(&e.to_string());
            }
            if let Err(e) = start(app, engine) {
                // The window is already open, and with nothing behind it would show a developer's
                // error: only the message is left.
                for w in app.webview_windows().values() {
                    let _ = w.hide();
                }
                cannot_start(&e.to_string());
            }
            Ok(())
        })
        .manage(JobRoot::default())
        .manage(Launches::default())
        .on_menu_event(|app, event| app_menu::handle(app, event.id.as_ref()))
        .on_window_event(on_window_event)
        .on_page_load(|webview, p| {
            trace::mark(&format!("page {:?}", p.event()));
            static TRAY: std::sync::Once = std::sync::Once::new();
            if matches!(p.event(), tauri::webview::PageLoadEvent::Finished) {
                TRAY.call_once(|| {
                    if !background() {
                        let _ = add_tray(webview.app_handle());
                    }
                });
            }
        })
        .invoke_handler(tauri::generate_handler![
            startup_mark,
            list_projects,
            create_project,
            delete_project,
            open_project,
            close_project,
            last_project,
            save_tabs,
            add_folder,
            remove_folder,
            launch_target,
            open_alone,
            project_for_file,
            list_dir,
            read_text,
            read_file_bytes,
            is_cloud_only,
            reveal_in_folder,
            open_with_default,
            open_dataset,
            read_rows,
            column_stats,
            dataset_overview,
            dataset_panel,
            glance_stats,
            value_counts,
            stop_work,
            dataset_columns,
            dataset_scan,
            dataset_scan_next,
            dataset_scan_close,
            pro_estimate,
            pro_check,
            pro_recheck,
            pro_check_stop,
            pro_check_close,
            mark_changes,
            mark_now,
            mark_stop,
            mark_stop,
            pro_compare,
            pro_compare_versions,
            pro_compare_rows,
            pro_compare_data,
            pro_compare_data_rows,
            pro_compare_data_stop,
            pro_compare_forget,
            commands::remote::pro_db_servers,
            commands::remote::pro_db_save,
            commands::remote::pro_db_remove,
            commands::remote::pro_db_test,
            commands::remote::pro_db_connect,
            commands::remote::pro_db_disconnect,
            commands::remote::pro_db_refresh,
            commands::remote::pro_db_schemas,
            commands::remote::pro_db_tables,
            commands::remote::pro_db_columns,
            commands::remote::pro_db_search,
            commands::remote::pro_db_run,
            commands::remote::pro_db_rows,
            commands::remote::pro_db_export,
            commands::remote::pro_db_open,
            commands::remote::pro_db_progress,
            commands::remote::pro_db_stop,
            commands::remote::pro_db_close,
            commands::remote::pro_db_forget,
            folder_roles,
            set_folder_role,
            set_file_role,
            file_role_counts,
            file_role_page,
            commands::matching::match_plan,
            commands::matching::match_helper,
            commands::matching::match_start,
            commands::matching::match_rerun,
            commands::matching::match_links,
            commands::matching::match_ask,
            commands::matching::match_ask_about,
            commands::matching::match_answer,
            commands::matching::match_save,
            commands::matching::match_remember,
            commands::matching::match_close,
            commands::matching::match_packs,
            commands::matching::match_pack_add,
            commands::matching::match_pack_remove,
            commands::library::pro_library,
            commands::library::pro_library_search,
            commands::library::pro_library_paper,
            commands::library::pro_library_edit,
            commands::library::pro_library_add,
            commands::library::pro_library_remove,
            commands::library::pro_library_merge,
            commands::library::pro_library_split,
            commands::library::pro_library_tags,
            commands::library::pro_library_note,
            commands::library::pro_library_list_create,
            commands::library::pro_library_list_update,
            commands::library::pro_library_list_remove,
            commands::library::pro_library_list_add,
            commands::library::pro_library_list_drop,
            commands::library::pro_library_list_order,
            commands::library::pro_library_list_items,
            commands::library::pro_library_item_note,
            commands::library::pro_library_import,
            commands::library::pro_library_export,
            commands::library::pro_library_export_notes,
            commands::library::pro_library_lookup,
            commands::library::pro_library_lookup_stop,
            commands::library::pro_library_lookup_settings,
            commands::library::pro_library_lookup_settings_set,
            commands::library::pro_library_candidate,
            commands::library::pro_library_meaning,
            commands::library::pro_library_brief_instructions,
            commands::library::pro_library_brief_instructions_set,
            commands::library::pro_library_briefs_again,
            commands::library::pro_library_brief_now,
            commands::library::pro_library_briefs,
            commands::library::pro_library_mend,
            commands::library::pro_library_source_add,
            commands::library::pro_library_source_on,
            commands::library::pro_library_source_rescan,
            commands::library::pro_library_source_remove,
            commands::library::library_count,
            commands::library::pro_library_remove_many,
            commands::library::pro_library_cite,
            commands::library::library_keep,
            commands::literature::pro_literature_papers,
            commands::literature::pro_literature_paper,
            commands::literature::pro_literature_read_cloud,
            commands::literature::pro_literature_for_dataset,
            commands::literature::pro_literature_models,
            commands::literature::pro_literature_runtime_remove,
            commands::literature::pro_literature_runtime_faster,
            commands::literature::pro_literature_model_download,
            commands::literature::pro_literature_model_remove,
            commands::literature::pro_literature_model_hosted,
            commands::literature::pro_literature_model_off,
            pro_compare_history,
            pro_compare_refs,
            pro_compare_changes,
            git_status,
            git_line_changes,
            git_show_text,
            close_dataset,
            dataset_is_open,
            view_dataset,
            run_query,
            dataset_meta,
            paper_info,
            rescan,
            pause_indexing,
            search,
            dataset_links,
            script_links,
            project_graph,
            replication_manifest,
            timeline,
            index_bulk_folder,
            column_lineage,
            column_names,
            definitions,
            variable_uses,
            project_duplicates,
            path_variables,
            set_path_variable,
            get_note,
            set_note,
            list_tags,
            list_smart_folders,
            add_smart_folder,
            remove_smart_folder,
            get_settings,
            system_language,
            set_settings,
            check_update,
            update_note,
            open_download_page,
            disk_space,
            app_usage,
            list_plugins,
            set_plugin_enabled,
            install_plugin,
            uninstall_plugin,
            plugin_folder,
            licence_status,
            set_licence,
            remove_licence,
            check_licence,
            open_pro_page,
            blueprint::pro_blueprint_ready,
            blueprint::pro_blueprint_reply,
            blueprint::pro_blueprint_ack,
            blueprint::pro_blueprint_db,
            blueprint::blueprint_status,
        ])
        .build(tauri::generate_context!())
        .expect("error while running frds")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                model::stop_all();
            }
            on_run_event(app, event)
        });
}

/// macOS sends files opened with frds (double-clicked in the Finder, or
/// dropped on its icon) as an event. The window asks for them with
/// `launch_target`, at start and on each `launch` event.
///
/// Clicking the Dock icon with the window closed opens it again.
#[cfg(target_os = "macos")]
fn on_run_event(app: &tauri::AppHandle, event: tauri::RunEvent) {
    match event {
        tauri::RunEvent::Opened { urls } => {
            let paths: Vec<PathBuf> = urls.iter().filter_map(|u| u.to_file_path().ok()).collect();
            let n = paths.len();
            app.state::<Launches>().0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).extend(paths);
            for _ in 0..n {
                let _ = app.emit("launch", ());
            }
            if n > 0 {
                show_main(app);
            }
        }
        tauri::RunEvent::Reopen { .. } => show_main(app),
        _ => {}
    }
}

/// On macOS, closing the window hides it and frds keeps running, as Mac apps do: the
/// agents' server, background jobs and indexing go on. frds ▸ Quit (Cmd+Q) ends it.
#[cfg(target_os = "macos")]
fn on_window_event(window: &tauri::Window, event: &tauri::WindowEvent) {
    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
        if window.label() == "main" {
            api.prevent_close();
            let _ = window.hide();
        }
    }
}

/// On Windows and Linux, closing the window quits frds, or keeps it running with its icon in the system tray, as
/// Settings say. Until the person has said, it quits, unless it is working for them in the background (agents may
/// connect, datasets are being read): then it asks once, and remembers the answer.
#[cfg(not(target_os = "macos"))]
fn on_window_event(window: &tauri::Window, event: &tauri::WindowEvent) {
    use settings::{Closing, OnClose};
    let tauri::WindowEvent::CloseRequested { api, .. } = event else { return };
    // In tests there is no tray to come back from.
    if window.label() != "main" || background() {
        return;
    }
    let app = window.app_handle().clone();
    let Some(state) = app.try_state::<Arc<App>>().map(|s| s.inner().clone()) else { return };
    let set = state.settings.get();
    match set.on_close.closing(set.agents || state.marks.working()) {
        Closing::Quit => {}
        Closing::Hide => {
            api.prevent_close();
            let _ = window.hide();
        }
        Closing::Ask => {
            api.prevent_close();
            let window = window.clone();
            std::thread::spawn(move || {
                let (keep, quit, cancel) = (t!("close.keep"), t!("close.quit"), t!("close.cancel"));
                let said = rfd::MessageDialog::new()
                    .set_level(rfd::MessageLevel::Info)
                    .set_title(t!("close.title"))
                    .set_description(t!("close.text"))
                    .set_buttons(rfd::MessageButtons::YesNoCancelCustom(keep.to_string(), quit.to_string(), cancel.to_string()))
                    .set_parent(&window)
                    .show();
                let chose = |on_close: OnClose| {
                    let mut s = state.settings.get();
                    s.on_close = on_close;
                    if let Ok(saved) = state.settings.set(s) {
                        let _ = app.emit("settings-changed", saved);
                    }
                };
                match said {
                    rfd::MessageDialogResult::Custom(c) if c == keep => {
                        chose(OnClose::Tray);
                        let _ = window.hide();
                    }
                    rfd::MessageDialogResult::Custom(c) if c == quit => {
                        chose(OnClose::Quit);
                        app.exit(0);
                    }
                    _ => {}
                }
            });
        }
    }
}

fn show_main(app: &tauri::AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.unminimize();
        let _ = w.show();
        let _ = w.set_focus();
    }
}

#[cfg(not(target_os = "macos"))]
fn on_run_event(_: &tauri::AppHandle, _: tauri::RunEvent) {}

#[cfg(test)]
mod version_tests {
    /// The app's version lives in package.json (which tauri.conf.json reads);
    /// Cargo.toml must say the same.
    #[test]
    fn versions_agree() {
        let pkg = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../package.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&pkg).unwrap();
        assert_eq!(v["version"].as_str(), Some(env!("CARGO_PKG_VERSION")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_stays_in_the_app() {
        let ok = |u: &str| stays_in_app(&tauri::Url::parse(u).unwrap());
        assert!(ok("http://tauri.localhost/index.html"));
        assert!(ok("tauri://localhost/"));
        assert!(ok("http://frds-plugin.localhost/pdf/index.js"));
        assert!(!ok("https://example.com/"));
        assert!(!ok("http://tauri.localhost.example.com/"));
        assert!(!ok("file:///C:/Windows/"));
    }
}
