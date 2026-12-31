//! frds Pro's literature library: every project's literature as one library
//! of papers, searched on this computer, with lists, tags, notes and cards
//! (`crate::shelf`, `crate::records`, `crate::lit_index`, `crate::lookup`).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use frds_pro_literature::card::Card;
use frds_pro_literature::library::{self, Ref};
use serde::Serialize;
use tauri::{Emitter, Manager};

use crate::commands::data::licensed;
use crate::commands::plugins::PluginState;
use crate::error::{Error, Result};
use crate::lit_index::Hit;
use crate::literature::{self, Reader};
use crate::lookup::Settings;
use crate::meaning::{self, Meaning};
use crate::records::{Imported, List, ListItem, Paper};
use crate::shelf::{self, Shelf};
use crate::store::Pdf;
use crate::{blocking, App, AppState};

type ShelfState<'a> = tauri::State<'a, Arc<Shelf>>;
type MeaningState<'a> = tauri::State<'a, Arc<Meaning>>;
type BriefState<'a> = tauri::State<'a, Arc<crate::brief::Briefer>>;

/// The library's folders: every project's literature folders, and the places outside every
/// project the user added. Those left out of the library are among them: their PDFs are still
/// kept up to date, or their papers would lose them.
pub(crate) fn roots(s: &App) -> Vec<String> {
    let mut all = s.library.folders_with_role(literature::ROLE).unwrap_or_default();
    all.extend(s.library.places().unwrap_or_default());
    all.sort();
    all.dedup();
    all
}

static SETTLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether frds has started and settled, for the work that would slow its start.
pub(crate) fn settled() -> bool {
    SETTLED.load(std::sync::atomic::Ordering::SeqCst)
}

/// Frds starts first. The work in the background that would slow it (a model on this computer
/// started for briefs or search by meaning, other projects' literature folders checked, papers'
/// publication details found) waits until the open project's files have been read and frds has
/// been quiet a few seconds: at least 8 seconds after it starts, at most 90.
pub(crate) fn settle(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let mut quiet = 0;
        while start.elapsed() < std::time::Duration::from_secs(90) {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let idle = app.try_state::<Arc<App>>().is_some_and(|s| s.indexer.idle());
            quiet = if idle { quiet + 1 } else { 0 };
            if quiet >= 4 && start.elapsed() >= std::time::Duration::from_secs(8) {
                break;
            }
        }
        SETTLED.store(true, std::sync::atomic::Ordering::SeqCst);
        resume_meaning(&app);
        resume_briefs(&app);
        if let Some(s) = app.try_state::<Arc<App>>() {
            catch_up_literature(&s);
        }
        auto_lookup(&app);
    });
}

/// Other projects' literature folders, unwatched while frds was closed: a project with a PDF the
/// index does not have is scanned. Only the literature folders are listed, not the projects.
fn catch_up_literature(s: &App) {
    let open: std::collections::HashSet<i64> = s.indexer.scope().folders.iter().map(|f| f.0).collect();
    for (id, root, within) in s.indexer.extra() {
        if open.contains(&id) {
            continue;
        }
        let known: std::collections::HashSet<String> = s
            .index
            .scope(&[root.to_string_lossy().into_owned()])
            .and_then(|sc| s.index.pdfs(&sc))
            .map(|p| p.into_iter().map(|x| crate::store::path_key_of(&x.path)).collect())
            .unwrap_or_default();
        let mut stack = vec![within.clone()];
        let mut new = false;
        while let Some(dir) = stack.pop() {
            let Ok(entries) = crate::cloud::read_dir(&dir) else { continue };
            for e in entries.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue;
                }
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    stack.push(p);
                } else if name.to_lowercase().ends_with(".pdf") && !known.contains(&crate::store::path_key_of(&p.to_string_lossy())) {
                    new = true;
                    break;
                }
            }
            if new {
                break;
            }
        }
        if new {
            s.indexer.scan_folder(id, root);
        }
    }
}

/// Papers lacking publication details found them, in the background, if the user has not turned
/// that off and a service is on: never while frds starts, nor after the user stopped lookups or
/// they failed paper after paper (until the settings change or the user asks), nor for a paper
/// whose lookup failed in this session.
pub(crate) fn auto_lookup(app: &tauri::AppHandle) {
    let (Some(sh), Some(plugins)) = (app.try_state::<Arc<Shelf>>(), app.try_state::<PluginState>()) else { return };
    if !settled() || licensed(&plugins).is_err() || sh.usable().is_err() || sh.lookups.running() || sh.lookups.held() {
        return;
    }
    let s = Settings::load(&sh.records);
    if !s.auto || s.services().is_empty() {
        return;
    }
    let Ok(ids) = sh.records.details_not_looked_up(100 + sh.lookups.failed()) else { return };
    let ids = sh.lookups.not_failed(ids, 100);
    if ids.is_empty() {
        return;
    }
    sh.lookups.add(&ids);
    let (sh, again) = (sh.inner().clone(), app.clone());
    crate::lookup::run(sh, move || {
        refresh(&again);
        changed(&again);
    });
}

/// Every project's literature folders watched, not only the open project's: a PDF put in one is
/// read and briefed wherever it is.
pub(crate) fn watch_literature(s: &App) {
    let spelt = |p: &str| crate::library::canonical_folder(std::path::Path::new(p)).unwrap_or_else(|_| std::path::PathBuf::from(p));
    let all = s.index.scope(&s.library.all_folders().unwrap_or_default()).map(|x| x.folders).unwrap_or_default();
    let all: Vec<(i64, std::path::PathBuf, std::path::PathBuf)> = all.into_iter().map(|(id, root)| (id, spelt(&root.to_string_lossy()), root)).collect();
    let mut extra: Vec<(i64, std::path::PathBuf, std::path::PathBuf)> = roots(s)
        .iter()
        .filter_map(|r| {
            let within = spelt(r);
            // The project folder it is in: the deepest one, if folders are nested. A place outside
            // every project is a folder of the index of its own.
            all.iter()
                .filter(|(_, root, _)| within.starts_with(root))
                .max_by_key(|(_, root, _)| root.as_os_str().len())
                .map(|(id, _, root)| (*id, root.clone(), within.clone()))
                .or_else(|| s.index.scope(std::slice::from_ref(r)).ok().and_then(|sc| sc.folders.first().map(|f| (f.0, f.1.clone(), within.clone()))))
        })
        .collect();
    extra.sort();
    extra.dedup();
    s.indexer.set_extra(extra);
}

/// The PDFs in every project's literature folders, as indexed, and those folders.
pub(crate) fn all_pdfs(s: &App) -> (Vec<Pdf>, Vec<String>) {
    let roots = roots(s);
    if roots.is_empty() {
        return (Vec::new(), roots);
    }
    let Ok(scope) = s.index.scope(&s.library.indexed_folders().unwrap_or_default()) else { return (Vec::new(), roots) };
    let mut pdfs = literature::in_folders(s.index.pdfs(&scope).unwrap_or_default(), &roots);
    // A place inside a project's folder is indexed twice: each PDF once.
    pdfs.dedup_by(|a, b| a.path == b.path);
    (pdfs, roots)
}

fn changed(app: &tauri::AppHandle) {
    let _ = app.emit("literature-changed", ());
}

/// Bring the library up to date with the literature folders, in the background, when frds Pro is in place.
pub(crate) fn refresh(app: &tauri::AppHandle) {
    let (Some(state), Some(plugins), Some(shelf)) = (app.try_state::<Arc<App>>(), app.try_state::<PluginState>(), app.try_state::<Arc<Shelf>>()) else { return };
    if licensed(&plugins).is_err() {
        return;
    }
    let s = state.inner().clone();
    let reader = app.try_state::<Arc<Reader>>().map(|r| r.inner().clone());
    let told = app.clone();
    shelf.refresh(
        move || all_pdfs(&s),
        reader,
        move |fresh| {
            changed(&told);
            refresh_meaning(&told);
            resume_briefs(&told);
            auto_lookup(&told);
            // The search is new: the PDFs are read again for their text.
            if fresh {
                crate::commands::literature::kick(&told);
            }
        },
    );
}

/// Why the user's records could not be opened, for the library to say.
pub(crate) fn broken(file: &std::path::Path, e: Error) -> shelf::Broken {
    shelf::Broken {
        why: e.to_string(),
        newer: crate::records::Records::is_newer(file),
        file: file.display().to_string(),
        backup: crate::records::Records::backups(file).into_iter().next().map(|b| b.0),
    }
}

/// Mend a library whose file could not be opened: the file is set aside, kept, as
/// `papers-damaged-<time>.sqlite`, and the newest backup restored in its place (`restore`) or a
/// new library begun. Not for a file saved by a newer frds.
#[tauri::command]
pub(crate) async fn pro_library_mend(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, restore: bool) -> Result<()> {
    licensed(&plugins)?;
    let Some(b) = shelf.broken.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone() else { return Ok(()) };
    if b.newer {
        return Err(Error::Other(b.why));
    }
    let file = PathBuf::from(&b.file);
    let sh = shelf.inner().clone();
    blocking(move || {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        for end in ["", "-wal", "-shm", "-journal"] {
            let f = PathBuf::from(format!("{}{end}", file.display()));
            if f.exists() {
                crate::own::rename(&f, file.with_file_name(format!("papers-damaged-{stamp}.sqlite{end}")))?;
            }
        }
        if restore {
            // The newest backup that opens.
            let mut restored = false;
            for (_, from) in crate::records::Records::backups(&file) {
                crate::own::copy_in(&from, &file)?;
                if sh.records.reopen(&file).is_ok() {
                    restored = true;
                    break;
                }
                let _ = crate::own::remove_file(&file);
            }
            if !restored {
                return Err(Error::Other(crate::t!("library.noBackup")));
            }
        } else {
            sh.records.reopen(&file)?;
        }
        *sh.broken.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        Ok(())
    })
    .await?;
    changed(&app);
    refresh(&app);
    Ok(())
}

/// A paper as the library's list shows it.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Row {
    id: i64,
    title: Option<String>,
    authors: Vec<String>,
    year: Option<i64>,
    venue: Option<String>,
    doi: Option<String>,
    doi_checked: bool,
    kind: Option<String>,
    /// The PDF to show, if it has one.
    path: Option<String>,
    copies: usize,
    /// Has a PDF in the open project's literature folders.
    in_project: bool,
    /// The sources in the library it comes from (`Source::key`).
    sources: Vec<String>,
    tags: Vec<String>,
    lists: Vec<i64>,
    designs: Vec<String>,
    databases: Vec<(String, String)>,
    /// The brief's one line, and the values the library is grouped by.
    tldr: Option<String>,
    topics: Vec<String>,
    facets: Facets,
    has_note: bool,
    has_abstract: bool,
    lookup: Option<String>,
    source: String,
    added: i64,
}

/// What a paper is grouped by: from its brief; until it has one, from what the rules read in its
/// PDF (methods and databases).
#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Facets {
    /// One of the brief's kinds.
    kind: Option<String>,
    /// JEL codes' first two characters (`G3`).
    fields: Vec<String>,
    /// Design ids (`did`).
    methods: Vec<String>,
    countries: Vec<String>,
    /// Database ids.
    data: Vec<String>,
    /// The sample's first and last years.
    period: Option<(i32, i32)>,
}

fn facets(brief: Option<&frds_pro_literature::brief::Brief>, designs: &[String], databases: &mut Vec<(String, String)>) -> Facets {
    let mut f = Facets { methods: designs.to_vec(), data: databases.iter().map(|d| d.0.clone()).collect(), ..Facets::default() };
    if let Some(b) = brief.filter(|b| !b.kind.is_empty()) {
        f.kind = Some(b.kind.clone());
        f.fields = b.fields();
        // A paper with a brief is grouped by it alone: the rules' reading only helped the model write it.
        f.methods = b.strategy.designs.clone();
        f.countries = b.data.countries.clone();
        f.data.clear();
        databases.clear();
        for id in b.databases() {
            if !f.data.contains(&id) {
                if let Some(d) = frds_pro_literature::catalogue::database(&id) {
                    databases.push((d.id.clone(), d.name.clone()));
                }
                f.data.push(id);
            }
        }
        f.period = (b.data.period_from > 0).then_some((b.data.period_from, b.data.period_to));
    }
    f
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LibraryView {
    papers: Vec<Row>,
    lists: Vec<List>,
    tags: Vec<(String, usize)>,
    /// Literature folders in all projects, and in the open one.
    folders: usize,
    project_folders: usize,
    /// Where the papers come from, each in the library or left out.
    sources: Vec<Source>,
    syncing: bool,
    error: Option<String>,
    lookup: LookupStatus,
    meaning: meaning::Status,
    /// Papers briefed by the literature model.
    briefs: crate::brief::Status,
    /// The literature model chosen, as the model button shows it.
    model: crate::commands::literature::ModelStatus,
    /// The user's records could not be opened.
    broken: Option<shelf::Broken>,
}

/// Where papers come from: a project's literature folder, a folder outside every project, or
/// papers imported from BibTeX.
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Source {
    /// The folder, or `imported`.
    key: String,
    /// `folder`, `place` or `imported`.
    kind: &'static str,
    /// The projects it is a literature folder of.
    projects: Vec<String>,
    /// A literature folder of the open project.
    here: bool,
    /// In the library, not left out.
    on: bool,
    /// The papers with a PDF in it, or imported.
    papers: usize,
    /// The folder is on this computer.
    found: bool,
}

/// The library's sources, the open project's first, then the other projects', the places and
/// what was imported.
fn sources(s: &App, papers: &[Paper], off: &[String]) -> Vec<Source> {
    let current = s.current().ok();
    let mut out: Vec<Source> = roots(s)
        .into_iter()
        .map(|f| {
            let projects = s.library.projects_with_role(&f, literature::ROLE).unwrap_or_default();
            Source {
                kind: if projects.is_empty() { "place" } else { "folder" },
                here: projects.iter().any(|p| Some(p.0) == current),
                projects: projects.into_iter().map(|p| p.1).collect(),
                on: !off.contains(&f),
                papers: papers.iter().filter(|p| p.copies.iter().any(|c| literature::under(&c.path, &f))).count(),
                found: std::path::Path::new(&f).is_dir(),
                key: f,
            }
        })
        .collect();
    let imported = papers.iter().filter(|p| p.source == "bibtex").count();
    if imported > 0 || off.iter().any(|o| o == crate::records::IMPORTED) {
        out.push(Source { key: crate::records::IMPORTED.into(), kind: "imported", projects: Vec::new(), here: false, on: !off.iter().any(|o| o == crate::records::IMPORTED), papers: imported, found: true });
    }
    let rank = |x: &Source| (!x.here, x.kind != "folder", x.kind == "imported", x.projects.first().map(|p| p.to_lowercase()), x.key.to_lowercase());
    out.sort_by_key(rank);
    out
}

/// The sources a paper comes from that are in the library.
fn sources_of(p: &Paper, sources: &[Source]) -> Vec<String> {
    sources
        .iter()
        .filter(|x| x.on && if x.kind == "imported" { p.source == "bibtex" } else { p.copies.iter().any(|c| literature::under(&c.path, &x.key)) })
        .map(|x| x.key.clone())
        .collect()
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LookupStatus {
    running: bool,
    /// (done, of) in this run.
    progress: Option<(usize, usize)>,
    error: Option<String>,
    /// Where a lookup asks, by name.
    services: Vec<&'static str>,
}

fn lookup_status(shelf: &Shelf) -> LookupStatus {
    let l = &shelf.lookups;
    LookupStatus {
        running: l.running(),
        progress: *l.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner),
        error: l.error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
        services: Settings::load(&shelf.records).services(),
    }
}

fn project_roots(s: &App) -> Vec<String> {
    let Ok(project) = s.current() else { return Vec::new() };
    s.library.folder_roles(project).unwrap_or_default().into_iter().filter(|(_, r)| r == literature::ROLE).map(|(p, _)| p).collect()
}

/// Each paper's text for search by meaning: its title and abstract, or the abstract its card read.
fn documents(sh: &Shelf, kept: Option<&crate::literature::Kept>) -> Vec<(i64, String)> {
    sh.records
        .papers()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|p| {
            let read = || shelf::from_pdf(&p, kept).card.map(|c| c.summary.into_iter().map(|e| e.sentence).collect::<Vec<_>>().join(" "));
            let abs = p.reference.abstract_.clone().filter(|a| !a.trim().is_empty()).or_else(read);
            meaning::document(p.reference.title.as_deref(), abs.as_deref()).map(|d| (p.id, d))
        })
        .collect()
}

/// Bring the papers' vectors up to date, in the background, when search by meaning is on.
pub(crate) fn refresh_meaning(app: &tauri::AppHandle) {
    let (Some(m), Some(sh)) = (app.try_state::<Arc<Meaning>>(), app.try_state::<Arc<Shelf>>()) else { return };
    let (sh, reader, told) = (sh.inner().clone(), app.try_state::<Arc<Reader>>().map(|r| r.inner().clone()), app.clone());
    m.refresh(move || documents(&sh, reader.as_ref().and_then(|r| r.kept().ok())), move || changed(&told));
}

/// The setting kept in the library: whether search by meaning is on.
const MEANING_ON: &str = "meaning";

/// Start search by meaning: llama.cpp and the embedding model downloaded if they are not here
/// (each checked against its published SHA-256), then the papers given their vectors. In
/// end-to-end tests of a debug build, a server of the test's own (`FRDS_E2E_EMBED`) instead.
pub(crate) fn start_meaning(app: &tauri::AppHandle) {
    let (Some(m), Some(reader)) = (app.try_state::<Arc<Meaning>>(), app.try_state::<Arc<Reader>>()) else { return };
    let (m, local, app) = (m.inner().clone(), reader.local.get().cloned().unwrap_or_default(), app.clone());
    if m.starting.swap(true, std::sync::atomic::Ordering::SeqCst) {
        return;
    }
    {
        let mut st = m.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        st.starting = true;
        // Tried again: what failed before is not said while it tries.
        st.error = None;
    }
    changed(&app);
    std::thread::spawn(move || {
        start_meaning_now(&m, &local, &app);
        m.starting.store(false, std::sync::atomic::Ordering::SeqCst);
        m.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).starting = false;
        changed(&app);
    });
}

fn start_meaning_now(m: &Arc<Meaning>, local: &std::path::Path, app: &tauri::AppHandle) {
    {
        #[cfg(debug_assertions)]
        if let Ok(at) = std::env::var("FRDS_E2E_EMBED") {
            m.use_embedder(Some(Arc::new(meaning::At(at))));
            refresh_meaning(app);
            return;
        }
        let told = app.clone();
        let tell = |what: &str, done: u64, total: u64| {
            m.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).download = Some((what.to_string(), done, total));
            // Told every few percent, not for every piece read.
            if total > 0 && (done * 50 / total) != ((done.saturating_sub(1 << 20)) * 50 / total) {
                changed(&told);
            }
        };
        let got = (|| -> Result<(PathBuf, PathBuf)> {
            let runtime = match crate::runtime::installed(local) {
                Some(r) => r,
                None => crate::runtime::fetch(local, |d, t| tell("runtime", d, t))?,
            };
            let listed = frds_pro_literature::model::ListedModel {
                id: meaning::MODEL_ID.into(),
                name: meaning::MODEL_NAME.into(),
                file: meaning::MODEL_FILE.into(),
                size: meaning::MODEL_SIZE,
                sha256: meaning::MODEL_SHA256.into(),
                licence: "Apache 2.0".into(),
                page: meaning::MODEL_PAGE.into(),
                link: model_link(),
                scores: String::new(),
                recommended: false,
                style: Default::default(),
            };
            let model = crate::commands::literature::download_model(&listed, &local.join("models"), |d, t| tell("model", d, t))?;
            Ok((runtime, model))
        })();
        m.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).download = None;
        match got {
            Ok((runtime, model)) => {
                m.use_embedder(Some(Arc::new(crate::model::Local::embedder(&runtime, &model))));
                refresh_meaning(app);
            }
            Err(e) => m.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).error = Some(e.to_string()),
        }
    }
}

/// At start: search by meaning as the user left it, with frds Pro in place and what it needs here
/// already; it never downloads unasked (a model removed leaves it off until turned on again).
pub(crate) fn resume_meaning(app: &tauri::AppHandle) {
    let (Some(sh), Some(plugins), Some(reader)) = (app.try_state::<Arc<Shelf>>(), app.try_state::<PluginState>(), app.try_state::<Arc<Reader>>()) else { return };
    if !settled() || licensed(&plugins).is_err() || sh.records.setting(MEANING_ON).as_deref() != Some("on") {
        return;
    }
    let local = reader.local.get().cloned().unwrap_or_default();
    let here = crate::runtime::installed(&local).is_some() && std::fs::metadata(local.join("models").join(meaning::MODEL_FILE)).is_ok_and(|f| f.len() == meaning::MODEL_SIZE);
    if here || (cfg!(debug_assertions) && std::env::var("FRDS_E2E_EMBED").is_ok()) {
        start_meaning(app);
    }
}

/// Turn search by meaning on (downloading what it needs, about 150 MB, the first time) or off.
#[tauri::command]
pub(crate) fn pro_library_meaning(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, meaning: MeaningState<'_>, on: bool) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    shelf.records.set_setting(MEANING_ON, Some(if on { "on" } else { "off" }))?;
    if on {
        start_meaning(&app);
    } else {
        meaning.use_embedder(None);
        changed(&app);
    }
    Ok(())
}

/// The setting kept in the library: whether papers are briefed by the literature model (named
/// for the distillation that came before).
const BRIEFS_ON: &str = "distil";

/// Brief the papers without a brief, when the user turned it on and a model is chosen (no
/// download is ever started for it). Each few papers the search is brought up to date.
pub(crate) fn resume_briefs(app: &tauri::AppHandle) {
    let (Some(sh), Some(plugins), Some(reader), Some(br)) = (app.try_state::<Arc<Shelf>>(), app.try_state::<PluginState>(), app.try_state::<Arc<Reader>>(), app.try_state::<Arc<crate::brief::Briefer>>()) else { return };
    // Not while frds starts: a model on this computer takes its memory and GPU (`settle`).
    // A run going on is left to go on (one stopped and winding down is followed by a new one).
    if !settled() || licensed(&plugins).is_err() || sh.usable().is_err() || sh.records.setting(BRIEFS_ON).as_deref() != Some("on") {
        return;
    }
    let provider = reader.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|m| m.1.clone());
    let told = app.clone();
    br.start(sh.inner().clone(), provider, briefs_on(sh.inner().clone()), move || after_briefs(&told));
}

/// Whether briefs are on, asked as a run goes.
fn briefs_on(sh: Arc<Shelf>) -> impl Fn() -> bool + Send + 'static {
    move || sh.records.setting(BRIEFS_ON).as_deref() == Some("on")
}

/// Brief these papers now, whether briefs are on or they have a brief already: the user asked.
#[tauri::command]
pub(crate) fn pro_library_brief_now(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, reader: tauri::State<'_, Arc<Reader>>, briefs: BriefState<'_>, ids: Vec<i64>) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    let provider = reader.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|m| m.1.clone());
    crate::brief::need_model(&provider)?;
    briefs.want(&ids);
    let told = app.clone();
    // A run going on takes them next; otherwise one starts for them.
    briefs.start(shelf.inner().clone(), provider, briefs_on(shelf.inner().clone()), move || after_briefs(&told));
    changed(&app);
    Ok(())
}

/// A few papers briefed: their search entries written, the page told.
fn after_briefs(app: &tauri::AppHandle) {
    let Some(sh) = app.try_state::<Arc<Shelf>>() else { return };
    let (sh, reader, told) = (sh.inner().clone(), app.try_state::<Arc<Reader>>().map(|r| r.inner().clone()), app.clone());
    std::thread::spawn(move || {
        let _ = sh.update_entries(reader.as_ref().and_then(|r| r.kept().ok()));
        // A brief may have given a paper its DOI: its details found by it.
        auto_lookup(&told);
        changed(&told);
    });
}

/// Turn briefing papers with the literature model on (it starts now) or off (it stops after the paper it is on).
#[tauri::command]
pub(crate) fn pro_library_briefs(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, reader: tauri::State<'_, Arc<Reader>>, briefs: BriefState<'_>, on: bool) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    if on {
        crate::brief::need_model(&reader.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|m| m.1.clone()))?;
    }
    shelf.records.set_setting(BRIEFS_ON, Some(if on { "on" } else { "off" }))?;
    if on {
        resume_briefs(&app);
    } else {
        briefs.stop();
        // The paper being read is let go, not finished: the model's memory and GPU come back now.
        crate::model::stop_readers();
    }
    changed(&app);
    Ok(())
}

/// The instructions the literature model is given to write a brief: the user's own, if they
/// wrote them, and frds's.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Instructions {
    own: Option<String>,
    frds: String,
}

#[tauri::command]
pub(crate) fn pro_library_brief_instructions(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>) -> Result<Instructions> {
    licensed(&plugins)?;
    shelf.usable()?;
    Ok(Instructions { own: shelf.records.setting(crate::brief::INSTRUCTIONS), frds: frds_pro_literature::brief::INSTRUCTIONS.to_string() })
}

/// Write the instructions to the literature model (None: frds's again). Briefs written already
/// stay until they are written again.
#[tauri::command]
pub(crate) fn pro_library_brief_instructions_set(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, text: Option<String>) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    let own = text.filter(|t| !t.trim().is_empty() && t.trim() != frds_pro_literature::brief::INSTRUCTIONS.trim());
    shelf.records.set_setting(crate::brief::INSTRUCTIONS, own.as_deref())
}

/// Write every paper's brief again (with the instructions as they are now), each shown until its
/// new one is written; started now if briefs are on.
#[tauri::command]
pub(crate) fn pro_library_briefs_again(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, briefs: BriefState<'_>) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    shelf.records.brief_again()?;
    // A run going on finishes the paper it is on with the instructions it began with; the next
    // run takes the new ones.
    briefs.stop();
    let told = app.clone();
    std::thread::spawn(move || {
        let br = told.try_state::<Arc<crate::brief::Briefer>>().map(|b| b.inner().clone());
        while br.as_ref().is_some_and(|b| b.running()) {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        resume_briefs(&told);
        changed(&told);
    });
    changed(&app);
    Ok(())
}

/// The library: every paper, with lists, tags and how syncing and lookups are going.
#[tauri::command]
pub(crate) async fn pro_library(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, reader: tauri::State<'_, Arc<Reader>>, meaning: MeaningState<'_>, briefs: BriefState<'_>) -> Result<LibraryView> {
    licensed(&plugins)?;
    let (s, sh, r, mn, br) = (state.inner().clone(), shelf.inner().clone(), reader.inner().clone(), meaning.inner().clone(), briefs.inner().clone());
    let view = blocking(move || {
        let kept = r.kept().ok();
        let mut briefs = sh.records.all_briefs().unwrap_or_default();
        let here = project_roots(&s);
        let all = sh.records.papers()?;
        let off = sh.records.sources_off();
        let srcs = sources(&s, &all, &off);
        // A paper whose every source is left out is not shown.
        let out = sh.records.left_out().unwrap_or_default();
        let papers = all
            .into_iter()
            .filter(|p| !out.contains(&p.id))
            .map(|p| {
                let got = shelf::from_pdf(&p, kept);
                let designs: Vec<String> = got.card.map(|c| c.designs.into_iter().map(|d| d.id).collect()).unwrap_or_default();
                let mut databases = got.databases;
                let brief = briefs.remove(&p.id);
                let facets = facets(brief.as_ref(), &designs, &mut databases);
                let (tldr, topics) = brief.map(|b| (Some(b.tldr).filter(|t| !t.is_empty()), b.topics)).unwrap_or_default();
                Row {
                    id: p.id,
                    path: Shelf::viewable(&p),
                    copies: p.copies.len(),
                    in_project: p.copies.iter().any(|c| here.iter().any(|h| literature::under(&c.path, h))),
                    sources: sources_of(&p, &srcs),
                    designs: facets.methods.clone(),
                    databases,
                    tldr,
                    topics,
                    facets,
                    has_abstract: p.reference.abstract_.as_deref().is_some_and(|a| !a.trim().is_empty()),
                    title: p.reference.title,
                    authors: p.reference.authors,
                    year: p.reference.year,
                    venue: p.reference.venue,
                    doi: p.reference.doi,
                    doi_checked: p.doi_checked,
                    kind: p.reference.kind,
                    tags: p.tags,
                    lists: p.lists,
                    has_note: p.has_note,
                    lookup: p.lookup.map(|l| l.outcome),
                    source: p.source,
                    added: p.added,
                }
            })
            .collect();
        let status = sh.status.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        Ok(LibraryView {
            papers,
            lists: sh.records.lists()?,
            tags: sh.records.all_tags()?,
            folders: roots(&s).len(),
            project_folders: here.len(),
            sources: srcs,
            syncing: status.syncing,
            error: status.error,
            lookup: lookup_status(&sh),
            broken: sh.broken.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
            briefs: br.status(&sh, sh.records.setting(BRIEFS_ON).as_deref() == Some("on")),
            model: crate::commands::literature::model_status(&r),
            meaning: meaning::Status {
                here: std::fs::metadata(r.local.get().cloned().unwrap_or_default().join("models").join(meaning::MODEL_FILE)).is_ok_and(|f| f.len() == meaning::MODEL_SIZE),
                ..mn.status()
            },
        })
    })
    .await?;
    // The first look, or one after a pass: the library is brought up to date in the background.
    if !view.syncing && shelf.records.papers().map(|p| p.is_empty()).unwrap_or(true) && view.folders > 0 {
        refresh(&app);
    }
    Ok(view)
}

/// What came of adding a folder to the library.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Added {
    /// The source: the folder added, or the one it is in when it was there already.
    key: String,
    /// The project it is a literature folder of, if it is in one.
    project: Option<String>,
    /// It was in the library already.
    already: bool,
}

/// Add a folder to the library. One inside a project's folder becomes that project's literature
/// folder (the open project's, if it is in it), as choosing Use as literature folder would make
/// it; one outside every project is a place of its own. A folder in the library already, or in
/// one that is, adds nothing.
#[tauri::command]
pub(crate) async fn pro_library_source_add(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>) -> Result<Option<Added>> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    let asker = app.clone();
    let added = blocking(move || {
        let Some(path) = pick_source(&asker) else { return Ok(None) };
        let folder = crate::library::canonical_folder(&path)?.to_string_lossy().into_owned();
        if let Some(have) = roots(&s).into_iter().find(|r| literature::same_folder(r, &folder) || literature::under(&folder, r)) {
            let project = s.library.projects_with_role(&have, literature::ROLE)?.into_iter().next().map(|p| p.1);
            return Ok(Some(Added { key: have, project, already: true }));
        }
        let current = s.current().ok();
        let mut projects = s.library.projects()?;
        projects.sort_by_key(|p| Some(p.id) != current);
        if let Some(p) = projects.iter().find(|p| p.folders.iter().any(|f| literature::same_folder(f, &folder) || literature::under(&folder, f))) {
            s.library.set_folder_role(p.id, &folder, Some(literature::ROLE))?;
            return Ok(Some(Added { key: folder, project: Some(p.name.clone()), already: false }));
        }
        s.library.add_place(&folder)?;
        Ok(Some(Added { key: folder, project: None, already: false }))
    })
    .await?;
    if let Some(a) = added.as_ref().filter(|a| !a.already) {
        sources_changed(&app, Some(&a.key));
    }
    Ok(added)
}

/// Asks for a folder of papers to add to the library; None if the person cancels.
fn pick_source(app: &tauri::AppHandle) -> Option<PathBuf> {
    use tauri_plugin_dialog::DialogExt;
    // End-to-end tests cannot click a dialog; a debug build takes the folder from them.
    #[cfg(debug_assertions)]
    if let Ok(f) = std::env::var("FRDS_E2E_PICK_SOURCE") {
        return Some(PathBuf::from(f));
    }
    app.dialog().file().set_title(crate::t!("library.addWhat")).blocking_pick_folder()?.into_path().ok()
}

/// Put a source back in the library, or leave it out: its papers are kept, with their notes,
/// tags and briefs, but not shown, briefed or looked up until it is put back.
#[tauri::command]
pub(crate) fn pro_library_source_on(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, key: String, on: bool) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    shelf.records.set_source_on(&key, on)?;
    crate::commands::literature::kick(&app);
    resume_briefs(&app);
    auto_lookup(&app);
    changed(&app);
    let _ = app.emit("literature", serde_json::json!({}));
    Ok(())
}

/// Look through a source's folder again for PDFs added, changed or gone.
#[tauri::command]
pub(crate) fn pro_library_source_rescan(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, key: String) -> Result<()> {
    licensed(&plugins)?;
    let s = state.inner();
    // The open project's folders are scanned whole; another's, or a place, as it is watched.
    let open = s.indexer.scope().folders.into_iter().find(|(_, root)| literature::same_folder(&root.to_string_lossy(), &key) || literature::under(&key, &root.to_string_lossy()));
    let job = open.or_else(|| s.indexer.extra().into_iter().find(|(_, _, within)| literature::same_folder(&within.to_string_lossy(), &key)).map(|(id, root, _)| (id, root)));
    if let Some((id, root)) = job {
        s.indexer.scan_folder(id, root);
    }
    crate::commands::literature::kick(&app);
    refresh(&app);
    Ok(())
}

/// Stop using a folder: it is no longer a literature folder of any project, nor a place in the
/// library. Its papers stay, with their notes and briefs, without its PDFs.
#[tauri::command]
pub(crate) fn pro_library_source_remove(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, key: String) -> Result<()> {
    licensed(&plugins)?;
    if key == crate::records::IMPORTED {
        return Ok(());
    }
    for (project, _) in state.library.projects_with_role(&key, literature::ROLE)? {
        state.library.set_folder_role(project, &key, None)?;
    }
    state.library.remove_place(&key)?;
    if shelf.usable().is_ok() {
        shelf.records.set_source_on(&key, true)?;
    }
    sources_changed(&app, None);
    Ok(())
}

/// The library's folders changed: watched, read and the library brought up to date. A folder
/// added (`scan`) is looked through now, unless it is the open project's, which is already.
fn sources_changed(app: &tauri::AppHandle, scan: Option<&str>) {
    if let Some(s) = app.try_state::<Arc<App>>() {
        watch_literature(&s);
        if let Some(folder) = scan {
            let open = s.indexer.scope().folders;
            let watched = s.indexer.extra().into_iter().find(|(_, _, within)| literature::same_folder(&within.to_string_lossy(), folder));
            if let Some((id, root, _)) = watched.filter(|(id, ..)| !open.iter().any(|f| f.0 == *id)) {
                s.indexer.scan_folder(id, root);
            }
        }
    }
    let _ = app.emit("folder-roles", ());
    crate::commands::literature::kick(app);
    refresh(app);
    changed(app);
}

/// Search the library: the papers matching, best first, each with a passage that matched.
#[tauri::command]
pub(crate) async fn pro_library_search(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, meaning: MeaningState<'_>, query: String) -> Result<Vec<Hit>> {
    licensed(&plugins)?;
    shelf.usable()?;
    let (sh, mn) = (shelf.inner().clone(), meaning.inner().clone());
    blocking(move || {
        let words = sh.index.search(&query, 2000)?;
        // Words a reader typed are met in meaning too, when search by meaning is on; a failing
        // model leaves the word search as it is.
        let near = if meaning::plain(&query) {
            mn.nearest(&query).unwrap_or_else(|e| {
                mn.failed(&e);
                Vec::new()
            })
        } else {
            Vec::new()
        };
        if near.is_empty() {
            return Ok(words);
        }
        let ids: Vec<i64> = words.iter().map(|h| h.id).collect();
        let near_ids: Vec<i64> = near.iter().map(|n| n.0).collect();
        let mut by_id: HashMap<i64, Hit> = words.into_iter().map(|h| (h.id, h)).collect();
        let total = ids.len() + near_ids.len();
        Ok(meaning::fuse(&ids, &near_ids)
            .into_iter()
            .enumerate()
            .map(|(rank, (id, only_meaning))| {
                let mut h = by_id.remove(&id).unwrap_or(Hit { id, score: 0.0, snippet: None, meaning: true });
                h.meaning = only_meaning;
                // The page sorts by score: the fused order, best first.
                h.score = (total - rank) as f32;
                h
            })
            .collect())
    })
    .await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Detail {
    paper: Paper,
    note: String,
    card: Option<Card>,
    /// Its brief, written by the literature model.
    brief: Option<frds_pro_literature::brief::Brief>,
    databases: Vec<(String, String)>,
    /// The PDF to show.
    path: Option<String>,
}

#[tauri::command]
pub(crate) async fn pro_library_paper(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, reader: tauri::State<'_, Arc<Reader>>, id: i64) -> Result<Detail> {
    licensed(&plugins)?;
    shelf.usable()?;
    let (sh, r) = (shelf.inner().clone(), reader.inner().clone());
    blocking(move || {
        let paper = sh.records.paper(id)?.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        let got = shelf::from_pdf(&paper, r.kept().ok());
        Ok(Detail { note: sh.records.note(id)?, card: got.card, brief: sh.records.brief(id)?.map(|d| d.1).filter(|b| !b.kind.is_empty()), databases: got.databases, path: Shelf::viewable(&paper), paper })
    })
    .await
}

/// After a change: the library's search brought up to date, and the page told.
/// Where search by meaning's model is downloaded from: Hugging Face, except that end-to-end tests
/// of a debug build serve it themselves (`FRDS_E2E_MODEL_LINK`).
fn model_link() -> String {
    #[cfg(debug_assertions)]
    if let Ok(link) = std::env::var("FRDS_E2E_MODEL_LINK") {
        return link;
    }
    meaning::MODEL_LINK.into()
}

/// How old today's backup may be when the library changes before it is made again.
fn backup_again() -> std::time::Duration {
    #[cfg(debug_assertions)]
    if let Some(s) = std::env::var("FRDS_E2E_BACKUP_SECS").ok().and_then(|s| s.parse().ok()) {
        return std::time::Duration::from_secs(s);
    }
    std::time::Duration::from_secs(600)
}

fn after(app: &tauri::AppHandle) {
    refresh(app);
}

macro_rules! change {
    ($app:expr, $plugins:expr, $shelf:expr, |$sh:ident| $body:expr) => {{
        licensed(&$plugins)?;
        $shelf.usable()?;
        let $sh = $shelf.inner().clone();
        let out = blocking(move || {
            let out = $body;
            if out.is_ok() {
                // A change, and today's backup made again if it is older than this.
                if let Err(e) = $sh.records.back_up(Some(backup_again())) {
                    eprintln!("library backup: {e}");
                }
            }
            out
        })
        .await?;
        after(&$app);
        Ok(out)
    }};
}

#[tauri::command]
pub(crate) async fn pro_library_edit(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64, reference: Ref) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.edit(id, &reference))
}

#[tauri::command]
pub(crate) async fn pro_library_add(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, reference: Ref) -> Result<i64> {
    change!(app, plugins, shelf, |sh| sh.records.add(&reference, "manual"))
}

#[tauri::command]
pub(crate) async fn pro_library_remove(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.remove(id))
}

/// Papers removed together: those of `ids` without a PDF (one with a PDF is the folder's).
#[tauri::command]
pub(crate) async fn pro_library_remove_many(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, ids: Vec<i64>) -> Result<usize> {
    change!(app, plugins, shelf, |sh| {
        let without: Vec<i64> = sh.records.papers_by_id(&ids)?.into_iter().filter(|p| p.copies.is_empty()).map(|p| p.id).collect();
        for id in &without {
            sh.records.remove(*id)?;
        }
        Ok(without.len())
    })
}

#[tauri::command]
pub(crate) async fn pro_library_merge(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, keep: i64, gone: i64) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.merge(keep, gone))
}

#[tauri::command]
pub(crate) async fn pro_library_split(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, path: String) -> Result<i64> {
    change!(app, plugins, shelf, |sh| sh.records.split(&path))
}

#[tauri::command]
pub(crate) async fn pro_library_tags(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64, tags: Vec<String>) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.set_tags(id, &tags))
}

#[tauri::command]
pub(crate) async fn pro_library_note(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64, body: String) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.set_note(id, &body))
}

#[tauri::command]
pub(crate) async fn pro_library_list_create(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, name: String, papers: Vec<i64>) -> Result<i64> {
    change!(app, plugins, shelf, |sh| {
        let id = sh.records.create_list(&name)?;
        sh.records.add_to_list(id, &papers)?;
        Ok(id)
    })
}

#[tauri::command]
pub(crate) async fn pro_library_list_update(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64, name: String, note: String) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.update_list(id, &name, &note))
}

#[tauri::command]
pub(crate) async fn pro_library_list_remove(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.remove_list(id))
}

#[tauri::command]
pub(crate) async fn pro_library_list_add(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, list: i64, papers: Vec<i64>) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.add_to_list(list, &papers))
}

#[tauri::command]
pub(crate) async fn pro_library_list_drop(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, list: i64, papers: Vec<i64>) -> Result<()> {
    change!(app, plugins, shelf, |sh| sh.records.remove_from_list(list, &papers))
}

#[tauri::command]
pub(crate) async fn pro_library_list_order(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, list: i64, papers: Vec<i64>) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    let sh = shelf.inner().clone();
    blocking(move || sh.records.order_list(list, &papers)).await
}

#[tauri::command]
pub(crate) async fn pro_library_list_items(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, list: i64) -> Result<Vec<ListItem>> {
    licensed(&plugins)?;
    shelf.usable()?;
    let sh = shelf.inner().clone();
    blocking(move || sh.records.list_items(list)).await
}

#[tauri::command]
pub(crate) async fn pro_library_item_note(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, list: i64, paper: i64, note: String) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    let sh = shelf.inner().clone();
    blocking(move || sh.records.set_item_note(list, paper, &note)).await
}

/// A BibTeX or BibLaTeX file the person picks, read into the library; nothing if they cancel.
#[tauri::command]
pub(crate) async fn pro_library_import(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>) -> Result<Option<Imported>> {
    licensed(&plugins)?;
    shelf.usable()?;
    let sh = shelf.inner().clone();
    let a = app.clone();
    let out = blocking(move || {
        let Some(path) = pick_file(&a) else { return Ok(None) };
        // Older reference managers write Windows-1252.
        let (text, _) = frds_pro_compare::decode::decode(&std::fs::read(&path)?);
        let (entries, skipped) = library::read_bibtex(&text);
        sh.records.import(&entries, skipped).map(Some)
    })
    .await?;
    after(&app);
    Ok(out)
}

/// Asks for a BibTeX file to read; None if the person cancels.
fn pick_file(app: &tauri::AppHandle) -> Option<PathBuf> {
    use tauri_plugin_dialog::DialogExt;
    // End-to-end tests cannot click a dialog; a debug build takes the file from them.
    #[cfg(debug_assertions)]
    if let Ok(f) = std::env::var("FRDS_E2E_PICK_FILE") {
        return Some(PathBuf::from(f));
    }
    app.dialog().file().set_title(crate::t!("library.importWhat")).add_filter("BibTeX", &["bib", "bibtex"]).blocking_pick_file()?.into_path().ok()
}

/// Papers saved as BibTeX in a new file, in a folder the person picks; nothing if they cancel.
#[tauri::command]
pub(crate) async fn pro_library_export(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, papers: Vec<i64>, name: String) -> Result<Option<PathBuf>> {
    licensed(&plugins)?;
    let sh = shelf.inner().clone();
    blocking(move || {
        let text = library::write_bibtex(&sh.records.cite_keys(&papers)?);
        let Some(folder) = crate::own::pick_folder(&app, &crate::t!("library.exportWhere")) else { return Ok(None) };
        let file = format!("{}.bib", file_name(&name, "library"));
        crate::own::write_new(&folder, &file, text).map(Some).map_err(|e| Error::Other(e.to_string()))
    })
    .await
}

/// A paper's citation: its key (kept from then on), its BibTeX and an author-date reference.
#[derive(Serialize)]
pub(crate) struct Cite {
    key: String,
    bibtex: String,
    reference: String,
}

#[tauri::command]
pub(crate) async fn pro_library_cite(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64) -> Result<Cite> {
    licensed(&plugins)?;
    shelf.usable()?;
    let sh = shelf.inner().clone();
    blocking(move || {
        let entries = sh.records.cite_keys(&[id])?;
        let (key, r) = entries.first().cloned().ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        Ok(Cite { bibtex: library::write_bibtex(&entries), reference: library::reference(&r), key })
    })
    .await
}

/// A name made safe for a file: no characters a file name cannot have.
fn file_name(name: &str, or: &str) -> String {
    let n: String = name.chars().map(|c| if "\\/:*?\"<>|".contains(c) || c.is_control() { ' ' } else { c }).collect();
    let n = n.split_whitespace().collect::<Vec<_>>().join(" ");
    let n: String = n.chars().take(80).collect();
    if n.trim_matches('.').is_empty() { or.to_string() } else { n }
}

/// The library as Markdown notes, as new files in a folder the person picks: one per paper (its
/// details, card with pages, tags and note), one per list, and one each by design and database,
/// linked to each other as `[[name]]`, as Obsidian and other note apps read them.
#[tauri::command]
pub(crate) async fn pro_library_export_notes(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, reader: tauri::State<'_, Arc<Reader>>) -> Result<Option<usize>> {
    licensed(&plugins)?;
    let (sh, r) = (shelf.inner().clone(), reader.inner().clone());
    blocking(move || {
        let notes = notes_of(&sh, r.kept().ok())?;
        let Some(folder) = crate::own::pick_folder(&app, &crate::t!("library.exportWhere")) else { return Ok(None) };
        for (name, body) in &notes {
            crate::own::write_new(&folder, &format!("{name}.md"), body).map_err(|e| Error::Other(e.to_string()))?;
        }
        Ok(Some(notes.len()))
    })
    .await
}

/// How many papers the library holds, with or without frds Pro (none if its file cannot be opened).
#[tauri::command]
pub(crate) async fn library_count(shelf: ShelfState<'_>) -> Result<usize> {
    if shelf.usable().is_err() {
        return Ok(0);
    }
    // Off the window's thread: the library may be busy taking in a folder of PDFs.
    let sh = shelf.inner().clone();
    blocking(move || Ok(sh.records.papers().map(|p| p.len()).unwrap_or(0))).await
}

/// The whole library, as BibTeX and Markdown notes, in a folder the person picks: with or without
/// frds Pro, so a person's papers, notes, tags and lists are always theirs to take.
#[tauri::command]
pub(crate) async fn library_keep(app: tauri::AppHandle, shelf: ShelfState<'_>, reader: tauri::State<'_, Arc<Reader>>) -> Result<Option<usize>> {
    shelf.usable()?;
    let (sh, r) = (shelf.inner().clone(), reader.inner().clone());
    blocking(move || {
        let ids: Vec<i64> = sh.records.papers()?.iter().map(|p| p.id).collect();
        let bib = library::write_bibtex(&sh.records.cite_keys(&ids)?);
        let notes = notes_of(&sh, r.kept().ok())?;
        let Some(folder) = crate::own::pick_folder(&app, &crate::t!("library.exportWhere")) else { return Ok(None) };
        crate::own::write_new(&folder, "library.bib", bib).map_err(|e| Error::Other(e.to_string()))?;
        for (name, body) in &notes {
            crate::own::write_new(&folder, &format!("{name}.md"), body).map_err(|e| Error::Other(e.to_string()))?;
        }
        Ok(Some(ids.len()))
    })
    .await
}

/// The Markdown notes of the library, by file name (without `.md`).
pub(crate) fn notes_of(sh: &Shelf, kept: Option<&literature::Kept>) -> Result<Vec<(String, String)>> {
    let papers = sh.records.papers()?;
    let keys: HashMap<i64, String> = sh.records.cite_keys(&papers.iter().map(|p| p.id).collect::<Vec<_>>())?.into_iter().zip(&papers).map(|((k, _), p)| (p.id, file_name(&k, "paper"))).collect();
    let lists = sh.records.lists()?;
    let list_names: HashMap<i64, String> = lists.iter().map(|l| (l.id, file_name(&format!("List - {}", l.name), "List"))).collect();
    let mut by_design: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut by_db: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut out = Vec::new();
    for p in &papers {
        let got = shelf::from_pdf(p, kept);
        let r = &p.reference;
        let mut md = format!("# {}\n\n", r.title.as_deref().unwrap_or("Untitled"));
        let mut line = |k: &str, v: Option<String>| {
            if let Some(v) = v.filter(|v| !v.is_empty()) {
                md.push_str(&format!("- **{k}:** {v}\n"));
            }
        };
        line("Authors", Some(r.authors.join("; ")));
        line("Year", r.year.map(|y| y.to_string()));
        line("Venue", r.venue.clone());
        line("DOI", r.doi.as_ref().map(|d| format!("[{d}](https://doi.org/{})", library::doi_in_link(d))));
        line("Tags", Some(p.tags.iter().map(|t| format!("#{}", t.replace(' ', "-"))).collect::<Vec<_>>().join(" ")));
        line("Lists", Some(p.lists.iter().filter_map(|l| list_names.get(l)).map(|n| format!("[[{n}]]")).collect::<Vec<_>>().join(", ")));
        line("PDF", Shelf::viewable(p));
        if let Some(a) = r.abstract_.as_deref().filter(|a| !a.trim().is_empty()) {
            md.push_str(&format!("\n## Abstract\n\n{a}\n"));
        }
        if let Some(c) = &got.card {
            let part = |md: &mut String, title: &str, ev: &[frds_pro_literature::Evidence]| {
                if !ev.is_empty() {
                    md.push_str(&format!("\n## {title}\n\n"));
                    for e in ev {
                        md.push_str(&format!("> {} (p. {})\n\n", e.sentence, e.page));
                    }
                }
            };
            if r.abstract_.is_none() {
                part(&mut md, "Summary (from the PDF)", &c.summary);
            }
            part(&mut md, "Question", &c.question);
            if !c.designs.is_empty() {
                md.push_str("\n## Design\n\n");
                for d in &c.designs {
                    let n = file_name(&format!("Design - {}", d.name), "Design");
                    by_design.entry(n.clone()).or_default().push(p.id);
                    md.push_str(&format!("- [[{n}]]{}\n", d.evidence.first().map(|e| format!(": \"{}\" (p. {})", e.sentence, e.page)).unwrap_or_default()));
                }
            }
            part(&mut md, "Instrument", &c.instrument);
            part(&mut md, "Findings", &c.findings);
            part(&mut md, "Conclusion", &c.conclusion);
        }
        if !got.databases.is_empty() {
            md.push_str("\n## Data\n\n");
            for (_, name) in &got.databases {
                let n = file_name(&format!("Data - {name}"), "Data");
                by_db.entry(n.clone()).or_default().push(p.id);
                md.push_str(&format!("- [[{n}]]\n"));
            }
        }
        let note = sh.records.note(p.id)?;
        if !note.trim().is_empty() {
            md.push_str(&format!("\n## Note\n\n{note}\n"));
        }
        out.push((keys[&p.id].clone(), md));
    }
    let title_of = |id: &i64| papers.iter().find(|p| p.id == *id).and_then(|p| p.reference.title.clone()).unwrap_or_default();
    let index_note = |title: &str, ids: &[i64], items: Option<&[ListItem]>| {
        let mut md = format!("# {title}\n\n");
        for id in ids {
            let note = items.and_then(|it| it.iter().find(|i| i.paper == *id)).map(|i| i.note.clone()).filter(|n| !n.is_empty()).map(|n| format!(" — {n}")).unwrap_or_default();
            md.push_str(&format!("- [[{}]] {}{note}\n", keys[id], title_of(id)));
        }
        md
    };
    for l in &lists {
        let items = sh.records.list_items(l.id)?;
        let ids: Vec<i64> = items.iter().map(|i| i.paper).collect();
        let mut md = index_note(&l.name, &ids, Some(&items));
        if !l.note.trim().is_empty() {
            md = md.replacen('\n', &format!("\n{}\n", l.note), 1);
        }
        out.push((list_names[&l.id].clone(), md));
    }
    for (name, ids) in by_design.iter().chain(&by_db) {
        out.push((name.clone(), index_note(name, ids, None)));
    }
    Ok(out)
}

/// Look papers up, after those waiting, in the background.
#[tauri::command]
pub(crate) async fn pro_library_lookup(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, ids: Vec<i64>) -> Result<()> {
    licensed(&plugins)?;
    shelf.usable()?;
    let sh = shelf.inner().clone();
    if Settings::load(&sh.records).services().is_empty() {
        return Err(Error::Other(crate::t!("library.noServices")));
    }
    // Asked: lookups held after a stop or failures go on.
    sh.lookups.release();
    sh.lookups.add(&ids);
    let told = app.clone();
    crate::lookup::run(sh, move || {
        refresh(&told);
        changed(&told);
    });
    changed(&app);
    Ok(())
}

#[tauri::command]
pub(crate) fn pro_library_lookup_stop(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>) -> Result<()> {
    licensed(&plugins)?;
    shelf.lookups.stop();
    changed(&app);
    Ok(())
}

#[tauri::command]
pub(crate) fn pro_library_lookup_settings(plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>) -> Result<Settings> {
    licensed(&plugins)?;
    shelf.usable()?;
    Ok(Settings::load(&shelf.records))
}

#[tauri::command]
pub(crate) fn pro_library_lookup_settings_set(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, settings: Settings) -> Result<Settings> {
    licensed(&plugins)?;
    shelf.usable()?;
    settings.save(&shelf.records)?;
    // Turned on, or changed after lookups stopped: the papers lacking their details found now.
    shelf.lookups.release();
    auto_lookup(&app);
    changed(&app);
    Ok(Settings::load(&shelf.records))
}

/// What a lookup offered to confirm: taken, or set aside.
#[tauri::command]
pub(crate) async fn pro_library_candidate(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, shelf: ShelfState<'_>, id: i64, take: bool) -> Result<()> {
    change!(app, plugins, shelf, |sh| {
        let p = sh.records.paper(id)?.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        let l = p.lookup.ok_or_else(|| Error::Other(crate::t!("library.noPaper")))?;
        match (take, l.candidate) {
            (true, Some(c)) => sh.records.take_lookup(id, &c, l.source.as_deref().unwrap_or("lookup")),
            _ => sh.records.note_lookup(id, "none", None, None),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lit_index::LitIndex;
    use crate::records::Records;

    #[test]
    fn the_library_as_notes_links_papers_lists_and_designs() {
        let dir = std::env::temp_dir().join(format!("frds-notes-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        crate::own::claim(&dir);
        let sh = Shelf::new(Records::in_memory(), LitIndex::new(dir.join("index")));
        let a = sh.records.add(&Ref { title: Some("Branch closures and small business credit".into()), authors: vec!["Smith, Ann".into()], year: Some(2019), ..Ref::default() }, "manual").unwrap();
        sh.records.set_tags(a, &["small business".into()]).unwrap();
        sh.records.set_note(a, "Good instrument.").unwrap();
        let l = sh.records.create_list("Seminar: week 3").unwrap();
        sh.records.add_to_list(l, &[a]).unwrap();
        sh.records.set_item_note(l, a, "read first").unwrap();
        let notes = notes_of(&sh, None).unwrap();
        let paper = notes.iter().find(|(n, _)| n == "smith2019").unwrap();
        assert!(paper.1.starts_with("# Branch closures and small business credit"));
        assert!(paper.1.contains("#small-business"));
        assert!(paper.1.contains("[[List - Seminar week 3]]"), "{}", paper.1);
        assert!(paper.1.contains("## Note\n\nGood instrument."));
        let list = notes.iter().find(|(n, _)| n == "List - Seminar week 3").unwrap();
        assert!(list.1.contains("[[smith2019]] Branch closures and small business credit — read first"));
        assert_eq!(file_name("a/b:c?", "x"), "a b c");
        assert_eq!(file_name("..", "x"), "x");
        drop(sh);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
