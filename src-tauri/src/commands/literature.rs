//! frds Pro's Literature: the papers in the open project's literature
//! folders and what they say about their data (`crate::literature`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;
use tauri::{Emitter, Manager};

use crate::commands::data::licensed;
use crate::error::{Error, Result};
use crate::literature::{self, DatasetLit, PaperDetail, PaperRow, Reader};
use crate::commands::plugins::PluginState;
use crate::store::Pdf;
use crate::{blocking, App, AppState};

/// The open project's literature folders.
fn folders(s: &App) -> Vec<String> {
    let Ok(project) = s.current() else { return Vec::new() };
    s.library.folder_roles(project).unwrap_or_default().into_iter().filter(|(_, r)| r == literature::ROLE).map(|(p, _)| p).collect()
}

/// The PDFs in them, as indexed.
fn pdfs(s: &App) -> Vec<Pdf> {
    let folders = folders(s);
    if folders.is_empty() {
        return Vec::new();
    }
    let scope = s.indexer.scope();
    literature::in_folders(s.index.pdfs(&scope).unwrap_or_default(), &folders)
}

fn wrong(s: &App, path: &str) -> HashSet<String> {
    s.library.wrong_findings(path).unwrap_or_default().into_iter().collect()
}

/// Read the literature folders' new and changed PDFs in the background, when frds Pro is in place.
pub(crate) fn kick(app: &tauri::AppHandle) {
    let (Some(state), Some(plugins), Some(reader)) = (app.try_state::<Arc<App>>(), app.try_state::<PluginState>(), app.try_state::<Arc<Reader>>()) else { return };
    if licensed(&plugins).is_err() || folders(&state).is_empty() {
        return;
    }
    let s = state.inner().clone();
    let told = app.clone();
    reader.kick(
        app.path().resource_dir().ok(),
        move || pdfs(&s),
        move |done, total, path| {
            let _ = told.emit("literature", serde_json::json!({ "done": done, "total": total, "path": path }));
        },
    );
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Papers {
    pub folders: Vec<String>,
    pub papers: Vec<PaperRow>,
    /// (read, to read) while reading.
    pub reading: Option<(usize, usize)>,
    pub model: ModelStatus,
}

/// The model checking what the rules found, as the page shows it (stage 2).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ModelStatus {
    /// The model's id, when one is in use.
    pub using: Option<String>,
    /// Its name as people know it: the file's, or the hosted model's.
    pub name: Option<String>,
    /// (checked, to check) while checking.
    pub checking: Option<(usize, usize)>,
    pub error: Option<String>,
}

fn model_status(r: &Reader) -> ModelStatus {
    ModelStatus {
        using: r.model.lock().unwrap().as_ref().map(|m| m.0.clone()),
        name: r.kept().ok().and_then(|k| k.choice()).map(|c| match c {
            literature::ModelChoice::Local { path } => Path::new(&path).file_stem().unwrap_or_default().to_string_lossy().into_owned(),
            literature::ModelChoice::OpenAi { model, .. } | literature::ModelChoice::Anthropic { model } => model,
        }),
        checking: *r.model_progress.lock().unwrap(),
        error: r.model_error.lock().unwrap().clone(),
    }
}

/// What to show of a paper: the model's check of its findings, when the current model has one.
fn served(r: &Reader, pdf: &Pdf, read: Option<literature::Read>) -> Option<literature::Read> {
    let rules = read.as_ref().and_then(|x| x.analysis.as_ref()).and_then(|a| a.findings.clone());
    literature::with_findings(read, r.served(pdf, rules))
}

/// Every paper in the literature folders with what was found, and how reading is going (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_papers(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>) -> Result<Papers> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    let r = reader.inner().clone();
    let papers = blocking(move || {
        let kept = r.kept()?;
        let papers = pdfs(&s)
            .iter()
            .map(|p| {
                let read = served(&r, p, kept.get(&p.path));
                literature::row(p, read.as_ref(), kept.stale(p), &wrong(&s, &p.path))
            })
            .collect();
        Ok(Papers { folders: folders(&s), papers, reading: *r.progress.lock().unwrap(), model: model_status(&r) })
    })
    .await?;
    if papers.papers.iter().any(|p| p.pending && !p.cloud) && !reader.reading() {
        kick(&app);
    }
    Ok(papers)
}

fn detail(s: &App, r: &Reader, path: &str) -> Result<PaperDetail> {
    let pdf = pdfs(s).into_iter().find(|p| p.path == path).ok_or_else(|| Error::Other(crate::t!("literature.notInFolders")))?;
    let kept = r.kept()?;
    let read = served(r, &pdf, kept.get(path));
    let wrong = wrong(s, path);
    Ok(PaperDetail {
        row: literature::row(&pdf, read.as_ref(), kept.stale(&pdf), &wrong),
        findings: read.and_then(|r| r.analysis).and_then(|a| a.findings),
        wrong: wrong.into_iter().collect(),
    })
}

/// One paper with every finding and where it is said (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_paper(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, path: String) -> Result<PaperDetail> {
    licensed(&plugins)?;
    let (s, r) = (state.inner().clone(), reader.inner().clone());
    blocking(move || detail(&s, &r, &path)).await
}

/// Mark a finding wrong, or right again; kept in the library, across readings (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_mark_wrong(
    app: tauri::AppHandle,
    state: AppState<'_>,
    plugins: tauri::State<'_, PluginState>,
    reader: tauri::State<'_, Arc<Reader>>,
    path: String,
    finding: String,
    wrong: bool,
) -> Result<PaperDetail> {
    licensed(&plugins)?;
    let (s, r) = (state.inner().clone(), reader.inner().clone());
    let d = blocking(move || {
        s.library.set_finding_wrong(&path, &finding, wrong)?;
        detail(&s, &r, &path)
    })
    .await?;
    let _ = app.emit("literature", serde_json::json!({ "path": d.row.path }));
    Ok(d)
}

/// Read a cloud-only PDF now, downloading it (the window asks first, as for any cloud file) (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_read_cloud(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, path: String) -> Result<PaperDetail> {
    licensed(&plugins)?;
    let (s, r) = (state.inner().clone(), reader.inner().clone());
    let resources = app.path().resource_dir().ok();
    let d = blocking(move || {
        let pdf = pdfs(&s).into_iter().find(|p| p.path == path).ok_or_else(|| Error::Other(crate::t!("literature.notInFolders")))?;
        s.gate(Path::new(&path), true)?;
        let read = literature::read_one(r.pdfium(resources)?, Path::new(&path));
        r.kept()?.put(&pdf, &read)?;
        detail(&s, &r, &path)
    })
    .await?;
    let _ = app.emit("literature", serde_json::json!({ "path": d.row.path }));
    Ok(d)
}

/// The papers that use the database a dataset comes from, the filters they apply and the columns they name (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_for_dataset(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, path: PathBuf) -> Result<DatasetLit> {
    licensed(&plugins)?;
    let (s, r) = (state.inner().clone(), reader.inner().clone());
    blocking(move || {
        let columns: Vec<String> = s.index.dataset(&path)?.map(|(m, _)| m.variables.into_iter().map(|v| v.name).collect()).unwrap_or_default();
        let kept = r.kept()?;
        let papers: Vec<_> = pdfs(&s)
            .into_iter()
            .map(|p| {
                let f = if kept.stale(&p) {
                    None
                } else {
                    r.served(&p, kept.get(&p.path).and_then(|r| r.analysis).and_then(|a| a.findings)).map(|f| literature::without_wrong(f, &wrong(&s, &p.path)))
                };
                (p, f)
            })
            .collect();
        Ok(literature::for_dataset(&path.to_string_lossy(), &columns, &papers))
    })
    .await
}

// Stage 2: the model that checks what the rules found.

/// The model for a choice, ready to ask (a local one is started on its first question).
pub(crate) fn provider_for(choice: &literature::ModelChoice, local: &Path) -> Result<Arc<dyn crate::model::Provider>> {
    use crate::model::{keys, Hosted, Kind, Local, ANTHROPIC_ENDPOINT};
    Ok(match choice {
        literature::ModelChoice::Local { path } => {
            let server = crate::runtime::installed(local).ok_or_else(|| Error::Other(crate::t!("literature.noRuntime")))?;
            Arc::new(Local::new(&server, Path::new(path)))
        }
        literature::ModelChoice::OpenAi { endpoint, model } => Arc::new(Hosted { kind: Kind::OpenAi, endpoint: endpoint.clone(), model: model.clone(), key: keys::get(Kind::OpenAi)? }),
        literature::ModelChoice::Anthropic { model } => Arc::new(Hosted { kind: Kind::Anthropic, endpoint: ANTHROPIC_ENDPOINT.into(), model: model.clone(), key: keys::get(Kind::Anthropic)? }),
    })
}

/// Use the kept choice, at start or after it changed; why it cannot be used is kept for the page.
pub(crate) fn use_choice(r: &Reader) {
    let local = r.local.get().cloned().unwrap_or_default();
    match r.kept().ok().and_then(|k| k.choice()) {
        None => r.set_model(None),
        Some(c) => match provider_for(&c, &local) {
            Ok(p) => r.set_model(Some(p)),
            Err(e) => {
                r.set_model(None);
                *r.model_error.lock().unwrap() = Some(e.to_string());
            }
        },
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Models {
    pub listed: Vec<frds_pro_literature::model::ListedModel>,
    pub choice: Option<literature::ModelChoice>,
    /// llama.cpp's server has been fetched.
    pub runtime: bool,
    /// There is a build of it for this computer.
    pub runtime_here: bool,
    pub status: ModelStatus,
}

/// The models frds recommends, the one chosen, and whether the runtime is here (frds Pro).
#[tauri::command]
pub(crate) fn pro_literature_models(plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>) -> Result<Models> {
    licensed(&plugins)?;
    let local = reader.local.get().cloned().unwrap_or_default();
    Ok(Models {
        listed: frds_pro_literature::model::listed_models(),
        choice: reader.kept()?.choice(),
        runtime: crate::runtime::installed(&local).is_some(),
        runtime_here: crate::runtime::asset().is_some(),
        status: model_status(&reader),
    })
}

/// Fetch llama.cpp's server for this computer, checked against its published checksum (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_runtime_fetch(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>) -> Result<()> {
    licensed(&plugins)?;
    let r = reader.inner().clone();
    let local = r.local.get().cloned().unwrap_or_default();
    let told = app.clone();
    blocking(move || {
        let last = std::sync::Mutex::new(0u64);
        crate::runtime::fetch(&local, |done, total| {
            // Every megabyte or so.
            let mut l = last.lock().unwrap();
            if done - *l > 1 << 20 || done == total {
                *l = done;
                let _ = told.emit("literature-runtime", serde_json::json!({ "done": done, "total": total }));
            }
        })?;
        use_choice(&r);
        Ok(())
    })
    .await?;
    kick(&app);
    Ok(())
}

/// Remove the fetched runtime (frds Pro).
#[tauri::command]
pub(crate) fn pro_literature_runtime_remove(plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>) -> Result<()> {
    licensed(&plugins)?;
    if matches!(reader.kept()?.choice(), Some(literature::ModelChoice::Local { .. })) {
        reader.set_model(None);
    }
    crate::runtime::remove(&reader.local.get().cloned().unwrap_or_default());
    Ok(())
}

/// The SHA-256 of a file, read through once.
fn file_sha256(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    Ok(ctx.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect())
}

/// Whether a file can be the model: a GGUF file of 5 GB at most, and a listed one as published.
pub(crate) fn check_model_file(path: &Path) -> Result<()> {
    use std::io::Read;
    let meta = std::fs::metadata(path)?;
    if meta.len() > frds_pro_literature::model::MOST_MODEL_BYTES {
        return Err(Error::Other(crate::t!("literature.modelTooLarge")));
    }
    let mut magic = [0u8; 4];
    std::fs::File::open(path)?.read_exact(&mut magic).map_err(|_| Error::Other(crate::t!("literature.notGguf")))?;
    if &magic != b"GGUF" {
        return Err(Error::Other(crate::t!("literature.notGguf")));
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
    if let Some(m) = frds_pro_literature::model::listed_models().into_iter().find(|m| m.file == name) {
        if meta.len() != m.size || file_sha256(path)? != m.sha256 {
            return Err(Error::Other(crate::t!("literature.modelChanged")));
        }
    }
    Ok(())
}

/// Use a model file on this computer (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_model_pick(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, path: String) -> Result<Models> {
    licensed(&plugins)?;
    let r = reader.inner().clone();
    blocking(move || {
        check_model_file(Path::new(&path))?;
        r.kept()?.set_choice(Some(&literature::ModelChoice::Local { path }))?;
        use_choice(&r);
        Ok(())
    })
    .await?;
    kick(&app);
    pro_literature_models(plugins, reader)
}

/// Use a hosted model with the user's own key, kept in the system's keychain (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_model_hosted(
    app: tauri::AppHandle,
    plugins: tauri::State<'_, PluginState>,
    reader: tauri::State<'_, Arc<Reader>>,
    kind: crate::model::Kind,
    endpoint: Option<String>,
    model: String,
    key: String,
) -> Result<Models> {
    licensed(&plugins)?;
    if model.trim().is_empty() || key.trim().is_empty() {
        return Err(Error::Other(crate::t!("literature.hostedIncomplete")));
    }
    let r = reader.inner().clone();
    blocking(move || {
        crate::model::keys::set(kind, key.trim())?;
        let choice = match kind {
            crate::model::Kind::OpenAi => literature::ModelChoice::OpenAi { endpoint: endpoint.unwrap_or_else(|| "https://api.openai.com/v1".into()), model: model.trim().into() },
            crate::model::Kind::Anthropic => literature::ModelChoice::Anthropic { model: model.trim().into() },
        };
        r.kept()?.set_choice(Some(&choice))?;
        use_choice(&r);
        Ok(())
    })
    .await?;
    kick(&app);
    pro_literature_models(plugins, reader)
}

/// Stop using a model; a hosted provider's key is removed from the keychain (frds Pro).
#[tauri::command]
pub(crate) fn pro_literature_model_off(plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>) -> Result<Models> {
    licensed(&plugins)?;
    reader.kept()?.set_choice(None)?;
    reader.set_model(None);
    crate::model::keys::remove(crate::model::Kind::OpenAi);
    crate::model::keys::remove(crate::model::Kind::Anthropic);
    pro_literature_models(plugins, reader)
}
