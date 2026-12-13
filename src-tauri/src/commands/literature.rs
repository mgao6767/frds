//! frds Pro's Literature: the papers in the open project's literature
//! folders and what they say about their data (`crate::literature`).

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

/// Read the literature folders' new and changed PDFs in the background, when frds Pro is in place.
pub(crate) fn kick(app: &tauri::AppHandle) {
    let (Some(state), Some(plugins), Some(reader)) = (app.try_state::<Arc<App>>(), app.try_state::<PluginState>(), app.try_state::<Arc<Reader>>()) else { return };
    if licensed(&plugins).is_err() || state.library.folders_with_role(literature::ROLE).map(|f| f.is_empty()).unwrap_or(true) {
        return;
    }
    let s = state.inner().clone();
    let told = app.clone();
    // Every project's literature is read: it is one library.
    reader.kick(
        app.path().resource_dir().ok(),
        move || crate::commands::library::all_pdfs(&s).0,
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
    /// What is being downloaded ("runtime" or "model"), how much, of how much.
    pub download: Option<(String, u64, u64)>,
    pub error: Option<String>,
}

pub(crate) fn model_status(r: &Reader) -> ModelStatus {
    ModelStatus {
        using: r.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|m| m.0.clone()),
        name: r.kept().ok().and_then(|k| k.choice()).map(|c| match c {
            literature::ModelChoice::Local { path } => Path::new(&path).file_stem().unwrap_or_default().to_string_lossy().into_owned(),
            literature::ModelChoice::OpenAi { model, .. } | literature::ModelChoice::Anthropic { model } => model,
        }),
        checking: *r.model_progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner),
        download: r.download.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
        error: r.model_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone(),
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
        let model = r.model.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref().map(|m| m.0.clone());
        let papers = pdfs(&s)
            .iter()
            .map(|p| {
                kept.row_kept(p, model.as_deref()).unwrap_or_else(|| {
                    let read = served(&r, p, kept.get(&p.path));
                    let row = literature::row(p, read.as_ref(), kept.stale(p));
                    kept.keep_row(p, model.as_deref(), &row);
                    row
                })
            })
            .collect();
        Ok(Papers { folders: folders(&s), papers, reading: *r.progress.lock().unwrap_or_else(std::sync::PoisonError::into_inner), model: model_status(&r) })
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
    Ok(PaperDetail { row: literature::row(&pdf, read.as_ref(), kept.stale(&pdf)), findings: read.and_then(|r| r.analysis).and_then(|a| a.findings) })
}

/// One paper with every finding and where it is said (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_paper(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, path: String) -> Result<PaperDetail> {
    licensed(&plugins)?;
    let (s, r) = (state.inner().clone(), reader.inner().clone());
    blocking(move || detail(&s, &r, &path)).await
}

/// Read a cloud-only PDF now, downloading it (the window asks first, as for any cloud file) (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_read_cloud(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, path: String) -> Result<PaperDetail> {
    licensed(&plugins)?;
    let (s, r) = (state.inner().clone(), reader.inner().clone());
    let d = blocking(move || {
        let pdf = pdfs(&s).into_iter().find(|p| p.path == path).ok_or_else(|| Error::Other(crate::t!("literature.notInFolders")))?;
        s.gate(Path::new(&path), true)?;
        let read = literature::read_one(Path::new(&path));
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
                    r.served(&p, kept.get(&p.path).and_then(|r| r.analysis).and_then(|a| a.findings))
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
                *r.model_error.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(e.to_string());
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
    /// The listed models downloaded, by id.
    pub downloaded: Vec<String>,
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
        downloaded: frds_pro_literature::model::listed_models().into_iter().filter(|m| std::fs::metadata(models_dir(&reader).join(&m.file)).is_ok_and(|x| x.len() == m.size)).map(|m| m.id).collect(),
        status: model_status(&reader),
    })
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
pub(crate) fn file_sha256(path: &Path) -> Result<String> {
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

/// Whether a file can be the model: a GGUF file of 5 GB at most (40 GB for a mixture of experts), and a
/// listed one as published.
pub(crate) fn check_model_file(path: &Path) -> Result<()> {
    use std::io::Read;
    let meta = std::fs::metadata(path)?;
    if meta.len() > frds_pro_literature::model::most_bytes(&path.file_name().unwrap_or_default().to_string_lossy()) {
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

/// Where frds keeps the models it downloads.
fn models_dir(r: &Reader) -> PathBuf {
    r.local.get().cloned().unwrap_or_default().join("models")
}

/// A model is fetched a piece at a time, each piece in a request of its own that must end in
/// `PIECE_WAIT` (at least about 50 KB a second), so a connection that stalls is noticed and the piece
/// asked again, rather than the download waiting for hours.
const PIECE: u64 = 32 << 20;
const PIECE_WAIT: std::time::Duration = std::time::Duration::from_secs(600);
const PIECE_TRIES: usize = 4;

/// Download a recommended model to `dir`, checked against its published SHA-256; `progress(read,
/// total)` hears how far it is. A file already there and whole is kept; a download cut short
/// goes on from where it stopped, the next time.
pub(crate) fn download_model(m: &frds_pro_literature::model::ListedModel, dir: &Path, progress: impl Fn(u64, u64)) -> Result<PathBuf> {
    use std::io::{Read, Write};
    let to = dir.join(&m.file);
    if std::fs::metadata(&to).is_ok_and(|x| x.len() == m.size) {
        return Ok(to);
    }
    crate::own::create_dir_all(dir)?;
    let part = dir.join(format!("{}.part", m.file));
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0; 1 << 20];
    // What an earlier download got: kept, and counted in the checksum.
    let mut done = std::fs::metadata(&part).map(|x| x.len()).unwrap_or(0);
    if done > m.size {
        crate::own::remove_file(&part)?;
        done = 0;
    }
    if done > 0 {
        let mut f = std::fs::File::open(&part)?;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
    }
    let mut out = crate::own::append(&part)?;
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(PIECE_WAIT)).build().into();
    let mut tries = 0;
    while done < m.size {
        let end = (done + PIECE).min(m.size);
        let got = (|| -> std::result::Result<u64, String> {
            let mut res = agent.get(&m.link).header("Range", &format!("bytes={done}-{}", end - 1)).call().map_err(|e| e.to_string())?;
            // A server that sends the whole file for a range: what is already here is skipped.
            let mut skip = if res.status() == 200 { done } else { 0 };
            let mut reader = res.body_mut().with_config().limit(m.size + 1).reader();
            let mut got = 0u64;
            while done + got < end {
                let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                let mut b = &buf[..n];
                let s = (skip.min(n as u64)) as usize;
                skip -= s as u64;
                b = &b[s..];
                let b = &b[..b.len().min((end - done - got) as usize)];
                out.write_all(b).map_err(|e| e.to_string())?;
                hash.update(b);
                got += b.len() as u64;
                progress(done + got, m.size);
            }
            Ok(got)
        })();
        match got {
            Ok(n) if n > 0 => {
                done += n;
                tries = 0;
            }
            other => {
                tries += 1;
                if tries >= PIECE_TRIES {
                    out.flush()?;
                    let why = other.err().unwrap_or_else(|| "the server sent nothing".into());
                    return Err(Error::Other(format!("the model could not be downloaded ({why}); downloading it again goes on from where it stopped")));
                }
            }
        }
    }
    out.flush()?;
    drop(out);
    let sum: String = hash.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect();
    if done != m.size || sum != m.sha256 {
        let _ = crate::own::remove_file(&part);
        return Err(Error::Other("the downloaded model did not match its published checksum, so it was not used".into()));
    }
    crate::own::rename(&part, &to)?;
    Ok(to)
}

/// Download a recommended model, with llama.cpp to run it, and use it (frds Pro).
#[tauri::command]
pub(crate) async fn pro_literature_model_download(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, id: String) -> Result<Models> {
    licensed(&plugins)?;
    let m = frds_pro_literature::model::listed_models().into_iter().find(|m| m.id == id).ok_or_else(|| Error::Other(format!("no model {id}")))?;
    let r = reader.inner().clone();
    let told = app.clone();
    let done = blocking(move || {
        let local = r.local.get().cloned().unwrap_or_default();
        let say = |what: &str, done: u64, total: u64| {
            *r.download.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some((what.to_string(), done, total));
            let _ = told.emit("literature-download", serde_json::json!({ "what": what, "done": done, "total": total }));
        };
        if crate::runtime::installed(&local).is_none() {
            let last = std::sync::Mutex::new(0u64);
            crate::runtime::fetch(&local, |done, total| {
                let mut l = last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if done - *l > 1 << 20 || done == total {
                    *l = done;
                    say("runtime", done, total);
                }
            })?;
        }
        let last = std::sync::Mutex::new(0u64);
        let path = download_model(&m, &models_dir(&r), |done, total| {
            let mut l = last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if done - *l > 8 << 20 || done == total {
                *l = done;
                say("model", done, total);
            }
        })?;
        *r.download.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        check_model_file(&path)?;
        r.kept()?.set_choice(Some(&literature::ModelChoice::Local { path: path.to_string_lossy().into_owned() }))?;
        use_choice(&r);
        Ok(())
    })
    .await;
    *reader.download.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    done?;
    kick(&app);
    pro_literature_models(plugins, reader)
}

/// Remove a downloaded model's file, no longer using it if it was in use (frds Pro).
#[tauri::command]
pub(crate) fn pro_literature_model_remove(plugins: tauri::State<'_, PluginState>, reader: tauri::State<'_, Arc<Reader>>, id: String) -> Result<Models> {
    licensed(&plugins)?;
    let m = frds_pro_literature::model::listed_models().into_iter().find(|m| m.id == id).ok_or_else(|| Error::Other(format!("no model {id}")))?;
    let path = models_dir(&reader).join(&m.file);
    if let Some(literature::ModelChoice::Local { path: p }) = reader.kept()?.choice() {
        if Path::new(&p) == path {
            reader.kept()?.set_choice(None)?;
            reader.set_model(None);
        }
    }
    let _ = crate::own::remove_file(&path);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn listed(link: String, body: &str, sha: Option<&str>) -> frds_pro_literature::model::ListedModel {
        let sha = sha.map(str::to_string).unwrap_or_else(|| ring::digest::digest(&ring::digest::SHA256, body.as_bytes()).as_ref().iter().map(|b| format!("{b:02x}")).collect());
        frds_pro_literature::model::ListedModel {
            id: "m".into(),
            name: "M".into(),
            file: "m.gguf".into(),
            size: body.len() as u64,
            sha256: sha,
            licence: "MIT".into(),
            page: String::new(),
            link,
            scores: String::new(),
            recommended: true,
            style: frds_pro_literature::model::Style::Template,
        }
    }

    #[test]
    fn a_model_is_downloaded_checked_and_kept() {
        let dir = std::env::temp_dir().join(format!("frds-dl-{}-{}", std::process::id(), line!()));
        let (port, _) = crate::model::tests::fake(vec![(200, "GGUF model bytes".into())]);
        let m = listed(format!("http://127.0.0.1:{port}/m.gguf"), "GGUF model bytes", None);
        let heard = std::sync::Mutex::new(0);
        let path = download_model(&m, &dir, |d, _| *heard.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = d).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "GGUF model bytes");
        assert_eq!(*heard.lock().unwrap_or_else(std::sync::PoisonError::into_inner), 16);
        // Already there and whole: not fetched again (the fake server answers only once).
        assert_eq!(download_model(&m, &dir, |_, _| {}).unwrap(), path);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_download_cut_short_goes_on_from_where_it_stopped() {
        let dir = std::env::temp_dir().join(format!("frds-dl-{}-{}", std::process::id(), line!()));
        std::fs::create_dir_all(&dir).unwrap();
        crate::own::claim(&dir);
        std::fs::write(dir.join("m.gguf.part"), "GGUF mod").unwrap();
        // A server that ignores the range sends it all; what is already here is skipped.
        let (port, _) = crate::model::tests::fake(vec![(200, "GGUF model bytes".into())]);
        let m = listed(format!("http://127.0.0.1:{port}/m.gguf"), "GGUF model bytes", None);
        let path = download_model(&m, &dir, |_, _| {}).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "GGUF model bytes");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_model_not_as_published_is_refused_and_nothing_kept() {
        let dir = std::env::temp_dir().join(format!("frds-dl-{}-{}", std::process::id(), line!()));
        let (port, _) = crate::model::tests::fake(vec![(200, "GGUF model bytes".into())]);
        let m = listed(format!("http://127.0.0.1:{port}/m.gguf"), "GGUF model bytes", Some(&"0".repeat(64)));
        assert!(download_model(&m, &dir, |_, _| {}).unwrap_err().to_string().contains("checksum"));
        assert!(std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0) == 0, "no part file is left");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod real {
    /// The whole set-up as a user's computer does it, over the network: llama.cpp's pinned build fetched, the
    /// recommended model downloaded and checked, and asked once. `FRDS_LIT_REAL_SETUP=<an empty folder>`.
    #[test]
    #[ignore]
    fn set_up_and_ask() {
        let Ok(dir) = std::env::var("FRDS_LIT_REAL_SETUP") else { return };
        let dir = std::path::PathBuf::from(dir);
        let t = std::time::Instant::now();
        let server = crate::runtime::fetch(&dir, |_, _| {}).unwrap();
        println!("runtime fetched and checked in {:.0} s", t.elapsed().as_secs_f64());
        let m = frds_pro_literature::model::listed_models().into_iter().find(|m| m.id == "nuextract-2.0-4b").unwrap();
        let t = std::time::Instant::now();
        let path = super::download_model(&m, &dir.join("models"), |_, _| {}).unwrap();
        super::check_model_file(&path).unwrap();
        println!("{} downloaded and checked in {:.0} s", m.name, t.elapsed().as_secs_f64());
        let local = crate::model::Local::new(&server, &path);
        use crate::model::Provider;
        let q = frds_pro_literature::model::TemplateQuestion {
            document: "We obtain stock returns from CRSP. Prior studies use TAQ quotes, which we do not.".into(),
            template: serde_json::json!({ "CRSP": ["used", "only mentioned"], "TAQ": ["used", "only mentioned"] }),
            instructions: "For each database: \"used\" if THIS paper obtains data from it; \"only mentioned\" otherwise.".into(),
        };
        let t = std::time::Instant::now();
        let a = local.ask_template(&q, 200).unwrap();
        println!("asked in {:.1} s (loading included): {a}", t.elapsed().as_secs_f64());
        assert!(a.contains("CRSP"));
    }
}
