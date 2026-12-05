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
                let read = kept.get(&p.path);
                literature::row(p, read.as_ref(), kept.stale(p), &wrong(&s, &p.path))
            })
            .collect();
        Ok(Papers { folders: folders(&s), papers, reading: *r.progress.lock().unwrap() })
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
    let read = kept.get(path);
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
                let f = if kept.stale(&p) { None } else { kept.get(&p.path).and_then(|r| r.analysis).and_then(|a| a.findings).map(|f| literature::without_wrong(f, &wrong(&s, &p.path))) };
                (p, f)
            })
            .collect();
        Ok(literature::for_dataset(&path.to_string_lossy(), &columns, &papers))
    })
    .await
}
