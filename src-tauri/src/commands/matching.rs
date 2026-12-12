//! Match: the commands of its page (`crate::matching`). Free, in frds Lite.

use std::path::PathBuf;
use std::sync::Arc;

use serde::Serialize;

use crate::error::Result;
use crate::matching::{self, HelperOut, Matches, Page, PackInfo, PlanOut, Question, Setup, Summary};
use crate::{blocking, AppState};

type MatchState<'a> = tauri::State<'a, Arc<Matches>>;

/// What a match of `a` to `b` would compare, and which packs would join it.
#[tauri::command]
pub(crate) async fn match_plan(state: AppState<'_>, m: MatchState<'_>, a: PathBuf, b: PathBuf, names: Option<[String; 2]>) -> Result<PlanOut> {
    let s = state.inner().clone();
    let m = m.inner().clone();
    blocking(move || {
        s.gate(&a, false)?;
        s.gate(&b, false)?;
        matching::plan(&m, &a, &b, names)
    })
    .await
}

/// How table `h` joins a match of `a` to `b`.
#[tauri::command]
pub(crate) async fn match_helper(state: AppState<'_>, m: MatchState<'_>, a: PathBuf, b: PathBuf, h: PathBuf) -> Result<HelperOut> {
    let s = state.inner().clone();
    let m = m.inner().clone();
    blocking(move || {
        for p in [&a, &b, &h] {
            s.gate(p, false)?;
        }
        matching::helper(&m, &a, &b, &h)
    })
    .await
}

/// Matches the records of dataset `a` to those of `b`, set up as `setup` says.
#[tauri::command]
pub(crate) async fn match_start(state: AppState<'_>, m: MatchState<'_>, a: PathBuf, b: PathBuf, setup: Option<Setup>) -> Result<Summary> {
    let s = state.inner().clone();
    let m = m.inner().clone();
    blocking(move || {
        let setup = setup.unwrap_or_default();
        for p in [&a, &b].into_iter().chain(&setup.helpers) {
            s.gate(p, false)?;
        }
        matching::start(&m, &a, &b, setup)
    })
    .await
}

/// Runs a match again with the answers given, and packs on or off.
#[tauri::command]
pub(crate) async fn match_rerun(m: MatchState<'_>, id: u64, off: Option<Vec<String>>) -> Result<Summary> {
    let m = m.inner().clone();
    blocking(move || matching::rerun(&m, id, off)).await
}

#[tauri::command]
pub(crate) async fn match_links(m: MatchState<'_>, id: u64, band: String, find: Option<String>, offset: usize, limit: usize) -> Result<Page> {
    let m = m.inner().clone();
    blocking(move || matching::links(&m, id, &band, find.as_deref().unwrap_or(""), offset, limit)).await
}

#[tauri::command]
pub(crate) async fn match_ask(m: MatchState<'_>, id: u64, k: usize) -> Result<Vec<Question>> {
    let m = m.inner().clone();
    blocking(move || matching::ask(&m, id, k)).await
}

#[tauri::command]
pub(crate) async fn match_ask_about(m: MatchState<'_>, id: u64, a_row: usize) -> Result<Question> {
    let m = m.inner().clone();
    blocking(move || matching::ask_about(&m, id, a_row)).await
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn match_answer(m: MatchState<'_>, id: u64, a_row: usize, shown: Vec<usize>, picked: Option<usize>, reason: Option<String>, drawn: bool) -> Result<()> {
    let m = m.inner().clone();
    blocking(move || matching::answer(&m, id, a_row, shown, picked, reason, drawn)).await
}

/// Asks for a folder and saves the match there as new files; nothing if the
/// person cancels. The folder is picked here, in frds's own dialog: the only
/// place frds writes outside its own folders (see `own::Picked`).
#[tauri::command]
pub(crate) async fn match_save(app: tauri::AppHandle, m: MatchState<'_>, id: u64, stem: String) -> Result<Option<Vec<PathBuf>>> {
    let m = m.inner().clone();
    blocking(move || {
        let Some(folder) = crate::own::pick_folder(&app, &crate::t!("match.save.where")) else { return Ok(None) };
        matching::save(&m, id, &folder, &stem).map(Some)
    })
    .await
}

#[tauri::command]
pub(crate) async fn match_remember(m: MatchState<'_>, id: u64) -> Result<String> {
    let m = m.inner().clone();
    blocking(move || matching::remember(&m, id)).await
}

#[tauri::command]
pub(crate) fn match_close(m: MatchState<'_>, id: u64) {
    matching::close(&m, id);
}

/// The knowledge Match keeps: packs, and any that do not read.
#[derive(Serialize)]
pub(crate) struct Knowledge {
    packs: Vec<PackInfo>,
    problems: Vec<String>,
}

#[tauri::command]
pub(crate) async fn match_packs(m: MatchState<'_>) -> Result<Knowledge> {
    let m = m.inner().clone();
    blocking(move || {
        let (packs, problems) = matching::installed(&m);
        Ok(Knowledge { packs, problems })
    })
    .await
}

#[tauri::command]
pub(crate) async fn match_pack_add(state: AppState<'_>, m: MatchState<'_>, path: PathBuf) -> Result<PackInfo> {
    let s = state.inner().clone();
    let m = m.inner().clone();
    blocking(move || {
        s.gate(&path, false)?;
        matching::add(&m, &path)
    })
    .await
}

#[tauri::command]
pub(crate) async fn match_pack_remove(m: MatchState<'_>, id: String) -> Result<()> {
    let m = m.inner().clone();
    blocking(move || matching::remove(&m, &id)).await
}
