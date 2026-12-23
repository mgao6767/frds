//! Datasets: opening, rows, statistics, queries, scans for plugins, and Data check.

use crate::*;

#[tauri::command]
pub(crate) async fn open_dataset(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<DatasetInfo> {
    let s = state.inner().clone();
    blocking(move || {
        let allow = allow_download.unwrap_or(false);
        s.gate(&path, allow)?;
        s.engine.set_large_bytes(s.settings.get().large_file_mb.saturating_mul(1 << 20));
        let info = s.engine.open_held(&path).map_err(|e| crate::engine::plain_read_error(e, &path))?;
        if allow {
            s.agreed.lock().map_err(|e| Error::Other(e.to_string()))?.insert(path);
        }
        Ok(info)
    })
    .await
}

#[tauri::command]
pub(crate) async fn read_rows(state: AppState<'_>, path: PathBuf, offset: u64, limit: u64) -> Result<Vec<Vec<Option<String>>>> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        let e = &s.engine;
        e.rows(&path, offset, limit.min(10_000))
    })
    .await
}

#[tauri::command]
pub(crate) async fn column_stats(state: AppState<'_>, path: PathBuf) -> Result<Option<Vec<ColumnStats>>> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        s.engine.background_stats(&path)
    })
    .await
}

/// A dataset at a glance (see `overview`), worked out when asked for and kept while the file stays as it is.
/// `id` and `time` name its key; without either, frds looks for one. `whole`: every row of a long file is read, not some.
#[tauri::command]
pub(crate) async fn dataset_overview(state: AppState<'_>, path: PathBuf, id: Option<String>, time: Option<String>, whole: Option<bool>) -> Result<Arc<serde_json::Value>> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        overview::overview(&s.engine, &path, id.as_deref(), time.as_deref(), whole.unwrap_or(false), s.settings.get().overview_rows)
    })
    .await
}

/// The panel a dataset's rows make over time, from every row's key.
#[tauri::command]
pub(crate) async fn dataset_panel(state: AppState<'_>, path: PathBuf, id: Option<String>, time: String) -> Result<Arc<serde_json::Value>> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        overview::panel(&s.engine, &path, id.as_deref(), &time)
    })
    .await
}

/// Statistics of a file's columns for the margin of a script: kept ones, or worked out when asked.
#[tauri::command]
pub(crate) async fn glance_stats(state: AppState<'_>, path: PathBuf, work_out: engine::Glance) -> Result<Option<Vec<ColumnStats>>> {
    let s = state.inner().clone();
    blocking(move || {
        // Never downloads a file kept only in the cloud, unless the person agreed for it.
        if work_out != engine::Glance::Kept {
            s.gate(&path, s.agreed(&path))?;
        }
        s.engine.glance_stats(&path, work_out)
    })
    .await
}

#[tauri::command]
pub(crate) async fn value_counts(state: AppState<'_>, path: PathBuf, column: String, kept_only: Option<bool>) -> Result<Option<stats::Counts>> {
    let s = state.inner().clone();
    blocking(move || {
        if kept_only.unwrap_or(false) {
            return Ok(s.engine.kept_value_counts(&path, &column));
        }
        s.gate_in_place(&path)?;
        s.engine.value_counts(&path, &column, 20).map(Some)
    })
    .await
}

/// Columns of an open dataset for a plugin, as one binary message (see
/// `columns`).
#[tauri::command]
pub(crate) async fn dataset_columns(
    state: AppState<'_>,
    path: PathBuf,
    columns: Vec<String>,
    offset: Option<u64>,
    limit: Option<u64>,
    direct: Option<bool>,
) -> Result<tauri::ipc::Response> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        let c = s.engine.read_columns(&path, &columns, offset.unwrap_or(0), limit.unwrap_or(u64::MAX), direct.unwrap_or(false))?;
        Ok(tauri::ipc::Response::new(c.encode()))
    })
    .await
}

/// Start reading some columns of an open dataset through, a chunk at a
/// time, for a plugin checking the whole file (see `Engine::scan_columns`).
#[tauri::command]
pub(crate) async fn dataset_scan(
    state: AppState<'_>,
    path: PathBuf,
    columns: Vec<String>,
    chunk: u64,
) -> Result<u64> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        let scan = s.engine.scan_columns(&path, &columns, chunk, false)?;
        let mut scans = s.scans.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        scans.next += 1;
        let id = scans.next;
        scans.open.insert(id, (path, Arc::new(std::sync::Mutex::new(scan))));
        Ok(id)
    })
    .await
}

/// The scan's next chunk, as `dataset_columns` sends columns; no rows once
/// the file is read through, when the scan is forgotten.
#[tauri::command]
pub(crate) async fn dataset_scan_next(state: AppState<'_>, id: u64) -> Result<tauri::ipc::Response> {
    let s = state.inner().clone();
    blocking(move || {
        let scan = s
            .scans
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .open
            .get(&id)
            .map(|(_, scan)| scan.clone())
            .ok_or_else(|| Error::Other("no such scan".into()))?;
        let next = scan.lock().unwrap_or_else(std::sync::PoisonError::into_inner).next();
        let chunk = match next {
            Ok(Some(c)) => c,
            other => {
                s.scans.lock().unwrap_or_else(std::sync::PoisonError::into_inner).open.remove(&id);
                match other {
                    Err(e) => return Err(e),
                    _ => columns::Columns {
                        rows: 0,
                        columns: Vec::new(),
                    },
                }
            }
        };
        Ok(tauri::ipc::Response::new(chunk.encode()))
    })
    .await
}

/// Stop a scan before it is through; its reader stops at its next chunk.
#[tauri::command]
pub(crate) fn dataset_scan_close(state: AppState<'_>, id: u64) {
    state.scans.lock().unwrap_or_else(std::sync::PoisonError::into_inner).open.remove(&id);
}

/// Whether a frds Pro licence key is in place; the Pro commands ask first.
pub(crate) fn licensed(plugins: &PluginState) -> Result<()> {
    match plugins.licence() {
        Some(Ok(_)) => Ok(()),
        _ => Err(Error::Other(t!("plugin.needsPro"))),
    }
}

/// About how long a Data check of a dataset would take, with the rules `off` left out (frds Pro).
#[tauri::command]
pub(crate) async fn pro_estimate(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, path: PathBuf, off: Option<Vec<String>>) -> Result<pro::Estimate> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        pro::estimate(&s.engine, &path, &off.unwrap_or_default())
    })
    .await
}

/// Start a Data check of a dataset (frds Pro); what it finds comes as `pro-check` events.
#[tauri::command]
pub(crate) fn pro_check(app: tauri::AppHandle, state: AppState<'_>, plugins: tauri::State<'_, PluginState>, checks: tauri::State<'_, Arc<pro::Checks>>, path: PathBuf, request: pro::Request, whole: bool) -> Result<u64> {
    licensed(&plugins)?;
    state.gate_in_place(&path)?;
    Ok(checks.start(app, state.engine.clone(), path, request, whole, state.settings.get().memory_bytes()))
}

/// Check the rows read again with other settings (frds Pro).
#[tauri::command]
pub(crate) fn pro_recheck(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, checks: tauri::State<'_, Arc<pro::Checks>>, id: u64, request: pro::Request, level_only: bool) -> Result<()> {
    licensed(&plugins)?;
    checks.again(app, id, request, level_only)
}

/// Stop a Data check of every row.
#[tauri::command]
pub(crate) fn pro_check_stop(checks: tauri::State<'_, Arc<pro::Checks>>, id: u64) {
    checks.stop(id);
}

/// Forget a Data check and what it read.
#[tauri::command]
pub(crate) fn pro_check_close(checks: tauri::State<'_, Arc<pro::Checks>>, id: u64) {
    checks.close(id);
}

/// Stop a filter or sort, or a count of values, running on an open file.
#[tauri::command]
pub(crate) async fn stop_work(state: AppState<'_>, path: PathBuf, task: engine::Task) -> Result<()> {
    state.engine.stop(&path, task);
    Ok(())
}

/// Whether a file is open, so a tab whose rows cannot be read can tell whether it was let go.
#[tauri::command]
pub(crate) fn dataset_is_open(state: AppState<'_>, path: PathBuf) -> bool {
    state.engine.is_open(&path)
}

/// The sheets of a workbook a tab has open, and the one its rows are shown from.
#[derive(serde::Serialize)]
pub(crate) struct Sheets {
    names: Vec<String>,
    current: Option<String>,
}

/// A workbook's sheet names, without reading their cells when it is open.
#[tauri::command]
pub(crate) async fn workbook_sheets(state: AppState<'_>, path: PathBuf) -> Result<Sheets> {
    let s = state.inner().clone();
    blocking(move || {
        if rows::loadable(&path) != Some(engine::Format::Excel) {
            return Ok(Sheets { names: Vec::new(), current: None });
        }
        s.gate_in_place(&path)?;
        let (names, current) = meta::excel::sheet_names(&path)?;
        Ok(Sheets { names, current })
    })
    .await
}

/// Show another sheet of a workbook: what was read of the file is let go, with what reads it,
/// so that its rows, columns, statistics, filters and sorts come from that sheet when it is opened again.
#[tauri::command]
pub(crate) async fn choose_sheet(state: AppState<'_>, checks: tauri::State<'_, Arc<pro::Checks>>, path: PathBuf, sheet: String) -> Result<()> {
    if !meta::excel::choose(&path, &sheet) {
        return Ok(());
    }
    checks.close_path(&path);
    state.scans.lock().unwrap_or_else(std::sync::PoisonError::into_inner).open.retain(|_, (p, _)| *p != path);
    let s = state.inner().clone();
    blocking(move || {
        s.engine.read_again(&path);
        Ok(())
    })
    .await
}

#[tauri::command]
pub(crate) async fn close_dataset(state: AppState<'_>, checks: tauri::State<'_, Arc<pro::Checks>>, path: PathBuf) -> Result<()> {
    // A Data check reading the file stops with it, and so does a plugin reading it through, whose reader
    // would wait for the plugin to ask for the next chunk until frds quit.
    checks.close_path(&path);
    state.scans.lock().unwrap_or_else(std::sync::PoisonError::into_inner).open.retain(|_, (p, _)| *p != path);
    let s = state.inner().clone();
    blocking(move || {
        s.agreed.lock().map_err(|e| Error::Other(e.to_string()))?.remove(&path);
        s.engine.close(&path)
    })
    .await
}

/// The page is about to load again (a plugin was turned on or off): close the files its tabs have
/// open and the results of its queries, filters and sorts, which its tabs will not get to close.
#[tauri::command]
pub(crate) async fn close_window(
    state: AppState<'_>,
    checks: tauri::State<'_, Arc<pro::Checks>>,
    remote: tauri::State<'_, Arc<crate::remote::Remote>>,
    matches: tauri::State<'_, Arc<crate::matching::Matches>>,
) -> Result<()> {
    checks.close_all();
    state.looks.clear();
    state.scans.lock().unwrap_or_else(std::sync::PoisonError::into_inner).open.clear();
    let s = state.inner().clone();
    let (remote, matches) = (remote.inner().clone(), matches.inner().clone());
    blocking(move || {
        remote.close_all();
        crate::matching::close_all(&matches);
        s.agreed.lock().map_err(|e| Error::Other(e.to_string()))?.clear();
        s.engine.close_window();
        Ok(())
    })
    .await
}

#[tauri::command]
pub(crate) async fn view_dataset(state: AppState<'_>, path: PathBuf, filter: Option<String>, sort: Option<String>, descending: bool) -> Result<DatasetInfo> {
    let s = state.inner().clone();
    blocking(move || s.engine.view_with(&path, filter.as_deref(), sort.as_deref().map(|c| (c, descending)), &|f| s.gate(f, s.agreed(f)))).await
}

/// Run a SQL query over the project's files.
#[tauri::command]
pub(crate) async fn run_query(state: AppState<'_>, sql: String) -> Result<DatasetInfo> {
    let s = state.inner().clone();
    blocking(move || {
        let folders = s.folders();
        let first = folders.first().ok_or_else(|| Error::Other(t!("error.openProjectFirst")))?;
        // DuckDB would read a cloud-only file and so make it download.
        s.engine.query_with(Path::new(first), &folders, &sql, &|f| s.gate(f, false))
    })
    .await
}

/// The most an image from the web may weigh to be shown.
const WEB_IMAGE_MOST: u64 = 10 * 1024 * 1024;

/// An image a document links to on the web, fetched when the person asks for it (Load image), as a data
/// URL the page can show: frds fetches nothing on its own, and the page itself reaches no other host.
/// Only http(s), only a picture (by its content type), and no more than `WEB_IMAGE_MOST`.
#[tauri::command]
pub(crate) async fn fetch_web_image(url: String) -> Result<String> {
    blocking(move || {
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(Error::Other(t!("error.webImage.notWeb")));
        }
        let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(std::time::Duration::from_secs(20))).build().into();
        let mut res = agent
            .get(&url)
            .header("User-Agent", concat!("frds/", env!("CARGO_PKG_VERSION")))
            .call()
            .map_err(|e| Error::Other(t!("error.webImage.failed", error = e)))?;
        let kind = res.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        if !kind.starts_with("image/") {
            return Err(Error::Other(t!("error.webImage.notImage")));
        }
        let bytes = res
            .body_mut()
            .with_config()
            .limit(WEB_IMAGE_MOST)
            .read_to_vec()
            .map_err(|e| Error::Other(t!("error.webImage.failed", error = e)))?;
        use base64::Engine;
        Ok(format!("data:{kind};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
    })
    .await
}

/// The value labels a Stata or SPSS file carries, by variable: each value as frds shows it, with its
/// label. Read from the file's dictionary when its rows are shown, so opening the file waits for nothing.
#[tauri::command]
pub(crate) async fn dataset_value_labels(state: AppState<'_>, path: PathBuf) -> Result<meta::ValueLabels> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate_in_place(&path)?;
        meta::value_labels(&path)
    })
    .await
}

/// A dataset's variables, from the file or else from the index.
#[tauri::command]
pub(crate) async fn dataset_meta(state: AppState<'_>, path: PathBuf) -> Result<DataMeta> {
    let s = state.inner().clone();
    blocking(move || {
        // A name relative to the project, as a query writes it, is found the way a query finds it: in each folder in turn.
        let path = if path.is_relative() {
            s.folders().iter().map(|f| Path::new(f).join(&path)).find(|p| p.exists()).unwrap_or(path)
        } else {
            path
        };
        if s.gate(&path, false).is_ok() {
            if let Ok(m) = meta::read(&path, &engine::offline_connection()?) {
                return Ok(m);
            }
        }
        s.index.dataset(&path)?.map(|(m, _)| m).ok_or_else(|| Error::Other(t!("error.unreadable")))
    })
    .await
}

#[tauri::command]
pub(crate) async fn paper_info(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<papers::Paper> {
    let s = state.inner().clone();
    blocking(move || match s.index.paper(&path)? {
        Some(p) => Ok(p),
        None => {
            s.gate(&path, allow_download.unwrap_or(false))?;
            papers::read(&path)
        }
    })
    .await
}

/// Two files of a kind compared (frds Pro): what changed from the older to the newer, or from `a` to `b`.
// A command's arguments are what the page sends, one by one.
#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub(crate) async fn pro_compare(
    state: AppState<'_>,
    plugins: tauri::State<'_, PluginState>,
    kept: tauri::State<'_, Arc<crate::compare::Cache>>,
    a: PathBuf,
    b: PathBuf,
    options: Option<frds_pro_compare::Options>,
    older_first: Option<bool>,
    allow_download: Option<bool>,
    sides: Option<[crate::compare::SideOpts; 2]>,
) -> Result<crate::compare::Pair> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    let kept = kept.inner().clone();
    blocking(move || {
        let allow = allow_download.unwrap_or(false);
        let sides = sides.unwrap_or_default();
        // Only a side read from disk may need downloading; a version comes from the repository.
        for (p, o) in [(&a, &sides[0]), (&b, &sides[1])] {
            if o.rev.is_none() && !o.empty {
                s.gate(p, allow)?;
            }
        }
        let folders = s.folders();
        let g = crate::compare::GitCtx { repos: &s.git, folders: &folders };
        crate::compare::pair(&a, &b, &sides, &options.unwrap_or_default(), older_first.unwrap_or(true), &kept, &g)
    })
    .await
}

/// Two datasets compared (frds Pro): their columns, the rows only one has, and the rows and values that changed.
#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub(crate) async fn pro_compare_data(
    state: AppState<'_>,
    plugins: tauri::State<'_, PluginState>,
    kept: tauri::State<'_, Arc<crate::compare_data::Cache>>,
    a: PathBuf,
    b: PathBuf,
    options: Option<frds_pro_compare::data::DataOptions>,
    token: Option<String>,
    older_first: Option<bool>,
    allow_download: Option<bool>,
) -> Result<crate::compare_data::DataPair> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    let kept = kept.inner().clone();
    blocking(move || {
        let allow = allow_download.unwrap_or(false);
        for p in [&a, &b] {
            s.gate(p, allow)?;
        }
        // About a file, the older on the left, as for text.
        let (a, b) = if older_first.unwrap_or(false) && crate::compare::modified(&b) < crate::compare::modified(&a) { (b, a) } else { (a, b) };
        crate::compare_data::pair(&s.engine, &a, &b, &options.unwrap_or_default(), &kept, token.as_deref())
    })
    .await
}

/// Rows `[from, to)` of one kind of a dataset comparison (frds Pro): `changed`, `left` or `right`; null once it is no longer kept.
#[tauri::command]
pub(crate) async fn pro_compare_data_rows(
    state: AppState<'_>,
    plugins: tauri::State<'_, PluginState>,
    kept: tauri::State<'_, Arc<crate::compare_data::Cache>>,
    id: u64,
    kind: String,
    from: u64,
    to: u64,
) -> Result<Option<crate::compare_data::Rows>> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    let kept = kept.inner().clone();
    blocking(move || crate::compare_data::rows(&s.engine, &kept, id, &kind, from, to)).await
}

/// Stop a dataset comparison the page started (frds Pro): its queries, and the files it was reading.
#[tauri::command]
pub(crate) async fn pro_compare_data_stop(state: AppState<'_>, kept: tauri::State<'_, Arc<crate::compare_data::Cache>>, token: String) -> Result<()> {
    let s = state.inner().clone();
    let kept = kept.inner().clone();
    blocking(move || {
        crate::compare_data::stop(&s.engine, &kept, &token);
        Ok(())
    })
    .await
}

/// Let go of comparisons a page no longer shows (a tab closed, or compared again): `text` and `data` by their ids.
#[tauri::command]
pub(crate) async fn pro_compare_forget(
    state: AppState<'_>,
    text_kept: tauri::State<'_, Arc<crate::compare::Cache>>,
    data_kept: tauri::State<'_, Arc<crate::compare_data::Cache>>,
    text: Vec<u64>,
    data: Vec<u64>,
) -> Result<()> {
    crate::compare::forget(&text_kept, &text);
    let s = state.inner().clone();
    let kept = data_kept.inner().clone();
    blocking(move || {
        crate::compare_data::forget(&s.engine, &kept, &data);
        Ok(())
    })
    .await
}

/// A file's history in Git (frds Pro): a page of the commits that changed it, and whether it has changed since the last.
#[tauri::command]
pub(crate) async fn pro_compare_history(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, path: PathBuf, after: Option<String>) -> Result<crate::git::FileHistory> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || Ok(crate::git::file_history(&s.git, &path, after.as_deref(), &s.folders()))).await
}

/// Each repository of the project with its tags and recent commits (frds Pro).
#[tauri::command]
pub(crate) async fn pro_compare_refs(state: AppState<'_>, plugins: tauri::State<'_, PluginState>) -> Result<Vec<crate::git::RepoRefs>> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || {
        let files = s.index.file_paths(&s.indexer.scope()).unwrap_or_default();
        Ok(crate::git::project_refs(&s.git, &s.folders(), &files))
    })
    .await
}

/// The project's files changed since a commit of one of its repositories (frds Pro).
#[tauri::command]
pub(crate) async fn pro_compare_changes(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, work: PathBuf, commit: String) -> Result<Vec<crate::git::Change>> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || {
        let folders = s.folders();
        let repo = s.git.for_path(&work, &folders).ok_or_else(|| Error::Other(t!("compare.notInGit", name = work.to_string_lossy())))?;
        let files = s.index.file_paths(&s.indexer.scope()).unwrap_or_default();
        crate::git::changes_since(&s.git, &repo, &commit, &folders, &files)
    })
    .await
}

/// A file's likely other versions, and with `query` other files of its kind (frds Pro).
#[tauri::command]
pub(crate) async fn pro_compare_versions(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, path: PathBuf, query: Option<String>) -> Result<Vec<crate::compare::Version>> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || {
        let project = s.index.file_paths(&s.indexer.scope()).unwrap_or_default();
        Ok(crate::compare::versions(&path, query.as_deref(), &project))
    })
    .await
}

/// Rows `[from, to)` of a comparison, to open a fold (frds Pro); null once it is no longer kept.
#[tauri::command]
pub(crate) fn pro_compare_rows(plugins: tauri::State<'_, PluginState>, kept: tauri::State<'_, Arc<crate::compare::Cache>>, id: u64, from: usize, to: usize) -> Result<Option<frds_pro_compare::View>> {
    licensed(&plugins)?;
    Ok(crate::compare::rows(&kept, id, from, to))
}
