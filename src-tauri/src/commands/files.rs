//! Files: listing folders, previews, and what the system does with a file.

use crate::*;

#[tauri::command]
pub(crate) async fn list_dir(state: AppState<'_>, path: PathBuf) -> Result<Vec<Entry>> {
    let show_hidden = state.settings.get().show_hidden_files;
    blocking(move || files::list_dir(&path, show_hidden)).await
}

#[tauri::command]
pub(crate) async fn read_text(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<TextPreview> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate(&path, allow_download.unwrap_or(false))?;
        files::read_text(&path, 512 * 1024)
    })
    .await
}

/// Downloads a file that is only in the cloud, which the user asked for, before it is opened; files read in
/// place later (Parquet, large datasets) may then be fetched again without asking.
#[tauri::command]
pub(crate) async fn download_cloud_file(state: AppState<'_>, path: PathBuf) -> Result<()> {
    let s = state.inner().clone();
    blocking(move || {
        if s.settings.get().cloud_files == crate::settings::CloudFiles::Never {
            return Err(Error::CloudOnly(path.display().to_string()));
        }
        crate::cloud::download(&path)?;
        s.agreed.lock().map_err(|e| Error::Other(e.to_string()))?.insert(path);
        Ok(())
    })
    .await
}

/// A file's bytes, for viewers that render them (PDF, images).
#[tauri::command]
pub(crate) async fn read_file_bytes(state: AppState<'_>, path: PathBuf, allow_download: Option<bool>) -> Result<tauri::ipc::Response> {
    let s = state.inner().clone();
    blocking(move || {
        s.gate(&path, allow_download.unwrap_or(false))?;
        Ok(tauri::ipc::Response::new(std::fs::read(&path)?))
    })
    .await
}

/// Only files inside the open project may be shown or opened from frds.
pub(crate) fn in_project(s: &App, path: &Path) -> Result<PathBuf> {
    let p = files::strip_verbatim(std::fs::canonicalize(path)?);
    if s.folders().iter().any(|f| p.starts_with(f)) {
        Ok(p)
    } else {
        Err(Error::Other(t!("error.notInProject")))
    }
}

/// Show a file or folder in the system's file manager.
#[tauri::command]
pub(crate) fn reveal_in_folder(state: AppState<'_>, path: PathBuf) -> Result<()> {
    let p = in_project(&state, &path)?;
    files::reveal(&p)
}

/// Open a file in the program the system uses for it (Stata, Excel, a PDF
/// reader…). Only data, documents and images are opened; programs, scripts
/// and other types whose program could run code are refused.
#[tauri::command]
pub(crate) fn open_with_default(state: AppState<'_>, path: PathBuf) -> Result<()> {
    let p = in_project(&state, &path)?;
    if !files::may_open(&p) {
        return Err(Error::Other(t!("error.mayNotOpen")));
    }
    files::open_default(&p)
}

/// Whether a file is only in the cloud, from its metadata alone.
#[tauri::command]
pub(crate) fn is_cloud_only(path: PathBuf) -> bool {
    cloud::is_online_only(&path)
}
