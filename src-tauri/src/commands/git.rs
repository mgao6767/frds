//! What the project's Git repositories say changed since the last commit, read only (frds Lite).

use crate::*;

/// Files of the project changed since the last commit: `modified`, `added` or `untracked`, by lower-cased path with `/`.
#[tauri::command]
pub(crate) async fn git_status(state: AppState<'_>) -> Result<std::collections::HashMap<String, git::Status>> {
    let s = state.inner().clone();
    blocking(move || {
        let files = s.index.file_paths(&s.indexer.scope()).unwrap_or_default();
        Ok((*git::status(&s.git, &s.folders(), &files)).clone())
    })
    .await
}

/// The lines of a file changed since the last commit; none outside a repository.
#[tauri::command]
pub(crate) async fn git_line_changes(state: AppState<'_>, path: PathBuf) -> Result<Vec<git::LineChange>> {
    let s = state.inner().clone();
    blocking(move || Ok(s.git.for_path(&path, &s.folders()).map(|r| git::line_changes(&r, &path)).unwrap_or_default())).await
}

/// A text file as it was at a commit, read as the viewer reads files, by its path then (`rev_path`, after a rename).
#[tauri::command]
pub(crate) async fn git_show_text(state: AppState<'_>, path: PathBuf, rev: String, rev_path: Option<String>) -> Result<TextPreview> {
    let s = state.inner().clone();
    blocking(move || {
        let repo = s.git.for_path(&path, &s.folders()).ok_or_else(|| Error::Other(t!("compare.notInGit", name = path.to_string_lossy())))?;
        let rel = match rev_path {
            Some(r) => repo.rel(Path::new(&r)).unwrap_or(r),
            None => repo.rel(&path).ok_or_else(|| Error::Other(t!("compare.notInGit", name = path.to_string_lossy())))?,
        };
        let bytes = git::blob(&repo, &rel, &rev)?;
        let most = 512 * 1024;
        let truncated = bytes.len() > most;
        // A notebook is shown as its code, as files are.
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ipynb")) {
            let mut code = links::notebook_code(&String::from_utf8_lossy(&bytes));
            let truncated = code.len() > most;
            if truncated {
                let mut end = most;
                while !code.is_char_boundary(end) {
                    end -= 1;
                }
                code.truncate(end);
            }
            return Ok(TextPreview { text: code, truncated });
        }
        let (text, _) = frds_pro_compare::decode(&bytes[..bytes.len().min(most)]);
        Ok(TextPreview { text, truncated })
    })
    .await
}
