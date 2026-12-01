//! Watching a project folder and re-indexing what changes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use notify_debouncer_mini::notify::{RecommendedWatcher, RecursiveMode};
use notify_debouncer_mini::{new_debouncer, DebounceEventResult, Debouncer};

use crate::error::{Error, Result};
use crate::index::{Index, IndexSummary};
use crate::{links, meta};

/// Whether a change to `path` can affect the index: a dataset or script that
/// is not inside a hidden folder.
pub fn is_relevant(root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let hidden = rel.components().any(|c| {
        let s = c.as_os_str().to_string_lossy();
        s.starts_with('.') || s == "node_modules" || s == "__pycache__"
    });
    !hidden && (meta::is_dataset(path) || links::language_of(path).is_some() || crate::papers::is_paper(path))
}

/// Watches one folder at a time. Dropping the watcher stops it.
#[derive(Default)]
pub struct FolderWatch {
    current: Mutex<Option<(PathBuf, Debouncer<RecommendedWatcher>)>>,
}

impl FolderWatch {
    /// Watch `root`. After each burst of changes settles, the index is updated
    /// and `on_change` receives the changed datasets and scripts.
    pub fn watch(
        &self,
        root: PathBuf,
        index: Arc<Index>,
        on_change: impl Fn(&Path, Vec<String>, IndexSummary) + Send + 'static,
    ) -> Result<()> {
        let mut current = self.current.lock().unwrap();
        if current.as_ref().is_some_and(|(r, _)| *r == root) {
            return Ok(());
        }
        *current = None; // stop watching the previous folder
        let watched = root.clone();
        let mut debouncer = new_debouncer(Duration::from_millis(800), move |res: DebounceEventResult| {
            let Ok(events) = res else { return };
            let mut changed: Vec<String> = events
                .iter()
                .filter(|e| is_relevant(&watched, &e.path))
                .map(|e| e.path.to_string_lossy().into_owned())
                .collect();
            changed.sort();
            changed.dedup();
            if changed.is_empty() {
                return;
            }
            if let Ok(summary) = index.update(&watched, |_, _| {}) {
                on_change(&watched, changed, summary);
            }
        })
        .map_err(|e| Error::Other(format!("cannot watch folder: {e}")))?;
        debouncer
            .watcher()
            .watch(&root, RecursiveMode::Recursive)
            .map_err(|e| Error::Other(format!("cannot watch folder: {e}")))?;
        *current = Some((root, debouncer));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn reindexes_when_files_change() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let root = crate::files::strip_verbatim(root);
        let index = Arc::new(Index::in_memory());
        index.update(&root, |_, _| {}).unwrap();

        let (tx, rx) = mpsc::channel();
        let watch = FolderWatch::default();
        watch
            .watch(root.clone(), index.clone(), move |_, changed, summary| {
                let _ = tx.send((changed, summary));
            })
            .unwrap();

        std::fs::write(root.join("notes.txt"), "ignored").unwrap();
        std::fs::write(root.join("new.csv"), "permno\n1\n").unwrap();
        let (changed, summary) = rx.recv_timeout(Duration::from_secs(10)).expect("no change reported");
        assert!(changed.iter().all(|p| p.ends_with("new.csv")), "{changed:?}");
        assert_eq!(summary.datasets, 1);
        assert_eq!(index.search(&root, "permno", 10).unwrap().len(), 1);
    }

    #[test]
    fn ignores_hidden_and_other_files() {
        let root = Path::new("/p");
        assert!(is_relevant(root, Path::new("/p/raw/a.csv")));
        assert!(is_relevant(root, Path::new("/p/code/a.do")));
        assert!(!is_relevant(root, Path::new("/p/.git/index.csv")));
        assert!(!is_relevant(root, Path::new("/p/notes.txt")));
    }
}
