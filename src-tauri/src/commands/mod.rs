//! The commands the window calls, by what they are about. Each file's commands are
//! listed in `run`'s handler; what they share (`App`, `AppState`, `blocking`) is in the crate root.

pub(crate) mod data;
pub(crate) mod files;
pub(crate) mod git;
pub(crate) mod index;
pub(crate) mod jobs;
pub(crate) mod library;
pub(crate) mod literature;
pub(crate) mod matching;
pub(crate) mod notes;
pub(crate) mod paths;
pub(crate) mod plugins;
pub(crate) mod projects;
pub(crate) mod remote;
pub(crate) mod settings;
