//! User settings, kept as JSON in the data folder.

use std::path::{Path, PathBuf};
use std::sync::RwLock;

use serde::{Deserialize, Serialize};

use crate::error::Result;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Theme {
    #[default]
    System,
    Light,
    Dark,
}

/// The language of the interface.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum Language {
    /// The computer's language, if frds is translated into it; English if not.
    #[default]
    #[serde(rename = "system")]
    System,
    #[serde(rename = "en")]
    En,
    #[serde(rename = "zh-CN")]
    ZhCn,
}

impl Language {
    pub fn resolve(self) -> crate::i18n::Lang {
        match self {
            Language::System => crate::i18n::Lang::system(),
            Language::En => crate::i18n::Lang::En,
            Language::ZhCn => crate::i18n::Lang::ZhCn,
        }
    }
}

/// Whether frds may read files that are only in the cloud, which makes the
/// sync client download them.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum CloudFiles {
    /// Never read them.
    Never,
    /// Ask each time a file is opened; never read them while indexing.
    #[default]
    Ask,
    /// Read them when opened; never while indexing.
    Open,
}

/// How the views down the window's left edge are shown: icons alone, or each with its name.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum RailLabels {
    Icons,
    #[default]
    Names,
}

/// How big the views down the window's left edge are.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum RailSize {
    Compact,
    #[default]
    Normal,
    Large,
}

/// What frds shows when it starts.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Startup {
    /// The project that was open when frds quit, with its tabs.
    #[default]
    Restore,
    /// The welcome screen, and projects open with no tabs.
    Fresh,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    /// What frds shows when it starts.
    pub startup: Startup,
    // Appearance
    pub language: Language,
    pub theme: Theme,
    /// Interface font size in pixels.
    pub font_size: u32,
    pub show_hidden_files: bool,
    pub file_icons: bool,
    /// The views down the left edge: with their names or not, and how big.
    pub rail_labels: RailLabels,
    pub rail_size: RailSize,
    /// Wrap long lines in scripts and text files instead of scrolling sideways.
    pub wrap_lines: bool,
    /// Data in the margin: beside a script's lines, the datasets and columns they read, write or set.
    pub data_in_margin: bool,
    // Tabs
    /// Single click opens a preview tab that the next single click replaces.
    pub preview_tabs: bool,
    /// Tabs kept open before the oldest unpinned one is closed.
    pub max_tabs: u32,
    // Indexing
    pub watch_folders: bool,
    /// Minutes between full rescans; 0 turns them off.
    pub rescan_minutes: u32,
    /// Read the text of scripts, notes, documents and PDFs for search.
    pub index_contents: bool,
    /// Let plain words match in scripts' comments. `comment:` searches
    /// them either way.
    pub search_comments: bool,
    /// Files larger than this are indexed by name only.
    pub max_index_mb: u32,
    /// Folder names to skip, e.g. "node_modules".
    pub skip_folders: Vec<String>,
    /// Bulk folders whose files' contents are read all the same (see `store::BULK_FILES`).
    pub bulk_indexed: Vec<String>,
    /// Work out paths that depend on this computer: its user name, host
    /// name, home folder and environment variables. Scripts are only read.
    pub resolve_with_computer: bool,
    pub cloud_files: CloudFiles,
    // Data
    /// Data files of this many megabytes or more are read a page at a time
    /// instead of loaded.
    pub large_file_mb: u64,
    /// Memory frds may use for data, in megabytes: DuckDB's limit, and what a
    /// Data check reads ahead and holds at once. 0 for a quarter of this
    /// computer's memory.
    pub memory_mb: u64,
    /// Rows a dataset's overview reads at once: a file of no more rows is read whole, a longer
    /// one by this many of its rows (and through every row when asked).
    pub overview_rows: u64,
    /// Whether a dataset's rows show their column's kind by colour: text in one, dates and times in
    /// another, numbers in the plain ink.
    pub type_colours: bool,
    /// What the right of the status bar shows.
    pub status_cpu: bool,
    pub status_memory: bool,
    pub status_disk_io: bool,
    pub status_disk_free: bool,
    /// Ask frds's website, at most once a day, whether a newer frds is out.
    pub check_updates: bool,
    /// Let agents on this computer use frds Pro's Blueprint over MCP, at
    /// `http://127.0.0.1:<agents_port>/mcp`, while frds is open.
    pub agents: bool,
    pub agents_port: u16,
    /// What closing the window does (Windows and Linux; on a Mac it always hides the window, as Mac apps do).
    pub on_close: OnClose,
    /// The newer version the person chose not to be told of.
    pub update_skipped: String,
    /// The newer version already announced once in a banner (the status bar still names it).
    pub update_told: String,
    /// Mark the open project when an agent connects, so Changes can show what the agent changed.
    pub mark_on_connect: bool,
    /// How much a mark reads of each dataset, quietly after it is taken: nothing (sizes and times only), each
    /// column's summary, or that and filters of its rows to count rows added, dropped and changed.
    pub mark_datasets: crate::prints::Level,
    /// Datasets larger than this many megabytes are not read at a mark; 0 for any size.
    pub mark_largest_mb: u64,
    /// How hard reading datasets at a mark works: gently (about a quarter of one processor) or about one processor,
    /// at background priority either way.
    pub mark_pace: MarkPace,
    /// Keep copies of datasets at a mark too, to see a changed one beside its version from before.
    pub mark_data_copies: bool,
    /// Copies of datasets up to this many megabytes each, and this many in all with the scripts'.
    pub mark_copy_mb: u64,
    pub mark_copies_mb: u64,
}

/// What closing the window does.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum OnClose {
    /// Quit, unless frds is working for the person in the background: then ask once, and remember the answer.
    #[default]
    Ask,
    Quit,
    /// Keep running, with its icon in the system tray.
    Tray,
}

#[cfg_attr(target_os = "macos", allow(dead_code))] // closing the window is the system's on macOS
/// What to do with a window being closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Closing {
    Quit,
    Hide,
    Ask,
}

impl OnClose {
    /// `working`: frds is doing something that closing would end (agents may connect, datasets are being read).
    #[cfg_attr(target_os = "macos", allow(dead_code))] // closing the window is the system's on macOS
    pub fn closing(self, working: bool) -> Closing {
        match self {
            OnClose::Quit => Closing::Quit,
            OnClose::Tray => Closing::Hide,
            OnClose::Ask if working => Closing::Ask,
            OnClose::Ask => Closing::Quit,
        }
    }
}

/// How hard reading datasets at a mark works.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum MarkPace {
    #[default]
    Gentle,
    Normal,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            startup: Startup::Restore,
            language: Language::System,
            theme: Theme::System,
            font_size: 13,
            show_hidden_files: false,
            file_icons: true,
            rail_labels: RailLabels::Names,
            rail_size: RailSize::Normal,
            wrap_lines: false,
            data_in_margin: true,
            preview_tabs: true,
            max_tabs: 12,
            watch_folders: true,
            rescan_minutes: 30,
            index_contents: true,
            search_comments: true,
            max_index_mb: 5,
            skip_folders: ["node_modules", "__pycache__", "venv", ".venv", "site-packages", ".git", ".ipynb_checkpoints"]
                .map(String::from)
                .to_vec(),
            bulk_indexed: Vec::new(),
            resolve_with_computer: false,
            cloud_files: CloudFiles::Ask,
            large_file_mb: 1024,
            memory_mb: 0,
            overview_rows: 200_000,
            type_colours: true,
            status_cpu: true,
            status_memory: true,
            status_disk_io: false,
            status_disk_free: false,
            check_updates: true,
            agents: false,
            agents_port: 6767,
            on_close: OnClose::Ask,
            update_skipped: String::new(),
            update_told: String::new(),
            mark_on_connect: true,
            mark_datasets: crate::prints::Level::Off,
            mark_largest_mb: 2048,
            mark_pace: MarkPace::Gentle,
            mark_data_copies: false,
            mark_copy_mb: 256,
            mark_copies_mb: 1024,
        }
    }
}

impl Settings {
    /// What a mark reads and keeps.
    pub fn mark_options(&self) -> crate::marks::Options {
        crate::marks::Options {
            level: self.mark_datasets,
            largest: self.mark_largest_mb << 20,
            pace: crate::prints::Pace { gentle: self.mark_pace == MarkPace::Gentle },
            copies: self.mark_data_copies,
            copy_most: self.mark_copy_mb.max(1) << 20,
            room: self.mark_copies_mb.max(1) << 20,
        }
    }

    /// The memory frds may use for data, in bytes (see `memory_mb`): at least 2 GB, below
    /// which a check of every row on a many-core computer goes over it anyway (as measured),
    /// and at most this computer's memory.
    pub fn memory_bytes(&self) -> u64 {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        let total = system.total_memory();
        let bytes = if self.memory_mb == 0 { total / 4 } else { self.memory_mb << 20 };
        bytes.max(2 << 30).min(total.max(2 << 30))
    }

    /// Keep values in sensible ranges.
    fn clamped(mut self) -> Self {
        self.font_size = self.font_size.clamp(10, 22);
        self.max_tabs = self.max_tabs.clamp(1, 50);
        self.max_index_mb = self.max_index_mb.clamp(1, 500);
        self.large_file_mb = self.large_file_mb.max(1);
        self.overview_rows = self.overview_rows.clamp(1_000, 100_000_000);
        self.agents_port = self.agents_port.max(1024);
        self.rescan_minutes = self.rescan_minutes.min(24 * 60);
        self.skip_folders.retain(|s| !s.trim().is_empty());
        self
    }

    pub fn skips(&self, name: &str) -> bool {
        (!self.show_hidden_files && name.starts_with('.')) || self.skip_folders.iter().any(|s| s.eq_ignore_ascii_case(name))
    }
}

/// The settings in `text`, one at a time: those this version cannot read (a choice a newer one added,
/// or a value edited by hand) take their defaults, and the rest are kept.
fn each_known(text: &str) -> Settings {
    use serde_json::Value;
    let (Ok(Value::Object(said)), Ok(Value::Object(mut known))) = (serde_json::from_str(text), serde_json::to_value(Settings::default())) else {
        return Settings::default();
    };
    for (k, v) in said {
        let before = known.insert(k.clone(), v);
        if serde_json::from_value::<Settings>(Value::Object(known.clone())).is_err() {
            match before {
                Some(b) => known.insert(k, b),
                None => known.remove(&k),
            };
        }
    }
    serde_json::from_value(Value::Object(known)).unwrap_or_default()
}

pub struct Store {
    file: PathBuf,
    current: RwLock<Settings>,
}

impl Store {
    pub fn open(file: &Path) -> Store {
        // A missing or unreadable file means the defaults; unknown or missing
        // keys take their defaults too, as do values this version does not know.
        let current = match std::fs::read_to_string(file) {
            Ok(t) => serde_json::from_str::<Settings>(&t).unwrap_or_else(|_| {
                crate::own::keep_unread(file);
                each_known(&t)
            }),
            Err(_) => Settings::default(),
        }
        .clamped();
        Store { file: file.to_path_buf(), current: RwLock::new(current) }
    }

    pub fn get(&self) -> Settings {
        self.current.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    pub fn set(&self, s: Settings) -> Result<Settings> {
        let s = s.clamped();
        // Held across the file and the settings in memory, so two saves at once leave both the same.
        let mut current = self.current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(dir) = self.file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        crate::own::write(&self.file, serde_json::to_string_pretty(&s).unwrap_or_default())?;
        *current = s.clone();
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_fill_gaps_and_values_are_clamped() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("settings.json");
        std::fs::write(&f, r#"{"theme": "dark", "fontSize": 99, "unknown": 1}"#).unwrap();
        let s = Store::open(&f);
        let got = s.get();
        assert_eq!(got.theme, Theme::Dark);
        assert_eq!(got.font_size, 22);
        assert!(got.watch_folders, "missing keys take defaults");
        assert!(got.type_colours, "values are coloured by type unless turned off");
        let mut next = got.clone();
        next.cloud_files = CloudFiles::Never;
        s.set(next).unwrap();
        assert_eq!(Store::open(&f).get().cloud_files, CloudFiles::Never);
    }

    #[test]
    fn a_value_not_known_loses_only_itself() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("settings.json");
        let text = r#"{"theme": "sepia", "cloudFiles": "never", "fontSize": "big", "maxTabs": 7}"#;
        std::fs::write(&f, text).unwrap();
        let got = Store::open(&f).get();
        assert_eq!((got.theme, got.font_size), (Settings::default().theme, Settings::default().font_size));
        assert_eq!((got.cloud_files, got.max_tabs), (CloudFiles::Never, 7));
        assert_eq!(std::fs::read_to_string(dir.path().join("settings.json.unread")).unwrap(), text);
        std::fs::write(&f, "{ cut").unwrap();
        assert_eq!(Store::open(&f).get(), Settings::default());
    }

    #[test]
    fn saves_at_once_leave_the_file_and_memory_alike() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("settings.json");
        let s = Store::open(&f);
        std::thread::scope(|scope| {
            for i in 0..8 {
                let s = &s;
                scope.spawn(move || {
                    for _ in 0..10 {
                        s.set(Settings { font_size: 10 + i, ..Settings::default() }).unwrap();
                    }
                });
            }
        });
        assert_eq!(Store::open(&f).get(), s.get());
    }

    #[test]
    fn skipped_folders() {
        let s = Settings::default();
        assert!(s.skips("node_modules") && s.skips(".git") && s.skips(".hidden"));
        assert!(!s.skips("raw"));
        let s = Settings { show_hidden_files: true, ..Settings::default() };
        assert!(!s.skips(".hidden") && s.skips(".git"));
    }
}

#[cfg(test)]
mod close_tests {
    use super::*;

    #[test]
    fn closing_quits_unless_told_to_stay_and_asks_only_when_working() {
        assert_eq!(OnClose::Ask.closing(false), Closing::Quit);
        assert_eq!(OnClose::Ask.closing(true), Closing::Ask);
        assert_eq!(OnClose::Quit.closing(true), Closing::Quit);
        assert_eq!(OnClose::Tray.closing(false), Closing::Hide);
        assert_eq!(Settings::default().on_close, OnClose::Ask);
    }
}
