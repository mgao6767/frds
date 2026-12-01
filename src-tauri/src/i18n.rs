//! The words frds shows from the Rust side, in the person's language: the
//! menu bar, notifications and error messages. The window has its own table
//! (src/i18n); this one covers only what Rust builds.
//!
//! Messages are looked up by key; `{name}` in a message is replaced by the
//! argument of that name. Errors from the system or DuckDB are shown as they
//! come.

use std::sync::RwLock;

use serde::{Deserialize, Serialize};

/// A language frds is translated into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Lang {
    #[default]
    #[serde(rename = "en")]
    En,
    #[serde(rename = "zh-CN")]
    ZhCn,
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::ZhCn => "zh-CN",
        }
    }

    /// The language for a locale name such as `zh-CN` or `en-US`. Chinese
    /// in any script gets Simplified Chinese, the one translation there is.
    pub fn from_locale(name: &str) -> Lang {
        if name.to_ascii_lowercase().starts_with("zh") {
            Lang::ZhCn
        } else {
            Lang::En
        }
    }

    /// The language of the computer's interface.
    pub fn system() -> Lang {
        Lang::from_locale(&system_locale())
    }
}

#[cfg(windows)]
fn system_locale() -> String {
    use windows_sys::Win32::Globalization::{GetUserDefaultUILanguage, LCIDToLocaleName};
    let mut buf = [0u16; 85];
    // SAFETY: the buffer is as long as the length passed.
    let n = unsafe { LCIDToLocaleName(GetUserDefaultUILanguage() as u32, buf.as_mut_ptr(), buf.len() as i32, 0) };
    if n > 1 {
        String::from_utf16_lossy(&buf[..n as usize - 1])
    } else {
        String::new()
    }
}

#[cfg(not(windows))]
fn system_locale() -> String {
    ["LC_ALL", "LC_MESSAGES", "LANG"].iter().find_map(|v| std::env::var(v).ok().filter(|s| !s.is_empty())).unwrap_or_default()
}

/// The language messages are shown in, set from the settings.
static CURRENT: RwLock<Lang> = RwLock::new(Lang::En);

pub fn set_current(lang: Lang) {
    *CURRENT.write().unwrap() = lang;
}

pub fn current() -> Lang {
    *CURRENT.read().unwrap()
}

/// `key` in `lang`, with `{name}` replaced by each argument.
pub fn tr(lang: Lang, key: &str, args: &[(&str, &str)]) -> String {
    let Some(&(_, en, zh)) = MESSAGES.iter().find(|m| m.0 == key) else {
        return key.to_string();
    };
    let mut text = match lang {
        Lang::En => en,
        Lang::ZhCn => zh,
    }
    .to_string();
    for (name, value) in args {
        text = text.replace(&format!("{{{name}}}"), value);
    }
    text
}

/// `key` in the current language.
pub fn t(key: &str, args: &[(&str, &str)]) -> String {
    tr(current(), key, args)
}

/// `t!("key")` or `t!("key", name = value, ...)`: a message in the current
/// language, with `{name}` replaced by the value.
#[macro_export]
macro_rules! t {
    ($key:literal) => {
        $crate::i18n::t($key, &[])
    };
    ($key:literal, $($name:ident = $value:expr),+ $(,)?) => {
        $crate::i18n::t($key, &[$((stringify!($name), &$value.to_string())),+])
    };
}

/// (key, English, Simplified Chinese).
const MESSAGES: &[(&str, &str, &str)] = &[
    // The menu bar.
    ("menu.file", "File", "文件"),
    ("menu.new-project", "New Project…", "新建项目…"),
    ("menu.open-project", "Open Project", "打开项目"),
    ("menu.no-projects", "No projects yet", "还没有项目"),
    ("menu.add-folder", "Add Folder to Project…", "将文件夹添加到项目…"),
    ("menu.close-tab", "Close Tab", "关闭标签页"),
    ("menu.reopen-tab", "Reopen Closed Tab", "重新打开关闭的标签页"),
    ("menu.settings", "Settings…", "设置…"),
    ("menu.quit", "Quit", "退出"),
    ("menu.edit", "Edit", "编辑"),
    ("menu.copy", "Copy", "复制"),
    ("menu.select-all", "Select All", "全选"),
    ("menu.copy-path", "Copy Path", "复制路径"),
    ("menu.find", "Find in Files", "在文件中查找"),
    ("menu.go-to-file", "Go to File…", "转到文件…"),
    ("menu.theme", "Theme", "主题"),
    ("menu.theme-system", "Follow System", "跟随系统"),
    ("menu.theme-light", "Light", "浅色"),
    ("menu.theme-dark", "Dark", "深色"),
    ("menu.view", "View", "视图"),
    ("menu.toggle-sidebar", "Toggle Sidebar", "显示/隐藏侧边栏"),
    ("menu.toggle-schema", "Toggle Schema Panel", "显示/隐藏结构面板"),
    ("menu.split-right", "Split Right", "向右拆分"),
    ("menu.open-search", "Search", "搜索"),
    ("menu.open-lineage", "Lineage", "数据血缘"),
    ("menu.open-query", "Query", "查询"),
    ("menu.zoom-in", "Larger Text", "放大文字"),
    ("menu.zoom-out", "Smaller Text", "缩小文字"),
    ("menu.zoom-reset", "Actual Size", "实际大小"),
    ("menu.go", "Go", "转到"),
    ("menu.back", "Back", "后退"),
    ("menu.forward", "Forward", "前进"),
    ("menu.next-tab", "Next Tab", "下一个标签页"),
    ("menu.prev-tab", "Previous Tab", "上一个标签页"),
    ("menu.index", "Index", "索引"),
    ("menu.rescan", "Rescan Project", "重新扫描项目"),
    ("menu.pause-indexing", "Pause Indexing", "暂停索引"),
    ("menu.resume-indexing", "Resume Indexing", "继续索引"),
    ("menu.path-variables", "Path Variables…", "路径变量…"),
    ("menu.help", "Help", "帮助"),
    ("menu.plugins", "Plugins…", "插件…"),
    ("menu.shortcuts", "Keyboard Shortcuts", "键盘快捷键"),
    ("menu.about", "About frds", "关于 frds"),
    // Notifications.
    ("jobs.finished", "{job} finished after {minutes}m {seconds}s", "{job} 已完成，用时 {minutes} 分 {seconds} 秒"),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn placeholders(s: &str) -> Vec<&str> {
        let mut v: Vec<&str> = s.split('{').skip(1).filter_map(|p| p.split_once('}').map(|x| x.0)).collect();
        v.sort();
        v
    }

    #[test]
    fn every_message_is_translated_with_the_same_placeholders() {
        let mut keys = std::collections::HashSet::new();
        for (key, en, zh) in MESSAGES {
            assert!(keys.insert(key), "{key} appears twice");
            assert!(!en.is_empty() && !zh.is_empty(), "{key}");
            assert_eq!(placeholders(en), placeholders(zh), "{key}");
        }
    }

    /// Every key the code asks for is in the table.
    #[test]
    fn every_key_used_exists() {
        let re = regex::Regex::new(r#"\bt!\(\s*"([^"]+)""#).unwrap();
        let mut missing = Vec::new();
        for entry in walkdir::WalkDir::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src")) {
            let entry = entry.unwrap();
            // This file only shows the macro in its documentation.
            if entry.path().extension().is_some_and(|e| e == "rs") && !entry.path().ends_with("i18n.rs") {
                let src = std::fs::read_to_string(entry.path()).unwrap();
                for c in re.captures_iter(&src) {
                    if !MESSAGES.iter().any(|m| m.0 == &c[1]) {
                        missing.push(format!("{}: {}", entry.path().display(), &c[1]));
                    }
                }
            }
        }
        assert!(missing.is_empty(), "{missing:#?}");
    }

    #[test]
    fn messages_are_filled_in() {
        assert_eq!(tr(Lang::En, "menu.file", &[]), "File");
        assert_eq!(tr(Lang::ZhCn, "menu.file", &[]), "文件");
        assert_eq!(tr(Lang::En, "no.such.key", &[]), "no.such.key");
        assert_eq!(Lang::from_locale("zh-TW"), Lang::ZhCn);
        assert_eq!(Lang::from_locale("en-GB"), Lang::En);
        assert_eq!(Lang::from_locale(""), Lang::En);
    }
}
