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

/// Apps opened from the Finder get no `LANG`, so macOS is asked for the
/// user's preferred languages first.
#[cfg(target_os = "macos")]
fn system_locale() -> String {
    std::process::Command::new("/usr/bin/defaults")
        .args(["read", "-g", "AppleLanguages"])
        .output()
        .ok()
        .and_then(|o| first_apple_language(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_else(env_locale)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn system_locale() -> String {
    env_locale()
}

#[cfg(not(windows))]
fn env_locale() -> String {
    ["LC_ALL", "LC_MESSAGES", "LANG"].iter().find_map(|v| std::env::var(v).ok().filter(|s| !s.is_empty())).unwrap_or_default()
}

/// The first entry of `defaults read -g AppleLanguages`, which prints one
/// language per line between parentheses, most preferred first.
#[cfg(any(target_os = "macos", test))]
fn first_apple_language(out: &str) -> Option<String> {
    out.lines()
        .map(|l| l.trim().trim_end_matches(',').trim_matches('"').trim())
        .find(|l| !l.is_empty() && *l != "(" && *l != ")")
        .map(str::to_string)
}

/// The language messages are shown in, set from the settings.
static CURRENT: RwLock<Lang> = RwLock::new(Lang::En);

pub fn set_current(lang: Lang) {
    *CURRENT.write().unwrap_or_else(std::sync::PoisonError::into_inner) = lang;
}

pub fn current() -> Lang {
    *CURRENT.read().unwrap_or_else(std::sync::PoisonError::into_inner)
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
    ("menu.close-project", "Close Project", "关闭项目"),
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
    ("menu.focus-mode", "Focus Mode", "专注模式"),
    ("menu.tab-settings", "Settings for This Tab", "此标签页的设置"),
    ("menu.toggle-schema", "Toggle Schema Panel", "显示/隐藏结构面板"),
    ("menu.split-right", "Split Right", "向右拆分"),
    ("menu.open-search", "Search", "搜索"),
    ("menu.open-lineage", "Lineage", "数据血缘"),
    ("menu.open-query", "Query", "查询"),
    ("menu.open-manifest", "Replication Manifest", "复现清单"),
    ("menu.open-timeline", "Timeline", "时间线"),
    ("manifest.title", "Replication package", "复现材料包"),
    (
        "manifest.intro",
        "Drafted by frds from the project's files and scripts. Check it, then fill in what it leaves blank, such as where each raw dataset comes from and how to get it.",
        "由 frds 根据项目的文件和脚本起草。请核对，并补充留空的部分，例如每个原始数据集的来源和获取方式。",
    ),
    ("manifest.data", "Data", "数据"),
    ("manifest.code", "Code (in an order to run it)", "代码（按运行顺序）"),
    ("manifest.outputs", "Tables, figures and other outputs", "表格、图形及其他输出"),
    ("manifest.check", "Check before submitting", "提交前检查"),
    ("manifest.none", "None found.", "未发现。"),
    ("manifest.col.file", "File", "文件"),
    ("manifest.col.format", "Format", "格式"),
    ("manifest.col.rows", "Rows", "行数"),
    ("manifest.col.variables", "Variables", "变量数"),
    ("manifest.col.madeBy", "Made by", "生成脚本"),
    ("manifest.col.source", "Source", "来源"),
    ("manifest.rawInput", "raw input", "原始输入"),
    ("manifest.databases", "Read from databases outside the project (to obtain from their providers):", "从项目之外的数据库读取（需向其提供方获取）："),
    ("manifest.runs", "runs {files}", "运行 {files}"),
    ("manifest.includes", "includes {files}", "包含 {files}"),
    ("manifest.reads", "reads {files}", "读取 {files}"),
    ("manifest.writes", "writes {files}", "写出 {files}"),
    ("manifest.notMade", "not found", "未找到"),
    ("manifest.madeBy", "made by `{script}`", "由 `{script}` 生成"),
    ("manifest.madeByFrom", "made by `{script}` from {files}", "由 `{script}` 根据 {files} 生成"),
    ("manifest.allClear", "No broken links, orphans or outputs that may be out of date were found.", "未发现失效链接、孤立数据集或可能过时的输出。"),
    ("manifest.broken", "Scripts read files that are not there:", "脚本读取了不存在的文件："),
    ("manifest.line", "line {n}", "第 {n} 行"),
    ("manifest.orphans", "Datasets no script reads or writes:", "没有任何脚本读取或写入的数据集："),
    ("manifest.stale", "Outputs that may be out of date (by file times):", "可能已过时的输出（按文件时间）："),
    ("manifest.staleOlder", "older than `{file}`", "比 `{file}` 旧"),
    ("manifest.staleUpstream", "made from `{file}`, which may be out of date", "由 `{file}` 生成，而它可能已过时"),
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
    ("menu.licence", "frds Pro Licence…", "frds Pro 许可证…"),
    ("menu.shortcuts", "Keyboard Shortcuts", "键盘快捷键"),
    ("menu.about", "About frds", "关于 frds"),
    // The app, Edit and Window menus on macOS.
    ("menu.services", "Services", "服务"),
    ("menu.hide", "Hide frds", "隐藏 frds"),
    ("menu.hide-others", "Hide Others", "隐藏其他"),
    ("menu.show-all", "Show All", "全部显示"),
    ("menu.quit-app", "Quit frds", "退出 frds"),
    ("menu.undo", "Undo", "撤销"),
    ("menu.redo", "Redo", "重做"),
    ("menu.cut", "Cut", "剪切"),
    ("menu.paste", "Paste", "粘贴"),
    ("menu.window", "Window", "窗口"),
    ("menu.minimize", "Minimize", "最小化"),
    ("menu.zoom-window", "Zoom", "缩放"),
    // Queries and filters.
    ("error.query.unreadable", "frds could not read this query", "frds 无法读取此查询"),
    (
        "error.query.pivot",
        "PIVOT needs the values to make columns of, as in PIVOT t ON year IN (2020, 2021) USING sum(x).",
        "PIVOT 需要列出用作列的值，例如 PIVOT t ON year IN (2020, 2021) USING sum(x)。",
    ),
    (
        "error.query.readOnly",
        "Only queries that read data can run here. Start with SELECT, WITH or FROM.",
        "这里只能运行读取数据的查询。请以 SELECT、WITH 或 FROM 开头。",
    ),
    ("error.query.oneAtATime", "Run one query at a time.", "一次只能运行一个查询。"),
    ("error.query.noQueryFunction", "{name}() is not available here. Write the query out instead.", "这里不能使用 {name}()，请直接写出查询。"),
    (
        "error.query.plainNames",
        "Name the files {name}() reads as plain quoted text, such as '{name}('raw/data.csv')'.",
        "请用带引号的纯文本写出 {name}() 读取的文件，例如 '{name}('raw/data.csv')'。",
    ),
    ("error.query.outside", "frds only reads files on this computer or in the project, not {name}.", "frds 只读取本机或项目中的文件，不读取 {name}。"),
    (
        "error.query.globLoadable",
        "{name} matches Stata, SAS, SPSS, Excel, R or Feather files, which a query reads one at a time. Name each file, joined with UNION ALL BY NAME.",
        "{name} 匹配到 Stata、SAS、SPSS、Excel、R 或 Feather 文件，查询只能逐个读取它们。请逐一写出每个文件，并用 UNION ALL BY NAME 连接。",
    ),
    ("error.query.empty", "the query is empty", "查询为空"),
    ("error.csv.rejected", "{rows} rows did not fit the sampled types", "{rows} 行不符合抽样推断的类型"),
    ("error.csv.noColumns", "could not find the columns of this file", "无法找到此文件的列"),
    ("error.filter.single", "A filter is a single condition, without semicolons.", "筛选条件只能是一个条件，不能包含分号。"),
    ("error.filter.otherFiles", "A filter can use this file's columns, but not read other files.", "筛选条件可以使用此文件的列，但不能读取其他文件。"),
    // Match.
    ("match.save.where", "Save the matches in…", "将匹配结果保存到…"),
    ("match.error.gone", "this match is no longer open; start it again", "此匹配已关闭，请重新开始"),
    ("match.error.empty", "one of the two datasets has no rows", "两个数据集中有一个没有行"),
    ("match.error.noNames", "no column of names was found in {file}", "在 {file} 中未找到名称列"),
    ("match.error.nothingConfirmed", "no matches confirmed yet: check a few first", "尚未确认任何匹配：请先核对几条"),
    ("match.error.cannotKeep", "cannot keep this as knowledge: {why}", "无法保存为知识：{why}"),
    // Files and projects.
    ("error.unsupported", "unsupported file type: {path}", "不支持的文件类型：{path}"),
    ("error.notOpen", "file is not open: {path}", "文件未打开：{path}"),
    ("error.cloudHeldBack", "this file is only in the cloud, so it was not downloaded. Open it from the file list to download it", "此文件仅在云端，因此未下载。从文件列表中打开它即可下载"),
    ("cloud.downloadFailed", "The sync app could not download this file", "同步应用无法下载此文件"),
    ("cloud.dropboxNotFetched", "Dropbox has not downloaded this file. Check that Dropbox is running and online, or in Finder right-click it and choose Make available offline", "Dropbox 尚未下载此文件。请确认 Dropbox 正在运行且已联网，或在访达中右键点按它，选择“设为可离线使用”"),
    ("error.noProject", "no project is open", "没有打开的项目"),
    ("error.follow.noColumn", "this dataset has no column {column}", "此数据集没有 {column} 列"),
    ("error.notInProject", "that file is not in the open project", "该文件不在已打开的项目中"),
    (
        "error.mayNotOpen",
        "frds only opens data, documents and images in other programs. Programs, scripts and other files could run code when opened.",
        "frds 只在其他程序中打开数据、文档和图片。程序、脚本和其他文件在打开时可能会运行代码。",
    ),
    ("error.openProjectFirst", "open a project first", "请先打开一个项目"),
    ("error.unreadable", "this file cannot be read", "无法读取此文件"),
    ("error.cannotOpen", "cannot open {path}: {error}", "无法打开 {path}：{error}"),
    ("error.notFolder", "{path} is not a folder", "{path} 不是文件夹"),
    ("error.cannotStart", "frds could not start: {error}\n\nYour projects and files are unchanged.", "frds 无法启动：{error}\n\n您的项目和文件均未改动。"),
    ("error.newerLibrary", "its library was written by a newer version of frds; install that version again (frds.io/download)", "其资料库由更新版本的 frds 写入；请重新安装该版本（frds.io/download）"),
    ("error.noSuchProject", "no project {id}", "没有编号为 {id} 的项目"),
    ("error.variableName", "a path variable's name is letters, digits and _ only", "路径变量名只能包含字母、数字和 _"),
    ("error.variableValue", "give the folder the variable stands for", "请指定该变量代表的文件夹"),
    ("error.workbook", "not a readable workbook: {error}", "无法读取的工作簿：{error}"),
    ("error.workbookEmpty", "the workbook has no data", "工作簿中没有数据"),
    ("error.webImage.notWeb", "only an image on the web (http or https) can be loaded", "只能加载网络上的图片（http 或 https）"),
    ("error.webImage.notImage", "the address does not give an image", "该地址返回的不是图片"),
    ("error.webImage.failed", "the image could not be loaded: {error}", "无法加载图片：{error}"),
    ("error.unreadableFormat", "not a readable {format} file: {error}", "无法读取的 {format} 文件：{error}"),
    (
        "error.rNoTable",
        "This R file holds no data frame, matrix or vector to show as a table: {names}",
        "此 R 文件中没有可以显示为表格的数据框、矩阵或向量：{names}",
    ),
    ("data.rObjects", "Showing {shown}. The file also holds: {others}.", "显示的是 {shown}。此文件还包含：{others}。"),
    ("error.pdfTooLarge", "the PDF is too large to read", "PDF 太大，无法读取"),
    ("error.pdf", "not a readable PDF: {error}", "无法读取的 PDF：{error}"),
    // Plugins.
    ("error.plugin.manifest", "the folder has no valid manifest.json", "该文件夹中没有有效的 manifest.json"),
    ("error.plugin.id", "{id} is not a valid plugin id", "{id} 不是有效的插件 ID"),
    ("error.plugin.notUser", "{id} is not a user plugin", "{id} 不是用户安装的插件"),
    ("plugin.needsVersion", "needs frds {version} or later", "需要 frds {version} 或更高版本"),
    ("plugin.badMinVersion", "has an unreadable minAppVersion", "minAppVersion 无法识别"),
    ("plugin.needsPro", "needs frds Pro", "需要 frds Pro"),
    ("literature.noRuntime", "get the model's runtime first", "请先获取模型运行程序"),
    ("literature.modelTooLarge", "the model file is larger than 5 GB (40 GB for a mixture of experts, such as Qwen4 35B-A3B)", "模型文件大于 5 GB（混合专家模型如 Qwen4 35B-A3B 为 40 GB）"),
    ("literature.notGguf", "the file is not a GGUF model", "该文件不是 GGUF 模型"),
    ("literature.modelChanged", "the file does not match the published model of that name", "该文件与同名的已发布模型不一致"),
    ("literature.hostedIncomplete", "give the model's name and your key", "请填写模型名称和密钥"),
    ("library.lookupBusy", "{host} asks frds to slow down; try again later", "{host} 要求 frds 放慢请求；请稍后再试"),
    ("literature.noFit", "the model does not fit in this computer's GPU memory; choose a smaller one", "该模型超出本机显卡显存；请选择更小的模型"),
    ("library.briefNoModel", "choose a model in the Literature settings first", "请先在文献设置中选择模型"),
    ("library.briefTemplate", "this model only checks databases; choose a chat model to brief papers", "该模型只能核对数据库；请选择对话模型来撰写论文简报"),
    ("library.noBackup", "there is no backup of the library to restore", "没有可恢复的文献库备份"),
    ("library.newer", "the library was saved by a newer frds; update frds to open it", "文献库由更新版本的 frds 保存；请更新 frds 后打开"),
    ("library.noPaper", "the paper is not in the library", "该文献不在文献库中"),
    ("library.hasPdf", "the paper has PDFs in a literature folder; remove them from the folder first, or it comes back with them", "该文献在文献文件夹中有 PDF；请先将其从文件夹中移除，否则它会随 PDF 回到文献库"),
    ("library.lookupUnreached", "the service could not be reached: {error}", "无法连接该服务：{error}"),
    ("library.lookupRefused", "the service refused (HTTP {status})", "该服务拒绝了请求（HTTP {status}）"),
    ("library.lookupNotJson", "the service's answer was not JSON", "该服务的回应不是 JSON"),
    ("library.importWhat", "Import a BibTeX file into the library", "将 BibTeX 文件导入文献库"),
    ("library.addWhat", "Choose a folder of papers to add to the library", "选择要加入文献库的论文文件夹"),
    ("library.exportWhere", "Choose a folder to save in", "选择保存的文件夹"),
    ("library.noServices", "no service is turned on for lookups; turn one on in the library's lookup settings", "未开启任何查询服务；请在文献库的查询设置中开启"),
    ("library.listName", "a list needs a name", "列表需要名称"),
    ("literature.notInFolders", "the PDF is not in a literature folder of the open project", "该 PDF 不在当前项目的文献文件夹中"),
    ("compare.cannot", "this kind of file cannot be compared", "无法比较这类文件"),
    ("compare.notSameKind", "only files of the same kind can be compared", "只能比较同类文件"),
    ("compare.notDocx", "{name} is not a Word document (.docx) frds can read", "{name} 不是 frds 能读取的 Word 文档（.docx）"),
    ("compare.tooLarge", "{name} is too large to compare", "{name} 太大，无法比较"),
    ("compare.notInGit", "{name} is not in a Git repository of the project", "{name} 不在项目的 Git 仓库中"),
    ("compare.stopped", "the comparison was stopped", "比较已停止"),
    ("error.notThere", "this file is not there any more: it was moved or deleted, or it held a database query's rows, which are kept only while frds runs", "此文件已不在：它被移动或删除了，或者它保存的是数据库查询的结果，这些结果只在 frds 运行期间保留"),
    ("database.unreachable", "the server could not be reached; check its name and port, and that this computer may reach it ({detail})", "无法连接到服务器；请检查其名称和端口，以及本机能否访问它（{detail}）"),
    ("database.signIn", "the server did not accept the user name or password ({detail})", "服务器未接受用户名或密码（{detail}）"),
    ("database.signInRefused", "the server turned the sign-in down; check the user name and password, and if the server asks you to approve sign-ins on your phone, approve it as you connect ({detail})", "服务器拒绝了登录；请检查用户名和密码；如果服务器要求在手机上批准登录，请在连接时批准（{detail}）"),
    ("database.tls", "the encrypted connection failed; if the server's certificate is its own making, choose to encrypt without checking it ({detail})", "加密连接失败；如果服务器的证书是自签名的，请选择加密但不检查证书（{detail}）"),
    ("database.stopped", "stopped", "已停止"),
    ("database.noPassword", "no password is kept for this server; enter it in the server's details", "未保存此服务器的密码；请在服务器详情中输入"),
    ("database.gone", "this server is no longer in the list", "此服务器已不在列表中"),
    ("database.incomplete", "a server needs its address, database and user name", "服务器需要地址、数据库和用户名"),
    ("database.noQuery", "there is no query to run", "没有要运行的查询"),
    ("database.saveWhere", "Save the rows in which folder?", "将这些行保存到哪个文件夹？"),
    ("database.resultGone", "this result is no longer kept; run the query again", "此结果已不再保留；请重新运行查询"),
    ("error.licence.malformed", "this is not an frds Pro licence key, or part of it is missing", "这不是 frds Pro 许可证密钥，或密钥不完整"),
    ("error.scanStopped", "reading the file stopped before its end", "读取文件在结束前中断"),
    ("error.licence.signature", "this key was not issued for frds Pro", "此密钥不是为 frds Pro 签发的"),
    ("error.licence.expired", "this licence ended on {date}", "此许可证已于 {date} 到期"),
    ("error.licence.revoked", "this key no longer works on this computer: its subscription has ended, or the computer was removed from it at Polar. Renew the subscription, or enter the key again", "此密钥在这台电脑上已不可用：订阅已结束，或已在 Polar 中移除了这台电脑。请续订，或重新输入密钥"),
    ("error.licence.unchecked", "frds has not been able to check this key with Polar for {days} days. Connect to the internet and frds will check it again", "frds 已有 {days} 天无法向 Polar 核对此密钥。连接互联网后，frds 会再次核对"),
    ("error.licence.clock", "this computer's clock seems to be behind: it shows a date before the last time frds checked this key with Polar. Once the clock is right, or frds can reach Polar, the key will be checked again", "这台电脑的时钟似乎慢了：它显示的日期早于 frds 上次向 Polar 核对此密钥的日期。时钟校准后，或 frds 能连接 Polar 时，会再次核对此密钥"),
    ("error.licence.unknown", "Polar does not know this key. Check that it was copied in full", "Polar 无法识别此密钥。请检查是否完整复制"),
    ("error.licence.notPermitted", "this key is already in use on as many computers as it allows. Remove it from a computer you no longer use (in frds there, or at Polar), then try again", "此密钥已在允许数量的电脑上使用。请先从不再使用的电脑上移除（在该电脑的 frds 中或在 Polar 中），然后重试"),
    ("error.licence.ended", "this key's subscription has ended. Renew it at Polar, then enter the key again", "此密钥的订阅已结束。请在 Polar 续订后重新输入密钥"),
    ("error.licence.offline", "frds could not reach Polar to activate the key. Check the internet connection and try again", "frds 无法连接 Polar 以激活密钥。请检查网络连接后重试"),
    ("error.licence.polar", "Polar could not activate the key: {detail}", "Polar 无法激活此密钥：{detail}"),
    // Reading delimited files.
    ("csv.note.latin1", "Read as Latin-1 text, since the file is not valid UTF-8.", "此文件不是有效的 UTF-8，已按 Latin-1 文本读取。"),
    (
        "csv.note.ragged",
        "Some rows have fewer or more fields than the header: what is missing is left empty, and what is extra is in columns of its own.",
        "部分行的字段比表头少或多：缺少的留空，多出的放在单独的列中。",
    ),
    (
        "csv.note.text",
        "Some rows do not match the header, so every column is shown as text and unreadable rows are skipped.",
        "部分行与表头不一致，因此所有列都按文本显示，并跳过无法读取的行。",
    ),
    (
        "csv.note.latin1Text",
        "Some rows do not match the header, so every column is shown as Latin-1 text and unreadable rows are skipped.",
        "部分行与表头不一致，因此所有列都按 Latin-1 文本显示，并跳过无法读取的行。",
    ),
    ("csv.note.decimalComma", "Read as numbers written with a decimal comma: {columns}.", "已按使用小数逗号的数字读取：{columns}。"),
    ("csv.note.missingCodes", "Read as numbers, with {codes} shown as missing: {columns}.", "已按数字读取，{codes} 显示为缺失值：{columns}。"),
    ("csv.note.bothCodes", "\".\" and \"NA\"", "\".\" 和 \"NA\""),
    // The tray icon.
    ("tray.show", "Show frds", "显示 frds"),
    ("tray.runningOne", "frds: {job} running", "frds：{job} 正在运行"),
    ("tray.runningMany", "frds: {count} jobs running", "frds：{count} 个任务正在运行"),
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
    fn the_system_language_is_found() {
        // Windows always has an interface language; elsewhere LANG may be unset.
        if cfg!(windows) {
            assert!(!system_locale().is_empty());
        }
    }

    #[test]
    fn the_first_preferred_language_is_read() {
        let out = "(\n    \"zh-Hans-CN\",\n    \"en-GB\"\n)\n";
        assert_eq!(first_apple_language(out).as_deref(), Some("zh-Hans-CN"));
        assert_eq!(Lang::from_locale(&first_apple_language(out).unwrap()), Lang::ZhCn);
        assert_eq!(first_apple_language("(\n    en\n)\n").as_deref(), Some("en"));
        assert_eq!(first_apple_language(""), None);
    }

    /// The window recognises a cloud-only file by this marker, in any language.
    #[test]
    fn the_cloud_marker_is_not_translated() {
        set_current(Lang::En);
        assert!(crate::error::Error::CloudOnly("x".into()).to_string().starts_with("cloud-only:"));
    }

    /// Keys kept in tables (CSV notes) rather than written as `t!("...")`.
    #[test]
    fn keys_in_tables_exist() {
        for key in ["csv.note.latin1", "csv.note.ragged", "csv.note.text", "csv.note.latin1Text"] {
            assert!(MESSAGES.iter().any(|m| m.0 == key), "{key}");
        }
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
