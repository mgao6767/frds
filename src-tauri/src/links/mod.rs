//! Finding the files that scripts read and write.
//!
//! Each language has pattern rules for the commands and functions that load
//! and save data. Paths built from simple variables and macros are expanded
//! where their values can be found in the same script; anything else is kept
//! as written and matched by file name.

#[cfg(test)]
mod audit;
#[cfg(test)]
mod odd_text;
mod julia;
pub(crate) mod parts;
pub(crate) mod project;
pub(crate) mod solve;
pub(crate) use project::Pattern;
mod python;
mod r;
mod sas;
mod sql;
pub(crate) mod stata;
mod tex;

use std::path::{Component, Path, PathBuf};

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Access {
    Read,
    Write,
}

impl Access {
    pub fn as_str(self) -> &'static str {
        match self {
            Access::Read => "read",
            Access::Write => "write",
        }
    }
}

/// References, each with the script it is in.
pub(crate) type Located = Vec<(PathBuf, FileRef)>;

/// What reads another script of the project, named from a script: its path and text.
pub(crate) type Loader<'a> = &'a dyn Fn(&str, &Path) -> Option<(PathBuf, String)>;

/// One file reference found in a script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRef {
    pub access: Access,
    /// 1-based line of the command.
    pub line: u32,
    /// The path as it appears after expanding what could be expanded.
    pub target: String,
    /// Directory set earlier in the script (Stata `cd`), if any.
    pub base: Option<String>,
    /// Whether macros or variables remain unexpanded in `target`.
    pub partial: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Stata,
    Python,
    Notebook,
    R,
    Sas,
    Sql,
    Julia,
    Tex,
    /// Quarto and R Markdown: code chunks, each in the language it names, among prose.
    Quarto,
}

pub fn language_of(path: &Path) -> Option<Language> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "do" | "ado" => Some(Language::Stata),
        "py" => Some(Language::Python),
        "ipynb" => Some(Language::Notebook),
        "r" => Some(Language::R),
        "sas" => Some(Language::Sas),
        "sql" => Some(Language::Sql),
        "jl" => Some(Language::Julia),
        "tex" => Some(Language::Tex),
        "qmd" | "rmd" => Some(Language::Quarto),
        _ => None,
    }
}

/// The files a script reads and writes.
/// What frds may know about this computer when working out paths: the
/// user name, host name, home folder, operating system and environment
/// variables. Used only when the person turns it on in Settings; scripts are
/// read, never run.
#[derive(Debug, Clone, Default)]
pub struct Machine {
    pub user: String,
    pub host: String,
    pub home: String,
    /// As Stata's c(os) says it: Windows, MacOSX or Unix.
    pub os: String,
    pub env: std::collections::HashMap<String, String>,
}

impl Machine {
    pub fn current() -> Machine {
        let env: std::collections::HashMap<String, String> = std::env::vars().collect();
        let get = |k: &str| env.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.clone());
        Machine {
            user: get("USERNAME").or_else(|| get("USER")).unwrap_or_default(),
            host: get("COMPUTERNAME").or_else(|| get("HOSTNAME")).unwrap_or_default(),
            home: get("USERPROFILE").or_else(|| get("HOME")).unwrap_or_default().replace('\\', "/"),
            os: if cfg!(windows) { "Windows" } else if cfg!(target_os = "macos") { "MacOSX" } else { "Unix" }.into(),
            env,
        }
    }

    /// An environment variable; names ignore case on Windows.
    pub fn var(&self, name: &str) -> Option<String> {
        self.env.get(name).cloned().or_else(|| {
            cfg!(windows).then(|| self.env.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone())).flatten()
        })
    }
}

#[cfg(test)]
pub fn extract(lang: Language, source: &str) -> Vec<FileRef> {
    extract_on(lang, source, None)
}

/// Like `extract`, answering questions about this computer (`c(username)`,
/// `os.getenv`, `Path.home()`…) from `machine` when given.
pub fn extract_on(lang: Language, source: &str, machine: Option<&Machine>) -> Vec<FileRef> {
    let refs = match lang {
        Language::Stata => stata::extract_on(source, machine),
        Language::Python => python::extract_on(source, machine),
        Language::Notebook | Language::Quarto => return split(lang, source).map(|p| extract_parts(&p, machine)).unwrap_or_default(),
        Language::R => r::extract_on(source, machine),
        Language::Sas => sas::extract(source),
        Language::Sql => sql::extract(source),
        Language::Julia => julia::extract_on(source, machine),
        Language::Tex => tex::extract(source),
    };
    refs.into_iter().filter(kept).collect()
}

/// Whether a reference names a file: not nothing, nor a web address.
pub(crate) fn kept(r: &FileRef) -> bool {
    let t = r.target.trim();
    !t.is_empty() && !t.contains("://")
}

/// A notebook or a Quarto or R Markdown document read into the code of each language in it (see
/// `parts`); None for a script in one language, or a notebook that is not a notebook's JSON.
pub fn split(lang: Language, source: &str) -> Option<parts::Parts> {
    match lang {
        Language::Notebook => parts::notebook(source, true),
        Language::Quarto => Some(parts::document(source)),
        _ => None,
    }
}

/// The files a split file's parts read and write, each part read by its language's rules.
pub fn extract_parts(p: &parts::Parts, machine: Option<&Machine>) -> Vec<FileRef> {
    let mut out: Vec<FileRef> = Vec::new();
    for (lang, code) in &p.parts {
        for r in extract_on(*lang, code, machine) {
            if !out.contains(&r) {
                out.push(r);
            }
        }
    }
    out.extend(p.refs.iter().filter(|r| kept(r)).cloned());
    out.sort_by_key(|r| r.line);
    out
}

/// What a document makes of itself when compiled or rendered: a LaTeX document the PDF of its
/// name, a Quarto or R Markdown document the HTML, PDF or Word file its header asks for.
pub fn made_by(lang: Language, path: &Path, source: &str) -> Vec<FileRef> {
    let Some(stem) = path.file_stem().map(|s| s.to_string_lossy()) else { return Vec::new() };
    match lang {
        Language::Tex if source.contains(r"\documentclass") => {
            vec![FileRef { access: Access::Write, line: 1, target: format!("{stem}.pdf"), base: None, partial: false }]
        }
        Language::Quarto => parts::rendered(source, &stem),
        _ => Vec::new(),
    }
}

/// The code cells of a notebook as one script, each headed `# In[n]:` as
/// Jupyter exports them. Previews, the index and links all use this text, so
/// line numbers agree. Empty when the file is not a notebook frds can read.
pub fn notebook_code(json: &str) -> String {
    notebook_cells(json).unwrap_or_default()
}

/// As `notebook_code`, or None when the text is not a notebook's JSON (cut short, or with a merge's
/// conflict marks in it). Outputs, however large, are passed over without being kept.
pub fn notebook_cells(json: &str) -> Option<String> {
    parts::notebook(json, false).map(|p| p.shown)
}

/// The most a notebook may weigh for its code to be read: its outputs (plots, tables) can make it
/// far larger than the code, which is all that is read of it.
pub const NOTEBOOK_MOST: u64 = 200 * 1024 * 1024;

/// The most a file may weigh to be read for the index: `most`, or for a notebook `NOTEBOOK_MOST`.
pub fn readable_size(path: &Path, size: u64, most: u64) -> bool {
    let notebook = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ipynb"));
    size <= if notebook { most.max(NOTEBOOK_MOST) } else { most }
}

pub(crate) fn placeholder_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    // Stata $name, ${name} and `name'; Python, R and Julia {name}.
    RE.get_or_init(|| regex::Regex::new(r"\$\{(\w+)\}|\$(\w+)|`(\w+)'|\{(\w+)\}").unwrap())
}

/// The names of the macros or variables left unexpanded in a target.
pub fn placeholders(target: &str) -> Vec<String> {
    placeholder_re()
        .captures_iter(target)
        .filter_map(|c| (1..=4).find_map(|i| c.get(i)).map(|m| m.as_str().to_string()))
        .collect()
}

/// Where the text after a placeholder at the very start of `target` begins.
pub fn placeholder_at_start(target: &str) -> Option<usize> {
    placeholder_re().find(target).filter(|m| m.start() == 0).map(|m| m.end())
}

/// Put the values of known path variables in place of their placeholders.
pub fn substitute(target: &str, vars: &[(String, String)]) -> String {
    placeholder_re()
        .replace_all(target, |c: &regex::Captures| {
            let name = (1..=4).find_map(|i| c.get(i)).map(|m| m.as_str()).unwrap_or("");
            match vars.iter().find(|(n, _)| n == name) {
                Some((_, v)) => v.replace('\\', "/"),
                None => c[0].to_string(),
            }
        })
        .into_owned()
}

/// The lower-case file name of a target, used to find candidate links quickly.
pub fn file_name_key(target: &str) -> String {
    target.rsplit(['/', '\\']).next().unwrap_or(target).to_lowercase()
}

/// Resolve `.` and `..` without touching the file system.
pub fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn to_path(s: &str) -> PathBuf {
    // Scripts written on one system often run on another, so accept both separators.
    PathBuf::from(s.replace(['/', '\\'], std::path::MAIN_SEPARATOR_STR))
}

pub fn is_absolute(s: &str) -> bool {
    let b = s.as_bytes();
    s.starts_with('/') || s.starts_with('\\') || s.starts_with('~') || (b.len() > 2 && b[1] == b':')
}

/// Whether a path is on another computer, as `\\server\share\...` is.
pub fn on_network(p: &Path) -> bool {
    if !cfg!(windows) {
        return false;
    }
    let s = p.to_string_lossy().replace('/', "\\");
    let upper = s.to_ascii_uppercase();
    (s.starts_with(r"\\") && !s.starts_with(r"\\?\")) || upper.starts_with(r"\\?\UNC\")
}

/// Where a reference may point, most likely first: relative to a `cd`
/// directory, to the script's folder, then to the project root.
///
/// Some may be on a network share; see `on_network` before looking at one.
pub fn candidates(r: &FileRef, script: &Path, root: &Path) -> Vec<PathBuf> {
    let target = to_path(&r.target);
    if is_absolute(&r.target) {
        let mut out = vec![normalize(&target)];
        out.extend(rerooted(&r.target, script, root));
        return out;
    }
    let mut out = Vec::new();
    if let Some(base) = &r.base {
        let dir = if is_absolute(base) { to_path(base) } else { script.parent().unwrap_or(root).join(to_path(base)) };
        out.push(normalize(&dir.join(&target)));
    }
    if let Some(dir) = script.parent() {
        out.push(normalize(&dir.join(&target)));
        // Scripts are often run from a folder above their own (the project's, or a paper's
        // within it): each folder up to the project's, nearest first.
        let mut up = dir.parent();
        while let Some(d) = up.filter(|d| d.starts_with(root) && *d != root) {
            out.push(normalize(&d.join(&target)));
            up = d.parent();
        }
    }
    out.push(normalize(&root.join(&target)));
    out.dedup();
    out
}

/// An absolute path from another computer (`C:/data/temp/x.dta`, `/Users/.../output/t1.tex`), placed in
/// this project as a person would: where the folders it ends in are, nearest the script first. Only
/// when its own folder is not on this computer, and at least one folder of it (besides the file's name)
/// is found here; the longest such ending wins.
fn rerooted(target: &str, script: &Path, root: &Path) -> Option<PathBuf> {
    let t = target.replace('\\', "/");
    let path = to_path(&t);
    // A share is refused before its folder is looked for: asking whether it is there would already reach for it.
    if on_network(&path) || path.parent().is_none_or(|d| d.exists()) {
        return None;
    }
    let parts: Vec<&str> = t.split('/').filter(|p| !p.is_empty() && *p != "." && !p.ends_with(':')).collect();
    let (file, dirs) = parts.split_last()?;
    // Folders to look in: the script's, each up to the project's, then the project's.
    let mut bases: Vec<&Path> = Vec::new();
    let mut d = script.parent();
    while let Some(dir) = d.filter(|d| d.starts_with(root)) {
        bases.push(dir);
        d = dir.parent();
    }
    if bases.is_empty() {
        bases.push(root);
    }
    // The longest ending of its folders that is found, then the nearest base holding it.
    for k in 0..dirs.len() {
        let tail = &dirs[k..];
        if tail.iter().any(|p| *p == ".." || p.contains("...")) {
            continue;
        }
        let rel: PathBuf = tail.iter().collect();
        if let Some(base) = bases.iter().find(|b| b.join(&rel).is_dir()) {
            return Some(normalize(&base.join(&rel).join(file)));
        }
    }
    None
}

/// Libraries of WRDS and the databases researchers name the same way (`set comp.funda`).
const DATABASES: &[&str] = &[
    "comp", "compa", "compd", "compg", "comph", "compm", "compq", "comp_na_daily_all", "comp_execucomp", "execcomp", "crsp", "crspa", "crspm",
    "crspq", "crsp_a_ccm", "crsp_a_stock", "crsp_m_stock", "ccm", "ibes", "tfn", "tr_ibes", "tr_13f", "tr_dealscan", "dealscan", "optionm",
    "optionm_all", "taq", "taqmsec", "taqm", "ff", "ff_all", "frb", "fisd", "trace", "trace_enhanced", "mergent", "boardex", "ciq", "audit",
    "risk", "issm", "kld", "ktmine", "ravenpack", "rpna", "wrdsapps", "wrdsapps_finratio", "bank", "totalq", "pitchbk", "markit", "msci",
    "sdc", "thomson", "factset", "bvd", "orbis", "worldscope", "datastream", "lseg", "cusip", "dmef", "ims",
];

/// A database a script reads from outside the project, named as researchers name it (`comp.funda`):
/// a WRDS library the script never set (`set comp.funda`), a folder on WRDS's servers
/// (`/wrds/crsp/sasdata/a_stock/dsf`), or a folder named for one on another computer
/// (`Q:/Data-ReadOnly/CRSP/dsf.sas7bdat`). Only for a path not found here.
pub fn database(target: &str) -> Option<String> {
    let t = target.replace('\\', "/");
    let parts: Vec<&str> = t.split('/').filter(|p| !p.is_empty()).collect();
    let (file, dirs) = parts.split_last()?;
    let table = file.rsplit_once('.').filter(|(_, e)| matches!(e.to_ascii_lowercase().as_str(), "sas7bdat" | "sas7bvew" | "sas7bndx" | "dta" | "parquet" | "csv")).map_or(*file, |(s, _)| s);
    if table.is_empty() || table.contains(['{', '`', '$', '%', '&', '*']) {
        return None;
    }
    let known = |d: &str| DATABASES.contains(&d.to_ascii_lowercase().as_str());
    let table = table.to_ascii_lowercase();
    // A library the script never set: `{comp}/funda`.
    if let [only] = dirs {
        if let Some(lib) = only.strip_prefix('{').and_then(|l| l.strip_suffix('}')) {
            return known(lib).then(|| format!("{}.{table}", lib.to_ascii_lowercase()));
        }
    }
    if !is_absolute(&t) || dirs.iter().any(|d| d.contains(['{', '`', '$', '%', '&'])) {
        return None;
    }
    let lower: Vec<String> = dirs.iter().map(|d| d.to_ascii_lowercase()).collect();
    let on_wrds = lower.iter().any(|d| d == "wrds" || d == "wrdslin" || d.starts_with("wrds-"));
    // The nearest folder named for a database; on WRDS's servers, the folder holding the file.
    let lib = lower.iter().rev().find(|d| known(d)).cloned().or_else(|| on_wrds.then(|| lower.last().cloned()).flatten())?;
    Some(format!("{lib}.{table}"))
}

/// Compare paths component by component, ignoring case where the file
/// system usually does.
pub fn same_path(a: &Path, b: &Path) -> bool {
    fold(a) == fold(b)
}

/// Whether `p` is `dir` or inside it, ignoring case where the file system
/// usually does.
pub fn is_under(p: &Path, dir: &Path) -> bool {
    let (p, dir) = (fold(p), fold(dir));
    !dir.is_empty() && p.starts_with(&dir)
}

pub(crate) fn fold(p: &Path) -> Vec<String> {
    normalize(p)
        .components()
        .map(|c| {
            let s = c.as_os_str().to_string_lossy();
            if cfg!(windows) || cfg!(target_os = "macos") {
                s.to_lowercase()
            } else {
                s.into_owned()
            }
        })
        .collect()
}

/// Whether `path` plausibly is the file `target` names, judged by their
/// trailing path components (ignoring case).
///
/// Either the whole literal tail of `target` (the part after any unexpanded
/// macro) matches, or, for a path that cannot be fully matched, such as an
/// absolute path on a co-author's machine, at least the file name and the
/// folder holding it match.
pub fn tail_matches(target: &str, path: &Path) -> bool {
    let tail: Vec<String> = target
        .rsplit(['/', '\\'])
        .take_while(|c| !c.contains(['$', '`', '{', '}']) && *c != ".." && *c != "." && !c.is_empty())
        .map(|c| c.to_lowercase())
        .collect();
    if tail.is_empty() {
        return false;
    }
    let comps = path.components().rev().map(|c| c.as_os_str().to_string_lossy().to_lowercase());
    let matched = tail.iter().zip(comps).take_while(|(t, c)| *t == c).count();
    matched == tail.len() || matched >= 2
}

// ---------------------------------------------------------------------------
// Helpers shared by the language rules.

/// Split `s` at top-level commas, ignoring commas inside quotes and brackets.
pub(crate) fn split_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if let Some(q) = quote {
            cur.push(c);
            if c == '\\' {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => {
                quote = Some(c);
                cur.push(c);
            }
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(c);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(c);
            }
            ',' if depth == 0 => out.push(std::mem::take(&mut cur).trim().to_string()),
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// The text between the bracket at `open` and its partner, if it closes.
pub(crate) fn balanced(s: &str, open: usize) -> Option<&str> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (i, c) in s[open..].char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' => depth += 1,
            ')' | ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[open + 1..open + i]);
                }
            }
            _ => {}
        }
    }
    None
}

pub(crate) fn line_of(s: &str, byte: usize) -> u32 {
    s[..byte].bytes().filter(|&b| b == b'\n').count() as u32 + 1
}

/// Remove `#` comments, keeping string contents and line numbers (Python, R).
pub(crate) fn strip_hash_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let mut quote: Option<char> = None;
        let mut end = line.len();
        for (i, c) in line.char_indices() {
            match quote {
                Some(q) if c == q => quote = None,
                Some(_) => {}
                None if c == '"' || c == '\'' => quote = Some(c),
                None if c == '#' => {
                    end = i;
                    break;
                }
                None => {}
            }
        }
        out.push_str(&line[..end]);
        out.push('\n');
    }
    out
}

/// What a rule of calls says: a function's name, whether it reads or writes, and the position
/// of the path among its positional arguments.
pub(crate) type CallRule = (&'static str, Access, usize);

/// A pattern finding a call of any of the functions named.
pub(crate) fn call_regex(rules: &[CallRule]) -> regex::Regex {
    let names: Vec<String> = rules.iter().map(|r| regex::escape(r.0)).collect();
    regex::Regex::new(&format!(r"(?:^|[^A-Za-z0-9_.])({})\s*\(", names.join("|"))).unwrap()
}

/// The files a script names in calls of the functions in `rules`, following its assignments in
/// order, so a later call sees earlier values (Julia, R). `src` has its comments removed already.
/// A call of a function in `chdir` (`setwd`, `cd`) moves the folder later paths are relative to;
/// `known` holds the values of names set before the script runs (by a script that runs it).
/// A call on the right of one of `pipes` (R's `%>%`, `|>`) has its first argument piped in.
#[allow(clippy::too_many_arguments)]
pub(crate) fn extract_calls(
    src: &str,
    machine: Option<&Machine>,
    rules: &[CallRule],
    keywords: &[&str],
    calls: &regex::Regex,
    assignment: &regex::Regex,
    chdir: &[&str],
    pipes: &[&str],
    known: &std::collections::HashMap<String, String>,
    branches: &[(usize, usize, Option<bool>)],
) -> Vec<FileRef> {
    let mut env = python::Env::new(machine);
    env.vars.extend(known.iter().map(|(k, v)| (k.clone(), v.clone())));
    let mut base: Option<String> = None;
    let mut assignments: Vec<(usize, String, String)> = assignment.captures_iter(src).map(|c| (c.get(0).unwrap().start(), c[1].to_string(), c[2].trim().to_string())).collect();
    assignments.reverse();

    let mut out = Vec::new();
    for m in calls.captures_iter(src) {
        let name = m.get(1).unwrap();
        while assignments.last().is_some_and(|(at, _, _)| *at < name.start()) {
            let (at, var, expr) = assignments.pop().unwrap();
            // An assignment in a branch that does not run (as assumed) is left out.
            if python::verdict(branches, at) == Some(Some(false)) {
                continue;
            }
            if let Some((v, false)) = env.eval(&expr) {
                env.vars.insert(var, v);
            }
        }
        let open = m.get(0).unwrap().end() - 1;
        let Some(inner) = balanced(src, open) else { continue };
        let args = split_args(inner);
        let (_, access, mut position) = *rules.iter().find(|r| r.0 == name.as_str()).unwrap();
        // `df %>% write_csv("x.csv")`: the path is one place earlier than written out.
        let before = src[..name.start()].trim_end_matches(|c: char| c.is_alphanumeric() || c == '_' || c == '.' || c == ':').trim_end();
        if position >= 1 && position != usize::MAX && pipes.iter().any(|p| before.ends_with(p)) {
            position -= 1;
        }
        let Some(arg) = python::path_argument(&args, position, keywords) else { continue };
        let Some((mut target, mut partial)) = env.eval(&arg) else { continue };
        // A loop's name (`for (f in files)`, `for f in files`): one of the paths it goes over.
        if partial && python::is_identifier(arg.trim()) && !arg.contains('.') {
            if let Some(v) = python::loop_value(src, name.start(), arg.trim(), &env, assignment) {
                (target, partial) = (v, true);
            }
        }
        if chdir.contains(&name.as_str()) {
            base = (!partial).then(|| match &base {
                Some(b) if !is_absolute(&target) => join_parts(&[b.clone(), target]),
                _ => target,
            });
            continue;
        }
        if partial && target.starts_with('{') && !target.contains(['/', '\\', '.']) {
            continue;
        }
        out.push(FileRef { access, line: line_of(src, name.start()), target, base: base.clone(), partial });
    }
    // `lapply(files, read.csv)`, `map_dfr(files, ~ read_csv(.x))`: each of `files` read so.
    static APPLY: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let apply = APPLY.get_or_init(|| {
        regex::Regex::new(r"\b(?:lapply|sapply|vapply|map|map_dfr|map_df|map_dfc|walk|future_map|future_lapply|mclapply)\s*\(\s*([A-Za-z_.][\w.]*)\s*,\s*(?:~\s*|function\s*\(\w*\)\s*)?([\w.:]+)").unwrap()
    });
    for c in apply.captures_iter(src) {
        let reader = c[2].rsplit("::").next().unwrap_or(&c[2]);
        let Some((_, access, _)) = rules.iter().find(|r| r.0 == reader) else { continue };
        let at = c.get(0).unwrap().start();
        // The list's value where it is used, from its last assignment above.
        let Some(assigned) = assignment.captures_iter(&src[..at]).filter(|a| a[1] == c[1]).last() else { continue };
        let Some((target, _)) = env.eval(assigned[2].trim()) else { continue };
        if target.contains(['/', '\\']) {
            out.push(FileRef { access: *access, line: line_of(src, at), target, base: base.clone(), partial: true });
        }
    }
    out
}

/// The values a script's top-level names hold once it has run (R `source`, Julia `include`).
pub(crate) fn script_vars(
    src: &str,
    machine: Option<&Machine>,
    assignment: &regex::Regex,
    known: &std::collections::HashMap<String, String>,
    branches: fn(&str) -> Branches,
) -> std::collections::HashMap<String, String> {
    let mut env = python::Env::new(machine);
    env.vars.extend(known.iter().map(|(k, v)| (k.clone(), v.clone())));
    let branches = branches(src);
    for c in assignment.captures_iter(src) {
        // The script's own names, and those set in its `if` blocks as they are taken to run.
        match python::verdict(&branches, c.get(0).unwrap().start()) {
            Some(Some(false)) => continue,
            Some(Some(true)) => {}
            _ if c.get(0).unwrap().as_str().starts_with([' ', '\t']) => continue,
            _ => {}
        }
        match env.eval(c[2].trim()) {
            Some((v, false)) => {
                env.vars.insert(c[1].to_string(), v);
            }
            _ => {
                env.vars.remove(&c[1]);
            }
        }
    }
    env.vars
}

/// Byte ranges of `if` blocks' insides, each with whether it runs (`python::verdict`).
pub(crate) type Branches = Vec<(usize, usize, Option<bool>)>;

/// The `if`/`else if`/`else` blocks of a language that writes them in braces (R):
/// byte ranges of each block's inside, with whether it runs: what is assumed of a
/// condition frds cannot decide (`python::Assume`), else not known.
pub(crate) fn brace_branches(src: &str) -> Vec<(usize, usize, Option<bool>)> {
    static IF: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let if_re = IF.get_or_init(|| regex::Regex::new(r"\bif\s*\(").unwrap());
    let b = src.as_bytes();
    // The index just past the `}` closing the `{` at `open`, skipping strings.
    let close = |open: usize| -> Option<usize> {
        let mut depth = 0i32;
        let mut quote: Option<u8> = None;
        let mut i = open;
        while i < b.len() {
            let c = b[i];
            match quote {
                Some(_) if c == b'\\' => i += 1,
                Some(q) if c == q => quote = None,
                Some(_) => {}
                None if c == b'"' || c == b'\'' => quote = Some(c),
                None if c == b'{' => depth += 1,
                None if c == b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                None => {}
            }
            i += 1;
        }
        None
    };
    let skip_ws = |mut i: usize| {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        i
    };
    let mut out = Vec::new();
    for m in if_re.find_iter(src) {
        // An `else if` is part of the chain begun by the first `if`.
        if src[..m.start()].trim_end().ends_with("else") {
            continue;
        }
        let mut at = m.end() - 1;
        let mut taken = Some(false);
        // `(condition)`, then the block.
        while let Some(cond) = balanced(src, at) {
            let open = skip_ws(at + cond.len() + 2);
            if b.get(open) != Some(&b'{') {
                break;
            }
            let Some(end) = close(open) else { break };
            let v = python::decide(None);
            let this = match taken {
                Some(true) => Some(false),
                Some(false) => v,
                None => v.filter(|x| !x),
            };
            out.push((open + 1, end - 1, this));
            taken = match (taken, this) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            };
            let next = skip_ws(end);
            if !src[next..].starts_with("else") {
                break;
            }
            let after = skip_ws(next + 4);
            if src[after..].starts_with("if") {
                let paren = skip_ws(after + 2);
                if b.get(paren) != Some(&b'(') {
                    break;
                }
                at = paren;
                continue;
            }
            if b.get(after) == Some(&b'{') {
                if let Some(end) = close(after) {
                    let this = match taken {
                        Some(true) => Some(false),
                        Some(false) => Some(true),
                        None => None,
                    };
                    out.push((after + 1, end - 1, this));
                }
            }
            break;
        }
    }
    out
}

/// The `if`/`elseif`/`else` blocks of a language that closes them with `end` (Julia), as
/// `brace_branches` gives them.
pub(crate) fn keyword_branches(src: &str) -> Vec<(usize, usize, Option<bool>)> {
    const OPENERS: &[&str] = &["if", "for", "while", "function", "let", "begin", "try", "module", "struct", "mutable", "macro", "quote"];
    let first = |l: &str| l.split(|c: char| !c.is_alphanumeric() && c != '_').next().unwrap_or("").to_string();
    // Per open block: whether it is an `if` chain, and that chain's segments so far.
    struct Chain {
        is_if: bool,
        taken: Option<bool>,
        start: usize,
        this: Option<bool>,
    }
    let mut stack: Vec<Chain> = Vec::new();
    let mut out = Vec::new();
    let mut at = 0;
    for line in src.split_inclusive('\n') {
        let t = line.trim();
        let w = first(t);
        let next_line = at + line.len();
        let opens_do = t.ends_with(" do") || t.contains(" do ") && !t.ends_with("end");
        if w == "if" && !t.ends_with("end") {
            let this = python::decide(None);
            stack.push(Chain { is_if: true, taken: this, start: next_line, this });
        } else if (w == "elseif" || w == "else") && stack.last().is_some_and(|c| c.is_if) {
            let c = stack.last_mut().unwrap();
            out.push((c.start, at, c.this));
            let v = if w == "else" { Some(true) } else { python::decide(None) };
            let this = match c.taken {
                Some(true) => Some(false),
                Some(false) => v,
                None => v.filter(|x| !x),
            };
            c.taken = match (c.taken, this) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            };
            c.start = next_line;
            c.this = this;
        } else if w == "end" {
            if let Some(c) = stack.pop() {
                if c.is_if {
                    out.push((c.start, at, c.this));
                }
            }
        } else if (OPENERS.contains(&w.as_str()) && !t.ends_with("end")) || opens_do {
            stack.push(Chain { is_if: false, taken: None, start: next_line, this: None });
        }
        at = next_line;
    }
    out
}

/// Join path parts the way `os.path.join` and `file.path` do.
pub(crate) fn join_parts(parts: &[String]) -> String {
    let mut out = String::new();
    for p in parts {
        if is_absolute(p) || out.is_empty() {
            out = p.clone();
        } else {
            if !out.ends_with(['/', '\\']) {
                out.push('/');
            }
            out.push_str(p.trim_start_matches(['/', '\\']));
        }
    }
    out
}

#[cfg(test)]
pub(crate) fn test_machine() -> Machine {
    Machine {
        user: "jane".into(),
        host: "LAPTOP".into(),
        home: "C:/Users/jane".into(),
        os: "Windows".into(),
        env: [("DATA_DIR".to_string(), "D:/data".to_string())].into_iter().collect(),
    }
}

#[cfg(test)]
mod machine_tests {
    use super::*;

    fn targets(lang: Language, src: &str, m: Option<&Machine>) -> Vec<(String, bool)> {
        extract_on(lang, src, m).into_iter().map(|r| (r.target, r.partial)).collect()
    }

    #[test]
    fn stata_master_do_file() {
        let src = r#"
if "`c(username)'" == "coauthor" global root "/Users/coauthor/Dropbox/proj"
if "`c(username)'" == "jane" global root "D:/Dropbox/proj"
use "$root/raw/a.dta"
if c(username) == "jane" {
    global out "D:/out"
}
else {
    global out "/home/x/out"
}
save "$out/b.dta"
local home : env DATA_DIR
use "`home'/c.dta"
use "`: env DATA_DIR'/d.dta"
"#;
        let m = test_machine();
        assert_eq!(
            targets(Language::Stata, src, Some(&m)),
            [
                ("D:/Dropbox/proj/raw/a.dta".to_string(), false),
                ("D:/out/b.dta".to_string(), false),
                ("D:/data/c.dta".to_string(), false),
                ("D:/data/d.dta".to_string(), false),
            ]
        );
        // Without this computer's details, the branch cannot be chosen: the
        // macros stay unexpanded rather than taking a co-author's folder.
        let off = targets(Language::Stata, src, None);
        assert_eq!(off[0], ("$root/raw/a.dta".to_string(), true));
        assert_eq!(off[1], ("$out/b.dta".to_string(), true));
    }

    #[test]
    fn python_and_r_on_this_computer() {
        let py = r#"
import os, getpass
from pathlib import Path
if getpass.getuser() == "jane":
    ROOT = "D:/proj"
elif getpass.getuser() == "coauthor":
    ROOT = "/Users/c/proj"
DATA = os.getenv("DATA_DIR", "data")
HOME = Path.home() / "Dropbox"
pd.read_csv(ROOT + "/a.csv")
pd.read_csv(os.path.join(DATA, "b.csv"))
pd.read_parquet(HOME / "c.parquet")
pd.read_csv(os.path.expanduser("~/d.csv"))
pd.read_csv(os.environ["DATA_DIR"] + "/e.csv")
"#;
        let m = test_machine();
        let on: Vec<String> = targets(Language::Python, py, Some(&m)).into_iter().map(|t| t.0).collect();
        assert_eq!(on, ["D:/proj/a.csv", "D:/data/b.csv", "C:/Users/jane/Dropbox/c.parquet", "C:/Users/jane/d.csv", "D:/data/e.csv"]);
        // Off: placeholders that path variables can fill, never guesses.
        let off = targets(Language::Python, py, None);
        assert!(off.iter().all(|(_, partial)| *partial), "{off:?}");
        assert!(off.iter().any(|(t, _)| t == "{DATA_DIR}/e.csv"), "{off:?}");
        assert!(off.iter().any(|(t, _)| t == "{HOME}/d.csv"), "{off:?}");

        let r = r#"
data <- Sys.getenv("DATA_DIR")
df <- read.csv(file.path(data, "f.csv"))
x <- readRDS(path.expand("~/g.rds"))
"#;
        let on: Vec<String> = targets(Language::R, r, Some(&m)).into_iter().map(|t| t.0).collect();
        assert_eq!(on, ["D:/data/f.csv", "C:/Users/jane/g.rds"]);
    }
}

#[cfg(test)]
mod tests {

    /// Databases read from outside the project are named as researchers name them.
    #[test]
    fn databases_outside_the_project() {
        assert_eq!(database("{comp}/funda.sas7bdat").as_deref(), Some("comp.funda"));
        assert_eq!(database("{CRSP}/msf").as_deref(), Some("crsp.msf"));
        assert_eq!(database("/wrdslin/tfn/sasdata/dealscan/facility.sas7bdat").as_deref(), Some("dealscan.facility"));
        assert_eq!(database("/wrds/crsp/sasdata/a_stock/dsf.sas7bdat").as_deref(), Some("crsp.dsf"));
        assert_eq!(database(r"Q:\Data-ReadOnly\CRSP/dsf.sas7bdat").as_deref(), Some("crsp.dsf"));
        assert_eq!(database("/wrds/lib/utility/wrdslib.sas").as_deref(), Some("utility.wrdslib.sas"));
        // Not a database: a project's own file, a library the reader does not know, a folder unknown.
        assert_eq!(database("../input/dealscan.sas7bdat"), None);
        assert_eq!(database("{mylib}/sample.sas7bdat"), None);
        assert_eq!(database("{root}/crsp/{y}.dta"), None);
        assert_eq!(database("C:/Users/x/projects/firms.dta"), None);
    }

    /// A path from the author's computer lands where its folders are in this project.
    #[test]
    fn a_path_from_another_computer_lands_in_the_project() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("data/temp")).unwrap();
        std::fs::create_dir_all(root.join("code/gen")).unwrap();
        let script = root.join("code/gen/a.do");
        let r = |t: &str| FileRef { access: Access::Write, line: 1, target: t.into(), base: None, partial: false };
        let want = normalize(&root.join("data/temp/x.dta"));
        let got = candidates(&r("/Users/someone-else/proj/data/temp/x.dta"), &script, root);
        assert!(got.iter().any(|c| same_path(c, &want)), "{got:?}");
        assert!(candidates(&r("C:/Users/...redacted/data/temp/x.dta"), &script, root).iter().any(|c| same_path(c, &want)));
        // Nothing of it here: left as written.
        assert_eq!(candidates(&r("/Users/someone-else/elsewhere/y.dta"), &script, root).len(), 1);
    }
    use super::*;

    fn r(target: &str, base: Option<&str>) -> FileRef {
        FileRef { access: Access::Read, line: 1, target: target.into(), base: base.map(Into::into), partial: false }
    }

    #[test]
    fn candidate_order() {
        let root = Path::new("/p");
        let script = Path::new("/p/code/a.do");
        let c = candidates(&r("../raw/x.dta", None), script, root);
        assert_eq!(c, [PathBuf::from("/p/raw/x.dta"), PathBuf::from("/raw/x.dta")]);
        let c = candidates(&r("x.dta", Some("/p/clean")), script, root);
        assert_eq!(c[0], PathBuf::from("/p/clean/x.dta"));
    }

    #[cfg(windows)]
    #[test]
    fn network_paths() {
        for p in ["//attacker/s/x.csv", r"\\attacker\s\x.csv", r"\\.\pipe\x", r"\\?\UNC\attacker\s\x.csv"] {
            assert!(on_network(Path::new(p)), "{p}");
        }
        assert!(!on_network(Path::new(r"\\?\C:\p\x.csv")));
        assert!(!on_network(Path::new(r"C:\p\x.csv")));
        assert!(is_under(Path::new(r"\\Server\Team\proj\raw\x.csv"), Path::new(r"\\server\team")));
        assert!(!is_under(Path::new(r"\\server\teamx\x.csv"), Path::new(r"\\server\team")));
    }

    #[test]
    fn tails() {
        assert!(tail_matches("$data/raw/funda.dta", Path::new("/p/raw/funda.dta")));
        assert!(!tail_matches("$data/clean/funda.dta", Path::new("/p/raw/funda.dta")));
        assert!(tail_matches("{DATA}/funda.dta", Path::new("/p/raw/funda.dta")));
    }

    #[test]
    fn notebooks_use_python_rules() {
        let nb = r#"{"cells":[{"cell_type":"markdown","source":["pd.read_csv('no.csv')"]},
            {"cell_type":"code","source":["import pandas as pd\n","df = pd.read_csv('yes.csv')"]}]}"#;
        let refs = extract(Language::Notebook, nb);
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].target, "yes.csv");
        // The line number points into the code shown for the notebook.
        let code = notebook_code(nb);
        assert_eq!(code.lines().nth(refs[0].line as usize - 1), Some("df = pd.read_csv('yes.csv')"));
    }

    #[test]
    fn notebooks_of_every_kind_are_read() {
        // nbformat 3, its cells in worksheets and their text as input.
        let v3 = r#"{"nbformat":3,"worksheets":[{"cells":[{"cell_type":"code","input":["df = pd.read_stata('old.dta')"]}]}]}"#;
        assert_eq!(extract(Language::Notebook, v3)[0].target, "old.dta");
        // Written with a byte-order mark, and with outputs that are passed over.
        let bom = "\u{feff}{\"cells\":[{\"cell_type\":\"code\",\"source\":\"x = pd.read_csv('b.csv')\",\"outputs\":[{\"data\":{\"image/png\":\"AAAA\"}}]}]}";
        assert_eq!(extract(Language::Notebook, bom)[0].target, "b.csv");
        // Not a notebook's JSON: told apart from a notebook with no code.
        assert_eq!(notebook_cells("<<<<<<< HEAD\n{\"cells\": []}"), None);
        assert_eq!(notebook_cells(""), None);
        assert_eq!(notebook_cells(r#"{"cells":[]}"#).as_deref(), Some(""));
    }

    #[test]
    fn a_notebook_is_read_whatever_its_outputs_weigh() {
        let most = 5 * 1024 * 1024;
        assert!(readable_size(Path::new("a.ipynb"), 40 * 1024 * 1024, most));
        assert!(!readable_size(Path::new("a.py"), 40 * 1024 * 1024, most));
        assert!(!readable_size(Path::new("a.ipynb"), 300 * 1024 * 1024, most));
    }

    #[test]
    fn skips_urls() {
        let refs = extract(Language::Python, "pd.read_csv('https://example.com/a.csv')");
        assert!(refs.is_empty());
    }
}
