//! The files a project's scripts read and write, worked out across the
//! project rather than one script at a time.
//!
//! A script is read with what the project knows: the do-files a do-file
//! runs are read and run in turn, sharing their globals as Stata does, so a
//! master do-file's `$root` reaches the do-files it runs and a config file's
//! globals reach the master. Loops are run over their values, and `c(pwd)`
//! and `: dir` listings are answered from the project's folders. Scripts
//! are read, never run.
//!
//! What is still not known afterwards is filled in two ways: a global given
//! exactly one value anywhere in the project takes it, and a path whose
//! unknown parts stand between known ones (`data_`yr'.dta`, `$root/raw/x.dta`)
//! is matched against the files that exist.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::{candidates, extract_on, language_of, placeholders, Access, FileRef, Language, Machine};

/// Files a pattern may match before it says too little to link them.
const MOST_MATCHES: usize = 50;

/// The project as scripts see it: its folder and every file in it.
pub(crate) struct Project<'a> {
    root: &'a Path,
    files: &'a [PathBuf],
    /// The text of a script, as the index read it.
    read: &'a dyn Fn(&Path) -> Option<String>,
    /// Scripts read so far: a do-file run in a loop is read once.
    texts: std::cell::RefCell<HashMap<PathBuf, Option<std::rc::Rc<str>>>>,
    /// The files by their lower-case name, made when first wanted.
    by_name: std::sync::OnceLock<HashMap<String, Vec<usize>>>,
    /// The files' paths as compared, made when first wanted.
    keys: std::sync::OnceLock<HashSet<Vec<String>>>,
    /// The columns of the project's datasets read so far, to tell apart datasets of one name.
    columns: &'a dyn Fn(&Path) -> Option<Vec<String>>,
    /// Whether a guess wanted the columns of a dataset not yet read.
    pub wanted_columns: std::cell::Cell<bool>,
}

/// Why a link was worked out by guessing its unknown part, by script, line and target: see `solve::Reason`.
pub(crate) type Notes = HashMap<(PathBuf, u32, String), String>;

impl<'a> Project<'a> {
    pub fn new(root: &'a Path, files: &'a [PathBuf], read: &'a dyn Fn(&Path) -> Option<String>) -> Self {
        Project { root, files, read, texts: Default::default(), by_name: Default::default(), keys: Default::default(), columns: &|_| None, wanted_columns: Default::default() }
    }

    /// With the columns of the datasets read so far.
    pub fn with_columns(mut self, columns: &'a dyn Fn(&Path) -> Option<Vec<String>>) -> Self {
        self.columns = columns;
        self
    }

    /// The files by their lower-case name.
    fn names(&self) -> &HashMap<String, Vec<usize>> {
        self.by_name.get_or_init(|| {
            let mut m: HashMap<String, Vec<usize>> = HashMap::new();
            for (i, f) in self.files.iter().enumerate() {
                m.entry(f.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default()).or_default().push(i);
            }
            m
        })
    }

    /// Whether a path is in the project's folder, judged by its text alone (so a path on another
    /// computer is never looked at, unless the project itself is there).
    fn inside(&self, p: &Path) -> bool {
        super::is_under(p, self.root)
    }

    /// Whether a path is one of the project's files: from the list, without asking the disk.
    fn has(&self, p: &Path) -> bool {
        self.keys.get_or_init(|| self.files.iter().map(|f| super::fold(f)).collect()).contains(&super::fold(p))
    }

    fn text(&self, path: &Path) -> Option<std::rc::Rc<str>> {
        if let Some(t) = self.texts.borrow().get(path) {
            return t.clone();
        }
        let t: Option<std::rc::Rc<str>> = (self.read)(path).map(Into::into);
        self.texts.borrow_mut().insert(path.to_path_buf(), t.clone());
        t
    }
}

impl super::stata::Host for Project<'_> {
    fn script(&self, target: &str, pwd: Option<&str>, from: &Path) -> Option<(PathBuf, String)> {
        let r = FileRef { access: Access::Read, line: 0, target: target.to_string(), base: pwd.map(str::to_string), partial: false };
        // Only the project's own files are looked at: never a network share a path names.
        let path = candidates(&r, from, self.root).into_iter().find(|c| self.inside(c) && self.has(c)).or_else(|| self.by_tail(target))?;
        let src = self.text(&path)?;
        Some((path, src.to_string()))
    }

    fn ado(&self, name: &str) -> Option<(PathBuf, String)> {
        let key = format!("{}.ado", name.to_lowercase());
        let by_name = self.names();
        let path = by_name.get(&key).and_then(|ix| ix.first()).map(|&i| self.files[i].clone())?;
        let src = self.text(&path)?;
        Some((path, src.to_string()))
    }

    fn list(&self, dir: &str, pattern: &str, dirs: bool, pwd: Option<&str>, from: &Path) -> Option<Vec<String>> {
        let r = FileRef { access: Access::Read, line: 0, target: if dir.is_empty() { ".".into() } else { dir.to_string() }, base: pwd.map(str::to_string), partial: false };
        let folder = candidates(&r, from, self.root).into_iter().find(|c| self.inside(c) && c.is_dir())?;
        let re = glob_regex(pattern);
        let mut names: Vec<String> = crate::cloud::read_dir(&folder)
            .ok()?
            .flatten()
            .filter(|e| e.path().is_dir() == dirs)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| re.is_match(&n.to_lowercase()))
            .collect();
        names.sort();
        Some(names)
    }
}

impl Project<'_> {
    /// The project's file a path from elsewhere names (a co-author's folder, a `<CODE_PATH>` left to
    /// fill in): the one whose trailing folders and name match most, at least the folder and name,
    /// or the name alone where only one file has it.
    fn by_tail(&self, target: &str) -> Option<PathBuf> {
        let want: Vec<String> = target.replace('\\', "/").rsplit('/').take_while(|c| !c.is_empty() && *c != "." && *c != "..").map(str::to_lowercase).collect();
        if want.is_empty() {
            return None;
        }
        let by_name = self.names();
        let mut best: Option<(usize, &PathBuf)> = None;
        let mut named = 0;
        for f in by_name.get(&want[0]).into_iter().flatten().map(|&i| &self.files[i]) {
            let comps = f.components().rev().map(|c| c.as_os_str().to_string_lossy().to_lowercase());
            let n = want.iter().zip(comps).take_while(|(w, c)| *w == c).count();
            if n >= 1 {
                named += 1;
            }
            if n >= 1 && best.is_none_or(|(b, _)| n > b) {
                best = Some((n, f));
            }
        }
        best.filter(|(n, _)| *n >= 2 || named == 1).map(|(_, f)| f.clone())
    }
}

/// A Stata or shell pattern (`*`, `?`) as a regular expression over a lower-case name.
fn glob_regex(pattern: &str) -> regex::Regex {
    let mut re = String::from("^");
    for c in pattern.to_lowercase().chars() {
        match c {
            '*' => re.push_str(".*"),
            '?' => re.push('.'),
            c => re.push_str(&regex::escape(&c.to_string())),
        }
    }
    re.push('$');
    regex::Regex::new(&re).unwrap()
}

/// Every script's references, worked out across the project.
#[cfg(test)]
pub(crate) fn resolve(p: &Project, machine: Option<&Machine>) -> HashMap<PathBuf, Vec<FileRef>> {
    resolve_noted(p, machine).0
}

/// As `resolve`, with why each link worked out by guessing was.
pub(crate) fn resolve_noted(p: &Project, machine: Option<&Machine>) -> (HashMap<PathBuf, Vec<FileRef>>, Notes) {
    let mut out: HashMap<PathBuf, Vec<FileRef>> = HashMap::new();
    // From the run of the script itself (0), or of a script that runs it (1): the latter knows more.
    let mut found: HashMap<(PathBuf, u32, Access), [Vec<FileRef>; 2]> = HashMap::new();
    let mut globals: HashMap<String, HashSet<String>> = HashMap::new();
    // Python modules' and sourced R scripts' names, read as if conditions frds cannot decide
    // hold, and as if not.
    let mut py_modules: [HashMap<PathBuf, HashMap<String, String>>; 2] = Default::default();
    let mut r_modules: [HashMap<PathBuf, HashMap<String, String>>; 2] = Default::default();
    // SAS libraries and macro variables, with the values programs give them.
    let mut sas_names: HashMap<String, HashSet<String>> = HashMap::new();
    // Do-files that run the most others first (a master), and a do-file another run reached is
    // not run again on its own: what it does is known, and better, from the run that reached it.
    let mut order: Vec<(usize, &PathBuf, Option<String>)> = p
        .files
        .iter()
        .filter(|f| language_of(f).is_some())
        .map(|f| {
            let src = p.text(f).map(|t| t.to_string());
            let runs = if language_of(f) == Some(Language::Stata) { src.as_deref().map_or(0, |s| runs_re().find_iter(s).count()) } else { 0 };
            (runs, f, src)
        })
        .collect();
    order.sort_by_key(|o| std::cmp::Reverse(o.0));
    // By the path as `same_path` knows it (case and separators folded), so each is looked up at once rather than
    // compared with every other: thousands of do-files were otherwise millions of comparisons.
    let mut reached_keys: HashSet<Vec<String>> = HashSet::new();
    // The lines of Stata and of SAS code in notebooks and Quarto documents, whose links take the
    // globals and names filled in below (and links of their other languages do not).
    let mut stata_lines: HashSet<(PathBuf, u32)> = HashSet::new();
    let mut sas_lines: HashSet<(PathBuf, u32)> = HashSet::new();
    for (_, f, src) in order {
        let Some(file_lang) = language_of(f) else { continue };
        let Some(src) = src else { continue };
        // What a document makes of itself: a PDF, a rendered page.
        let made = super::made_by(file_lang, f, &src);
        // A notebook's or a Quarto document's code is read a language at a time, each as a script
        // in that language would be; any other script is one part in one language.
        let pieces: Vec<(Language, String)> = match super::split(file_lang, &src) {
            Some(parts) => {
                let mine = out.entry(f.clone()).or_default();
                mine.extend(parts.refs.iter().filter(|r| super::kept(r)).cloned());
                for (l, code) in &parts.parts {
                    let lines = match l {
                        Language::Stata => &mut stata_lines,
                        Language::Sas => &mut sas_lines,
                        _ => continue,
                    };
                    lines.extend(code.lines().enumerate().filter(|(_, t)| !t.is_empty()).map(|(i, _)| (f.clone(), i as u32 + 1)));
                }
                parts.parts
            }
            None => vec![(file_lang, src)],
        };
        for (lang, src) in pieces {
            if lang == Language::Stata {
                if reached_keys.contains(&super::fold(f)) {
                    continue;
                }
                // Run as if conditions frds cannot decide hold (`if "`c(username)'" == ...`), then as
                // if not, keeping what both runs find and set.
                let mut whole = true;
                let mut all_entered = Vec::new();
                for holds in [true, false] {
                    let _assume = super::python::Assume::new(holds);
                    let super::stata::Ran { refs, set, cut, entered } = super::stata::run_project(f, &src, machine, p);
                    whole &= !cut;
                    all_entered.extend(entered);
                    for (script, r) in refs {
                        let inherited = usize::from(!super::same_path(&script, f));
                        let at = found.entry((script, r.line, r.access)).or_default();
                        if !at[inherited].contains(&r) {
                            at[inherited].push(r);
                        }
                    }
                    for (k, v) in set {
                        globals.entry(k).or_default().extend(v);
                    }
                }
                // A run cut short at its limits did not read all it reached: those are run on their own too.
                if whole {
                    reached_keys.extend(all_entered.iter().map(|p| super::fold(p)));
                }
            } else if lang == Language::Sas {
                let include = |target: &str, from: &Path| super::stata::Host::script(p, target, None, from);
                let super::sas::Ran { refs, libs, macros } = super::sas::run_project(f, &src, &include);
                for (script, r) in refs {
                    let inherited = usize::from(!super::same_path(&script, f));
                    found.entry((script, r.line, r.access)).or_default()[inherited].push(r);
                }
                for (k, v) in libs.into_iter().chain(macros) {
                    if !v.contains(['{', '&']) && !v.is_empty() {
                        sas_names.entry(k).or_default().insert(v);
                    }
                }
            } else if lang == Language::R {
                // Both ways, as for Python, with what each way's sourced scripts set.
                let mut refs = Vec::new();
                for (k, holds) in [true, false].into_iter().enumerate() {
                    let _assume = super::python::Assume::new(holds);
                    let known = r_sourced(p, f, &src, machine, &mut r_modules[k], 0);
                    for r in super::r::extract_in(&src, machine, &known) {
                        if !refs.contains(&r) {
                            refs.push(r);
                        }
                    }
                }
                add(&mut out, f, refs);
            } else if lang == Language::Python {
                // A notebook runs in its own folder, but has no `__file__`.
                let file = (file_lang == Language::Python).then_some(f.as_path());
                // Read as if conditions frds cannot decide hold, here and in the modules it
                // imports, then as if they do not, and keep what both find.
                let mut refs = Vec::new();
                for (k, holds) in [true, false].into_iter().enumerate() {
                    let _assume = super::python::Assume::new(holds);
                    let imported = python_imports(p, f, &src, machine, &mut py_modules[k], 0);
                    for r in super::python::extract_in(&src, machine, file, &imported) {
                        if !refs.contains(&r) {
                            refs.push(r);
                        }
                    }
                }
                add(&mut out, f, refs);
            } else {
                // Both ways, where the language has branches frds reads (Julia).
                let mut refs = Vec::new();
                for holds in [true, false] {
                    let _assume = super::python::Assume::new(holds);
                    for r in extract_on(lang, &src, machine) {
                        if !refs.contains(&r) {
                            refs.push(r);
                        }
                    }
                }
                add(&mut out, f, refs);
            }
        }
        if !made.is_empty() {
            add(&mut out, f, made);
        }
    }
    // Per line, what the best-informed runs found: worked out over not, a caller's over the script's own.
    for ((script, _, _), [own, inherited]) in found {
        let pick = |v: &Vec<FileRef>| v.iter().any(|r| !r.partial);
        let chosen = if pick(&inherited) {
            inherited
        } else if pick(&own) {
            own
        } else if !inherited.is_empty() {
            inherited
        } else {
            own
        };
        let list = out.entry(script).or_default();
        let mut seen: HashSet<(String, Option<String>)> = HashSet::new();
        let complete = chosen.iter().any(|r| !r.partial);
        for r in chosen {
            if (complete && r.partial) || !seen.insert((r.target.clone(), r.base.clone())) {
                continue;
            }
            list.push(r);
        }
    }
    // Globals given one value in the whole project.
    let single: Vec<(String, String)> = globals.into_iter().filter(|(_, v)| v.len() == 1).map(|(k, v)| (k, v.into_iter().next().unwrap())).collect();
    let sas_single: HashMap<String, String> = sas_names.into_iter().filter(|(_, v)| v.len() == 1).map(|(k, v)| (k, v.into_iter().next().unwrap())).collect();
    let index: Vec<(String, &PathBuf)> = p.files.iter().map(|f| (f.to_string_lossy().replace('\\', "/").to_lowercase(), f)).collect();
    for (script, refs) in out.iter_mut() {
        let lang = language_of(script);
        let of = |lines: &HashSet<(PathBuf, u32)>, r: &FileRef| !lines.is_empty() && lines.contains(&(script.clone(), r.line));
        for r in refs.iter_mut() {
            if r.partial && (lang == Some(Language::Stata) || of(&stata_lines, r)) {
                (r.target, r.partial) = super::stata::expand_globals(&r.target, &single);
            }
            if r.partial && (lang == Some(Language::Sas) || of(&sas_lines, r)) {
                (r.target, r.partial) = super::sas::fill(&r.target, &sas_single);
            }
        }
    }
    // Unknown folders worked out from the files there are and those the scripts write.
    let written: Vec<PathBuf> = out
        .iter()
        .flat_map(|(script, refs)| refs.iter().filter(|r| r.access == Access::Write && !r.partial).filter_map(move |r| candidates(r, script, p.root).into_iter().find(|c| p.inside(c))))
        .collect();
    let ground = super::solve::Ground::new(p.files.iter().cloned().chain(written), p.columns);
    let mut notes = Notes::new();
    for (script, refs) in out.iter_mut() {
        let text = p.text(script);
        for (i, why) in super::solve::solve_script(refs, &ground, text.as_deref()) {
            notes.insert((script.clone(), refs[i].line, refs[i].target.clone()), why.code());
        }
    }
    p.wanted_columns.set(ground.wanted.get());
    for (script, refs) in out.iter_mut() {
        let mut done = Vec::with_capacity(refs.len());
        for mut r in std::mem::take(refs) {
            if !r.partial && language_of(script) == Some(Language::Tex) {
                if let Some(f) = tex_search(&r, script, &index, p.root) {
                    r.target = f;
                }
            }
            let found = if r.partial { matching(&r, &index, p.root) } else { vec![] };
            if found.is_empty() {
                done.push(r);
            } else {
                done.extend(found);
            }
        }
        done.sort_by_key(|r| r.line);
        *refs = done;
    }
       (out, notes)
}

/// A script's references found by one more of its parts, after those found already.
fn add(out: &mut HashMap<PathBuf, Vec<FileRef>>, f: &Path, refs: Vec<FileRef>) {
    let list = out.entry(f.to_path_buf()).or_default();
    for r in refs {
        if !list.contains(&r) {
            list.push(r);
        }
    }
}

/// Where TeX finds a file a document inputs that is not beside it: TeX's search path is often set
/// outside the files (`TEXINPUTS=sections:`, latexmk), so `\input{1_introduction}` is
/// `sections/1_introduction.tex`. The one file so named under the document's folder (or the folder
/// above it, then the one above that), nearest first; none when two are.
fn tex_search(r: &FileRef, script: &Path, index: &[(String, &PathBuf)], root: &Path) -> Option<String> {
    if super::is_absolute(&r.target) || super::candidates(r, script, root).iter().any(|c| c.exists()) {
        return None;
    }
    let tail = format!("/{}", r.target.replace('\\', "/").trim_start_matches("./").to_lowercase());
    let mut dir = script.parent();
    for _ in 0..3 {
        let d = dir.filter(|d| d.starts_with(root))?;
        let under = format!("{}/", d.to_string_lossy().replace('\\', "/").to_lowercase());
        let hits: Vec<&PathBuf> = index.iter().filter(|(l, _)| l.starts_with(&under) && l.ends_with(&tail)).map(|(_, f)| *f).collect();
        match hits[..] {
            [one] => return Some(one.to_string_lossy().replace('\\', "/")),
            [] => dir = d.parent(),
            _ => return None,
        }
    }
    None
}

fn runs_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"(?m)^[ \t]*(?:(?:cap\w*|qui\w*|noi\w*)[ \t:]+)*(?:do|run|include)[ \t]").unwrap())
}

/// Modules imported within one another at most.
const MOST_IMPORT_DEPTH: usize = 4;

/// The project's module a script imports: `a.b` as `a/b.py` or `a/b/__init__.py`, looked for from
/// the script's folder up to the project's, and in its `src` folder; `.b` from the script's package.
fn python_module(p: &Project, script: &Path, module: &str, level: usize) -> Option<PathBuf> {
    let rel: PathBuf = module.split('.').filter(|s| !s.is_empty()).collect();
    let mut bases: Vec<PathBuf> = Vec::new();
    if level > 0 {
        let mut d = script.parent()?.to_path_buf();
        for _ in 1..level {
            d = d.parent()?.to_path_buf();
        }
        bases.push(d);
    } else {
        let mut d = script.parent();
        while let Some(dir) = d.filter(|d| d.starts_with(p.root)) {
            bases.push(dir.to_path_buf());
            d = dir.parent();
        }
        bases.push(p.root.join("src"));
    }
    for b in bases {
        let file = b.join(&rel).with_extension("py");
        let init = b.join(&rel).join("__init__.py");
        for c in [file, init] {
            if p.inside(&c) && p.has(&c) {
                return Some(c);
            }
        }
    }
    None
}

/// What a script sees of the names it imports from the project's modules: `from config import
/// DATA` as `DATA`, `import paths as p` as `p.DATA`.
fn python_imports(p: &Project, script: &Path, src: &str, machine: Option<&Machine>, memo: &mut HashMap<PathBuf, HashMap<String, String>>, depth: usize) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if depth >= MOST_IMPORT_DEPTH {
        return out;
    }
    for imp in super::python::imports(src) {
        // `from pkg import name`, where name is a module of its own: `name.X`.
        let module = python_module(p, script, &imp.module, imp.level);
        let vars = match &module {
            Some(m) => module_vars(p, m, machine, memo, depth),
            None => HashMap::new(),
        };
        if let Some(alias) = &imp.alias {
            for (k, v) in &vars {
                out.insert(format!("{alias}.{k}"), v.clone());
            }
            continue;
        }
        if imp.star {
            out.extend(vars.iter().filter(|(k, _)| !k.starts_with('_')).map(|(k, v)| (k.clone(), v.clone())));
        }
        for (name, local) in &imp.names {
            if let Some(v) = vars.get(name) {
                out.insert(local.clone(), v.clone());
            } else if let Some(sub) = python_module(p, script, &format!("{}.{name}", imp.module), imp.level) {
                for (k, v) in module_vars(p, &sub, machine, memo, depth) {
                    out.insert(format!("{local}.{k}"), v);
                }
            }
        }
    }
    out
}

/// The names an R script's `source`d scripts set: R runs them in the same environment.
fn r_sourced(p: &Project, script: &Path, src: &str, machine: Option<&Machine>, memo: &mut HashMap<PathBuf, HashMap<String, String>>, depth: usize) -> HashMap<String, String> {
    let mut known = HashMap::new();
    if depth >= MOST_IMPORT_DEPTH {
        return known;
    }
    use super::stata::Host;
    for r in super::r::extract_in(src, machine, &HashMap::new()) {
        if r.partial || !r.target.to_lowercase().ends_with(".r") {
            continue;
        }
        let Some((path, text)) = p.script(&r.target, r.base.as_deref(), script) else { continue };
        let vars = match memo.get(&path) {
            Some(v) => v.clone(),
            None => {
                memo.insert(path.clone(), HashMap::new());
                let inner = r_sourced(p, &path, &text, machine, memo, depth + 1);
                let v = super::r::vars(&text, machine, &inner);
                memo.insert(path.clone(), v.clone());
                v
            }
        };
        known.extend(vars);
    }
    known
}

fn module_vars(p: &Project, module: &Path, machine: Option<&Machine>, memo: &mut HashMap<PathBuf, HashMap<String, String>>, depth: usize) -> HashMap<String, String> {
    if let Some(v) = memo.get(module) {
        return v.clone();
    }
    // Set first, so a module importing itself in a cycle sees nothing rather than looping.
    memo.insert(module.to_path_buf(), HashMap::new());
    let Some(src) = p.text(module) else { return HashMap::new() };
    let imported = python_imports(p, module, &src, machine, memo, depth + 1);
    let vars = super::python::module_vars(&src, machine, Some(module), &imported);
    memo.insert(module.to_path_buf(), vars.clone());
    vars
}

/// A path with unknown parts as a pattern over the files that exist: each unknown part as
/// any text in a name, or, at the start, as any folder. None where the known parts say too
/// little (`{x}.csv`), or the only unknown is at the start (`$root/raw/x.dta`, which the
/// lineage links by its tail, marked uncertain, offering the folder as the variable's value).
pub(crate) struct Pattern {
    re: regex::Regex,
    ending: String,
    under: String,
}

impl Pattern {
    pub(crate) fn new(target: &str, root: &Path) -> Option<Pattern> {
        let t = target.replace('\\', "/");
        let names = placeholders(&t);
        if names.is_empty() || (names.len() == 1 && super::placeholder_at_start(&t).is_some()) {
            return None;
        }
        // Known text in the file's own name, or a known folder above it, besides any extension.
        let file = t.rsplit('/').next().unwrap_or(&t);
        let stem_known = super::placeholder_re().replace_all(file.rsplit_once('.').map_or(file, |(s, _)| s), "").chars().filter(|c| c.is_alphanumeric()).count();
        let dirs_known = t.split('/').rev().skip(1).filter(|d| !d.is_empty() && placeholders(d).is_empty() && *d != "." && *d != "..").count();
        // A name wholly unknown (`CLEAN / fname` in a loop, `{name}.dta`) says nothing of which
        // file it is; known text between unknown parts (`{c}__{k}.csv`) does, in a known folder.
        let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
        let stem_text = super::placeholder_re().replace_all(stem, "");
        if stem_text.trim().is_empty() || (stem_known < 2 && dirs_known == 0) {
            return None;
        }
        let under = root.to_string_lossy().replace('\\', "/").to_lowercase();
        // A path worked out to inside the project is matched as the part below it, as the files are.
        let lower = t.to_lowercase();
        let rel = lower.strip_prefix(&under).filter(|r| r.starts_with('/')).unwrap_or(&lower);
        let mut re = String::from("(?:^|/)");
        let mut rest = rel;
        let mut first = true;
        while let Some(m) = super::placeholder_re().find(rest) {
            let lit = &rest[..m.start()];
            re.push_str(&regex::escape(lit));
            // A path's leading unknown is any folders; one inside a name is any text in it.
            re.push_str(if first && lit.is_empty() { ".*" } else { "[^/]*" });
            first = false;
            rest = &rest[m.end()..];
        }
        re.push_str(&regex::escape(rest));
        re.push('$');
        Some(Pattern { re: regex::Regex::new(&re).ok()?, ending: rest.to_string(), under })
    }

    /// Whether a file, lower case with `/`, is one the pattern stands for.
    pub(crate) fn is_match(&self, file: &str) -> bool {
        // The known ending first, a cheap test, then the whole pattern.
        file.ends_with(&self.ending) && self.re.is_match(file.strip_prefix(&self.under).unwrap_or(file))
    }
}

/// The files that exist where a path with unknown parts may point (`Pattern`), when they are
/// few enough to link one by one.
fn matching(r: &FileRef, files: &[(String, &PathBuf)], root: &Path) -> Vec<FileRef> {
    let Some(pattern) = Pattern::new(&r.target, root) else { return vec![] };
    let hits: Vec<&PathBuf> = files.iter().filter(|(l, _)| pattern.is_match(l)).map(|(_, f)| *f).collect();
    if hits.is_empty() || hits.len() > MOST_MATCHES {
        return vec![];
    }
    // A glob's pattern in a known folder (`QR.glob("results_*.json")`) reads exactly the files it
    // matches: known. Any other unknown part (a variable, a macro) is a guess at it, shown as uncertain.
    let names = placeholders(&r.target);
    let only_glob = names.iter().all(|n| n == "glob") && super::placeholder_at_start(&r.target).is_none();
    hits.into_iter()
        .map(|f| FileRef { access: r.access, line: r.line, target: f.to_string_lossy().replace('\\', "/"), base: None, partial: !only_glob })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path naming another computer, as a `cd` to a co-author's share does, is never looked at.
    #[test]
    fn looks_only_inside_the_project() {
        let files = vec![PathBuf::from("C:/p/code/a.do")];
        let read = |_: &Path| None;
        let p = Project::new(Path::new("C:/p"), &files, &read);
        assert!(p.inside(Path::new("C:/p/code/b.do")));
        assert!(!p.inside(Path::new("//server/share/b.do")));
        assert!(!p.inside(Path::new(r"\\server\share\b.do")));
        assert!(!p.inside(Path::new("C:/other/b.do")));
        assert!(p.has(Path::new("C:/P/Code/A.do")) == cfg!(any(windows, target_os = "macos")));
    }

    /// A paths module that picks folders by a setting frds cannot know (an environment
    /// variable): what scripts importing it read and write is found under either.
    #[test]
    fn a_paths_module_with_a_switch_is_read_both_ways() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let put = |rel: &str, text: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, text).unwrap();
            p
        };
        put(
            "code/py/study/paths.py",
            "import os\nfrom pathlib import Path\n\nROOT = Path(__file__).resolve().parents[3]\nWHOLE = os.environ.get(\"STUDY_SAMPLE\", \"\").lower() == \"whole\"\n\
             if WHOLE:\n    CLEAN = ROOT / \"data\" / \"clean\" / \"whole\"\nelse:\n    CLEAN = ROOT / \"data\" / \"clean\" / \"pilot\"\n",
        );
        let script = put(
            "code/py/study/merge.py",
            "import pandas as pd\nfrom paths import CLEAN, ROOT\n\ndf = pd.read_csv(CLEAN / \"firms.csv.gz\")\nfor c in codes:\n    pd.read_csv(CLEAN / \"parts\" / f\"{c}__A.csv\")\n",
        );
        let full = put("data/clean/whole/firms.csv.gz", "x");
        let pilot = put("data/clean/pilot/firms.csv.gz", "x");
        let part = put("data/clean/whole/parts/f001__A.csv", "x");
        let files: Vec<PathBuf> = walkdir::WalkDir::new(root).into_iter().flatten().filter(|e| e.file_type().is_file()).map(|e| e.into_path()).collect();
        let read = |p: &Path| std::fs::read_to_string(p).ok();
        let p = Project::new(root, &files, &read);
        let refs = resolve(&p, None);
        let mine = refs.iter().find(|(f, _)| super::super::same_path(f, &script)).map(|(_, r)| r.clone()).unwrap_or_default();
        let found = |want: &Path| {
            mine.iter().any(|r| super::super::candidates(r, &script, root).iter().any(|c| super::super::same_path(c, want)))
        };
        assert!(found(&full) && found(&pilot), "both samples' files: {mine:?}");
        assert!(found(&part), "the part files named by firm code: {mine:?}");
    }

    #[test]
    fn unknown_parts_inside_names_match_files() {
        let root = Path::new("/p");
        let files = [PathBuf::from("/p/raw/data_2001.dta"), PathBuf::from("/p/raw/data_2002.dta"), PathBuf::from("/p/raw/other.dta")];
        let index: Vec<(String, &PathBuf)> = files.iter().map(|f| (f.to_string_lossy().replace('\\', "/").to_lowercase(), f)).collect();
        let r = |t: &str| FileRef { access: Access::Read, line: 1, target: t.into(), base: None, partial: true };
        assert_eq!(matching(&r("raw/data_`yr'.dta"), &index, root).len(), 2);
        assert_eq!(matching(&r("$root/raw/data_`yr'.dta"), &index, root).len(), 2);
        // Too little known, or unknown only at the start (left to the lineage, marked uncertain).
        assert!(matching(&r("`f'.dta"), &index, root).is_empty());
        // A name wholly unknown, even in a known folder (`CLEAN / fname` in a loop), is not every file there.
        assert!(matching(&r("/p/raw/{fname}"), &index, root).is_empty());
        assert!(matching(&r("raw/{name}.dta"), &index, root).is_empty());
        assert!(matching(&r("$root/raw/other.dta"), &index, root).is_empty());
        // A glob in a known folder: exactly the files it matches. A variable's value: a guess.
        assert!(matching(&r("/p/raw/data_{glob}.dta"), &index, root).iter().all(|m| !m.partial));
        assert!(matching(&r("raw/data_`yr'.dta"), &index, root).iter().all(|m| m.partial));
    }
}

#[cfg(test)]
mod project_tests {
    use super::*;

    fn project(files: &[(&str, &str)]) -> (tempfile::TempDir, HashMap<PathBuf, Vec<FileRef>>) {
        let dir = tempfile::tempdir().unwrap();
        let root = crate::files::strip_verbatim(dir.path().canonicalize().unwrap());
        let mut paths = Vec::new();
        for (rel, text) in files {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, text).unwrap();
            paths.push(p);
        }
        let read = |p: &Path| std::fs::read_to_string(p).ok();
        let p = Project::new(&root, &paths, &read);
        let out = resolve(&p, None);
        (dir, out)
    }

    fn of<'a>(out: &'a HashMap<PathBuf, Vec<FileRef>>, name: &str) -> &'a Vec<FileRef> {
        out.iter().find(|(k, _)| k.ends_with(name)).map(|(_, v)| v).unwrap()
    }

    /// A config run in a branch frds cannot decide (whose computer is it?) leaves its globals unknown
    /// after it, though the config's own paths use them.
    /// A document's sections found where TeX's search path, set outside the files, puts them.
    #[test]
    fn tex_inputs_found_where_the_search_path_puts_them() {
        let (dir, refs) = project(&[
            ("paper/main.tex", "\\documentclass{article}\n\\begin{document}\n\\input{1_introduction}\n\\input{tables/t1}\n\\end{document}\n"),
            ("paper/sections/1_introduction.tex", "Hello."),
            ("paper/tables/t1.tex", "x"),
        ]);
        let _keep = dir;
        let mine = of(&refs, "main.tex");
        let intro = mine.iter().find(|r| r.target.contains("1_introduction")).unwrap();
        assert!(!intro.partial && intro.target.replace('\\', "/").ends_with("paper/sections/1_introduction.tex"), "{intro:?}");
        assert!(mine.iter().any(|r| r.target == "tables/t1.tex"), "{mine:?}");
    }

    #[test]
    fn globals_from_undecided_branches_are_each_taken() {
        let (_d, out) = project(&[
            ("master.do", "if \"`c(username)'\" == \"a\" {\n  do cfg_a.do\n}\nelse {\n  do cfg_b.do\n}\nuse \"$root/x.dta\"\n"),
            ("cfg_a.do", "global root \"C:/a\"\nuse \"$root/a_only.dta\"\n"),
            ("cfg_b.do", "global root \"C:/b\"\n"),
        ]);
        // Which configuration runs depends on who runs it: what each one gives is found.
        let master: Vec<String> = of(&out, "master.do").iter().filter(|r| r.target.ends_with("x.dta")).map(|r| r.target.clone()).collect();
        assert!(master.contains(&"C:/a/x.dta".to_string()) && master.contains(&"C:/b/x.dta".to_string()), "{master:?}");
        assert_eq!(of(&out, "cfg_a.do")[0].target, "C:/a/a_only.dta");
    }

    /// A master kept in `code/` that takes its folder from `c(pwd)` finds data at the project's root:
    /// where Stata starts is not known, so the path is looked for from the folders around it.
    #[test]
    fn c_pwd_is_where_paths_are_looked_for() {
        let (d, out) = project(&[("code/master.do", "global root \"`c(pwd)'\"\nuse \"$root/data/x.dta\"\n"), ("data/x.dta", "")]);
        let r = &of(&out, "master.do")[0];
        assert!(!r.partial, "{r:?}");
        let root = crate::files::strip_verbatim(d.path().canonicalize().unwrap());
        let script = root.join("code/master.do");
        assert!(candidates(r, &script, &root).iter().any(|c| c.is_file()), "{r:?}");
    }

    /// Files found by matching a path's unknown part stay marked as a guess.
    #[test]
    fn matches_are_guesses() {
        let (_d, out) = project(&[("clean.do", "use \"raw/data_`y'.dta\"\n"), ("raw/data_2001.dta", ""), ("raw/data_2002.dta", "")]);
        let refs = of(&out, "clean.do");
        assert_eq!(refs.len(), 2);
        assert!(refs.iter().all(|r| r.partial && !super::placeholders(&r.target).iter().any(|_| true)));
    }
}
