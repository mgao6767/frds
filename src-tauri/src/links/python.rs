//! Pattern rules for Python scripts and notebooks.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

use super::{balanced, join_parts, line_of, split_args, Access, FileRef};

/// A call that reads or writes a file: which argument holds the path.
pub(crate) struct Rule {
    pub name: &'static str,
    pub access: Access,
    /// Position of the path among the positional arguments.
    pub position: usize,
}

const fn rule(name: &'static str, access: Access, position: usize) -> Rule {
    Rule { name, access, position }
}

use Access::{Read, Write};

const RULES: &[Rule] = &[
    // pandas, polars, numpy and friends
    rule("read_csv", Read, 0),
    rule("read_table", Read, 0),
    rule("read_fwf", Read, 0),
    rule("read_parquet", Read, 0),
    rule("read_stata", Read, 0),
    rule("read_sas", Read, 0),
    rule("read_spss", Read, 0),
    rule("read_excel", Read, 0),
    rule("read_feather", Read, 0),
    rule("read_json", Read, 0),
    rule("read_ndjson", Read, 0),
    rule("read_pickle", Read, 0),
    rule("read_hdf", Read, 0),
    rule("read_ipc", Read, 0),
    rule("read_dta", Read, 0),
    rule("read_sav", Read, 0),
    rule("read_file", Read, 0),
    rule("scan_csv", Read, 0),
    rule("scan_parquet", Read, 0),
    rule("scan_ipc", Read, 0),
    rule("read_xpt", Read, 0),
    rule("read_sas7bdat", Read, 0),
    rule("loadtxt", Read, 0),
    rule("genfromtxt", Read, 0),
    rule("load", Read, 0),
    rule("to_csv", Write, 0),
    rule("to_parquet", Write, 0),
    rule("to_stata", Write, 0),
    rule("to_excel", Write, 0),
    rule("to_feather", Write, 0),
    rule("to_json", Write, 0),
    rule("to_pickle", Write, 0),
    rule("to_hdf", Write, 0),
    rule("to_latex", Write, 0),
    rule("to_file", Write, 0),
    rule("write_csv", Write, 0),
    rule("write_parquet", Write, 0),
    rule("write_ipc", Write, 0),
    rule("write_excel", Write, 0),
    rule("write_json", Write, 0),
    rule("write_ndjson", Write, 0),
    rule("sink_parquet", Write, 0),
    rule("sink_csv", Write, 0),
    rule("savefig", Write, 0),
    rule("save", Write, 0),
    rule("savetxt", Write, 0),
    rule("savez", Write, 0),
    rule("ExcelWriter", Write, 0),
];

/// pathlib's methods that read or write the path they are called on.
const PATH_METHODS: &[(&str, Access)] = &[("read_text", Read), ("read_bytes", Read), ("write_text", Write), ("write_bytes", Write)];

const PATH_KEYWORDS: &[&str] = &[
    "path", "path_or_buf", "filepath_or_buffer", "fname", "file", "io", "source", "filename", "excel_writer", "target",
];

/// Values of simple variables, so that paths built from them can be expanded.
pub(crate) struct Env {
    pub vars: HashMap<String, String>,
    /// This computer, when frds may use it to work out paths.
    pub machine: Option<super::Machine>,
    /// How deeply `eval` is nested, so that absurdly nested code cannot
    /// overflow the stack.
    depth: std::cell::Cell<u32>,
}

impl Env {
    pub fn new(machine: Option<&super::Machine>) -> Env {
        Env { vars: HashMap::new(), machine: machine.cloned(), depth: Default::default() }
    }

    /// A fact about this computer, or a `{NAME}` placeholder if frds may not
    /// look (it can then be set as a path variable).
    fn machine_value(&self, name: &str, get: impl Fn(&super::Machine) -> Option<String>) -> Option<(String, bool)> {
        match self.machine.as_ref().and_then(get) {
            Some(v) if !v.is_empty() => Some((v.replace('\\', "/"), false)),
            _ => Some((format!("{{{name}}}"), true)),
        }
    }

    /// `~/x` with the home folder in place of `~`.
    fn expand_home(&self, v: (String, bool)) -> (String, bool) {
        match v.0.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
                let (home, partial) = self.machine_value("HOME", |m| Some(m.home.clone())).unwrap();
                (format!("{home}{rest}"), v.1 || partial)
            }
            _ => v,
        }
    }

    /// The text of the first argument when it is a plain string.
    fn literal_arg(args: &[String], i: usize) -> Option<String> {
        args.get(i).and_then(|a| string_literal(a.trim())).map(|(s, _)| s)
    }

    /// An environment variable, its default if the call gives one, or a placeholder.
    fn env_var(&self, name: &str, default: Option<&String>) -> Option<(String, bool)> {
        if let Some(v) = self.machine.as_ref().and_then(|m| m.var(name)) {
            return Some((v.replace('\\', "/"), false));
        }
        match default {
            Some(d) if self.machine.is_some() => self.eval(d),
            _ => Some((format!("{{{name}}}"), true)),
        }
    }

    /// Whether a condition such as `getpass.getuser() == "jane"` holds on
    /// this computer; None when that cannot be known.
    pub fn condition(&self, cond: &str) -> Option<bool> {
        self.machine.as_ref()?;
        let c = cond.trim().trim_start_matches('(').trim_end_matches(')');
        for (op, want) in [("==", true), ("!=", false)] {
            if let Some((a, b)) = c.split_once(op) {
                let (a, pa) = self.eval(a.trim())?;
                let (b, pb) = self.eval(b.trim())?;
                if pa || pb {
                    return None;
                }
                let same = if cfg!(windows) && (a.contains('/') || b.contains('/')) { a.eq_ignore_ascii_case(&b) } else { a == b };
                return Some(same == want);
            }
        }
        None
    }
}

impl Env {
    /// Evaluate a path expression, returning the value and whether any part
    /// was unknown (and kept as `{name}`).
    pub fn eval(&self, expr: &str) -> Option<(String, bool)> {
        /// Far deeper than any real path expression.
        const MAX_DEPTH: u32 = 64;
        if self.depth.get() >= MAX_DEPTH {
            return None;
        }
        self.depth.set(self.depth.get() + 1);
        let out = self.eval_inner(expr);
        self.depth.set(self.depth.get() - 1);
        out
    }

    /// The files a listing call stands for, as a pattern whose unknown parts are `{glob}`:
    /// Python's `glob.glob("raw/*.csv")`, R's `list.files("raw", pattern = "\\.csv$")`, `dir()`,
    /// `Sys.glob()` and `fs::dir_ls(path, glob =)`, Julia's `readdir(dir)` and `glob(pattern, dir)`.
    fn listing(&self, func: &str, args: &[String]) -> Option<(String, bool)> {
        let positional: Vec<&String> = args.iter().filter(|a| !is_keyword_arg(a)).collect();
        let keyword = |k: &str| args.iter().find_map(|a| a.split_once('=').filter(|(n, _)| n.trim() == k).map(|(_, v)| v.trim().to_string()));
        let value = |a: &str| self.eval(a);
        let pattern = match func.trim_start_matches("fs::").trim_start_matches("Glob.") {
            "glob.glob" | "glob.iglob" | "iglob" | "Sys.glob" => value(positional.first()?)?.0,
            // Julia's `glob(pattern, dir)`; Python's `glob(pathname)` from `from glob import glob`.
            "glob" if positional.len() >= 2 => {
                let (dir, _) = value(positional[1])?;
                format!("{}/{}", dir.trim_end_matches('/'), value(positional[0])?.0)
            }
            "glob" => value(positional.first()?)?.0,
            "list.files" | "dir" => {
                let dir = keyword("path").or_else(|| positional.first().map(|s| s.to_string())).map_or(Some((".".into(), false)), |d| value(&d))?.0;
                let re = keyword("pattern").or_else(|| positional.get(1).map(|s| s.to_string())).and_then(|p| value(&p)).map(|v| v.0);
                format!("{}/{}", dir.trim_end_matches('/'), re.as_deref().map_or(Some("*".to_string()), regex_as_glob)?)
            }
            "dir_ls" => {
                let dir = keyword("path").or_else(|| positional.first().map(|s| s.to_string())).map_or(Some((".".into(), false)), |d| value(&d))?.0;
                let name = match keyword("glob") {
                    Some(g) => value(&g)?.0.rsplit('/').next().unwrap_or("*").to_string(),
                    None => keyword("regexp").and_then(|r| value(&r)).map_or(Some("*".to_string()), |r| regex_as_glob(&r.0))?,
                };
                format!("{}/{}", dir.trim_end_matches('/'), name)
            }
            "readdir" => format!("{}/*", value(positional.first()?)?.0.trim_end_matches('/')),
            _ => return None,
        };
        let pattern = pattern.replace("**/", "{glob}/").replace("**", "{glob}").replace(['*', '?'], "{glob}");
        Some((pattern, true))
    }

    fn eval_inner(&self, expr: &str) -> Option<(String, bool)> {
        let e = expr.trim();
        if e.is_empty() {
            return None;
        }
        // A comprehension, `[partdir / f"{c}__A.csv" for c in codes]`: the paths it makes, as a
        // pattern with the loop's names unknown.
        if let Some(inner) = e.strip_prefix('[').and_then(|r| r.strip_suffix(']')).or_else(|| e.strip_prefix('(').and_then(|r| r.strip_suffix(')'))) {
            if let Some(at) = top_level_for(inner) {
                let (v, _) = self.eval(&inner[..at])?;
                return Some((v, true));
            }
        }
        // Path(a) / "b" / c
        let parts = split_top(e, '/');
        if parts.len() > 1 {
            let mut partial = false;
            let mut vals = Vec::new();
            for p in parts {
                let (v, pa) = self.eval(&p)?;
                partial |= pa;
                vals.push(v);
            }
            return Some((join_parts(&vals), partial));
        }
        // a + "b"
        let parts = split_top(e, '+');
        if parts.len() > 1 {
            let mut partial = false;
            let mut out = String::new();
            for p in parts {
                let (v, pa) = self.eval(&p)?;
                partial |= pa;
                out.push_str(&v);
            }
            return Some((out, partial));
        }
        if let Some((s, is_f)) = string_literal(e) {
            return Some(if is_f { self.fill(&s) } else { (s, false) });
        }
        // A number, as in `year = 2020` used in f"crsp_{year}.csv".
        if e.parse::<f64>().is_ok() && e.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            return Some((e.to_string(), false));
        }
        // (a / b)
        if e.starts_with('(') && e.ends_with(')') && opening(e.as_bytes(), e.len() - 1) == Some(0) {
            return self.eval(&e[1..e.len() - 1]);
        }
        // "%s/x.csv" % d, "%s_%d.csv" % (a, b)
        let parts = split_top(e, '%');
        if parts.len() == 2 {
            if let Some((fmt, false)) = string_literal(&parts[0]) {
                let r = parts[1].trim();
                let values = if r.starts_with('(') && r.ends_with(')') { split_args(&r[1..r.len() - 1]) } else { vec![r.to_string()] };
                let mut out = String::new();
                let mut partial = false;
                let mut values = values.iter();
                let mut chars = fmt.chars().peekable();
                while let Some(c) = chars.next() {
                    if c != '%' {
                        out.push(c);
                        continue;
                    }
                    // A conversion: flags and width, then its letter.
                    let mut spec = String::new();
                    while let Some(&n) = chars.peek() {
                        chars.next();
                        if n.is_ascii_alphabetic() || n == '%' {
                            spec.push(n);
                            break;
                        }
                    }
                    if spec == "%" {
                        out.push('%');
                        continue;
                    }
                    let (v, p) = values.next().and_then(|v| self.eval(v)).unwrap_or(("{}".into(), true));
                    partial |= p;
                    out.push_str(&v);
                }
                return Some((out, partial));
            }
        }
        if let Some(v) = self.postfix(e) {
            return Some(v);
        }
        // os.environ["X"], ENV["X"], Sys.info()[["user"]]
        if let Some(c) = subscript_re().captures(e) {
            let key = c[2].to_string();
            return match &c[1] {
                "os.environ" | "ENV" => self.env_var(&key, None),
                _ if key == "user" || key == "login" || key == "effective_user" => self.machine_value("USER", |m| Some(m.user.clone())),
                _ if key == "nodename" => self.machine_value("HOSTNAME", |m| Some(m.host.clone())),
                _ => None,
            };
        }
        if matches!(e, "sys.platform" | "Sys.info()[[\"sysname\"]]") {
            return self.machine_value("PLATFORM", |m| Some(match m.os.as_str() { "Windows" => "win32", "MacOSX" => "darwin", _ => "linux" }.into()));
        }
        if let Some(open) = e.find('(') {
            if e.ends_with(')') {
                let func = e[..open].trim();
                let args = split_args(&e[open + 1..e.len() - 1]);
                if let Some(v) = self.listing(func, &args) {
                    return Some(v);
                }
                // `os.path.join` -> `join`, but R's `file.path` keeps its name.
                // R's `here::here` is `here`.
                let short = if func.ends_with("file.path") { "file.path" } else { func.rsplit('.').next().unwrap_or(func) };
                let short = short.rsplit("::").next().unwrap_or(short);
                return match short {
                    // The working folder, which paths without a root are already read from.
                    "getcwd" | "cwd" | "getwd" | "pwd" if args.is_empty() => Some((".".to_string(), false)),
                    "join" | "Path" | "PurePath" | "PosixPath" | "WindowsPath" | "file.path" | "here" => {
                        let mut partial = false;
                        let mut vals = Vec::new();
                        if short == "here" {
                            vals.push(".".to_string());
                        }
                        for a in args.iter().filter(|a| !a.contains('=')) {
                            let (v, pa) = self.eval(a)?;
                            partial |= pa;
                            vals.push(v);
                        }
                        Some((join_parts(&vals), partial))
                    }
                    "expanduser" => Some(self.expand_home(self.eval(args.first()?)?)),
                    "dirname" => self.eval(args.first()?).map(|(v, p)| (dirname(&v), p)),
                    "basename" => self.eval(args.first()?).map(|(v, p)| (basename(&v), p)),
                    "expand" if func.ends_with("path.expand") => Some(self.expand_home(self.eval(args.first()?)?)),
                    "str" | "fspath" | "abspath" | "normpath" | "resolve" | "normalizePath" | "abspath!" => {
                        Some(self.expand_home(self.eval(args.first()?)?))
                    }
                    "home" | "homedir" if args.is_empty() => self.machine_value("HOME", |m| Some(m.home.clone())),
                    "getenv" => self.env_var(&Self::literal_arg(&args, 0)?, args.get(1)),
                    "get" if func == "os.environ.get" => self.env_var(&Self::literal_arg(&args, 0)?, args.get(1)),
                    "get" if args.first().map(|a| a.trim()) == Some("ENV") => self.env_var(&Self::literal_arg(&args, 1)?, args.get(2)),
                    "getuser" | "getlogin" => self.machine_value("USER", |m| Some(m.user.clone())),
                    "gethostname" | "node" => self.machine_value("HOSTNAME", |m| Some(m.host.clone())),
                    "system" if func == "platform.system" => {
                        self.machine_value("PLATFORM", |m| Some(match m.os.as_str() { "MacOSX" => "Darwin", "Unix" => "Linux", o => o }.into()))
                    }
                    "paste0" => {
                        let mut partial = false;
                        let mut out = String::new();
                        for a in args.iter().filter(|a| !a.contains('=')) {
                            let (v, pa) = self.eval(a)?;
                            partial |= pa;
                            out.push_str(&v);
                        }
                        Some((out, partial))
                    }
                    _ => None,
                };
            }
        }
        // Julia's folder of the script itself.
        if e == "@__DIR__" {
            return Some((".".to_string(), false));
        }
        if is_identifier(e) {
            return Some(match self.vars.get(e) {
                Some(v) => (v.clone(), false),
                None => (format!("{{{e}}}"), true),
            });
        }
        None
    }

    /// A path's method or attribute: `p.parent`, `p.parents[1]`, `p.resolve()`, `p.joinpath(...)`,
    /// `p.with_suffix(...)`, `"{}/x.csv".format(d)`. None for anything else, such as a module's function.
    fn postfix(&self, e: &str) -> Option<(String, bool)> {
        let (recv, post) = last_postfix(e)?;
        let recv = recv.trim();
        // `os.path`, `pd`: a module, not a value; `config.DATA` is looked up as a name.
        let plain = recv.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.');
        if plain && !self.vars.contains_key(recv) {
            if let Post::Index(i) = &post {
                if let Some(base) = recv.strip_suffix(".parents") {
                    let (mut v, p) = self.eval(base)?;
                    for _ in 0..=i.parse::<usize>().ok()? {
                        let up = dirname(&v);
                        // At the top: further parents are the same.
                        if up == v {
                            break;
                        }
                        v = up;
                    }
                    return Some((v, p));
                }
            }
            return None;
        }
        match post {
            Post::Member(name) => {
                let (v, p) = self.eval(recv)?;
                match name.as_str() {
                    "parent" => Some((dirname(&v), p)),
                    "name" => Some((basename(&v), p)),
                    "stem" => Some((basename(&v).rsplit_once('.').map_or(basename(&v), |(s, _)| s.to_string()), p)),
                    _ => None,
                }
            }
            Post::Index(i) => {
                let base = recv.strip_suffix(".parents")?;
                let (mut v, p) = self.eval(base)?;
                for _ in 0..=i.parse::<usize>().ok()? {
                    let up = dirname(&v);
                    if up == v {
                        break;
                    }
                    v = up;
                }
                Some((v, p))
            }
            Post::Call(name, args) => match name.as_str() {
                "resolve" | "absolute" | "as_posix" | "__fspath__" | "__str__" | "strip" => self.eval(recv),
                "expanduser" => Some(self.expand_home(self.eval(recv)?)),
                "joinpath" => {
                    let (mut v, mut p) = self.eval(recv)?;
                    for a in &args {
                        let (x, px) = self.eval(a)?;
                        v = join_parts(&[v, x]);
                        p |= px;
                    }
                    Some((v, p))
                }
                "with_suffix" => {
                    let (v, p) = self.eval(recv)?;
                    let (suffix, ps) = self.eval(args.first()?)?;
                    let name = basename(&v);
                    let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
                    Some((format!("{}{stem}{suffix}", &v[..v.len() - name.len()]), p || ps))
                }
                "with_name" => {
                    let (v, p) = self.eval(recv)?;
                    let (n, pn) = self.eval(args.first()?)?;
                    Some((join_parts(&[dirname(&v), n]), p || pn))
                }
                "format" => {
                    let (fmt, false) = string_literal(recv)? else { return None };
                    Some(self.format(&fmt, &args))
                }
                _ => None,
            },
        }
    }

    /// `"{}/{name}.csv".format(a, name=b)`.
    fn format(&self, fmt: &str, args: &[String]) -> (String, bool) {
        let mut positional = args.iter().filter(|a| !is_keyword_arg(a));
        let keyword: HashMap<&str, &str> = args.iter().filter_map(|a| a.split_once('=').filter(|_| is_keyword_arg(a))).map(|(k, v)| (k.trim(), v.trim())).collect();
        let all: Vec<&String> = args.iter().filter(|a| !is_keyword_arg(a)).collect();
        let mut out = String::new();
        let mut partial = false;
        let mut rest = fmt;
        while let Some(open) = rest.find('{') {
            out.push_str(&rest[..open]);
            let Some(close) = rest[open..].find('}') else { break };
            let field = rest[open + 1..open + close].split([':', '!']).next().unwrap_or("").trim();
            let expr = if field.is_empty() {
                positional.next().map(|s| s.as_str())
            } else if let Ok(k) = field.parse::<usize>() {
                all.get(k).map(|s| s.as_str())
            } else {
                keyword.get(field).copied()
            };
            match expr.and_then(|x| self.eval(x)) {
                Some((v, p)) => {
                    out.push_str(&v);
                    partial |= p;
                }
                None => {
                    out.push_str(&format!("{{{}}}", if field.is_empty() { "_" } else { field }));
                    partial = true;
                }
            }
            rest = &rest[open + close + 1..];
        }
        out.push_str(rest);
        (out, partial)
    }

    /// Fill the fields of an f-string: `{name}`, `{a.b}`, `{os.environ['X']}`, with any format spec
    /// (`{n:03d}`) left out.
    fn fill(&self, s: &str) -> (String, bool) {
        let mut out = String::new();
        let mut partial = false;
        let mut rest = s;
        while let Some(open) = rest.find('{') {
            out.push_str(&rest[..open]);
            let Some(close) = rest[open..].find('}') else {
                out.push_str(&rest[open..]);
                return (out, partial);
            };
            let field = rest[open + 1..open + close].trim();
            // The expression, without a conversion (`!r`) or format spec (`:03d`) after it.
            let name = field.split_once(['!', ':']).filter(|(e, _)| !e.contains(['[', '('])).map_or(field, |(e, _)| e).trim();
            match self.vars.get(name).map(|v| (v.clone(), false)).or_else(|| self.eval(name)) {
                Some((v, p)) => {
                    out.push_str(&v);
                    partial |= p;
                }
                None => {
                    partial = true;
                    let shown = if name.chars().all(|c| c.is_alphanumeric() || c == '_') { name.to_string() } else { name.split(|c: char| !(c.is_alphanumeric() || c == '_')).find(|w| !w.is_empty()).unwrap_or("_").to_string() };
                    out.push_str(&format!("{{{shown}}}"));
                }
            }
            rest = &rest[open + close + 1..];
        }
        out.push_str(rest);
        (out, partial)
    }
}

/// The last postfix operation of an expression: `.name`, `.name(args)` or `[index]`.
enum Post {
    Member(String),
    Call(String, Vec<String>),
    Index(String),
}

/// Where the bracket closing at `close` opens, skipping quoted text; scanning back.
fn opening(s: &[u8], close: usize) -> Option<usize> {
    let (open, shut) = if s[close] == b')' { (b'(', b')') } else { (b'[', b']') };
    let mut depth = 0i32;
    let mut i = close as isize;
    while i >= 0 {
        let c = s[i as usize];
        if c == b'"' || c == b'\'' {
            // Back to the quote that opens this string.
            let mut j = i - 1;
            while j >= 0 && s[j as usize] != c {
                j -= 1;
            }
            i = j - 1;
            continue;
        }
        if c == shut {
            depth += 1;
        } else if c == open {
            depth -= 1;
            if depth == 0 {
                return Some(i as usize);
            }
        }
        i -= 1;
    }
    None
}

fn last_postfix(e: &str) -> Option<(&str, Post)> {
    let b = e.as_bytes();
    let end = b.len().checked_sub(1)?;
    if b[end] == b']' {
        let open = opening(b, end)?;
        if open == 0 {
            return None;
        }
        return Some((&e[..open], Post::Index(e[open + 1..end].trim().to_string())));
    }
    let (name_end, args) = if b[end] == b')' {
        let open = opening(b, end)?;
        (open, Some(split_args(&e[open + 1..end])))
    } else {
        (b.len(), None)
    };
    let name_start = e[..name_end].rfind(|c: char| !(c.is_alphanumeric() || c == '_')).map(|i| i + 1).unwrap_or(0);
    if name_start == 0 || b[name_start - 1] != b'.' || name_start == name_end {
        return None;
    }
    let name = e[name_start..name_end].to_string();
    let recv = &e[..name_start - 1];
    Some((recv, match args {
        Some(a) => Post::Call(name, a),
        None => Post::Member(name),
    }))
}

/// The folder holding a path, as `Path.parent` and `os.path.dirname` give it.
fn dirname(v: &str) -> String {
    let t = v.trim_end_matches(['/', '\\']);
    match t.rfind(['/', '\\']) {
        Some(0) => "/".into(),
        Some(i) => t[..i].to_string(),
        None => ".".into(),
    }
}

fn basename(v: &str) -> String {
    v.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or(v).to_string()
}

/// The expression a method is called on, ending just before the `.` at `dot`: names, attributes,
/// calls, subscripts and parenthesized expressions, as `(OUT / "x.txt")` or `Path(p).with_suffix(".csv")`.
fn receiver_before(src: &str, dot: usize) -> &str {
    let b = src.as_bytes();
    let mut i = dot;
    while i > 0 {
        let c = b[i - 1];
        if c == b')' || c == b']' {
            match opening(b, i - 1) {
                Some(o) => i = o,
                None => break,
            }
        } else if c == b'"' || c == b'\'' {
            match src[..i - 1].rfind(c as char) {
                Some(o) => i = o,
                None => break,
            }
        } else if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' {
            i -= 1;
        } else {
            break;
        }
    }
    // A string's prefix (f"...", r'...').
    while i > 0 && matches!(b[i - 1], b'f' | b'r' | b'b' | b'F' | b'R') && (i < 2 || !(b[i - 2].is_ascii_alphanumeric() || b[i - 2] == b'_')) {
        i -= 1;
    }
    &src[i..dot]
}

fn subscript_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"^(os\.environ|ENV|Sys\.info\(\))\[\[?\s*["'](\w+)["']\s*\]\]?$"#).unwrap())
}

thread_local! {
    /// What to take a condition frds cannot decide to be, for this read (`Assume`).
    static ASSUME: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// While it lives, conditions frds cannot decide (`if FULL:`, set from an environment
/// variable, say) are taken to hold, or not: a script is read once each way and what
/// both find is kept, as a person reading it would say "one or the other". Without one,
/// a name such a branch sets is unknown.
pub(crate) struct Assume(Option<bool>);

impl Assume {
    pub(crate) fn new(holds: bool) -> Assume {
        Assume(ASSUME.with(|a| a.replace(Some(holds))))
    }
}

impl Drop for Assume {
    fn drop(&mut self) {
        ASSUME.with(|a| a.set(self.0));
    }
}

/// A condition's value: what this computer says, else what is assumed, else unknown.
pub(crate) fn decide(known: Option<bool>) -> Option<bool> {
    known.or_else(|| ASSUME.with(|a| a.get()))
}

/// Whether the code at `at` runs, from the blocks around it: None outside any block;
/// else Some(false) if a block around it does not run, Some(None) if one may or may
/// not, Some(Some(true)) if all of them do.
pub(crate) fn verdict(branches: &[(usize, usize, Option<bool>)], at: usize) -> Option<Option<bool>> {
    let around: Vec<Option<bool>> = branches.iter().filter(|(s, e, _)| (*s..*e).contains(&at)).map(|b| b.2).collect();
    if around.is_empty() {
        None
    } else if around.contains(&Some(false)) {
        Some(Some(false))
    } else if around.contains(&None) {
        Some(None)
    } else {
        Some(Some(true))
    }
}

/// Byte ranges of a script's `if`/`elif`/`else` blocks, with whether each
/// runs on this computer: Some(false) when a condition such as
/// `getpass.getuser() == "x"` rules it out, None when frds cannot tell.
fn branches(src: &str, env: &Env) -> Vec<(usize, usize, Option<bool>)> {
    let lines: Vec<(usize, &str)> = src.split_inclusive('\n').scan(0, |at, l| {
        let start = *at;
        *at += l.len();
        Some((start, l))
    }).collect();
    let indent = |l: &str| l.len() - l.trim_start().len();
    // For each indent: whether a branch of the current chain has been taken.
    let mut taken: HashMap<usize, Option<bool>> = HashMap::new();
    let mut out = Vec::new();
    for (i, (start, line)) in lines.iter().enumerate() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let ind = indent(line);
        let run = if let Some(c) = t.strip_prefix("if ").and_then(|c| c.strip_suffix(':')) {
            let v = decide(env.condition(c));
            taken.insert(ind, v);
            v
        } else if let Some(c) = t.strip_prefix("elif ").and_then(|c| c.strip_suffix(':')) {
            let before = taken.get(&ind).copied().flatten();
            let v = if before == Some(true) { Some(false) } else { decide(env.condition(c)).filter(|_| before.is_some()) };
            taken.insert(ind, if before == Some(true) { Some(true) } else { v });
            v
        } else if t == "else:" {
            let before = taken.get(&ind).copied().flatten();
            before.map(|b| !b)
        } else {
            taken.retain(|k, _| *k < ind);
            continue;
        };
        // The block: following lines indented deeper than this one.
        let end = lines[i + 1..]
            .iter()
            .find(|(_, l)| !l.trim().is_empty() && indent(l) <= ind)
            .map(|(s, _)| *s)
            .unwrap_or(src.len());
        out.push((*start, end, run));
    }
    out
}

pub(crate) fn is_identifier(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(f) if f.is_alphabetic() || f == '_') && c.all(|c| c.is_alphanumeric() || c == '_' || c == '.')
}

/// The text of a string literal with optional r/f/b prefixes, and whether it
/// is an f-string.
fn string_literal(e: &str) -> Option<(String, bool)> {
    let prefix_len = e.find(['"', '\'']).filter(|&i| i <= 2)?;
    let prefix = e[..prefix_len].to_ascii_lowercase();
    if !prefix.chars().all(|c| matches!(c, 'r' | 'f' | 'b' | 'u')) {
        return None;
    }
    let body = &e[prefix_len..];
    let q = body.chars().next()?;
    let triple = body.starts_with(&q.to_string().repeat(3));
    let strip = if triple { 3 } else { 1 };
    if body.len() < 2 * strip || !body.ends_with(q) {
        return None;
    }
    let inner = &body[strip..body.len() - strip];
    if inner.contains(q) && !triple && !inner.contains('\\') {
        return None; // two literals, e.g. "a" "b"
    }
    let raw = prefix.contains('r');
    let text = if raw { inner.to_string() } else { inner.replace("\\\\", "\\") };
    Some((text, prefix.contains('f')))
}

/// Split at a top-level operator, outside quotes and brackets.
/// A file name pattern as R and fs write it, a regular expression such as `\\.csv$` or
/// `^part_.*\\.rds$`, as a glob (`*.csv`, `part_*.rds`); None for one that says more than that.
fn regex_as_glob(re: &str) -> Option<String> {
    let mut r = re.replace("\\\\.", "\\.");
    let start = r.starts_with('^');
    let end = r.ends_with('$') && !r.ends_with("\\$");
    r = r.trim_start_matches('^').to_string();
    if end {
        r.pop();
    }
    let mut out = String::new();
    let mut chars = r.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some(n) if !n.is_alphanumeric() => out.push(n),
                _ => return None,
            },
            '.' if chars.peek() == Some(&'*') || chars.peek() == Some(&'+') => {
                chars.next();
                out.push('*');
            }
            '.' => out.push('?'),
            '[' | ']' | '(' | ')' | '{' | '}' | '|' | '+' | '*' | '?' | '^' | '$' => return None,
            c => out.push(c),
        }
    }
    Some(format!("{}{out}{}", if start { "" } else { "*" }, if end { "" } else { "*" }))
}

/// Where ` for ` begins a comprehension's loop in `s`, outside quotes and brackets.
fn top_level_for(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    for (i, c) in s.char_indices() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ' ' if depth == 0 && s[i..].starts_with(" for ") && i > 0 => return Some(i),
            _ => {}
        }
    }
    None
}

/// What a loop's name stands for where a call uses it: `f` in `[read_csv(f) for f in parts]`,
/// or under `for f in parts:`, is one of `parts`, when `parts` holds paths.
pub(crate) fn loop_value(src: &str, at: usize, name: &str, env: &Env, assignment: &Regex) -> Option<String> {
    static FOR: OnceLock<Regex> = OnceLock::new();
    let re = FOR.get_or_init(|| Regex::new(r"\bfor\s*\(?\s*([A-Za-z_][\w\s,]*?)\s+in\s+([A-Za-z_][\w.]*)\s*(?:\]|\)|:|\{|\bif\b|$)").unwrap());
    let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
    let line_end = src[at..].find('\n').map_or(src.len(), |i| at + i);
    let indent = |l: &str| l.len() - l.trim_start().len();
    let here = indent(&src[line_start..line_end]);
    // The call's own line (a comprehension), then the lines above it that it is indented under.
    let mut lines = vec![&src[line_start..line_end]];
    let mut deepest = here;
    for l in src[..line_start].lines().rev().take(40) {
        if l.trim().is_empty() {
            continue;
        }
        if indent(l) < deepest {
            deepest = indent(l);
            lines.push(l);
        }
        if deepest == 0 {
            break;
        }
    }
    for l in lines {
        for c in re.captures_iter(l) {
            if c[1].split(',').any(|n| n.trim() == name) {
                let iter = &c[2];
                let (mut v, _) = env.eval(iter)?;
                // A list of paths made by a comprehension is not kept as a value (it is a
                // pattern): its last assignment above, read again.
                if !v.contains('/') {
                    let assigned = assignment.captures_iter(&src[..at]).filter(|a| &a[1] == iter).last()?;
                    v = env.eval(assigned[2].trim())?.0;
                }
                return v.contains('/').then_some(v);
            }
        }
    }
    None
}

/// Most values a loop is followed over, one reference each.
const MOST_LOOP_VALUES: usize = 400;

/// The lines a call is written under: its own, then each line above it with less indent.
fn enclosing_lines(src: &str, at: usize) -> Vec<&str> {
    let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
    let line_end = src[at..].find('\n').map_or(src.len(), |i| at + i);
    let indent = |l: &str| l.len() - l.trim_start().len();
    let mut lines = vec![&src[line_start..line_end]];
    let mut deepest = indent(&src[line_start..line_end]);
    for l in src[..line_start].lines().rev().take(60) {
        if deepest == 0 {
            break;
        }
        if !l.trim().is_empty() && indent(l) < deepest {
            deepest = indent(l);
            lines.push(l);
        }
    }
    lines
}

/// The values a loop's name takes where a call uses it, when the loop goes over something known:
/// `for i in range(NCHUNK)` (NCHUNK = 32), `range(1, 5)`, a list or tuple written out, or a name
/// assigned one. None when any of it is unknown (data read at run time, say).
fn loop_values(src: &str, at: usize, name: &str, env: &Env) -> Option<Vec<String>> {
    static FOR: OnceLock<Regex> = OnceLock::new();
    let re = FOR.get_or_init(|| Regex::new(r"\bfor\s+([A-Za-z_]\w*)\s+in\s+").unwrap());
    for l in enclosing_lines(src, at) {
        for c in re.captures_iter(l) {
            if &c[1] != name {
                continue;
            }
            let rest = &l[c.get(0).unwrap().end()..];
            let iterable = if let Some(open) = rest.find(['(', '[']).filter(|&o| rest[..o].trim().chars().all(|ch| ch.is_alphanumeric() || ch == '_')) {
                let inner = super::balanced(rest, open)?;
                &rest[..open + inner.len() + 2]
            } else {
                rest.split(|ch: char| !(ch.is_alphanumeric() || ch == '_' || ch == '.')).next().unwrap_or("")
            };
            return values_of(src, at, iterable.trim(), env, 0);
        }
    }
    None
}

/// The values of a known iterable: `range(...)`, `[...]`, `(...)`, or a name assigned one above `at`.
fn values_of(src: &str, at: usize, e: &str, env: &Env, depth: u32) -> Option<Vec<String>> {
    let int = |a: &str| -> Option<i64> {
        let a = a.trim();
        a.parse::<i64>().ok().or_else(|| env.vars.get(a).and_then(|v| v.trim().parse().ok())).or_else(|| {
            let assigned = assignment_re().captures_iter(&src[..at]).filter(|m| &m[1] == a).last()?;
            assigned[2].split('#').next()?.trim().parse().ok()
        })
    };
    if let Some(args) = e.strip_prefix("range(").and_then(|r| r.strip_suffix(')')) {
        let n: Vec<i64> = super::split_args(args).iter().map(|a| int(a)).collect::<Option<_>>()?;
        let (from, to, step) = match n[..] {
            [to] => (0, to, 1),
            [from, to] => (from, to, 1),
            [from, to, step] if step != 0 => (from, to, step),
            _ => return None,
        };
        let count = if step > 0 { (to - from + step - 1) / step } else { (from - to - step - 1) / -step };
        if count <= 0 || count as usize > MOST_LOOP_VALUES {
            return None;
        }
        return Some((0..count).map(|k| (from + k * step).to_string()).collect());
    }
    if (e.starts_with('[') && e.ends_with(']')) || (e.starts_with('(') && e.ends_with(')')) {
        let items = super::split_args(&e[1..e.len() - 1]);
        let out: Vec<String> = items
            .iter()
            .filter(|i| !i.trim().is_empty())
            .map(|i| {
                let i = i.trim();
                string_literal(i).filter(|(_, unknown)| !unknown).map(|(v, _)| v).or_else(|| i.parse::<f64>().is_ok().then(|| i.to_string()))
            })
            .collect::<Option<_>>()?;
        return (!out.is_empty() && out.len() <= MOST_LOOP_VALUES).then_some(out);
    }
    if depth < 3 && is_identifier(e) {
        let assigned = assignment_re().captures_iter(&src[..at]).filter(|m| &m[1] == e).last()?;
        return values_of(src, at, assigned[2].trim().trim_end_matches(':'), env, depth + 1);
    }
    None
}

/// An f-string field's value as its format spec writes it: `{i:02d}` of 7 is `07`.
fn formatted(value: &str, spec: Option<&str>) -> String {
    let Some(spec) = spec else { return value.to_string() };
    if let (Some(width), Ok(n)) = (spec.strip_suffix('d'), value.parse::<i64>()) {
        let zero = width.starts_with('0');
        // A file name's number is padded to a few places; a width of millions is not one.
        if let Some(w) = width.trim_start_matches('0').parse::<usize>().ok().filter(|w| *w <= 64) {
            return if zero { format!("{n:0w$}") } else { format!("{n:w$}") };
        }
        return n.to_string();
    }
    value.to_string()
}

/// A path whose only unknown parts are names of loops over known values, one per value: the files
/// the loop goes through, known exactly. `expr` is the path as written, for its format specs.
fn enumerate_loops(src: &str, at: usize, expr: &str, target: &str, env: &Env) -> Option<Vec<String>> {
    let names = super::placeholders(target);
    if names.is_empty() || !target.contains('{') {
        return None;
    }
    let mut out = vec![target.to_string()];
    let mut seen = HashSet::new();
    for name in names {
        if !seen.insert(name.clone()) {
            continue;
        }
        let values = loop_values(src, at, &name, env)?;
        let spec_re = Regex::new(&format!(r"\{{\s*{}\s*(?:![rsa])?\s*:\s*([^}}]*)\}}", regex::escape(&name))).ok()?;
        let spec = spec_re.captures(expr).map(|c| c[1].to_string());
        let field = format!("{{{name}}}");
        out = out.iter().flat_map(|t| values.iter().map(|v| t.replace(&field, &formatted(v, spec.as_deref())))).collect();
        if out.len() > MOST_LOOP_VALUES {
            return None;
        }
    }
    (!out.iter().any(|t| !super::placeholders(t).is_empty())).then_some(out)
}

pub(crate) fn split_top(s: &str, op: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut cur = String::new();
    for c in s.chars() {
        if let Some(q) = quote {
            cur.push(c);
            if c == q {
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
            c if c == op && depth == 0 => out.push(std::mem::take(&mut cur).trim().to_string()),
            c => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    out
}

/// The path argument of a call: by keyword, or else by position.
pub(crate) fn path_argument(args: &[String], position: usize, keywords: &[&str]) -> Option<String> {
    for a in args {
        if let Some((k, v)) = a.split_once('=') {
            let k = k.trim();
            if keywords.contains(&k) && !v.starts_with('=') {
                return Some(v.trim().to_string());
            }
        }
    }
    args.iter().filter(|a| !is_keyword_arg(a)).nth(position).cloned()
}

fn is_keyword_arg(a: &str) -> bool {
    match a.split_once('=') {
        Some((k, v)) => is_identifier(k.trim()) && !k.contains('.') && !v.starts_with('='),
        None => false,
    }
}

fn assignment_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^[ \t]*([A-Za-z_][A-Za-z0-9_]*)[ \t]*(?::[^=\n]+)?=[ \t]*([^=\n].*)$").unwrap())
}

fn call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let names: Vec<&str> = RULES.iter().map(|r| r.name).chain(["open", "glob", "rglob", "iglob"]).chain(PATH_METHODS.iter().map(|m| m.0)).collect();
        Regex::new(&format!(r"(?:^|[^A-Za-z0-9_])({})\s*\(", names.join("|"))).unwrap()
    })
}

#[cfg(test)]
pub fn extract(src: &str) -> Vec<FileRef> {
    extract_on(src, None)
}

pub fn extract_on(src: &str, machine: Option<&super::Machine>) -> Vec<FileRef> {
    extract_in(src, machine, None, &HashMap::new())
}

/// The script's references, knowing its own path (for `__file__`) and the values of names it
/// imports from the project's modules.
pub(crate) fn extract_in(src: &str, machine: Option<&super::Machine>, file: Option<&std::path::Path>, imported: &HashMap<String, String>) -> Vec<FileRef> {
    let mut known = imported.clone();
    known.extend(argparse_defaults(src));
    let mut out = extract_flat(src, machine, file, &known);
    functions_at_calls(src, machine, file, &known, &mut out);
    out
}

/// The script read top to bottom, as one run: what it names with the values its names hold there.
fn extract_flat(src: &str, machine: Option<&super::Machine>, file: Option<&std::path::Path>, imported: &HashMap<String, String>) -> Vec<FileRef> {
    let src = super::strip_hash_comments(src);
    let mut env = Env::new(machine);
    env.vars.extend(imported.iter().map(|(k, v)| (k.clone(), v.clone())));
    if let Some(f) = file {
        env.vars.insert("__file__".into(), f.to_string_lossy().replace('\\', "/"));
    }
    let branches = branches(&src, &env);
    // Assignments are applied in order, so a later call sees earlier values.
    let mut assignments: Vec<(usize, String, String)> = assignment_re()
        .captures_iter(&src)
        .map(|c| (c.get(0).unwrap().start(), c[1].to_string(), c[2].trim().to_string()))
        .collect();
    assignments.reverse();

    let mut out = Vec::new();
    // The script's own functions: `load(...)` calling one is not numpy's.
    static DEF: OnceLock<Regex> = OnceLock::new();
    let def = DEF.get_or_init(|| Regex::new(r"(?m)^[ 	]*(?:async[ 	]+)?def[ 	]+(\w+)").unwrap());
    let own: std::collections::HashSet<&str> = def.captures_iter(&src).map(|c| c.get(1).unwrap().as_str()).collect();
    for m in call_re().captures_iter(&src) {
        let name = m.get(1).unwrap();
        if own.contains(name.as_str()) && (name.start() == 0 || src.as_bytes()[name.start() - 1] != b'.') {
            continue;
        }
        while assignments.last().is_some_and(|(at, _, _)| *at < name.start()) {
            let (at, var, expr) = assignments.pop().unwrap();
            // Assignments in a branch that does not run here are left out;
            // in one frds cannot decide, the variable becomes unknown.
            match verdict(&branches, at) {
                Some(Some(false)) => continue,
                Some(None) => {
                    env.vars.remove(&var);
                    continue;
                }
                _ => {}
            }
            if let Some((v, false)) = env.eval(&expr) {
                env.vars.insert(var, v);
            }
        }
        let open = m.get(0).unwrap().end() - 1;
        let Some(inner) = balanced(&src, open) else { continue };
        let args = split_args(inner);
        // A method of the path it is called on: `p.read_text()`, `(OUT / "x.csv").open("w")`.
        // `p.open("w")` opens the path it is called on; `gzip.open("a.csv.gz")`, `Image.open(f)` and
        // `io.open(f)` open their first argument, as the built-in does.
        let mode_first = || args.first().and_then(|a| string_literal(a.trim())).is_some_and(|(m, _)| !m.is_empty() && m.chars().all(|c| "rwaxbt+".contains(c)));
        let method = PATH_METHODS.iter().find(|m| m.0 == name.as_str()).map(|m| m.1).or_else(|| {
            (name.as_str() == "open" && name.start() > 0 && src.as_bytes()[name.start() - 1] == b'.' && (args.is_empty() || mode_first())).then(|| {
                let mode = path_argument(&args, 0, &["mode"]).unwrap_or_default();
                if mode.contains(['w', 'a', 'x']) { Access::Write } else { Access::Read }
            })
        });
        // `P.glob("*__A.csv")`, `P.rglob(...)`, `glob.glob("raw/*.csv")`: the files read, as a
        // pattern whose `*` and `?` are unknown parts, matched against the files there are.
        if matches!(name.as_str(), "glob" | "rglob" | "iglob") {
            let dotted = name.start() > 0 && src.as_bytes()[name.start() - 1] == b'.';
            let recv = if dotted { receiver_before(&src, name.start() - 1) } else { "" };
            let Some(arg) = path_argument(&args, 0, &["pattern", "pathname"]) else { continue };
            let Some((pattern, unknown)) = env.eval(&arg) else { continue };
            let target = if dotted && recv != "glob" {
                let Some((base, base_unknown)) = env.eval(recv) else { continue };
                if base_unknown && base.starts_with('{') && !base.contains(['/', '\\', '.']) {
                    continue;
                }
                format!("{}/{}", base.trim_end_matches(['/', '\\']), pattern.trim_start_matches("./"))
            } else {
                pattern
            };
            let target = target.replace("**/", "{glob}/").replace("**", "{glob}").replace(['*', '?'], "{glob}");
            let partial = unknown || target.contains("{glob}");
            out.push(FileRef { access: Access::Read, line: line_of(&src, name.start()), target, base: None, partial });
            continue;
        }
        if let Some(access) = method {
            if name.start() == 0 || src.as_bytes()[name.start() - 1] != b'.' {
                continue;
            }
            let recv = receiver_before(&src, name.start() - 1);
            let Some((target, partial)) = env.eval(recv) else { continue };
            if partial && target.starts_with('{') && !target.contains(['/', '\\', '.']) {
                continue;
            }
            let line = line_of(&src, name.start());
            if let Some(all) = partial.then(|| enumerate_loops(&src, name.start(), recv, &target, &env)).flatten() {
                out.extend(all.into_iter().map(|target| FileRef { access, line, target, base: None, partial: false }));
                continue;
            }
            out.push(FileRef { access, line, target, base: None, partial });
            continue;
        }
        let (access, arg) = if name.as_str() == "open" {
            let mode = path_argument(&args, 1, &["mode"]).unwrap_or_default();
            let access = if mode.contains(['w', 'a', 'x']) { Access::Write } else { Access::Read };
            (access, path_argument(&args, 0, &["file"]))
        } else {
            let r = RULES.iter().find(|r| r.name == name.as_str()).unwrap();
            (r.access, path_argument(&args, r.position, PATH_KEYWORDS))
        };
        let Some(arg) = arg else { continue };
        let Some((mut target, mut partial)) = env.eval(&arg) else { continue };
        // A loop's name: one of the paths it goes over.
        if partial && is_identifier(arg.trim()) && !arg.contains('.') {
            if let Some(v) = loop_value(&src, name.start(), arg.trim(), &env, assignment_re()) {
                (target, partial) = (v, true);
            }
        }
        if partial && target.starts_with('{') && !target.contains(['/', '\\', '.']) {
            continue; // a bare unknown variable tells us nothing
        }
        let line = line_of(&src, name.start());
        // A loop over known values (`for i in range(32)`): each of its files, known exactly.
        if let Some(all) = partial.then(|| enumerate_loops(&src, name.start(), &arg, &target, &env)).flatten() {
            out.extend(all.into_iter().map(|target| FileRef { access, line, target, base: None, partial: false }));
            continue;
        }
        out.push(FileRef { access, line, target, base: None, partial });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deeply nested code gives up instead of overflowing the indexer's stack.
    #[test]
    fn deep_nesting_does_not_overflow() {
        let py = format!("pd.read_csv({}'a.csv'{})", "str(".repeat(5000), ")".repeat(5000));
        let r = format!("read.csv({}'a.csv'{})", "paste0(".repeat(5000), ")".repeat(5000));
        std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || {
                extract(&py);
                crate::links::r::extract(&r);
            })
            .unwrap()
            .join()
            .unwrap();
        // Ordinary nesting still works.
        assert_eq!(extract("pd.read_csv(str(str('a.csv')))")[0].target, "a.csv");
        // The working folder, by its calls.
        assert_eq!(extract("pd.read_csv(os.path.join(os.getcwd(), 'data', 'x.csv'))")[0].target, "./data/x.csv");
        assert_eq!(extract("pd.read_csv(Path.cwd() / 'data' / 'x.csv')")[0].target, "./data/x.csv");
    }

    fn found(src: &str) -> Vec<(Access, u32, String, bool)> {
        extract(src).into_iter().map(|r| (r.access, r.line, r.target, r.partial)).collect()
    }

    #[test]
    fn pandas_reads_and_writes() {
        let src = r#"import pandas as pd
df = pd.read_csv("raw/msf.csv", parse_dates=["date"])
names = pd.read_stata('raw/names.dta')
df.to_parquet(path="clean/msf.parquet", index=False)
out = df.merge(names).to_csv(r"C:\out\merged.csv")
# pd.read_csv("commented.csv")
plt.savefig("figures/f1.pdf")
with open("notes.txt") as f: pass
with open("log.txt", "w") as f: pass
x = json.load(f)
"#;
        assert_eq!(
            found(src),
            [
                (Access::Read, 2, "raw/msf.csv".into(), false),
                (Access::Read, 3, "raw/names.dta".into(), false),
                (Access::Write, 4, "clean/msf.parquet".into(), false),
                (Access::Write, 5, r"C:\out\merged.csv".into(), false),
                (Access::Write, 7, "figures/f1.pdf".into(), false),
                (Access::Read, 8, "notes.txt".into(), false),
                (Access::Write, 9, "log.txt".into(), false),
            ]
        );
    }

    #[test]
    fn expands_variables_and_joins() {
        let src = r#"
DATA = "data"
RAW = os.path.join(DATA, "raw")
CLEAN = Path(DATA) / "clean"
year = 2020
a = pd.read_csv(os.path.join(RAW, "msf.csv"))
b = pd.read_parquet(CLEAN / "msf.parquet")
c = pd.read_csv(f"{RAW}/crsp_{year}.csv")
d = pd.read_csv(f"{RAW}/crsp_{yr}.csv")
e = pd.read_csv(RAW + "/x.csv")
"#;
        assert_eq!(
            found(src),
            [
                (Access::Read, 6, "data/raw/msf.csv".into(), false),
                (Access::Read, 7, "data/clean/msf.parquet".into(), false),
                (Access::Read, 8, "data/raw/crsp_2020.csv".into(), false),
                (Access::Read, 9, "data/raw/crsp_{yr}.csv".into(), true),
                (Access::Read, 10, "data/raw/x.csv".into(), false),
            ]
        );
    }

    #[test]
    fn later_assignments_win() {
        let src = "f = 'a.csv'\npd.read_csv(f)\nf = 'b.csv'\npd.read_csv(f)\n";
        let got: Vec<_> = found(src).into_iter().map(|x| x.2).collect();
        assert_eq!(got, ["a.csv", "b.csv"]);
    }

    #[test]
    fn paths_relative_to_the_script_and_their_methods() {
        let src = r#"
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = ROOT / "results"
DATA = ROOT.joinpath("data", "raw")
pd.read_csv(DATA / "a.csv")
(OUT / "t1.tex").write_text(table)
(OUT / "log.txt").open("w")
cfg = (ROOT / "config.json").read_text()
pd.read_csv(os.path.join(HERE, "b.csv"))
pd.read_csv("{}/c_{}.csv".format(DATA, 2020))
pd.read_csv("%s/d.csv" % DATA)
pd.read_csv(f"{os.environ['HOME_DIR']}/e.csv")
pd.read_csv(f"{DATA}/chunk_{i:03d}.csv")
pd.read_csv((DATA / "f.csv").with_suffix(".parquet"))
"#;
        let got: Vec<(Access, String, bool)> = extract_in(src, None, Some(std::path::Path::new("/p/code/run.py")), &HashMap::new())
            .into_iter()
            .map(|r| (r.access, r.target, r.partial))
            .collect();
        assert_eq!(
            got,
            [
                (Access::Read, "/p/data/raw/a.csv".to_string(), false),
                (Access::Write, "/p/results/t1.tex".to_string(), false),
                (Access::Write, "/p/results/log.txt".to_string(), false),
                (Access::Read, "/p/config.json".to_string(), false),
                (Access::Read, "/p/code/b.csv".to_string(), false),
                (Access::Read, "/p/data/raw/c_2020.csv".to_string(), false),
                (Access::Read, "/p/data/raw/d.csv".to_string(), false),
                (Access::Read, "{HOME_DIR}/e.csv".to_string(), true),
                (Access::Read, "/p/data/raw/chunk_{i}.csv".to_string(), true),
                (Access::Read, "/p/data/raw/f.parquet".to_string(), false),
            ]
        );
    }

    #[test]
    fn modules_give_their_names() {
        let config = "from pathlib import Path\nROOT = Path(__file__).parent\nDATA = ROOT / 'data'\ndef f():\n    DATA = 'no'\n";
        let vars = module_vars(config, None, Some(std::path::Path::new("/p/config.py")), &HashMap::new());
        assert_eq!(vars.get("DATA").map(String::as_str), Some("/p/data"));
        let imps = imports("from config import DATA as D, ROOT\nimport paths as p\nfrom .x import *\n");
        assert_eq!(imps[0].names, [("DATA".to_string(), "D".to_string()), ("ROOT".to_string(), "ROOT".to_string())]);
        assert_eq!(imps[1].alias.as_deref(), Some("p"));
        assert!(imps[2].star && imps[2].level == 1);
    }

    #[test]
    fn ignores_unknown_bare_variables() {
        assert!(found("df = pd.read_csv(path)\n").is_empty());
    }
}

/// One import: `from <dots><module> import a as b, c` or `import <module> as y`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Import {
    pub module: String,
    /// The dots before a relative module: 1 for `.paths`.
    pub level: usize,
    /// Names taken, with the name each is known by here.
    pub names: Vec<(String, String)>,
    pub star: bool,
    /// For `import x as y`, the name the module is known by: `y` (or `x`).
    pub alias: Option<String>,
}

fn import_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^[ \t]*(?:from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n]+)|import[ \t]+([^\n]+))").unwrap())
}

/// The imports of a script, in order.
pub(crate) fn imports(src: &str) -> Vec<Import> {
    let src = super::strip_hash_comments(src);
    let mut out = Vec::new();
    for c in import_re().captures_iter(&src) {
        if let Some(what) = c.get(3) {
            let level = c.get(1).map_or(0, |m| m.len());
            let module = c.get(2).map_or("", |m| m.as_str()).to_string();
            let list = what.as_str().trim().trim_start_matches('(').trim_end_matches(')');
            let mut imp = Import { module, level, names: vec![], star: false, alias: None };
            for item in list.split(',').map(str::trim).filter(|i| !i.is_empty()) {
                if item == "*" {
                    imp.star = true;
                } else if let Some((n, a)) = item.split_once(" as ") {
                    imp.names.push((n.trim().to_string(), a.trim().to_string()));
                } else {
                    imp.names.push((item.to_string(), item.to_string()));
                }
            }
            out.push(imp);
        } else if let Some(list) = c.get(4) {
            for item in list.as_str().split(',').map(str::trim).filter(|i| !i.is_empty()) {
                let (module, alias) = match item.split_once(" as ") {
                    Some((m, a)) => (m.trim().to_string(), a.trim().to_string()),
                    None => (item.to_string(), item.to_string()),
                };
                out.push(Import { module, level: 0, names: vec![], star: false, alias: Some(alias) });
            }
        }
    }
    out
}

/// The values a module's top-level names hold once it has run, as far as frds can tell: what a
/// script importing it sees.
pub(crate) fn module_vars(src: &str, machine: Option<&super::Machine>, file: Option<&std::path::Path>, imported: &HashMap<String, String>) -> HashMap<String, String> {
    let src = super::strip_hash_comments(src);
    let mut env = Env::new(machine);
    env.vars.extend(imported.iter().map(|(k, v)| (k.clone(), v.clone())));
    if let Some(f) = file {
        env.vars.insert("__file__".into(), f.to_string_lossy().replace('\\', "/"));
    }
    let branches = branches(&src, &env);
    for c in assignment_re().captures_iter(&src) {
        let at = c.get(0).unwrap().start();
        // Only the module's own names: not those inside functions and classes.
        if src[at..].starts_with([' ', '\t']) && !branches.iter().any(|(s, e, _)| (*s..*e).contains(&at)) {
            continue;
        }
        let (var, expr) = (c[1].to_string(), c[2].trim().to_string());
        match verdict(&branches, at) {
            Some(Some(false)) => continue,
            Some(None) => {
                env.vars.remove(&var);
                continue;
            }
            _ => {}
        }
        match env.eval(&expr) {
            Some((v, false)) => {
                env.vars.insert(var, v);
            }
            _ => {
                env.vars.remove(&var);
            }
        }
    }
    env.vars.remove("__file__");
    env.vars
}

#[cfg(test)]
mod open_tests {
    use super::*;

    #[test]
    fn module_open_and_path_open() {
        let src = "import gzip, io\nfrom PIL import Image\nfrom pathlib import Path\nOUT = Path('out')\ngzip.open('raw/a.csv.gz')\nImage.open('fig/f.png')\nio.open('notes.txt', 'w')\n(OUT / 'log.txt').open('w')\nOUT.joinpath('x.txt').open()\n";
        let got: Vec<(Access, String)> = extract(src).into_iter().map(|r| (r.access, r.target)).collect();
        assert_eq!(
            got,
            [
                (Access::Read, "raw/a.csv.gz".to_string()),
                (Access::Read, "fig/f.png".to_string()),
                (Access::Write, "notes.txt".to_string()),
                (Access::Write, "out/log.txt".to_string()),
                (Access::Read, "out/x.txt".to_string()),
            ]
        );
    }
}


/// `parser.add_argument("--data", default="raw/x.csv")` read by `args = parser.parse_args()`:
/// `args.data` holds its default when the script is run without it.
fn argparse_defaults(src: &str) -> HashMap<String, String> {
    static ADD: OnceLock<Regex> = OnceLock::new();
    let add = ADD.get_or_init(|| Regex::new(r"\.add_argument\s*\(").unwrap());
    static PARSED: OnceLock<Regex> = OnceLock::new();
    let parsed = PARSED.get_or_init(|| Regex::new(r"(?m)^[ \t]*(\w+)\s*=\s*[\w.]*parse(?:_known)?_args\s*\(").unwrap());
    let holders: Vec<String> = parsed.captures_iter(src).map(|c| c[1].to_string()).collect();
    let env = Env::new(None);
    let mut out = HashMap::new();
    for m in add.find_iter(src) {
        let Some(inner) = balanced(src, m.end() - 1) else { continue };
        let args = split_args(inner);
        let Some(default) = args.iter().find_map(|a| a.split_once('=').filter(|(k, _)| k.trim() == "default").map(|(_, v)| v.trim().to_string())) else { continue };
        let Some((value, false)) = env.eval(&default) else { continue };
        // dest=, else the long option's name, else the first.
        let names: Vec<String> = args.iter().filter_map(|a| string_literal(a.trim()).map(|(s, _)| s)).collect();
        let dest = args
            .iter()
            .find_map(|a| a.split_once('=').filter(|(k, _)| k.trim() == "dest").and_then(|(_, v)| string_literal(v.trim()).map(|(s, _)| s)))
            .or_else(|| names.iter().find(|n| n.starts_with("--")).or(names.first()).map(|n| n.trim_start_matches('-').replace('-', "_")));
        let Some(dest) = dest else { continue };
        for h in &holders {
            out.insert(format!("{h}.{dest}"), value.clone());
        }
    }
    out
}

/// A function defined in the script: its name, parameters (with defaults), and its body's text
/// and first line.
struct Function {
    name: String,
    params: Vec<(String, Option<String>)>,
    /// Whether it is a method, whose first parameter is the object it is called on.
    method: bool,
    def_line: u32,
    body: String,
    body_line: u32,
}

fn functions(src: &str) -> Vec<Function> {
    static DEF: OnceLock<Regex> = OnceLock::new();
    let def = DEF.get_or_init(|| Regex::new(r"(?m)^([ \t]*)(?:async[ \t]+)?def[ \t]+(\w+)[ \t]*\(").unwrap());
    let mut out = Vec::new();
    for c in def.captures_iter(src) {
        let indent = c[1].len();
        let open = c.get(0).unwrap().end() - 1;
        let Some(sig) = balanced(src, open) else { continue };
        let params: Vec<(String, Option<String>)> = split_args(sig)
            .into_iter()
            .filter(|p| !p.starts_with('*') && !p.is_empty() && p != "/")
            .map(|p| {
                let (head, default) = match p.split_once('=') {
                    Some((h, d)) => (h.to_string(), Some(d.trim().to_string())),
                    None => (p.clone(), None),
                };
                (head.split(':').next().unwrap_or("").trim().to_string(), default)
            })
            .collect();
        // The body: the lines after the signature's colon, indented deeper than `def`.
        let after = open + sig.len() + 2;
        let Some(colon) = src[after..].find(':').map(|i| after + i) else { continue };
        let Some(nl) = src[colon..].find('\n').map(|i| colon + i + 1) else { continue };
        let mut end = nl;
        for line in src[nl..].split_inclusive('\n') {
            let t = line.trim();
            if !t.is_empty() && line.len() - line.trim_start().len() <= indent {
                break;
            }
            end += line.len();
        }
        let method = params.first().is_some_and(|p| p.0 == "self" || p.0 == "cls");
        out.push(Function {
            name: c[2].to_string(),
            params,
            method,
            def_line: line_of(src, c.get(0).unwrap().start()),
            body: src[nl..end].to_string(),
            body_line: line_of(src, nl),
        });
    }
    out
}

/// Calls of a function at most, each read through its body with the call's values.
const MOST_CALLS: usize = 20;

/// What a function reads and writes, read again for each place it is called with the values it
/// is called with (`def load(path): return pd.read_csv(path)` and `load("raw/x.csv")`), or with
/// its defaults; a path named in it is then known where it was not.
fn functions_at_calls(src: &str, machine: Option<&super::Machine>, file: Option<&std::path::Path>, known: &HashMap<String, String>, out: &mut Vec<FileRef>) {
    let clean = super::strip_hash_comments(src);
    let fns = functions(&clean);
    if fns.is_empty() {
        return;
    }
    let mut base = module_vars(src, machine, file, known);
    base.extend(known.iter().map(|(k, v)| (k.clone(), v.clone())));
    let env = {
        let mut e = Env::new(machine);
        e.vars = base.clone();
        if let Some(f) = file {
            e.vars.insert("__file__".into(), f.to_string_lossy().replace('\\', "/"));
        }
        e
    };
    for func in &fns {
        if func.params.is_empty() || !call_re().is_match(&func.body) {
            continue;
        }
        let call = Regex::new(&format!(r"(?:^|[^A-Za-z0-9_])({})\s*\(", regex::escape(&func.name))).unwrap();
        let mut bindings: Vec<HashMap<String, String>> = Vec::new();
        for m in call.captures_iter(&clean).take(MOST_CALLS * 4) {
            let at = m.get(1).unwrap().start();
            if line_of(&clean, at) == func.def_line {
                continue;
            }
            let Some(inner) = balanced(&clean, m.get(0).unwrap().end() - 1) else { continue };
            let args = split_args(inner);
            let mut bound: HashMap<String, String> = HashMap::new();
            let positional: Vec<&String> = args.iter().filter(|a| !is_keyword_arg(a)).collect();
            let skip = usize::from(func.method && clean[..at].ends_with('.'));
            for (k, (name, default)) in func.params.iter().enumerate() {
                let given = args
                    .iter()
                    .find_map(|a| a.split_once('=').filter(|(n, _)| is_keyword_arg(a) && n.trim() == name).map(|(_, v)| v.trim().to_string()))
                    .or_else(|| k.checked_sub(skip).and_then(|i| positional.get(i)).map(|s| s.to_string()))
                    .or_else(|| default.clone());
                if let Some((v, false)) = given.as_deref().and_then(|g| env.eval(g)) {
                    bound.insert(name.clone(), v);
                }
            }
            if !bound.is_empty() && !bindings.contains(&bound) {
                bindings.push(bound);
            }
            if bindings.len() >= MOST_CALLS {
                break;
            }
        }
        // Never called here (a library's function): its defaults, if any.
        if bindings.is_empty() {
            let d: HashMap<String, String> = func.params.iter().filter_map(|(n, d)| d.as_deref().and_then(|d| env.eval(d)).filter(|(_, p)| !p).map(|(v, _)| (n.clone(), v))).collect();
            if !d.is_empty() {
                bindings.push(d);
            }
        }
        if bindings.is_empty() {
            continue;
        }
        let lines = func.body_line..func.body_line + func.body.lines().count() as u32;
        let mut found: Vec<FileRef> = Vec::new();
        for b in bindings {
            let mut vars = base.clone();
            vars.extend(b);
            for mut r in extract_flat(&func.body, machine, file, &vars) {
                r.line += func.body_line - 1;
                found.push(r);
            }
        }
        // In the body, a reference known at some call replaces what was not known there. A
        // glob's pattern (`parts/{glob}__A.csv`) is as known as it gets, not waiting on a call.
        let unknown = |r: &FileRef| r.partial && super::placeholders(&r.target).iter().any(|n| n != "glob");
        let solved: std::collections::HashSet<u32> = found.iter().filter(|r| !unknown(r)).map(|r| r.line).collect();
        out.retain(|r| !(lines.contains(&r.line) && (solved.contains(&r.line) || unknown(r))));
        for r in found {
            if (!unknown(&r) || !solved.contains(&r.line)) && !out.iter().any(|o| o.line == r.line && o.target == r.target && o.access == r.access) {
                out.push(r);
            }
        }
    }
    out.sort_by_key(|r| r.line);
}

#[cfg(test)]
mod function_tests {
    use super::*;

    #[test]
    fn functions_read_at_their_calls() {
        let src = r#"
import argparse
from pathlib import Path
DATA = Path("data")

def load(name, folder=DATA):
    return pd.read_csv(folder / f"{name}.csv")

def save(df, path):
    df.to_parquet(path)

class Store:
    def read(self, table):
        return pd.read_parquet(f"warehouse/{table}.parquet")

msf = load("msf")
ff = load("ff5", folder=Path("other"))
save(msf, "clean/msf.parquet")
Store().read("funda")

p = argparse.ArgumentParser()
p.add_argument("--out-dir", default="results")
args = p.parse_args()
pd.DataFrame().to_csv(f"{args.out_dir}/summary.csv")
"#;
        let mut got: Vec<(Access, String, bool)> = extract(src).into_iter().map(|r| (r.access, r.target, r.partial)).collect();
        got.sort_by(|a, b| a.1.cmp(&b.1));
        assert_eq!(
            got,
            [
                (Access::Write, "clean/msf.parquet".to_string(), false),
                (Access::Read, "data/msf.csv".to_string(), false),
                (Access::Read, "other/ff5.csv".to_string(), false),
                (Access::Write, "results/summary.csv".to_string(), false),
                (Access::Read, "warehouse/funda.parquet".to_string(), false),
            ]
        );
    }
}


#[cfg(test)]
mod glob_tests {
    use super::*;

    #[test]
    fn globs_are_read_as_patterns() {
        let src = "import glob\nfrom pathlib import Path\nANN = Path('data/ann')\nPARTS = Path('clean') / 'parts'\n\
                   for f in ANN.glob('*/listing.csv'):\n    pass\nany(PARTS.glob('*__A.csv'))\nfiles = glob.glob('raw/crsp_*.csv')\nfor p in PARTS.rglob('*.parquet'):\n    pass\n";
        let got: Vec<(Access, String, bool)> = extract(src).into_iter().map(|r| (r.access, r.target, r.partial)).collect();
        for want in ["data/ann/{glob}/listing.csv", "clean/parts/{glob}__A.csv", "raw/crsp_{glob}.csv", "clean/parts/{glob}.parquet"] {
            assert!(got.contains(&(Access::Read, want.to_string(), true)), "{want} in {got:?}");
        }
    }

    /// A loop over known values reads known files: each one, exactly, as its f-string writes it.
    #[test]
    fn loops_over_known_values_name_each_file() {
        let src = "from pathlib import Path\nimport numpy as np\nFULL = Path('clean')\nNCHUNK = 3\n\ndef go():\n    parts = [np.load(FULL / 'intervals' / f'part_{i:02d}.npz') for i in range(NCHUNK)]\n";
        let got: Vec<(String, bool)> = extract(src).into_iter().map(|r| (r.target, r.partial)).collect();
        assert_eq!(got, [("clean/intervals/part_00.npz".to_string(), false), ("clean/intervals/part_01.npz".to_string(), false), ("clean/intervals/part_02.npz".to_string(), false)]);
        let src = "import pandas as pd\nYEARS = [2001, 2002]\nfor y in YEARS:\n    for k in ('a', 'b'):\n        pd.read_csv(f'raw/{k}_{y}.csv')\n";
        let mut got: Vec<String> = extract(src).into_iter().filter(|r| !r.partial).map(|r| r.target).collect();
        got.sort();
        assert_eq!(got, ["raw/a_2001.csv", "raw/a_2002.csv", "raw/b_2001.csv", "raw/b_2002.csv"]);
        let src = "import pandas as pd\nfor y in range(1990, 2000, 5):\n    pd.read_csv(f'raw/y{y}.csv')\n";
        let got: Vec<String> = extract(src).into_iter().map(|r| r.target).collect();
        assert_eq!(got, ["raw/y1990.csv", "raw/y1995.csv"]);
        // Over values known only when it runs: left as before, unknown.
        let src = "import pandas as pd\ncodes = pd.read_csv('codes.csv').code\nfor c in codes:\n    pd.read_csv(f'raw/{c}/listing.csv')\n";
        assert!(extract(src).iter().any(|r| r.partial && r.target.contains("{c}")), "{:?}", extract(src));
    }

    /// Paths made in a comprehension and read in another, as part files joined together are.
    #[test]
    fn paths_listed_in_a_comprehension_and_read_in_a_loop() {
        let src = "from pathlib import Path
CLEAN = Path('clean')
partdir = CLEAN / 'parts'
for k in OUTS:
    parts = [partdir / f\"{c}__{k}.csv\" for c in codes]
    frames = [pd.read_csv(f, dtype=str) for f in parts if f.exists()]
for p in parts:
    pd.read_parquet(p)
";
        let got: Vec<(u32, String)> = extract(src).into_iter().map(|r| (r.line, r.target)).collect();
        assert!(got.contains(&(6, "clean/parts/{c}__{k}.csv".to_string())), "{got:?}");
        assert!(got.contains(&(8, "clean/parts/{c}__{k}.csv".to_string())), "{got:?}");
    }

    /// In a function, beside a file worked out on the same line: the pattern is kept.
    #[test]
    fn a_glob_beside_a_known_file_in_a_function_is_kept() {
        let src = "from pathlib import Path
CLEAN = Path('clean')

def run(workers=4):
    partdir = CLEAN / 'parts'
    stamp = partdir / '_version.txt'
    if any(partdir.glob('*__A.csv')) and stamp.read_text() != 'v':
        raise SystemExit(1)

run()
";
        let got: Vec<String> = extract(src).into_iter().map(|r| r.target).collect();
        assert!(got.contains(&"clean/parts/{glob}__A.csv".to_string()) && got.contains(&"clean/parts/_version.txt".to_string()), "{got:?}");
    }
}

