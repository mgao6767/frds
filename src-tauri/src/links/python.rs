//! Pattern rules for Python scripts and notebooks.

use std::collections::HashMap;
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

    /// Whether a condition such as `getpass.getuser() == "adrian"` holds on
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

    fn eval_inner(&self, expr: &str) -> Option<(String, bool)> {
        let e = expr.trim();
        if e.is_empty() {
            return None;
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
                // `os.path.join` -> `join`, but R's `file.path` keeps its name.
                let short = if func.ends_with("file.path") { "file.path" } else { func.rsplit('.').next().unwrap_or(func) };
                return match short {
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
        if is_identifier(e) {
            return Some(match self.vars.get(e) {
                Some(v) => (v.clone(), false),
                None => (format!("{{{e}}}"), true),
            });
        }
        None
    }

    /// Fill `{name}` fields of an f-string.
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
            let name = rest[open + 1..open + close].trim();
            match self.vars.get(name) {
                Some(v) => out.push_str(v),
                None => {
                    partial = true;
                    out.push_str(&format!("{{{name}}}"));
                }
            }
            rest = &rest[open + close + 1..];
        }
        out.push_str(rest);
        (out, partial)
    }
}

fn subscript_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"^(os\.environ|ENV|Sys\.info\(\))\[\[?\s*["'](\w+)["']\s*\]\]?$"#).unwrap())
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
            let v = env.condition(c);
            taken.insert(ind, v);
            v
        } else if let Some(c) = t.strip_prefix("elif ").and_then(|c| c.strip_suffix(':')) {
            let before = taken.get(&ind).copied().flatten();
            let v = if before == Some(true) { Some(false) } else { env.condition(c).filter(|_| before.is_some()) };
            taken.insert(ind, if before == Some(true) { Some(true) } else { v });
            v
        } else if t == "else:" {
            let before = taken.get(&ind).copied().flatten();
            before.map(|b| !b)
        } else {
            taken.retain(|k, _| *k < ind);
            continue;
        };
        if run != Some(true) {
            // The block: following lines indented deeper than this one.
            let end = lines[i + 1..]
                .iter()
                .find(|(_, l)| !l.trim().is_empty() && indent(l) <= ind)
                .map(|(s, _)| *s)
                .unwrap_or(src.len());
            out.push((*start, end, run));
        }
    }
    out
}

fn is_identifier(s: &str) -> bool {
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
        let names: Vec<&str> = RULES.iter().map(|r| r.name).chain(["open"]).collect();
        Regex::new(&format!(r"(?:^|[^A-Za-z0-9_])({})\s*\(", names.join("|"))).unwrap()
    })
}

/// Remove `#` comments, keeping string contents and line numbers.
fn strip_comments(src: &str) -> String {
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

#[cfg(test)]
pub fn extract(src: &str) -> Vec<FileRef> {
    extract_on(src, None)
}

pub fn extract_on(src: &str, machine: Option<&super::Machine>) -> Vec<FileRef> {
    let src = strip_comments(src);
    let mut env = Env::new(machine);
    let branches = branches(&src, &env);
    // Assignments are applied in order, so a later call sees earlier values.
    let mut assignments: Vec<(usize, String, String)> = assignment_re()
        .captures_iter(&src)
        .map(|c| (c.get(0).unwrap().start(), c[1].to_string(), c[2].trim().to_string()))
        .collect();
    assignments.reverse();

    let mut out = Vec::new();
    for m in call_re().captures_iter(&src) {
        let name = m.get(1).unwrap();
        while assignments.last().is_some_and(|(at, _, _)| *at < name.start()) {
            let (at, var, expr) = assignments.pop().unwrap();
            // Assignments in a branch that does not run here are left out;
            // in one frds cannot decide, the variable becomes unknown.
            let mut inside = branches.iter().filter(|(s, e, _)| (*s..*e).contains(&at));
            match inside.next().map(|b| b.2) {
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
        let (access, arg) = if name.as_str() == "open" {
            let mode = path_argument(&args, 1, &["mode"]).unwrap_or_default();
            let access = if mode.contains(['w', 'a', 'x']) { Access::Write } else { Access::Read };
            (access, path_argument(&args, 0, &["file"]))
        } else {
            let r = RULES.iter().find(|r| r.name == name.as_str()).unwrap();
            (r.access, path_argument(&args, r.position, PATH_KEYWORDS))
        };
        let Some(arg) = arg else { continue };
        let Some((target, partial)) = env.eval(&arg) else { continue };
        if partial && target.starts_with('{') && !target.contains(['/', '\\', '.']) {
            continue; // a bare unknown variable tells us nothing
        }
        out.push(FileRef { access, line: line_of(&src, name.start()), target, base: None, partial });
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
                (Access::Read, 8, "data/raw/crsp_{year}.csv".into(), true),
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
    fn ignores_unknown_bare_variables() {
        assert!(found("df = pd.read_csv(path)\n").is_empty());
    }
}
