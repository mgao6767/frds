//! SAS programs: the datasets and files they read and write.
//!
//! A dataset is named `lib.member`, where `libname lib "folder"` says which
//! folder; its file is `folder/member.sas7bdat`. One-level names are in the
//! WORK library, gone when SAS stops, and are left out. Macro variables set
//! with `%let` are expanded (`&root.`); those not known are kept as `{name}`,
//! as other languages' variables are.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::{Access, FileRef};

/// Programs included within one another at most.
const MOST_DEPTH: usize = 12;

/// Libraries that are not the project's files.
const SYSTEM_LIBS: &[&str] = &["work", "sashelp", "sasuser", "maps", "mapsgfk", "mapssas", "user", "dictionary"];

/// A program's statements, each with the line it starts on: comments removed, split at `;`
/// outside quotes.
fn statements(src: &str) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut start: Option<u32> = None;
    let mut line = 1u32;
    let mut quote: Option<char> = None;
    let mut chars = src.chars().peekable();
    // Whether the statement so far is only blanks: `*` there starts a comment statement.
    while let Some(c) = chars.next() {
        if c == '\n' {
            line += 1;
        }
        if let Some(q) = quote {
            cur.push(c);
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut prev = ' ';
                for d in chars.by_ref() {
                    if d == '\n' {
                        line += 1;
                    }
                    if prev == '*' && d == '/' {
                        break;
                    }
                    prev = d;
                }
                cur.push(' ');
            }
            '*' if cur.trim().is_empty() || cur.trim() == "%" => {
                // `* comment;` and `%* comment;`
                for d in chars.by_ref() {
                    if d == '\n' {
                        line += 1;
                    }
                    if d == ';' {
                        break;
                    }
                }
                cur.clear();
                start = None;
            }
            '"' | '\'' => {
                quote = Some(c);
                start.get_or_insert(line);
                cur.push(c);
            }
            ';' => {
                let s = cur.trim().to_string();
                if !s.is_empty() {
                    out.push((start.unwrap_or(line), s));
                }
                cur.clear();
                start = None;
            }
            c => {
                if !c.is_whitespace() {
                    start.get_or_insert(line);
                }
                cur.push(c);
            }
        }
    }
    let s = cur.trim().to_string();
    if !s.is_empty() {
        out.push((start.unwrap_or(line), s));
    }
    out
}

/// Split into words, keeping quoted strings and parenthesized groups whole and `=` a word of its own.
fn words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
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
            '(' => {
                depth += 1;
                cur.push(c);
            }
            ')' => {
                depth -= 1;
                cur.push(c);
            }
            '=' if depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                out.push("=".into());
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn macro_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"&+(\w+)\.?").unwrap())
}

struct Program<'a> {
    macros: HashMap<String, String>,
    libs: HashMap<String, String>,
    filerefs: HashMap<String, String>,
    out: super::Located,
    /// The program being read, and those including it.
    stack: Vec<PathBuf>,
    /// Another program `%include` names, read from the project: its path and text.
    include: Option<super::Loader<'a>>,
}

impl Program<'_> {
    /// Macro variables in `s` put in; unknown ones kept as `{name}`.
    fn expand(&self, s: &str) -> (String, bool) {
        let mut partial = false;
        let mut s = s.to_string();
        for _ in 0..8 {
            if !s.contains('&') {
                break;
            }
            let next = macro_re()
                .replace_all(&s, |c: &regex::Captures| match self.macros.get(&c[1].to_lowercase()) {
                    Some(v) => v.clone(),
                    None => {
                        partial = true;
                        format!("{{{}}}", &c[1])
                    }
                })
                .into_owned();
            if next == s {
                break;
            }
            s = next;
        }
        (s, partial)
    }

    /// A word naming a file: a quoted path (macros expanded), or a fileref.
    fn file(&self, w: &str) -> Option<(String, bool)> {
        let t = w.trim();
        if let Some(q) = t.chars().next().filter(|c| *c == '"' || *c == '\'') {
            // To the closing quote: what follows it (a letter typed by mistake) is not the path.
            let inner = t[1..].split(q).next().unwrap_or_default();
            // Macros resolve in double quotes only.
            return Some(if t.starts_with('"') { self.expand(inner) } else { (inner.to_string(), false) });
        }
        self.filerefs.get(&t.to_lowercase()).map(|p| (p.clone(), false))
    }

    /// A word naming a dataset: `lib.member` in a library's folder, a quoted path, or None for a
    /// one-level (WORK) name. Options in brackets after it are left out.
    fn dataset(&self, w: &str) -> Option<(String, bool)> {
        let t = w.split('(').next().unwrap_or(w).trim();
        if t.starts_with('"') || t.starts_with('\'') {
            return self.file(t);
        }
        let (t, partial) = self.expand(t);
        let (lib, member) = t.split_once('.')?;
        let (lib, member) = (lib.trim(), member.trim());
        // SAS names start with a letter or `_`: `1.8` is a number.
        let name_start = |x: &str| x.starts_with(|c: char| c.is_alphabetic() || c == '_' || c == '{');
        if !name_start(lib) || !name_start(member) {
            return None;
        }
        if lib.is_empty() || member.is_empty() || SYSTEM_LIBS.contains(&lib.to_lowercase().as_str()) || member.contains(['.', '/', '\\']) {
            return None;
        }
        if !member.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '{' || c == '}') {
            return None;
        }
        let member = member.to_lowercase();
        Some(match self.libs.get(&lib.to_lowercase()) {
            Some(folder) => (super::join_parts(&[folder.clone(), format!("{member}.sas7bdat")]), partial),
            // A library not set here (`&lib..y`, or one set elsewhere): its folder is not known.
            None if lib.starts_with('{') => (format!("{lib}/{member}.sas7bdat"), true),
            None => (format!("{{{lib}}}/{member}.sas7bdat"), true),
        })
    }

    fn push(&mut self, access: Access, line: u32, v: Option<(String, bool)>) {
        if let Some((target, partial)) = v {
            if !target.trim().is_empty() {
                let at = self.stack.last().cloned().unwrap_or_default();
                self.out.push((at, FileRef { access, line, target, base: None, partial }));
            }
        }
    }

    /// A library's folder: the first quoted path after its name, or a macro holding one (`libname x &dir;`).
    fn library(&self, ws: &[String]) -> Option<String> {
        if let Some(path) = ws.iter().find(|w| w.starts_with(['"', '\''])).and_then(|w| self.file(w)) {
            return Some(path.0);
        }
        let w = ws.first().filter(|w| w.starts_with('&'))?;
        let (v, partial) = self.expand(w);
        (!partial).then_some(v)
    }
}

pub fn extract(src: &str) -> Vec<FileRef> {
    let mut p = Program { macros: HashMap::new(), libs: HashMap::new(), filerefs: HashMap::new(), out: Vec::new(), stack: vec![PathBuf::new()], include: None };
    run(&mut p, src);
    p.out.into_iter().map(|(_, r)| r).collect()
}

/// A program read as part of a project: the programs it `%include`s are read in turn, sharing its
/// macro variables and libraries. Each reference comes with the program it is in; also the
/// libraries and macro variables it set, with their values.
/// What a program run as part of a project found: its references, and the libraries and macro
/// variables it set.
pub(crate) struct Ran {
    pub refs: super::Located,
    pub libs: HashMap<String, String>,
    pub macros: HashMap<String, String>,
}

pub(crate) fn run_project(path: &Path, src: &str, include: super::Loader) -> Ran {
    let mut p = Program { macros: HashMap::new(), libs: HashMap::new(), filerefs: HashMap::new(), out: Vec::new(), stack: vec![path.to_path_buf()], include: Some(include) };
    run(&mut p, src);
    Ran { refs: p.out, libs: p.libs, macros: p.macros }
}

/// A reference's unknown libraries and macro variables (`{name}`), filled with those given.
pub(crate) fn fill(target: &str, known: &HashMap<String, String>) -> (String, bool) {
    let mut partial = false;
    let out = super::placeholder_re()
        .replace_all(target, |c: &regex::Captures| {
            let name = (1..=4).find_map(|i| c.get(i)).map(|m| m.as_str().to_lowercase()).unwrap_or_default();
            match known.get(&name) {
                Some(v) => v.clone(),
                None => {
                    partial = true;
                    c[0].to_string()
                }
            }
        })
        .into_owned();
    (out, partial)
}

fn run(p: &mut Program, src: &str) {
    let mut in_sql = false;
    for (line, stmt) in statements(src) {
        let ws = words(&stmt);
        let Some(first) = ws.first().map(|w| w.to_lowercase()) else { continue };
        match first.as_str() {
            "%let" => {
                // %let name = value
                let body = stmt[4..].trim();
                if let Some((name, value)) = body.split_once('=') {
                    let (v, _) = p.expand(value.trim());
                    p.macros.insert(name.trim().to_lowercase(), v.trim().to_string());
                }
            }
            "libname" if ws.len() >= 3 => {
                let lib = ws[1].to_lowercase();
                // `libname x clear`, `libname x list`, or an engine before the path.
                if let Some(path) = p.library(&ws[2..]) {
                    p.libs.insert(lib, path);
                }
            }
            "filename" if ws.len() >= 3 => {
                let fref = ws[1].to_lowercase();
                if let Some((path, _)) = ws[2..].iter().find_map(|w| p.file(w).filter(|_| w.starts_with(['"', '\'']))) {
                    p.filerefs.insert(fref, path);
                }
            }
            "%include" | "%inc" => {
                for w in ws[1..].iter().take_while(|w| *w != "/") {
                    let v = p.file(w);
                    p.push(Access::Read, line, v.clone());
                    let (Some((target, false)), Some(include)) = (v, p.include) else { continue };
                    if p.stack.len() >= MOST_DEPTH {
                        continue;
                    }
                    let from = p.stack.last().cloned().unwrap_or_default();
                    let Some((path, text)) = include(&target, &from) else { continue };
                    if p.stack.iter().any(|s| super::same_path(s, &path)) {
                        continue;
                    }
                    p.stack.push(path);
                    run(p, &text);
                    p.stack.pop();
                }
            }
            "data" => {
                for w in ws[1..].iter().take_while(|w| *w != "/") {
                    let v = p.dataset(w);
                    p.push(Access::Write, line, v);
                }
            }
            "set" | "merge" | "update" | "modify" => {
                let mut i = 1;
                while i < ws.len() {
                    if ws.get(i + 1).map(String::as_str) == Some("=") {
                        i += 3; // end=last, nobs=n
                        continue;
                    }
                    let v = p.dataset(&ws[i]);
                    p.push(Access::Read, line, v);
                    i += 1;
                }
            }
            "infile" | "file" if ws.len() >= 2 => {
                let access = if first == "infile" { Access::Read } else { Access::Write };
                let w = ws[1].to_lowercase();
                if !matches!(w.as_str(), "print" | "log" | "datalines" | "cards" | "cards4" | "datalines4") {
                    let v = p.file(&ws[1]);
                    p.push(access, line, v);
                }
            }
            // `output out=lib.x` in PROC MEANS and the like.
            "ods" | "output" => options(p, &ws, line),
            "proc" => {
                in_sql = ws.get(1).is_some_and(|w| w.eq_ignore_ascii_case("sql"));
                options(p, &ws, line);
            }
            "quit" | "run" => in_sql = false,
            _ if in_sql => sql(p, &stmt, line),
            _ => {}
        }
    }
}

/// A PROC or ODS statement's options: `data=` and `datafile=` read; `out=`, `outfile=` and `file=` write.
fn options(p: &mut Program, ws: &[String], line: u32) {
    for (i, w) in ws.iter().enumerate() {
        if ws.get(i + 1).map(String::as_str) != Some("=") {
            continue;
        }
        let Some(value) = ws.get(i + 2) else { continue };
        let key = w.to_lowercase();
        match key.as_str() {
            "data" | "base" => {
                let v = p.dataset(value);
                p.push(Access::Read, line, v);
            }
            "datafile" | "infile" => {
                let v = p.file(value);
                p.push(Access::Read, line, v);
            }
            "outfile" | "file" => {
                let v = p.file(value);
                p.push(Access::Write, line, v);
            }
            k if k.starts_with("out") => {
                let v = p.dataset(value);
                p.push(Access::Write, line, v);
            }
            _ => {}
        }
    }
}

fn sql_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"(?i)\b(create\s+(?:table|view)|from|join|into|update|insert\s+into)\s+([\w&.]+(?:\.[\w&.]+)?)").unwrap())
}

/// A PROC SQL statement: tables created, and those read after FROM and JOIN (and after commas in a FROM list).
fn sql(p: &mut Program, stmt: &str, line: u32) {
    for c in sql_re().captures_iter(stmt) {
        let kw = c[1].to_lowercase();
        let access = if kw.starts_with("create") || kw.starts_with("insert") || kw == "into" || kw == "update" { Access::Write } else { Access::Read };
        let v = p.dataset(&c[2]);
        p.push(access, line, v);
    }
    // FROM a.b x, c.d y
    let lower = stmt.to_lowercase();
    if let Some(at) = lower.find(" from ") {
        let rest = &stmt[at + 6..];
        let end = ["where", "group", "order", "having", "join", "left", "inner", "union", "on "].iter().filter_map(|k| rest.to_lowercase().find(k)).min().unwrap_or(rest.len());
        for item in rest[..end].split(',').skip(1) {
            if let Some(name) = item.split_whitespace().next() {
                let v = p.dataset(name);
                p.push(Access::Read, line, v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(src: &str) -> Vec<(Access, String, bool)> {
        extract(src).into_iter().map(|r| (r.access, r.target, r.partial)).collect()
    }

    #[test]
    fn datasets_files_and_macros() {
        let src = r#"
%let root = /home/me/proj;
libname comp '/wrds/comp/sasdata/d_na';
libname out "&root./data";
* a comment, data never.read;
/* set comp.nope; */
data out.funda_clean (keep=gvkey fyear at);
  set comp.funda (where=(fyear>2000)) end=last;
  merge work.x comp.names;
run;
proc sort data=out.funda_clean out=out.sorted nodupkey; by gvkey; run;
proc import datafile="&root./raw/ratings.csv" out=out.ratings dbms=csv replace; run;
proc export data=out.sorted outfile="&root./out/table.csv" dbms=csv replace; run;
proc sql;
  create table out.merged as select a.*, b.x from out.sorted a, comp.company b where a.gvkey=b.gvkey;
quit;
filename raw "&root./raw/flat.txt";
data x; infile raw; input a b; run;
%include "&root./code/macros.sas";
data &lib..y; set &lib..z; run;
"#;
        assert_eq!(
            found(src),
            [
                (Access::Write, "/home/me/proj/data/funda_clean.sas7bdat".into(), false),
                (Access::Read, "/wrds/comp/sasdata/d_na/funda.sas7bdat".into(), false),
                (Access::Read, "/wrds/comp/sasdata/d_na/names.sas7bdat".into(), false),
                (Access::Read, "/home/me/proj/data/funda_clean.sas7bdat".into(), false),
                (Access::Write, "/home/me/proj/data/sorted.sas7bdat".into(), false),
                (Access::Read, "/home/me/proj/raw/ratings.csv".into(), false),
                (Access::Write, "/home/me/proj/data/ratings.sas7bdat".into(), false),
                (Access::Read, "/home/me/proj/data/sorted.sas7bdat".into(), false),
                (Access::Write, "/home/me/proj/out/table.csv".into(), false),
                (Access::Write, "/home/me/proj/data/merged.sas7bdat".into(), false),
                (Access::Read, "/home/me/proj/data/sorted.sas7bdat".into(), false),
                (Access::Read, "/wrds/comp/sasdata/d_na/company.sas7bdat".into(), false),
                (Access::Read, "/home/me/proj/raw/flat.txt".into(), false),
                (Access::Read, "/home/me/proj/code/macros.sas".into(), false),
                (Access::Write, "{lib}/y.sas7bdat".into(), true),
                (Access::Read, "{lib}/z.sas7bdat".into(), true),
            ]
        );
    }
}
