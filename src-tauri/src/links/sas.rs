//! SAS programs: the datasets and files they read and write.
//!
//! A dataset is named `lib.member`, where `libname lib "folder"` says which
//! folder; its file is `folder/member.sas7bdat`. One-level names are in the
//! WORK library, gone when SAS stops, and are left out. Macro variables set
//! with `%let` are expanded (`&root.`), as are macro functions (`%sysget`,
//! `%substr`, `%sysfunc(pathname(lib))` and others) and macros defined with
//! `%macro` that give a line of text; what is not known, variable or macro,
//! is kept as `{name}`, as other languages' variables are.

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

/// A part not known, kept as `{name}`.
fn unknown_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"\{\w+\}").unwrap())
}

/// `%mend`, which ends a macro's definition.
fn mend_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"(?i)%mend\b").unwrap())
}

/// Macros called within one another at most, in one value.
const MOST_NESTING: usize = 16;

/// The length of the SAS name at the start of `s`.
fn name_len(s: &str) -> usize {
    let b = s.as_bytes();
    if !b.first().is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_') {
        return 0;
    }
    b.iter().take_while(|c| c.is_ascii_alphanumeric() || **c == b'_').count()
}

/// Where the bracket opened at `open` closes. Quotes are kept whole, and `%(`, `%)` and `%'`
/// (as `%str` writes them) are not brackets or quotes.
fn closing(s: &str, open: usize) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut chars = s[open..].char_indices();
    while let Some((i, c)) = chars.next() {
        if c == '%' {
            chars.next();
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// A macro call's arguments: split at commas outside brackets and quotes, each trimmed.
fn arguments(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut quote, mut start) = (0i32, None::<char>, 0);
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        if c == '%' {
            chars.next();
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            continue;
        }
        match c {
            '"' | '\'' => quote = Some(c),
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    out.push(s[start..].trim());
    out
}

/// A whole-number expression as `%eval` reads one: `+ - * /` and brackets.
fn arithmetic(s: &str) -> Option<i64> {
    fn sum(t: &[u8], i: &mut usize) -> Option<i64> {
        let mut v = product(t, i)?;
        while let Some(&op) = t.get(*i).filter(|c| matches!(c, b'+' | b'-')) {
            *i += 1;
            let r = product(t, i)?;
            v = if op == b'+' { v.checked_add(r)? } else { v.checked_sub(r)? };
        }
        Some(v)
    }
    fn product(t: &[u8], i: &mut usize) -> Option<i64> {
        let mut v = unit(t, i)?;
        while let Some(&op) = t.get(*i).filter(|c| matches!(c, b'*' | b'/')) {
            *i += 1;
            let r = unit(t, i)?;
            v = if op == b'*' { v.checked_mul(r)? } else { v.checked_div(r)? };
        }
        Some(v)
    }
    fn unit(t: &[u8], i: &mut usize) -> Option<i64> {
        match t.get(*i)? {
            b'-' => {
                *i += 1;
                unit(t, i)?.checked_neg()
            }
            b'+' => {
                *i += 1;
                unit(t, i)
            }
            b'(' => {
                *i += 1;
                let v = sum(t, i)?;
                if t.get(*i) != Some(&b')') {
                    return None;
                }
                *i += 1;
                Some(v)
            }
            _ => {
                let n = t[*i..].iter().take_while(|c| c.is_ascii_digit()).count();
                let v = std::str::from_utf8(&t[*i..*i + n]).ok()?.parse().ok()?;
                *i += n;
                Some(v)
            }
        }
    }
    let t: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    let mut i = 0;
    let v = sum(&t, &mut i)?;
    (i == t.len()).then_some(v)
}

/// A macro defined with `%macro`: its parameters, each with its default if it is a keyword
/// parameter, and its statements.
#[derive(Clone, Default)]
struct Def {
    params: Vec<(String, Option<String>)>,
    body: Vec<String>,
}

/// `%macro name(a, b=x) / options`: the macro's name and parameters.
fn definition(stmt: &str) -> Option<(String, Def)> {
    let rest = stmt.get(6..)?.trim_start();
    let n = name_len(rest);
    if n == 0 {
        return None;
    }
    let mut def = Def::default();
    let after = rest[n..].trim_start();
    if after.starts_with('(') {
        let end = closing(after, 0)?;
        for a in arguments(&after[1..end]).into_iter().filter(|a| !a.is_empty()) {
            def.params.push(match a.split_once('=') {
                Some((k, v)) => (k.trim().to_lowercase(), Some(v.trim().to_string())),
                None => (a.to_lowercase(), None),
            });
        }
    }
    Some((rest[..n].to_lowercase(), def))
}

struct Program<'a> {
    macros: HashMap<String, String>,
    libs: HashMap<String, String>,
    filerefs: HashMap<String, String>,
    /// Macros defined with `%macro`, by their lower-case name.
    defs: HashMap<String, Def>,
    /// The macro being defined: statements up to `%mend` are its body.
    defining: Option<(String, Def)>,
    out: super::Located,
    /// The program being read, and those including it.
    stack: Vec<PathBuf>,
    /// Another program `%include` names, read from the project: its path and text.
    include: Option<super::Loader<'a>>,
}

impl Program<'_> {
    /// Macro variables and macros in `s` put in; those not known kept as `{name}`.
    fn expand(&self, s: &str) -> (String, bool) {
        let (v, partial) = self.eval(s, &HashMap::new(), 0);
        let partial = partial || unknown_re().is_match(&v);
        (v, partial)
    }

    /// A macro variable: the macro's own first, then the program's.
    fn var(&self, name: &str, locals: &HashMap<String, String>) -> Option<String> {
        let name = name.to_lowercase();
        locals.get(&name).or_else(|| self.macros.get(&name)).cloned()
    }

    /// Macro text resolved, as SAS's macro processor would: `&name`, macro functions, and
    /// macros defined here. What cannot be worked out becomes `{name}`, never the text as written.
    fn eval(&self, s: &str, locals: &HashMap<String, String>, depth: usize) -> (String, bool) {
        if depth > MOST_NESTING {
            return ("{macro}".into(), true);
        }
        let mut out = String::new();
        let mut partial = false;
        let mut i = 0;
        while let Some(c) = s[i..].chars().next() {
            if c == '&' {
                let amps = s[i..].bytes().take_while(|b| *b == b'&').count();
                let n = name_len(&s[i + amps..]);
                if n == 0 {
                    out.push_str(&s[i..i + amps]);
                    i += amps;
                    continue;
                }
                let name = &s[i + amps..i + amps + n];
                i += amps + n;
                if s[i..].starts_with('.') {
                    i += 1;
                }
                match self.var(name, locals) {
                    Some(v) => out.push_str(&v),
                    None => {
                        partial = true;
                        out.push_str(&format!("{{{name}}}"));
                    }
                }
                continue;
            }
            if c == '%' {
                let n = name_len(&s[i + 1..]);
                if n > 0 {
                    let (v, p, end) = self.call(s, i + 1, n, locals, depth);
                    out.push_str(&v);
                    partial |= p;
                    i = end;
                    continue;
                }
            }
            out.push(c);
            i += c.len_utf8();
        }
        (out, partial)
    }

    /// The call of the macro or macro function named at `s[at..at + n]`: its value, whether it
    /// is not wholly known, and where the call ends.
    fn call(&self, s: &str, at: usize, n: usize, locals: &HashMap<String, String>, depth: usize) -> (String, bool, usize) {
        let word = &s[at..at + n];
        let name = word.to_lowercase();
        let after = at + n;
        // The bracketed text after the name, if any: its inside and where it ends.
        let bracket = || {
            let open = after + (s[after..].len() - s[after..].trim_start().len());
            s[open..].starts_with('(').then(|| closing(s, open).map(|end| (&s[open + 1..end], end + 1))).flatten()
        };
        let unknown = |end: usize| (format!("{{{name}}}"), true, end);
        let eval = |t: &str| self.eval(t, locals, depth + 1);
        let builtin = matches!(
            name.as_str(),
            "str" | "nrstr" | "quote" | "nrquote" | "bquote" | "nrbquote" | "unquote" | "superq" | "sysget" | "length" | "klength" | "upcase" | "qupcase" | "lowcase" | "qlowcase" | "trim" | "qtrim" | "left" | "qleft" | "eval" | "substr" | "qsubstr" | "ksubstr" | "scan" | "qscan" | "sysfunc" | "qsysfunc"
        );
        if builtin {
            let Some((inside, end)) = bracket() else { return unknown(after) };
            let (v, p) = match name.as_str() {
                "nrstr" => (inside.to_string(), false),
                "superq" => match self.var(inside.trim(), locals) {
                    Some(v) => (v, false),
                    None => return unknown(end),
                },
                "sysget" => {
                    // The program SAS was asked to run: the first, not one it includes.
                    let program = self.stack.first().filter(|p| !p.as_os_str().is_empty());
                    let v = match inside.trim().to_uppercase().as_str() {
                        "SAS_EXECFILEPATH" => program.map(|p| p.to_string_lossy().into_owned()),
                        "SAS_EXECFILENAME" => program.and_then(|p| p.file_name()).map(|f| f.to_string_lossy().into_owned()),
                        _ => None,
                    };
                    match v {
                        Some(v) => (v, false),
                        None => return (format!("{{{}}}", inside.trim()), true, end),
                    }
                }
                "length" | "klength" => match eval(inside) {
                    (v, false) => (v.chars().count().to_string(), false),
                    _ => return unknown(end),
                },
                "upcase" | "qupcase" => {
                    let (v, p) = eval(inside);
                    (v.to_uppercase(), p)
                }
                "lowcase" | "qlowcase" => {
                    let (v, p) = eval(inside);
                    (v.to_lowercase(), p)
                }
                "trim" | "qtrim" => {
                    let (v, p) = eval(inside);
                    (v.trim_end().to_string(), p)
                }
                "left" | "qleft" => {
                    let (v, p) = eval(inside);
                    (v.trim_start().to_string(), p)
                }
                "eval" => match eval(inside) {
                    (v, false) => match arithmetic(&v) {
                        Some(x) => (x.to_string(), false),
                        None => return unknown(end),
                    },
                    _ => return unknown(end),
                },
                "substr" | "qsubstr" | "ksubstr" => {
                    let args = arguments(inside);
                    let vals: Vec<(String, bool)> = args.iter().map(|a| eval(a)).collect();
                    if vals.iter().any(|v| v.1) || !(2..=3).contains(&vals.len()) {
                        return unknown(end);
                    }
                    let chars: Vec<char> = vals[0].0.chars().collect();
                    let Some(start) = arithmetic(&vals[1].0).filter(|s| *s >= 1 && *s as usize <= chars.len()) else { return unknown(end) };
                    let from = start as usize - 1;
                    let len = match vals.get(2) {
                        Some((l, _)) => match arithmetic(l).filter(|l| *l >= 0) {
                            Some(l) => (l as usize).min(chars.len() - from),
                            None => return unknown(end),
                        },
                        None => chars.len() - from,
                    };
                    (chars[from..from + len].iter().collect(), false)
                }
                "scan" | "qscan" => {
                    let args = arguments(inside);
                    let vals: Vec<(String, bool)> = args.iter().map(|a| eval(a)).collect();
                    if vals.iter().any(|v| v.1) || !(2..=3).contains(&vals.len()) {
                        return unknown(end);
                    }
                    let delims: Vec<char> = match vals.get(2) {
                        Some((d, _)) if !d.is_empty() => d.chars().collect(),
                        _ => " .<(+&!$*);^-/,%|".chars().collect(),
                    };
                    let parts: Vec<&str> = vals[0].0.split(|c| delims.contains(&c)).filter(|w| !w.is_empty()).collect();
                    let pick = match arithmetic(&vals[1].0) {
                        Some(k) if k > 0 => parts.get(k as usize - 1),
                        Some(k) if k < 0 => parts.len().checked_sub(k.unsigned_abs() as usize).and_then(|j| parts.get(j)),
                        _ => return unknown(end),
                    };
                    (pick.map(|w| w.to_string()).unwrap_or_default(), false)
                }
                "sysfunc" | "qsysfunc" => match self.sysfunc(inside, locals, depth) {
                    Some(v) => (v, false),
                    None => return unknown(end),
                },
                // %str, %quote and the like: the text, resolved.
                _ => eval(inside),
            };
            return (v, p, end);
        }
        let named = |n: &str| self.defs.get(n).map(|d| (n.len(), d));
        // `%grabpathRaw_data`, where no macro has that name but `grabpath` does: written for
        // `%grabpath` followed by the text, so read that way.
        let found = named(&name).or_else(|| {
            (1..name.len()).rev().filter_map(|k| name.get(..k)).find_map(|pre| named(pre).filter(|(_, d)| d.params.is_empty()))
        });
        let Some((len, def)) = found else {
            // A macro not known here: its arguments, if any, are part of the call.
            return unknown(bracket().map_or(after, |(_, end)| end));
        };
        let rest = &word[len..];
        let (args, end) = match bracket().filter(|_| !def.params.is_empty() && rest.is_empty()) {
            Some((inside, end)) => (Some(inside), end),
            None if !def.params.is_empty() => return unknown(after),
            None => (None, after),
        };
        // Its parameters: positional ones in order, keyword ones by name or their default.
        let mut own = HashMap::new();
        let mut positional = def.params.iter().filter(|p| p.1.is_none());
        for a in args.map(arguments).unwrap_or_default().into_iter().filter(|a| !a.is_empty()) {
            let keyword = a.split_once('=').filter(|(k, _)| def.params.iter().any(|p| p.1.is_some() && p.0.eq_ignore_ascii_case(k.trim())));
            let (key, value) = match keyword {
                Some((k, v)) => (k.trim().to_lowercase(), v.trim()),
                None => match positional.next() {
                    Some(p) => (p.0.clone(), a),
                    None => return unknown(end),
                },
            };
            let (v, p) = eval(value);
            if p {
                return unknown(end);
            }
            own.insert(key, v);
        }
        for (k, default) in &def.params {
            if !own.contains_key(k) {
                let (v, p) = default.as_deref().map_or((String::new(), false), eval);
                if p {
                    return unknown(end);
                }
                own.insert(k.clone(), v);
            }
        }
        match self.body(def, own, depth + 1) {
            Some(v) => (format!("{v}{rest}"), false, end),
            None => (format!("{{{}}}{rest}", &name[..len]), true, end),
        }
    }

    /// The text a macro gives, if it gives one line of text: `%let`, `%local` and `%put` may
    /// come before it. One that writes steps, or decides with `%if` or `%do`, is not followed.
    fn body(&self, def: &Def, mut locals: HashMap<String, String>, depth: usize) -> Option<String> {
        let mut text = None;
        for stmt in &def.body {
            let first = stmt.split(|c: char| c.is_whitespace() || c == '(').next().unwrap_or_default().to_lowercase();
            match first.as_str() {
                "%let" => {
                    let (name, value) = stmt[4..].split_once('=')?;
                    let (v, p) = self.eval(value.trim(), &locals, depth);
                    if p {
                        return None;
                    }
                    locals.insert(name.trim().to_lowercase(), v.trim().to_string());
                }
                "%local" | "%global" | "%put" => {}
                "%if" | "%do" | "%end" | "%else" | "%then" | "%goto" | "%return" | "%abort" => return None,
                _ if text.is_some() => return None,
                _ => text = Some(stmt.as_str()),
            }
        }
        let (v, p) = self.eval(text.unwrap_or_default(), &locals, depth);
        (!p).then(|| v.trim().to_string())
    }

    /// What `%sysfunc` gives: `pathname` of a library or fileref set here. WORK's folder is
    /// SAS's own, gone when it stops, so not known.
    fn sysfunc(&self, inside: &str, locals: &HashMap<String, String>, depth: usize) -> Option<String> {
        let t = inside.trim();
        let n = name_len(t);
        let rest = t[n..].trim_start();
        if !t[..n].eq_ignore_ascii_case("pathname") || !rest.starts_with('(') || closing(rest, 0)? != rest.len() - 1 {
            return None;
        }
        let args = arguments(&rest[1..rest.len() - 1]);
        let (name, p) = self.eval(args.first()?, locals, depth + 1);
        if p {
            return None;
        }
        let name = name.trim().trim_matches(['"', '\'']).to_lowercase();
        if SYSTEM_LIBS.contains(&name.as_str()) {
            return None;
        }
        self.libs.get(&name).or_else(|| self.filerefs.get(&name)).cloned()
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
        // A quoted path may hold brackets (`%sysfunc(...)`): it ends at its closing quote.
        if w.trim().starts_with(['"', '\'']) {
            return self.file(w);
        }
        let t = w.split('(').next().unwrap_or(w).trim();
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
                // A part kept as `{name}` is not known, however it got there.
                let partial = partial || unknown_re().is_match(&target);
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
        let w = ws.first().filter(|w| w.starts_with(['&', '%']))?;
        let (v, partial) = self.expand(w);
        // The macro holds the quotes the statement needs (`%let dir = "/proj/data";`): not part of the path.
        let v = v.trim();
        let v = v.strip_prefix('"').and_then(|s| s.strip_suffix('"')).or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\''))).unwrap_or(v);
        (!partial).then(|| v.to_string())
    }
}

pub fn extract(src: &str) -> Vec<FileRef> {
    let mut p = Program { macros: HashMap::new(), libs: HashMap::new(), filerefs: HashMap::new(), defs: HashMap::new(), defining: None, out: Vec::new(), stack: vec![PathBuf::new()], include: None };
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
    let mut p = Program { macros: HashMap::new(), libs: HashMap::new(), filerefs: HashMap::new(), defs: HashMap::new(), defining: None, out: Vec::new(), stack: vec![path.to_path_buf()], include: Some(include) };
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
        // A macro's statements are kept as its body, and read as they are as well. Its text
        // line is often written without `;` before `%mend`.
        if let Some((_, def)) = p.defining.as_mut() {
            let end = mend_re().find(&stmt).map(|m| m.start());
            let own = stmt[..end.unwrap_or(stmt.len())].trim();
            if !own.is_empty() {
                def.body.push(own.to_string());
            }
            if end.is_some() {
                if let Some((name, def)) = p.defining.take() {
                    p.defs.insert(name, def);
                }
            }
        }
        match first.as_str() {
            "%macro" => p.defining = definition(&stmt),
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
            // PROC APPEND's `base=` is the dataset added to.
            "base" if ws.get(1).is_some_and(|w| w.eq_ignore_ascii_case("append")) => {
                let v = p.dataset(value);
                p.push(Access::Write, line, v);
            }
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
    // FROM a.b x, c.d y: the tables after the first, up to the word that ends the list (a whole word, so
    // not the `order` of `raw.orders` or the `on` of `region`), found in the statement as written.
    static FROM: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static END: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let from = FROM.get_or_init(|| regex::Regex::new(r"(?i)\bfrom\s").unwrap());
    let ends = END.get_or_init(|| regex::Regex::new(r"(?i)(?:^|[\s)])(?:where|group|order|having|join|left|inner|union|on)(?:\s|$)").unwrap());
    if let Some(m) = from.find(stmt) {
        let rest = &stmt[m.end()..];
        let end = ends.find(rest).map_or(rest.len(), |e| e.start());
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

    /// A table after a comma is read whatever the names before it: `orders` holds "order" and `region r` holds "on ",
    /// the words that end the list, and a FROM may end its line.
    #[test]
    fn sql_reads_every_table_of_a_from_list() {
        let read = |src: &str| -> Vec<String> { extract(src).into_iter().filter(|r| r.access == Access::Read).map(|r| r.target).collect() };
        let names = |src: &str| read(src).iter().map(|t| t.rsplit('/').next().unwrap().to_string()).collect::<Vec<_>>();
        let lib = "libname raw \"/p/raw\";\n";
        assert_eq!(names(&format!("{lib}proc sql; create table t as select * from raw.orders o, raw.items i where o.id = i.id; quit;")), ["orders.sas7bdat", "items.sas7bdat"]);
        assert_eq!(names(&format!("{lib}proc sql; create table t as select * from raw.region r, raw.sales s order by 1; quit;")), ["region.sas7bdat", "sales.sas7bdat"]);
        assert_eq!(names(&format!("{lib}proc sql; create table t as select * from\n  raw.a x,\n  raw.b y; quit;")), ["a.sas7bdat", "b.sas7bdat"]);
    }

    #[test]
    fn append_writes_its_base_and_a_library_from_a_quoted_macro() {
        let src = "%let dir = \"/proj/data\";\nlibname in &dir;\nlibname out '/p/out';\ndata a; set in.x; run;\nproc append base=out.all data=work.new; run;\nproc compare base=out.all compare=in.x; run;\n";
        let f = found(src);
        assert!(f.contains(&(Access::Read, "/proj/data/x.sas7bdat".to_string(), false)), "{f:?}");
        assert!(f.contains(&(Access::Write, "/p/out/all.sas7bdat".to_string(), false)), "{f:?}");
        assert!(f.contains(&(Access::Read, "/p/out/all.sas7bdat".to_string(), false)), "compared, it is read: {f:?}");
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

    /// As a project reads it: the program at `path`, including nothing.
    fn ran(path: &str, src: &str) -> Vec<(Access, String, bool)> {
        let none = |_: &str, _: &Path| None;
        run_project(Path::new(path), src, &none).refs.into_iter().map(|(_, r)| (r.access, r.target, r.partial)).collect()
    }

    const GRABPATH: &str = r#"
%macro GrabPath;
  %qsubstr(%sysget(SAS_EXECFILEPATH), 1
    ,%length(%sysget(SAS_EXECFILEPATH)) - %length(%sysget(SAS_EXECFILEname)));
%mend grabpath;
libname PROJ "%grabpath";
data proj.final; set "%grabpathRaw_data/comp.sas7bdat"; run;
%include "%GRABPATHMacros/winsor.sas";
%let prog = %sysget(SAS_EXECFILENAME);
%let here = %grabpath;
data _null_; file "&here.logs/&prog..txt"; run;
"#;

    #[test]
    fn the_programs_own_folder() {
        assert_eq!(
            ran("/proj/code/main.sas", GRABPATH),
            [
                (Access::Write, "/proj/code/final.sas7bdat".into(), false),
                (Access::Read, "/proj/code/Raw_data/comp.sas7bdat".into(), false),
                (Access::Read, "/proj/code/Macros/winsor.sas".into(), false),
                (Access::Write, "/proj/code/logs/main.sas.txt".into(), false),
            ]
        );
        // Read alone, the program's path is not known: never the macro as written.
        let alone = found(GRABPATH);
        assert_eq!(alone.len(), 4, "{alone:?}");
        assert!(alone.iter().all(|(_, t, partial)| *partial && !t.contains('%')), "{alone:?}");
        assert_eq!(alone[1].1, "{grabpath}Raw_data/comp.sas7bdat");
    }

    #[test]
    fn pathname_of_a_library_or_fileref() {
        let src = r#"
%let root = /proj;
libname input "&root/input";
filename cfg "&root/conf/settings.txt";
%include "%sysfunc(pathname(input))/x.sas";
data a; set "%sysfunc(pathname(INPUT))/y"; run;
data "%qsysfunc(pathname( 'input' ))/z"; set b; run;
data c; infile "%sysfunc(pathname(cfg))"; run;
data d; set "%sysfunc(pathname(work))/w"; run;
data e; set "%sysfunc(pathname(nolib))/v"; run;
"#;
        assert_eq!(
            found(src),
            [
                (Access::Read, "/proj/input/x.sas".into(), false),
                (Access::Read, "/proj/input/y".into(), false),
                (Access::Write, "/proj/input/z".into(), false),
                (Access::Read, "/proj/conf/settings.txt".into(), false),
                (Access::Read, "{sysfunc}/w".into(), true),
                (Access::Read, "{sysfunc}/v".into(), true),
            ]
        );
    }

    #[test]
    fn macros_not_known_leave_the_path_unknown() {
        let src = r#"
data a; set "%grabpath/proj_final.sas7bdat"; run;
%include "%dir(code, x)/m.sas";
libname l "%nowhere";
data l.x; run;
data b; set "&undefined/y.sas7bdat"; run;
%let p = &missing/raw;
data c; set "&p/z.sas7bdat"; run;
%macro steps; data out.q; set in.r; run; %mend;
%include "%steps/s.sas";
"#;
        let got = found(src);
        assert_eq!(
            got[..6],
            [
                (Access::Read, "{grabpath}/proj_final.sas7bdat".into(), true),
                (Access::Read, "{dir}/m.sas".into(), true),
                (Access::Write, "{nowhere}/x.sas7bdat".into(), true),
                (Access::Read, "{undefined}/y.sas7bdat".into(), true),
                (Access::Read, "{missing}/raw/z.sas7bdat".into(), true),
                (Access::Write, "{out}/q.sas7bdat".into(), true),
            ]
        );
        // A macro that writes steps gives no path.
        assert_eq!(got.last(), Some(&(Access::Read, "{steps}/s.sas".into(), true)));
        assert!(got.iter().all(|(_, t, partial)| *partial && !t.contains(['%', '&'])), "{got:?}");
    }

    #[test]
    fn macros_with_parameters_and_functions() {
        let src = r#"
%macro sub(dir, file=main.sas);
  %let d = %lowcase(&dir);
  &d/&file
%mend sub;
%macro top;
  %scan(%sysget(SAS_EXECFILEPATH), 1, /)
%mend;
%include "/%top/%SUB(CODE)";
%include "/%top/%sub(Code, file=Clean.sas)";
%include "/%top/%sub(%str(a,b))";
%let n = %eval(2 * (3 + 1) - 1);
data x; set "/proj/%substr(abcdefgh, 2, &n - 4)/%upcase(%trim(%left(%str( q ))))"; run;
"#;
        assert_eq!(
            ran("/proj/code/main.sas", src),
            [
                (Access::Read, "/proj/code/main.sas".into(), false),
                (Access::Read, "/proj/code/Clean.sas".into(), false),
                (Access::Read, "/proj/a,b/main.sas".into(), false),
                (Access::Read, "/proj/bcd/Q".into(), false),
            ]
        );
    }
}
