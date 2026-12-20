//! Pattern rules for Stata do-files.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::{Access, FileRef};

/// Join `///` continuations and remove comments, keeping each command on the
/// line where it starts. After `#delimit ;` commands end at `;` instead, until `#delimit cr`.
pub(crate) fn logical_lines(src: &str) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let mut in_block = false;
    let mut pending: Option<(u32, String)> = None;
    // Under `#delimit ;`: the command read so far, from the line where it starts.
    let mut semi: Option<Option<(u32, String)>> = None;
    let keep = |out: &mut Vec<(u32, String)>, text: (u32, String)| {
        if !text.1.trim().is_empty() && !text.1.trim_start().starts_with('*') {
            out.push(text);
        }
    };
    for (i, raw) in src.lines().enumerate() {
        let start = (i + 1) as u32;
        if !in_block {
            let mut ws = raw.split(|c: char| c.is_whitespace() || c == ';').filter(|w| !w.is_empty());
            if ws.next().is_some_and(|w| w.len() >= 2 && "#delimit".starts_with(w)) {
                let to_semi = raw.contains(';');
                if to_semi || ws.next() == Some("cr") {
                    if let Some(Some(text)) = semi.take() {
                        keep(&mut out, text);
                    }
                    out.extend(pending.take());
                    semi = to_semi.then_some(None);
                    continue;
                }
            }
        }
        let mut line = String::new();
        let mut chars = raw.chars().peekable();
        let mut quote = false;
        let mut prev_space = true;
        let mut continues = false;
        while let Some(c) = chars.next() {
            if in_block {
                if c == '*' && chars.peek() == Some(&'/') {
                    chars.next();
                    in_block = false;
                }
                continue;
            }
            if c == '"' {
                quote = !quote;
            }
            if !quote && c == '/' && chars.peek() == Some(&'*') {
                chars.next();
                in_block = true;
                continue;
            }
            if !quote && c == '/' && chars.peek() == Some(&'/') && prev_space {
                // `//` and `///` comments run to the end of the line; after `///` the line goes on.
                let mut ahead = chars.clone();
                ahead.next();
                continues = ahead.next() == Some('/');
                break;
            }
            prev_space = c.is_whitespace();
            line.push(c);
        }
        if let Some(cur) = semi.as_mut() {
            let mut quote = false;
            for c in line.chars() {
                if c == '"' {
                    quote = !quote;
                }
                if c == ';' && !quote {
                    if let Some(text) = cur.take() {
                        keep(&mut out, text);
                    }
                    continue;
                }
                match cur {
                    Some((_, acc)) => acc.push(c),
                    None if !c.is_whitespace() => *cur = Some((start, c.to_string())),
                    None => {}
                }
            }
            if let Some((_, acc)) = cur {
                acc.push(' ');
            }
            continue;
        }
        let continues = continues || raw.trim_end().ends_with("///");
        let text = match pending.take() {
            Some((n, mut acc)) => {
                acc.push(' ');
                acc.push_str(&line);
                (n, acc)
            }
            None => (start, line),
        };
        if continues {
            pending = Some(text);
        } else if !text.1.trim_start().starts_with('*') {
            out.push(text);
        }
    }
    if let Some(Some(text)) = semi {
        keep(&mut out, text);
    }
    out.extend(pending);
    out
}

/// Remove prefixes such as `capture` and `quietly:`.
pub(crate) fn strip_prefixes(mut s: &str) -> &str {
    loop {
        let t = s.trim_start();
        let word_end = t.find(|c: char| c.is_whitespace() || c == ':').unwrap_or(t.len());
        let word = &t[..word_end];
        if matches!(word, "capture" | "cap" | "capt" | "quietly" | "qui" | "quietl" | "noisily" | "noi" | "n") {
            s = t[word_end..].trim_start().trim_start_matches(':');
        } else {
            return t;
        }
    }
}

/// Split into words, keeping quoted strings (including `"..."'`) whole and
/// treating a comma as a word of its own.
fn words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '`' if chars.peek() == Some(&'"') => {
                chars.next();
                let mut q = String::new();
                while let Some(c) = chars.next() {
                    if c == '"' && chars.peek() == Some(&'\'') {
                        chars.next();
                        break;
                    }
                    q.push(c);
                }
                out.push(format!("\"{q}\""));
            }
            '"' => {
                let mut q = String::from('"');
                for c in chars.by_ref() {
                    q.push(c);
                    if c == '"' {
                        break;
                    }
                }
                cur.push_str(&q);
            }
            ',' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                out.push(",".into());
            }
            c if c.is_whitespace() => {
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

fn unquote(w: &str) -> String {
    w.trim_matches('"').to_string()
}

/// The words before the first comma.
fn before_comma(ws: &[String]) -> &[String] {
    let end = ws.iter().position(|w| w == ",").unwrap_or(ws.len());
    &ws[..end]
}

/// Files named after `using`, or else the first word.
fn using_or_first(ws: &[String], many: bool) -> Vec<String> {
    let ws = before_comma(ws);
    if let Some(p) = ws.iter().position(|w| w == "using") {
        let files = &ws[p + 1..];
        return if many { files.to_vec() } else { files.iter().take(1).cloned().collect() };
    }
    ws.iter().take(1).cloned().collect()
}

/// The file after `using` only.
fn using_only(ws: &[String]) -> Vec<String> {
    let ws = before_comma(ws);
    ws.iter().position(|w| w == "using").and_then(|p| ws.get(p + 1)).cloned().into_iter().collect()
}

/// Stata adds an extension, such as `.dta` to a data file, when a file is
/// named without one.
fn with_ext(f: String, ext: &str) -> String {
    let name = f.rsplit(['/', '\\']).next().unwrap_or(&f);
    if name.contains('.') {
        f
    } else {
        format!("{f}.{ext}")
    }
}

fn env_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"`:\s*env\s+(\w+)\s*'").unwrap())
}

pub(crate) fn is_abbrev(word: &str, full: &str, min: usize) -> bool {
    word.len() >= min && full.starts_with(word)
}

/// Read one side of a condition: a quoted string, `c(name)` or a word.
fn operand(s: &str) -> (String, &str) {
    let s = s.trim_start();
    if let Some(r) = s.strip_prefix("`\"") {
        if let Some(end) = r.find("\"'") {
            return (r[..end].to_string(), &r[end + 2..]);
        }
    }
    if let Some(r) = s.strip_prefix('"') {
        if let Some(end) = r.find('"') {
            return (r[..end].to_string(), &r[end + 1..]);
        }
    }
    if s.starts_with("c(") {
        if let Some(end) = s.find(')') {
            return (format!("`{}'", &s[..=end]), &s[end + 1..]);
        }
    }
    let end = s.find(|c: char| c.is_whitespace() || "=!<>{)|&".contains(c)).unwrap_or(s.len());
    (s[..end].to_string(), &s[end..])
}

/// Two conditions joined: with `any` by `|`, else by `&`. What cannot be told stays so unless the other settles it.
fn both(a: Option<bool>, b: Option<bool>, any: bool) -> Option<bool> {
    match (a, b) {
        (Some(x), _) | (_, Some(x)) if x == any => Some(any),
        (Some(_), Some(_)) => Some(!any),
        _ => None,
    }
}

/// A condition, with its comparisons joined by `&` and `|` (`&` first, as in Stata) and in parentheses.
fn condition<'a>(s: &'a str, macros: &HashMap<String, String>) -> (Option<bool>, &'a str) {
    let (mut v, mut rest) = all(s, macros);
    while let Some(r) = rest.trim_start().strip_prefix('|') {
        let (w, r) = all(r, macros);
        (v, rest) = (both(v, w, true), r);
    }
    (v, rest)
}

fn all<'a>(s: &'a str, macros: &HashMap<String, String>) -> (Option<bool>, &'a str) {
    let (mut v, mut rest) = comparison(s, macros);
    while let Some(r) = rest.trim_start().strip_prefix('&') {
        let (w, r) = comparison(r, macros);
        (v, rest) = (both(v, w, false), r);
    }
    (v, rest)
}

/// A condition such as `"`c(username)'" == "jane"`: whether it holds, if
/// frds can tell, and the text after it.
fn comparison<'a>(s: &'a str, macros: &HashMap<String, String>) -> (Option<bool>, &'a str) {
    if let Some(inner) = s.trim_start().strip_prefix('(') {
        let (v, rest) = condition(inner, macros);
        return match rest.trim_start().strip_prefix(')') {
            Some(r) => (v, r),
            None => (None, rest),
        };
    }
    let (a, rest) = operand(s);
    let rest = rest.trim_start();
    let (want, rest) = if let Some(r) = rest.strip_prefix("==") {
        (true, r)
    } else if let Some(r) = rest.strip_prefix("!=").or_else(|| rest.strip_prefix("~=")) {
        (false, r)
    } else {
        return (None, rest);
    };
    let (b, rest) = operand(rest);
    let (a, pa) = expand(&a, macros);
    let (b, pb) = expand(&b, macros);
    if pa || pb || a.contains('$') || b.contains('$') {
        return (None, rest);
    }
    (Some((a == b) == want), rest)
}

/// What a run of a do-file can ask of the project it is in.
pub(crate) trait Host {
    /// The do-file `target` names, run from `from` with the working folder `pwd`: its path and text.
    fn script(&self, target: &str, pwd: Option<&str>, from: &Path) -> Option<(PathBuf, String)>;
    /// The names of the files (or, with `dirs`, folders) in `dir` matching a Stata pattern such as `*.dta`.
    fn list(&self, dir: &str, pattern: &str, dirs: bool, pwd: Option<&str>, from: &Path) -> Option<Vec<String>>;
    /// The project's `.ado` file defining the command `name`, as Stata finds one on its path.
    fn ado(&self, _name: &str) -> Option<(PathBuf, String)> {
        None
    }
}

/// A program the do-files define: where, and its lines.
struct Program {
    path: PathBuf,
    lines: Vec<(u32, String)>,
}

/// Values a loop takes at most; more are left as unknown.
const MOST_VALUES: usize = 200;
/// References one run gives at most, however its loops multiply.
const MOST_REFS: usize = 20_000;
/// Do-files run within one another at most.
const MOST_DEPTH: usize = 16;
/// Lines of a project's `.ado` file at most for it to be run where its command is used.
const MOST_ADO_LINES: usize = 300;
/// Times one program is run at most, with different words.
const MOST_CALLS: usize = 20;

/// Lines one run executes at most, loops and do-files run in them included.
const MOST_STEPS: usize = 100_000;

/// The files a do-file reads and writes, run with the macros it defines, the folder it moves to
/// and, given a project, the do-files it runs (whose globals it shares, as Stata does).
struct Run<'a> {
    machine: Option<&'a super::Machine>,
    host: Option<&'a dyn Host>,
    /// The working folder: where the run started (the first do-file's folder) or moved to.
    pwd: Option<String>,
    /// Whether the do-files moved it (`cd`), so references say where they are relative to.
    moved: bool,
    out: Vec<(PathBuf, FileRef)>,
    stack: Vec<PathBuf>,
    /// The values each global was given, where frds could tell.
    set: HashMap<String, HashSet<String>>,
    /// Do-files being run in a branch frds cannot decide: what they set is not known to hold.
    undecided: usize,
    /// Whether the run stopped at its limits, so some of what it reached was not read through.
    pub cut: bool,
    /// Every do-file the run entered.
    entered: Vec<PathBuf>,
    /// Programs defined so far, by name, and those called.
    programs: HashMap<String, std::rc::Rc<Program>>,
    called: HashSet<String>,
    /// Commands looked for as a project's `.ado` file and not found.
    no_ado: HashSet<String>,
    /// Programs run, with the words they were run with: run again the same way, nothing is new.
    calls: HashSet<(String, String)>,
    /// Lines executed so far.
    steps: usize,
    /// Do-files run, by their path and the globals they started with: one run again the same way finds nothing new.
    ran: HashSet<(PathBuf, u64)>,
}

/// One do-file's state: its macros (globals as `$name`, locals as `` `name ``), and its tempfiles.
struct Frame {
    path: PathBuf,
    macros: HashMap<String, String>,
    /// Macros set somewhere frds could not follow: unknown, not empty, when named again.
    dropped: HashSet<String>,
    temps: Vec<String>,
}

fn innermost_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"`([^`']*)'").unwrap())
}

/// Expand `` `name' `` (innermost first, as Stata does), `$name` and `${name}` using known macros.
/// A value that names another global set later (`global temp "$data/temp"` before `$data` is set)
/// is expanded again, as the person meant.
fn expand(s: &str, macros: &HashMap<String, String>) -> (String, bool) {
    let (mut out, mut partial) = expand_once(s, macros);
    for _ in 0..4 {
        if !out.contains('$') {
            break;
        }
        // A second pass also tells whether a global named in a value is still unknown.
        let (again, p) = expand_once(&out, macros);
        partial |= p;
        if again == out {
            break;
        }
        out = again;
        partial = p;
    }
    (out, partial)
}

fn expand_once(s: &str, macros: &HashMap<String, String>) -> (String, bool) {
    let mut partial = false;
    let mut s = s.to_string();
    // Unknown locals are set aside while those around them are expanded, then put back.
    let mut kept: Vec<String> = Vec::new();
    // A macro whose value names itself (`local list `list' a`, the list unknown) would expand for
    // ever: past a few rounds, what is left is unknown.
    let mut rounds = 0;
    while let Some(c) = innermost_re().captures(&s) {
        let m = c.get(0).unwrap();
        let name = c[1].to_string();
        rounds += 1;
        let value = match macros.get(&format!("`{name}")).filter(|_| rounds <= 64 && s.len() < 4096) {
            Some(v) => v.clone(),
            None => {
                partial = true;
                kept.push(format!("`{name}'"));
                format!("\u{1}{}\u{2}", kept.len() - 1)
            }
        };
        s.replace_range(m.range(), &value);
    }
    let b: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c != '$' {
            out.push(c);
            i += 1;
            continue;
        }
        let (name, next) = if b.get(i + 1) == Some(&'{') {
            match b[i + 2..].iter().position(|&c| c == '}').map(|p| i + 2 + p) {
                Some(e) => (b[i + 2..e].iter().collect::<String>(), e + 1),
                None => (String::new(), i + 1),
            }
        } else {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_alphanumeric() || b[j] == '_') {
                j += 1;
            }
            (b[i + 1..j].iter().collect(), j)
        };
        if name.is_empty() {
            out.push(c);
            i += 1;
            continue;
        }
        match macros.get(&format!("${name}")) {
            Some(v) => out.push_str(v),
            None => {
                partial = true;
                out.push_str(&b[i..next].iter().collect::<String>());
            }
        }
        i = next;
    }
    if !kept.is_empty() {
        // An unknown macro around another (`` `file`n'' ``) holds its marker: put back from the outside in.
        let re = regex::Regex::new("\u{1}(\\d+)\u{2}").unwrap();
        for _ in 0..=kept.len() {
            if !out.contains('\u{1}') {
                break;
            }
            out = re.replace_all(&out, |c: &regex::Captures| c[1].parse::<usize>().ok().and_then(|k| kept.get(k)).cloned().unwrap_or_default()).into_owned();
        }
    }
    (out, partial)
}

/// Whether a line may name a file or change what later paths are: a file command, a do-file run,
/// a macro (a list of files built in a loop) or `cd`.
fn names_files(line: &str) -> bool {
    let cmd = strip_prefixes(line.trim().trim_start_matches('}').trim());
    let first = cmd.split(|c: char| c.is_whitespace() || c == ',').next().unwrap_or("");
    let second = cmd.split_whitespace().nth(1).unwrap_or("");
    matches!(first, "do" | "run" | "include" | "cd" | "setroot" | "joinby" | "cross" | "import" | "export" | "insheet" | "infile" | "infix" | "outsheet" | "esttab" | "estout" | "outreg2" | "outreg" | "texsave" | "putdocx" | "putpdf" | "saveold" | "tempfile")
        || is_abbrev(first, "use", 1)
        || is_abbrev(first, "append", 2)
        || is_abbrev(first, "merge", 3)
        || is_abbrev(first, "save", 2)
        || is_abbrev(first, "global", 2)
        || is_abbrev(first, "local", 3)
        || (matches!(first, "graph" | "gr") && second == "export")
        || (first == "putexcel" && second == "set")
        || (first == "log" && second == "using")
}

/// The name a `program define name` (or `program name`) line defines.
fn program_name(cmd: &str) -> Option<String> {
    let ws: Vec<&str> = cmd.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty()).collect();
    if !is_abbrev(ws.first()?, "program", 3) {
        return None;
    }
    let mut name = *ws.get(1)?;
    if is_abbrev(name, "define", 1) {
        name = ws.get(2)?;
    } else if matches!(name, "drop" | "dir" | "list" | "di" | "l") {
        return None;
    }
    Some(name.to_string())
}

/// The line closing the block that the line at `open` opens.
fn block_end(lines: &[(u32, String)], open: usize) -> usize {
    let mut depth = 1i32;
    for (j, (_, text)) in lines.iter().enumerate().skip(open + 1) {
        let mut t = text.trim();
        while let Some(r) = t.strip_prefix('}') {
            depth -= 1;
            if depth == 0 {
                return j;
            }
            t = r.trim_start();
        }
        if t.ends_with('{') {
            depth += 1;
        }
    }
    lines.len()
}

/// The numbers of a Stata numlist: `1/5`, `2000(5)2020`, `10(-1)1`, `1 2 3`.
fn numlist(s: &str) -> Option<Vec<String>> {
    // `2020 (1) 2050` is `2020(1)2050`.
    let s = regex::Regex::new(r"\s*\(\s*").unwrap().replace_all(s, "(");
    let s = regex::Regex::new(r"\s*\)\s*").unwrap().replace_all(&s, ")").into_owned();
    let mut out = Vec::new();
    for w in s.split_whitespace() {
        let range = |a: &str, step: f64, b: &str| -> Option<Vec<String>> {
            let (a, b): (f64, f64) = (a.trim().parse().ok()?, b.trim().parse().ok()?);
            if step == 0.0 || (b - a) / step < 0.0 || ((b - a) / step) as usize > MOST_VALUES {
                return None;
            }
            let n = ((b - a) / step).floor() as usize;
            Some((0..=n).map(|k| number(a + step * k as f64)).collect())
        };
        if let Some((a, b)) = w.split_once('/') {
            out.extend(range(a, 1.0, b)?);
        } else if let (Some(o), Some(c)) = (w.find('('), w.find(')')) {
            let step: f64 = w[o + 1..c].trim().parse().ok()?;
            out.extend(range(&w[..o], step, &w[c + 1..])?);
        } else {
            let x: f64 = w.parse().ok()?;
            out.push(number(x));
        }
        if out.len() > MOST_VALUES {
            return None;
        }
    }
    Some(out)
}

pub(crate) fn number(x: f64) -> String {
    if x.fract() == 0.0 {
        format!("{}", x as i64)
    } else {
        format!("{x}")
    }
}

/// A loop's variable, and the values it takes if they can be known: `foreach x in a b`, `of local`,
/// `of global`, `of numlist`; `forvalues i = 1/10`.
fn loop_values(cmd: &str, macros: &HashMap<String, String>) -> Option<(String, Option<Vec<String>>)> {
    let head = cmd.trim_end_matches('{').trim();
    let mut it = head.splitn(2, char::is_whitespace);
    let first = it.next()?;
    let rest = it.next()?.trim();
    if is_abbrev(first, "forvalues", 4) {
        let (var, range) = rest.split_once('=')?;
        let (range, _) = expand(range.trim(), macros);
        return Some((var.trim().to_string(), numlist(&range.replace(" to ", "/").replace(',', " "))));
    }
    if !is_abbrev(first, "foreach", 4) {
        return None;
    }
    let mut ws = rest.splitn(3, char::is_whitespace);
    let var = ws.next()?.to_string();
    let how = ws.next().unwrap_or("");
    let list = ws.next().unwrap_or("").trim();
    let items = |s: &str| -> Vec<String> { words(s).into_iter().filter(|w| w != ",").map(|w| unquote(&w)).collect() };
    let values = match how {
        "in" => {
            let (l, partial) = expand(list, macros);
            (!partial).then(|| items(&l))
        }
        "of" => {
            let mut k = list.splitn(2, char::is_whitespace);
            let kind = k.next().unwrap_or("");
            let names = k.next().unwrap_or("").trim();
            if is_abbrev(kind, "local", 3) {
                macros.get(&format!("`{names}")).map(|v| items(v))
            } else if is_abbrev(kind, "global", 2) {
                macros.get(&format!("${names}")).map(|v| items(v))
            } else if is_abbrev(kind, "numlist", 3) {
                let (l, partial) = expand(names, macros);
                if partial {
                    None
                } else {
                    numlist(&l)
                }
            } else {
                None
            }
        }
        _ => None,
    };
    Some((var, values.filter(|v| v.len() <= MOST_VALUES)))
}

/// A string expression after `=`: quoted strings, macros, `c(pwd)` and the like joined by `+`.
/// Macros not known are kept as written, so what is known of the rest is kept too.
fn string_expression(e: &str, macros: &HashMap<String, String>) -> Option<String> {
    let mut out = String::new();
    for part in super::python::split_top(e, '+') {
        let p = part.trim();
        if let Some(c) = p.strip_prefix("c(").and_then(|r| r.strip_suffix(')')) {
            out.push_str(macros.get(&format!("`c({})", c.trim()))?);
            continue;
        }
        let (v, _) = expand(p, macros);
        let v = v.trim();
        if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
            out.push_str(&v[1..v.len() - 1]);
        } else if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) && e.matches('+').count() == 0 {
            // A whole number by itself (`local y = 2020`); a sum of numbers is not worked out.
            out.push_str(v);
        } else {
            return None;
        }
    }
    Some(out)
}

#[cfg(test)]
pub fn extract(src: &str) -> Vec<FileRef> {
    extract_on(src, None)
}

/// With `machine`, `c(username)`, `c(hostname)`, `c(os)` and `: env` are
/// answered from this computer, so conditions on them can be decided.
pub fn extract_on(src: &str, machine: Option<&super::Machine>) -> Vec<FileRef> {
    let mut run = Run { machine, host: None, pwd: None, moved: false, out: Vec::new(), stack: Vec::new(), set: HashMap::new(), steps: 0, ran: HashSet::new(), undecided: 0, cut: false, entered: Vec::new(), programs: HashMap::new(), called: HashSet::new(), no_ado: HashSet::new(), calls: HashSet::new() };
    run.file(Path::new(""), src, HashMap::new(), None);
    run.uncalled();
    run.out.into_iter().map(|(_, r)| r).collect()
}

/// A do-file run as the start of a project's work: the do-files it runs are read from the project
/// and run in turn, sharing globals. Where it starts is not known: `c(pwd)` is `.` until it moves,
/// so paths built from it are looked for from the do-file's folder, the folders above, and the
/// project's. Each reference comes with the do-file it is in.
pub(crate) struct Ran {
    pub refs: super::Located,
    /// The values each global was given, where frds could tell.
    pub set: HashMap<String, HashSet<String>>,
    /// Whether the run stopped at its limits.
    pub cut: bool,
    /// Every do-file the run entered, references or not.
    pub entered: Vec<PathBuf>,
}

pub(crate) fn run_project(path: &Path, src: &str, machine: Option<&super::Machine>, host: &dyn Host) -> Ran {
    let mut run = Run { machine, host: Some(host), pwd: None, moved: false, out: Vec::new(), stack: Vec::new(), set: HashMap::new(), steps: 0, ran: HashSet::new(), undecided: 0, cut: false, entered: Vec::new(), programs: HashMap::new(), called: HashSet::new(), no_ado: HashSet::new(), calls: HashSet::new() };
    run.file(path, src, HashMap::new(), None);
    run.uncalled();
    Ran { refs: run.out, set: run.set, cut: run.cut, entered: run.entered }
}

/// A path with the globals given (`$name`, `${name}`) put in; whether some remain unknown.
pub(crate) fn expand_globals(target: &str, globals: &[(String, String)]) -> (String, bool) {
    let macros: HashMap<String, String> = globals.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    expand(target, &macros)
}

impl Run<'_> {
    /// Run one do-file with the globals it starts with; the globals it leaves.
    /// `args`: the words a calling do-file gave it (`do grid.do nosole`), its `0', `1'...; none when
    /// it is read alone, so they are not known.
    fn file(&mut self, path: &Path, src: &str, globals: HashMap<String, String>, args: Option<&[String]>) -> HashMap<String, String> {
        let mut frame = Frame { path: path.to_path_buf(), macros: globals, dropped: HashSet::new(), temps: Vec::new() };
        if let Some(args) = args {
            frame.macros.insert("`0".into(), args.join(" "));
            // Arguments not given are empty, as in Stata.
            for k in 1..=args.len().max(9) {
                frame.macros.insert(format!("`{k}"), args.get(k - 1).map(|w| unquote(w)).unwrap_or_default());
            }
        }
        if let Some(m) = self.machine {
            for (k, v) in [("username", &m.user), ("hostname", &m.host), ("os", &m.os)] {
                frame.macros.insert(format!("`c({k})"), v.clone());
            }
        }
        self.stack.push(path.to_path_buf());
        self.entered.push(path.to_path_buf());
        let lines = logical_lines(src);
        self.lines(&mut frame, &lines, 0, lines.len(), false);
        self.stack.pop();
        frame.macros.retain(|k, _| k.starts_with('$'));
        frame.macros
    }

    fn lines(&mut self, f: &mut Frame, lines: &[(u32, String)], start: usize, end: usize, uncertain: bool) {
        let mut i = start;
        // Whether the one-line `if` just before held, for an `else` after it.
        let mut last_if: Option<Option<bool>> = None;
        while i < end.min(lines.len()) {
            if self.out.len() >= MOST_REFS || self.steps >= MOST_STEPS {
                self.cut = true;
                return;
            }
            self.steps += 1;
            let (line, text) = &lines[i];
            let text = match self.machine {
                Some(m) => env_re().replace_all(text, |c: &regex::Captures| m.var(&c[1]).unwrap_or_default().replace('\\', "/")).into_owned(),
                None => text.clone(),
            };
            let mut cmd = text.trim();
            while let Some(r) = cmd.strip_prefix('}') {
                cmd = r.trim_start();
            }
            if cmd.is_empty() {
                i += 1;
                continue;
            }
            let head = cmd.split_whitespace().next().unwrap_or("");
            // `program define name` ... `end`: kept, and run where it is called, its arguments known there.
            if let Some(name) = program_name(cmd) {
                let end_at = lines[i + 1..end.min(lines.len())].iter().position(|(_, t)| t.trim() == "end").map_or(end.min(lines.len()), |p| i + 1 + p);
                let body = lines[i + 1..end_at].to_vec();
                self.programs.insert(name, std::rc::Rc::new(Program { path: f.path.clone(), lines: body }));
                i = end_at + 1;
                continue;
            }
            if !cmd.ends_with('{') {
                if head == "else" {
                    // `else command` after a one-line `if`: runs when that `if` did not, if known.
                    match last_if.take() {
                        Some(Some(true)) => {}
                        Some(Some(false)) => self.command(f, *line, cmd["else".len()..].trim(), uncertain),
                        _ => self.command(f, *line, cmd["else".len()..].trim(), true),
                    }
                } else if head == "if" {
                    let (v, rest) = condition(&cmd[2..], &f.macros);
                    let v = super::python::decide(v);
                    last_if = Some(v);
                    if v != Some(false) && !rest.trim().is_empty() {
                        let rest = rest.trim().to_string();
                        self.command(f, *line, &rest, uncertain || v.is_none());
                    }
                    i += 1;
                    continue;
                } else {
                    last_if = None;
                    self.command(f, *line, cmd, uncertain);
                }
                i += 1;
                continue;
            }
            let close = block_end(lines, i);
            if head == "if" || head == "else" {
                i = self.chain(f, lines, i, cmd.to_string(), uncertain);
                continue;
            }
            if let Some((var, values)) = loop_values(cmd, &f.macros) {
                let key = format!("`{var}");
                let before = f.macros.get(&key).cloned();
                // A loop whose body names no file, runs no do-file and sets no global finds the
                // same on every pass: once is enough (a calibration over a grid of values).
                let matters = lines[i + 1..close.min(lines.len())].iter().any(|(_, t)| names_files(t) || self.is_program(t));
                match values.filter(|_| matters) {
                    Some(vs) => {
                        for v in vs {
                            f.macros.insert(key.clone(), v);
                            self.lines(f, lines, i + 1, close, uncertain);
                        }
                    }
                    None => {
                        f.macros.remove(&key);
                        self.lines(f, lines, i + 1, close, uncertain);
                    }
                }
                match before {
                    Some(b) => f.macros.insert(key, b),
                    None => f.macros.remove(&key),
                };
            } else {
                // while, program blocks, quietly { }: run once, as far as frds knows.
                self.lines(f, lines, i + 1, close, uncertain);
            }
            i = close + 1;
        }
    }

    /// An `if`/`else if`/`else` chain from the line at `at`; the line after it.
    fn chain(&mut self, f: &mut Frame, lines: &[(u32, String)], mut at: usize, mut opener: String, uncertain: bool) -> usize {
        // Whether an earlier branch ran: Some(false) none did, None not known.
        let mut taken = Some(false);
        loop {
            let close = block_end(lines, at);
            let header = opener.trim_end_matches('{').trim();
            let v = if header == "else" {
                Some(true)
            } else {
                let cond = header.strip_prefix("else").map(str::trim_start).unwrap_or(header);
                super::python::decide(condition(cond.strip_prefix("if").unwrap_or(cond), &f.macros).0)
            };
            let this = match taken {
                Some(true) => Some(false),
                Some(false) => v,
                None => v.filter(|b| !b),
            };
            if this != Some(false) {
                self.lines(f, lines, at + 1, close, uncertain || this.is_none());
            }
            taken = match (taken, this) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            };
            // `} else {` on the closing line, or `else` on the next.
            let Some((_, text)) = lines.get(close) else { return close };
            let mut after = text.trim().trim_start_matches('}').trim().to_string();
            let mut next = close;
            if after.is_empty() {
                if let Some((_, t)) = lines.get(close + 1).filter(|(_, t)| t.split_whitespace().next() == Some("else")) {
                    after = t.trim().to_string();
                    next = close + 1;
                }
            }
            if !after.starts_with("else") {
                return close + 1;
            }
            if after.ends_with('{') {
                opener = after;
                at = next;
                continue;
            }
            // `else command` on one line.
            let this = match taken {
                Some(true) => Some(false),
                Some(false) => Some(true),
                None => None,
            };
            if this != Some(false) {
                let (l, _) = lines[next];
                self.command(f, l, after["else".len()..].trim(), uncertain || this.is_none());
            }
            return next + 1;
        }
    }

    /// One command: a macro defined, a folder moved to, a do-file run, a file read or written.
    fn command(&mut self, f: &mut Frame, line: u32, cmd: &str, uncertain: bool) {
        f.macros.insert("`c(pwd)".into(), self.pwd.clone().unwrap_or_else(|| ".".into()));
        let cmd = strip_prefixes(cmd);
        let ws = words(cmd);
        let Some(first) = ws.first().map(|s| s.as_str()) else { return };
        let rest = &ws[1..];
        // A macro's name written against its `=` or `:` (`global root="C:/proj"`, `local files: dir ...`).
        let apart: Vec<String>;
        let defines = is_abbrev(first, "global", 2) || is_abbrev(first, "local", 3);
        let rest = match rest.first().and_then(|w| w.find(['=', ':']).filter(|i| *i > 0 && !w.starts_with(['"', '`'])).map(|i| (w, i))) {
            Some((w, i)) if defines => {
                apart = [&w[..i], &w[i..=i], &w[i + 1..]].into_iter().filter(|p| !p.is_empty()).map(String::from).chain(rest[1..].iter().cloned()).collect();
                &apart[..]
            }
            // The sign against the value (`local d ="out"`).
            None if defines && rest.get(1).is_some_and(|w| w.len() > 1 && w.starts_with(['=', ':'])) => {
                apart = [rest[0].clone(), rest[1][..1].to_string(), rest[1][1..].to_string()].into_iter().chain(rest[2..].iter().cloned()).collect();
                &apart[..]
            }
            _ => rest,
        };

        // Macro definitions: global name "value", local name value, local name = expression,
        // local name : env NAME, local name : dir "folder" files "*.dta".
        let is_global = is_abbrev(first, "global", 2);
        let is_local = is_abbrev(first, "local", 3);
        if (is_global || is_local) && !rest.is_empty() {
            let key = if is_global { format!("${}", rest[0]) } else { format!("`{}", rest[0]) };
            // Set in a branch frds cannot decide: its value is unknown here.
            if uncertain {
                f.macros.remove(&key);
                f.dropped.insert(key);
                return;
            }
            // A macro named in its own value before it is defined (`local files `files' a.dta`)
            // is empty, as in Stata; one set where frds could not follow stays unknown.
            if !f.dropped.contains(&key) {
                f.macros.entry(key.clone()).or_default();
            }
            let value = match rest.get(1).map(|s| s.as_str()) {
                None => Some(String::new()),
                Some("=") => {
                    let e = cmd.split_once('=').map(|(_, e)| e).unwrap_or("");
                    string_expression(e, &f.macros)
                }
                Some(":") => match rest.get(2).map(|s| s.as_str()) {
                    Some("env") => self.machine.and_then(|m| m.var(rest.get(3).map(|s| s.as_str()).unwrap_or(""))).map(|v| v.replace('\\', "/")),
                    Some("dir") => self.dir_listing(f, &rest[3..]),
                    _ => None,
                },
                Some(_) => {
                    let text = rest[1..].iter().map(|w| unquote(w)).collect::<Vec<_>>().join(" ");
                    // Added to itself while its value is unknown: the whole is unknown too.
                    let name = &rest[0];
                    let names_itself = if is_global { text.contains(&format!("${name}")) || text.contains(&format!("${{{name}}}")) } else { text.contains(&format!("`{name}'")) };
                    if names_itself && !f.macros.contains_key(&key) {
                        None
                    } else {
                        Some(expand(&text, &f.macros).0.trim().to_string())
                    }
                }
            };
            match value {
                Some(v) => {
                    if is_global && self.undecided == 0 && !v.contains(['$', '`']) && !v.is_empty() {
                        self.set.entry(key.clone()).or_default().insert(v.clone());
                    }
                    f.dropped.remove(&key);
                    f.macros.insert(key, v)
                }
                None => {
                    f.dropped.insert(key.clone());
                    f.macros.remove(&key)
                }
            };
            return;
        }
        // Arguments of a program: the words it was called with, `1', `2'..., where known.
        if first == "args" {
            for (k, a) in rest.iter().enumerate() {
                match f.macros.get(&format!("`{}", k + 1)).cloned() {
                    Some(v) => f.macros.insert(format!("`{a}"), v),
                    None => f.macros.remove(&format!("`{a}")),
                };
            }
            return;
        }
        // `syntax [using/] [, saving(string) ...]`: `using' and options from the call's `0'.
        if first == "syntax" {
            self.syntax(f, cmd);
            return;
        }
        // Temporary files live only while the do-file runs.
        if first == "tempfile" {
            f.temps.extend(before_comma(rest).iter().map(|n| format!("`{n}'")));
            return;
        }
        if first == "cd" || first == "chdir" {
            if let Some(dir) = rest.first() {
                let (dir, _) = expand(&unquote(dir), &f.macros);
                self.pwd = Some(match &self.pwd {
                    Some(b) if !super::is_absolute(&dir) => super::join_parts(&[b.clone(), dir]),
                    _ => dir,
                });
                self.moved = true;
            }
            return;
        }
        if first == "setroot" {
            self.setroot(f, cmd["setroot".len()..].trim(), uncertain);
            return;
        }

        // The files, how they are used, and the extension Stata adds when there is none.
        let (files, access, ext): (Vec<String>, Access, Option<&str>) = if matches!(first, "do" | "run" | "include") {
            // Running another do-file reads it.
            (before_comma(rest).iter().take(1).cloned().collect(), Access::Read, Some("do"))
        } else if is_abbrev(first, "use", 1) {
            (using_or_first(rest, false), Access::Read, Some("dta"))
        } else if is_abbrev(first, "append", 2) {
            (using_or_first(rest, true), Access::Read, Some("dta"))
        } else if is_abbrev(first, "merge", 3) || first == "joinby" || first == "cross" {
            (using_only(rest), Access::Read, Some("dta"))
        } else if is_abbrev(first, "save", 2) || first == "saveold" {
            (before_comma(rest).iter().take(1).cloned().collect(), Access::Write, Some("dta"))
        } else if first == "import" && rest.len() > 1 {
            (using_or_first(&rest[1..], false), Access::Read, None)
        } else if first == "export" && rest.len() > 1 {
            // `export excel using "t.xlsx"` or `export excel "t.xlsx"`.
            (using_or_first(&rest[1..], false), Access::Write, None)
        } else if matches!(first, "insheet" | "infile" | "infix") {
            (using_only(rest), Access::Read, None)
        } else if matches!(first, "putdocx" | "putpdf") && rest.first().map(|s| s.as_str()) == Some("save") {
            (before_comma(&rest[1..]).iter().take(1).cloned().collect(), Access::Write, Some(if first == "putdocx" { "docx" } else { "pdf" }))
        } else if matches!(first, "outsheet" | "esttab" | "estout" | "outreg2" | "outreg" | "texsave" | "putdocx") {
            (using_only(rest), Access::Write, None)
        } else if matches!(
            (first, rest.first().map(|s| s.as_str())),
            ("graph" | "gr", Some("export")) | ("putexcel", Some("set")) | ("log", Some("using"))
        ) {
            (before_comma(&rest[1..]).iter().take(1).cloned().collect(), Access::Write, None)
        } else {
            // Not a command frds reads: perhaps a program the project defines.
            self.call(f, first, cmd, uncertain);
            return;
        };

        for w in files {
            if f.temps.iter().any(|t| w.contains(t.as_str())) {
                continue;
            }
            let (target, partial) = expand(&unquote(&w), &f.macros);
            let target = match ext {
                Some(e) => with_ext(target, e),
                None => target,
            };
            let base = self.moved.then(|| self.pwd.clone()).flatten();
            self.out.push((f.path.clone(), FileRef { access, line, target: target.clone(), base, partial }));
            // A do-file run in a branch frds cannot decide may run: its references are worth having.
            if access == Access::Read && ext == Some("do") && !partial {
                let args: Vec<String> = before_comma(rest).iter().skip(1).cloned().collect();
                self.run_child(f, first == "include", &target, &args, uncertain);
            }
        }
    }

    /// `setroot` (a community command): the nearest folder, from the working folder up, holding one
    /// of its markers (`.git`, `README.md`...) is `$root`, or the local `root` with `local`; with
    /// `more`, `$code`, `$data` and the other usual folders under it too. Only whether a marker
    /// exists is asked of the disk. With no root found, nothing is set, as in Stata.
    fn setroot(&mut self, f: &mut Frame, args: &str, uncertain: bool) {
        static OPT: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let opt = OPT.get_or_init(|| regex::Regex::new(r"([A-Za-z]+)\s*(?:\(([^)]*)\))?").unwrap());
        let (opts, _) = expand(args.split_once(',').map_or("", |(_, o)| o), &f.macros);
        let mut markers: Vec<String> = [".here", ".project", ".git", "DESCRIPTION", "LICENSE", "README.md", "project.toml", "manifest.toml", "pyproject.toml"].map(String::from).to_vec();
        let (mut local, mut more) = (false, false);
        for c in opt.captures_iter(&opts) {
            let name = &c[1];
            if is_abbrev(name, "local", 3) {
                local = true;
            } else if is_abbrev(name, "global", 3) {
                local = false;
            } else if name == "more" {
                more = true;
            } else if is_abbrev(name, "search", 3) {
                markers = c.get(2).map_or("", |v| v.as_str()).replace(['"', '`', '\''], " ").split_whitespace().map(String::from).collect();
            } else if is_abbrev(name, "add", 3) {
                // Makes a marker and stops, without looking for the root.
                return;
            }
        }
        let Some(start) = self.working_folder() else { return };
        let Some(root) = start.ancestors().find(|d| markers.iter().any(|m| d.join(m).exists())) else { return };
        let root = root.to_string_lossy().replace('\\', "/");
        let root = if root.len() > 1 && !root.ends_with(":/") { root.trim_end_matches('/').to_string() } else { root };
        let mut set = vec![(if local { "`root" } else { "$root" }, root.clone())];
        if more {
            for (k, sub) in [("$code", "code"), ("$data", "data"), ("$temp", "temp"), ("$log", "log"), ("$input", "input"), ("$output", "output"), ("$figures", "output/figures")] {
                set.push((k, super::join_parts(&[root.clone(), sub.into()])));
            }
        }
        for (key, value) in set {
            // Set in a branch frds cannot decide: unknown here.
            if uncertain {
                f.macros.remove(key);
                f.dropped.insert(key.into());
                continue;
            }
            if key.starts_with('$') && self.undecided == 0 {
                self.set.entry(key.into()).or_default().insert(value.clone());
            }
            f.dropped.remove(key);
            f.macros.insert(key.into(), value);
        }
    }

    /// The working folder on this computer: the folder the run started in (the first do-file's),
    /// or the one it moved to. None where that is not known, or is on another computer.
    fn working_folder(&self) -> Option<PathBuf> {
        let started = self.stack.first()?.parent().filter(|d| d.is_absolute())?;
        let dir = match &self.pwd {
            Some(p) if p.contains(['$', '`']) => return None,
            Some(p) if Path::new(p).is_absolute() => PathBuf::from(p),
            // `~`, or a path absolute only on another system.
            Some(p) if super::is_absolute(p) => return None,
            Some(p) => started.join(p),
            None => started.to_path_buf(),
        };
        let dir = super::normalize(&dir);
        (!super::on_network(&dir)).then_some(dir)
    }

    /// Whether a line calls a program the do-files defined, or one the project has as an `.ado` file.
    fn is_program(&mut self, line: &str) -> bool {
        let cmd = strip_prefixes(line.trim().trim_start_matches('}').trim());
        let first = cmd.split(|c: char| c.is_whitespace() || c == ',').next().unwrap_or("");
        !first.is_empty() && (self.programs.contains_key(first) || self.find_ado(first).is_some())
    }

    fn find_ado(&mut self, name: &str) -> Option<(PathBuf, String)> {
        if name.is_empty() || self.no_ado.contains(name) || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }
        // A project's own helper, not a package shipped in its folder (`estout.ado`, `regsave.ado`),
        // whose workings are not the project's paths.
        let found = self.host.and_then(|h| h.ado(name)).filter(|(_, src)| logical_lines(src).len() <= MOST_ADO_LINES);
        if found.is_none() {
            self.no_ado.insert(name.to_string());
        }
        found
    }

    /// A program called: its body run with the words it was called with. False if `first` is not one.
    fn call(&mut self, f: &mut Frame, first: &str, cmd: &str, uncertain: bool) -> bool {
        if !self.programs.contains_key(first) {
            // A command the project defines in an `.ado` file: read it, defining its programs.
            let Some((path, src)) = self.find_ado(first) else { return false };
            if self.stack.iter().any(|s| super::same_path(s, &path)) {
                return false;
            }
            self.no_ado.insert(first.to_string());
            let globals: HashMap<String, String> = f.macros.iter().filter(|(k, _)| k.starts_with('$')).map(|(k, v)| (k.clone(), v.clone())).collect();
            self.file(&path, &src, globals, None);
            if !self.programs.contains_key(first) {
                return false;
            }
        }
        if self.stack.len() >= MOST_DEPTH {
            return true;
        }
        let Some(program) = self.programs.get(first).cloned() else { return false };
        self.called.insert(first.to_string());
        // The words as the caller sees them: its locals are not the program's.
        let args = expand(cmd[first.len()..].trim(), &f.macros).0;
        let times = self.calls.iter().filter(|(n, _)| n == first).count();
        if times >= MOST_CALLS || !self.calls.insert((first.to_string(), args.clone())) {
            return true;
        }
        let mut frame = Frame { path: program.path.clone(), macros: f.macros.iter().filter(|(k, _)| k.starts_with('$') || k.starts_with("`c(")).map(|(k, v)| (k.clone(), v.clone())).collect(), dropped: HashSet::new(), temps: Vec::new() };
        frame.macros.insert("`0".into(), args.clone());
        for (k, w) in words(&args).iter().take_while(|w| *w != ",").enumerate() {
            frame.macros.insert(format!("`{}", k + 1), unquote(w));
        }
        self.stack.push(program.path.clone());
        self.lines(&mut frame, &program.lines, 0, program.lines.len(), uncertain);
        self.stack.pop();
        // Globals a program sets hold afterwards.
        f.macros.retain(|k, _| !k.starts_with('$'));
        f.macros.extend(frame.macros.into_iter().filter(|(k, _)| k.starts_with('$')));
        true
    }

    /// `syntax`: the file after `using` (`using/` without its quotes) and options taking a value,
    /// from what the program was called with.
    fn syntax(&mut self, f: &mut Frame, spec: &str) {
        let given = f.macros.get("`0").cloned();
        let spec_l = spec.to_lowercase();
        let (main, opts) = given.as_deref().map(|g| g.split_once(',').unwrap_or((g, ""))).unwrap_or(("", ""));
        if spec_l.contains("using") {
            let ws = words(main);
            let v = ws.iter().position(|w| w == "using").and_then(|p| ws.get(p + 1)).map(|w| unquote(w));
            match v.filter(|_| given.is_some()) {
                Some(v) => f.macros.insert("`using".into(), v),
                None => f.macros.remove("`using"),
            };
        }
        if spec_l.contains("anything") {
            match given.as_ref() {
                Some(_) => f.macros.insert("`anything".into(), main.trim().to_string()),
                None => f.macros.remove("`anything"),
            };
        }
        // Options with a value: `saving(string)`, `Outfile(string asis)`.
        static OPT: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let opt = OPT.get_or_init(|| regex::Regex::new(r"\b([A-Za-z][A-Za-z0-9_]*)\((?:string|str|passthru)[^)]*\)").unwrap());
        for c in opt.captures_iter(spec.split_once(',').map_or("", |(_, o)| o)) {
            let name = c[1].to_lowercase();
            let value = given.as_ref().and_then(|_| {
                let re = regex::Regex::new(&format!(r"(?i)\b{}\(([^)]*)\)", regex::escape(&name))).ok()?;
                re.captures(opts).map(|m| unquote(m[1].trim()))
            });
            match value {
                Some(v) => f.macros.insert(format!("`{name}"), v),
                None => f.macros.remove(&format!("`{name}")),
            };
        }
    }

    /// Programs defined and never called: run once, their arguments unknown, so what they read
    /// and write is still listed.
    fn uncalled(&mut self) {
        let mut names: Vec<String> = self.programs.keys().filter(|n| !self.called.contains(*n)).cloned().collect();
        names.sort();
        for name in names {
            let Some(program) = self.programs.get(&name).cloned() else { continue };
            let mut frame = Frame { path: program.path.clone(), macros: HashMap::new(), dropped: HashSet::new(), temps: Vec::new() };
            self.stack.push(program.path.clone());
            self.lines(&mut frame, &program.lines, 0, program.lines.len(), false);
            self.stack.pop();
        }
    }

    /// `local x : dir "folder" files "*.dta"`: the names, quoted as Stata gives them.
    fn dir_listing(&self, f: &Frame, ws: &[String]) -> Option<String> {
        let host = self.host?;
        let (dir, _) = expand(&unquote(ws.first()?), &f.macros);
        let kind = ws.get(1)?.as_str();
        let (pattern, partial) = expand(&unquote(ws.get(2)?), &f.macros);
        if partial || !matches!(kind, "files" | "dirs") {
            return None;
        }
        let names = host.list(&dir, &pattern, kind == "dirs", self.pwd.as_deref(), &f.path)?;
        Some(names.iter().map(|n| format!("\"{n}\"")).collect::<Vec<_>>().join(" "))
    }

    /// Run a do-file another runs: `do` and `run` share globals, `include` its locals too.
    fn run_child(&mut self, f: &mut Frame, include: bool, target: &str, args: &[String], uncertain: bool) {
        let Some(host) = self.host else { return };
        if self.stack.len() >= MOST_DEPTH {
            return;
        }
        let Some((path, src)) = host.script(target, self.pwd.as_deref(), &f.path) else { return };
        if self.stack.iter().any(|p| super::same_path(p, &path)) {
            return;
        }
        if include {
            let saved = std::mem::replace(&mut f.path, path.clone());
            self.stack.push(path);
            let lines = logical_lines(&src);
            self.lines(f, &lines, 0, lines.len(), uncertain);
            self.stack.pop();
            f.path = saved;
            return;
        }
        let globals: HashMap<String, String> = f.macros.iter().filter(|(k, _)| k.starts_with('$')).map(|(k, v)| (k.clone(), v.clone())).collect();
        let key = {
            use std::hash::{Hash, Hasher};
            let mut sorted: Vec<_> = globals.iter().collect();
            sorted.sort();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            sorted.hash(&mut h);
            args.hash(&mut h);
            (path.clone(), h.finish())
        };
        if !self.ran.insert(key) {
            return;
        }
        self.undecided += usize::from(uncertain);
        let after = self.file(&path, &src, globals.clone(), Some(args));
        self.undecided -= usize::from(uncertain);
        f.macros.retain(|k, _| !k.starts_with('$'));
        if uncertain {
            // Run in a branch that may not run: the globals it changed are not known afterwards.
            f.macros.extend(globals.into_iter().filter(|(k, v)| after.get(k) == Some(v)));
        } else {
            f.macros.extend(after);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(src: &str) -> Vec<(Access, u32, String, bool)> {
        extract(src).into_iter().map(|r| (r.access, r.line, r.target, r.partial)).collect()
    }

    /// A root picked by who runs it, which frds may not look up: read as if the first branch
    /// runs, and as if the other does.
    #[test]
    fn a_switch_is_read_both_ways() {
        let src = "if \"`c(username)'\" == \"jane\" {\n    global root \"D:/jane/proj\"\n}\nelse {\n    global root \"C:/proj\"\n}\nuse \"$root/raw/funda.dta\", clear\n";
        let holds = {
            let _a = crate::links::python::Assume::new(true);
            found(src).into_iter().map(|f| f.2).collect::<Vec<_>>()
        };
        let not = {
            let _a = crate::links::python::Assume::new(false);
            found(src).into_iter().map(|f| f.2).collect::<Vec<_>>()
        };
        assert_eq!(holds, ["D:/jane/proj/raw/funda.dta"]);
        assert_eq!(not, ["C:/proj/raw/funda.dta"]);
    }

    #[test]
    fn conditions_in_parentheses_and_joined_are_decided() {
        let t = |src: &str| found(src).into_iter().map(|f| (f.2, f.3)).collect::<Vec<_>>();
        let branch = "{\n    use \"data/full.dta\", clear\n}\nelse {\n    use \"data/test.dta\", clear\n}\n";
        assert_eq!(t(&format!("local mode \"full\"\nif (\"`mode'\" == \"full\") {branch}")), [("data/full.dta".to_string(), false)]);
        assert_eq!(t(&format!("local y 2020\nif (`y' == 2020) {branch}")), [("data/full.dta".to_string(), false)]);
        assert_eq!(t(&format!("local s \"full\"\nif \"`s'\" == \"test\" | \"`s'\" == \"full\" {branch}")), [("data/full.dta".to_string(), false)]);
        assert_eq!(t(&format!("local s \"full\"\nlocal y 2020\nif \"`s'\" == \"full\" & `y' != 2020 {branch}")), [("data/test.dta".to_string(), false)]);
        assert_eq!(t(&format!("local s \"x\"\nif \"`s'\" == \"a\" & \"`s'\" == \"b\" | (\"`s'\" == \"x\") {branch}")), [("data/full.dta".to_string(), false)]);
        // On one line, the command comes after the whole condition.
        assert_eq!(t("local s \"b\"\nif \"`s'\" == \"a\" | \"`s'\" == \"b\" global root \"C:/p\"\nuse \"$root/x.dta\"\n"), [("C:/p/x.dta".to_string(), false)]);
    }

    #[test]
    fn a_macro_named_against_its_sign() {
        let t = |src: &str| found(src).into_iter().map(|f| (f.2, f.3)).collect::<Vec<_>>();
        assert_eq!(t("global root=\"C:/proj\"\nuse \"$root/data/x.dta\"\n"), [("C:/proj/data/x.dta".to_string(), false)]);
        assert_eq!(t("local y=2020\nuse \"data/x`y'.dta\"\n"), [("data/x2020.dta".to_string(), false)]);
        assert_eq!(t("local y = 2020\nuse \"data/x`y'.dta\"\n"), [("data/x2020.dta".to_string(), false)]);
        assert_eq!(t("local d =\"out\"\nsave \"`d'/x.dta\"\n"), [("out/x.dta".to_string(), false)]);
    }

    #[test]
    fn runs_other_do_files() {
        let src = "do \"code/clean\"\nqui run lib/winsor.ado, nostop\ninclude settings.doh\ndoedit x.do\n";
        assert_eq!(
            found(src),
            [
                (Access::Read, 1, "code/clean.do".into(), false),
                (Access::Read, 2, "lib/winsor.ado".into(), false),
                (Access::Read, 3, "settings.doh".into(), false),
            ]
        );
    }

    #[test]
    fn reads_and_writes() {
        let src = r#"
use "raw/funda.dta", clear
merge 1:1 gvkey fyear using raw/names, keep(match)
capture noisily append using "a.dta" b
qui: save clean/funda_clean, replace
use gvkey fyear using "raw/funda.dta" if fyear > 2000
import delimited using "raw/msf.csv", clear
import excel "raw/ratings.xlsx", firstrow
export delimited using "out/table.csv", replace
graph export "figures/fig1.png", replace
esttab m1 m2 using "tables/t1.tex", replace
save, replace
"#;
        assert_eq!(
            found(src),
            [
                (Access::Read, 2, "raw/funda.dta".into(), false),
                (Access::Read, 3, "raw/names.dta".into(), false),
                (Access::Read, 4, "a.dta".into(), false),
                (Access::Read, 4, "b.dta".into(), false),
                (Access::Write, 5, "clean/funda_clean.dta".into(), false),
                (Access::Read, 6, "raw/funda.dta".into(), false),
                (Access::Read, 7, "raw/msf.csv".into(), false),
                (Access::Read, 8, "raw/ratings.xlsx".into(), false),
                (Access::Write, 9, "out/table.csv".into(), false),
                (Access::Write, 10, "figures/fig1.png".into(), false),
                (Access::Write, 11, "tables/t1.tex".into(), false),
            ]
        );
    }

    #[test]
    fn expands_macros() {
        let src = r#"
global root "C:/proj"
global data "$root/data"
local f funda
use "$data/`f'.dta"
use "${data}/raw/msf"
use "$unknown/x.dta"
"#;
        assert_eq!(
            found(src),
            [
                (Access::Read, 5, "C:/proj/data/funda.dta".into(), false),
                (Access::Read, 6, "C:/proj/data/raw/msf.dta".into(), false),
                (Access::Read, 7, "$unknown/x.dta".into(), true),
            ]
        );
    }

    #[test]
    fn ignores_comments_and_joins_lines() {
        let src = "* use \"no.dta\"\n// use no2\n/* use no3\n */ use yes1\nmerge 1:1 id ///\n  using yes2 // trailing\nuse \"http://x//y.dta\"\n";
        let got: Vec<_> = found(src).into_iter().map(|(_, l, t, _)| (l, t)).collect();
        assert_eq!(got, [(4, "yes1.dta".into()), (5, "yes2.dta".into()), (7, "http://x//y.dta".into())]);
    }

    /// Text after `///` is a comment, and the line still goes on.
    #[test]
    fn a_comment_after_a_continuation() {
        let src = "merge 1:1 id /// keys\n  using \"raw/names\"\n";
        assert_eq!(found(src), [(Access::Read, 1, "raw/names.dta".into(), false)]);
    }

    /// After `#delimit ;` a command ends at `;`, over lines; `#delimit cr` goes back.
    #[test]
    fn delimit_semicolon() {
        let src = "#delimit ;\nsave out/clean;\nmerge 1:1 id\n using \"x.dta\"; use\n a;\n#delimit cr\nuse b\n";
        assert_eq!(
            found(src),
            [
                (Access::Write, 2, "out/clean.dta".into(), false),
                (Access::Read, 3, "x.dta".into(), false),
                (Access::Read, 4, "a.dta".into(), false),
                (Access::Read, 7, "b.dta".into(), false),
            ]
        );
    }

    /// `export excel` and `export delimited` with the file first, `putdocx save` and `putpdf save`.
    #[test]
    fn exports_without_using() {
        let src = "export excel \"tables/t1.xlsx\", firstrow(var) replace\nexport delimited \"x.csv\"\nputdocx save \"x.docx\", replace\nputpdf save \"x.pdf\"\n";
        assert_eq!(
            found(src),
            [
                (Access::Write, 1, "tables/t1.xlsx".into(), false),
                (Access::Write, 2, "x.csv".into(), false),
                (Access::Write, 3, "x.docx".into(), false),
                (Access::Write, 4, "x.pdf".into(), false),
            ]
        );
    }

    #[test]
    fn skips_tempfiles() {
        let src = "tempfile names t2\nsave `names'\nmerge 1:1 id using \"`t2'\"\nsave real\n";
        let got: Vec<_> = found(src).into_iter().map(|(_, _, t, _)| t).collect();
        assert_eq!(got, ["real.dta"]);
    }

    #[test]
    fn follows_cd() {
        let r = extract("cd \"C:/proj\"\ncd data\nuse x\n");
        assert_eq!(r[0].base.as_deref(), Some("C:/proj/data"));
    }
}

#[cfg(test)]
mod run_tests {
    use super::*;

    #[test]
    fn numlists() {
        assert_eq!(numlist("2020 (5) 2030").unwrap(), ["2020", "2025", "2030"]);
        assert_eq!(numlist("1/3 7").unwrap(), ["1", "2", "3", "7"]);
        assert_eq!(numlist("10(-5)0").unwrap(), ["10", "5", "0"]);
    }

    #[test]
    fn loops_run_over_their_values() {
        let src = "foreach y in 2001 2002 {\n  use \"raw/data_`y'.dta\"\n}\nforvalues k = 1/2 {\n  save out_`k'\n}\nlocal list a b\nforeach f of local list {\n  use `f'\n}\n";
        let got: Vec<String> = extract(src).into_iter().map(|r| r.target).collect();
        assert_eq!(got, ["raw/data_2001.dta", "raw/data_2002.dta", "out_1.dta", "out_2.dta", "a.dta", "b.dta"]);
    }

    #[test]
    fn nested_macros_and_globals_set_later() {
        let src = "global temp \"$data/temp\"\nglobal data \"D:/d\"\nlocal n 2\nlocal file2 x\nuse \"$temp/`file`n''\"\n";
        let got: Vec<(String, bool)> = extract(src).into_iter().map(|r| (r.target, r.partial)).collect();
        assert_eq!(got, [("D:/d/temp/x.dta".to_string(), false)]);
    }

    #[test]
    fn a_list_naming_itself_ends() {
        let src = "foreach v in a b {\n local list `list' `v'\n}\nuse \"`list'\"\n";
        assert_eq!(extract(src).len(), 1);
    }

    /// A list of files built in a loop, then read in another.
    #[test]
    fn a_list_built_in_a_loop() {
        let src = "foreach y in 2001 2002 {\n  local files `files' raw_`y'.dta\n}\nforeach f of local files {\n  use `f'\n}\n";
        let got: Vec<(String, bool)> = extract(src).into_iter().map(|r| (r.target, r.partial)).collect();
        assert_eq!(got, [("raw_2001.dta".to_string(), false), ("raw_2002.dta".to_string(), false)]);
    }

    #[test]
    fn a_list_set_where_frds_cannot_follow_stays_unknown() {
        // Whether `files` holds a.dta depends on $mode, so the list is not just b.dta.
        let src = "if \"$mode\" == \"a\" {\n  local files a.dta\n}\nlocal files `files' b.dta\nforeach f of local files {\n  use `f'\n}\n";
        let got: Vec<(String, bool)> = extract(src).into_iter().map(|r| (r.target, r.partial)).collect();
        assert_ne!(got, [("b.dta".to_string(), false)]);
        assert!(got.iter().all(|(t, _)| !t.contains("b.dta b.dta")), "{got:?}");
    }
}

#[cfg(test)]
mod program_tests {
    use super::*;

    #[test]
    fn programs_run_where_they_are_called() {
        let src = r#"
program define clean_year
    args year
    use "raw/firms_`year'.dta", clear
    save "clean/firms_`year'", replace
end
program define export_table
    syntax using/ [, title(string)]
    esttab m1 using "`using'", replace
end
program never_called
    args f
    use "`f'"
end
foreach y in 2001 2002 {
    clean_year `y'
}
export_table using "tables/t1.tex", title("x")
"#;
        let got: Vec<(String, bool)> = extract(src).into_iter().map(|r| (r.target, r.partial)).collect();
        assert_eq!(
            got,
            [
                ("raw/firms_2001.dta".to_string(), false),
                ("clean/firms_2001.dta".to_string(), false),
                ("raw/firms_2002.dta".to_string(), false),
                ("clean/firms_2002.dta".to_string(), false),
                ("tables/t1.tex".to_string(), false),
                ("`f'.dta".to_string(), true),
            ]
        );
    }
}

#[cfg(test)]
mod nested_tests {
    use super::*;

    #[test]
    fn unknown_macros_inside_unknown_macros() {
        let m = HashMap::new();
        assert_eq!(expand("`file`n''.dta", &m), ("`file`n''.dta".to_string(), true));
        let (t, p) = expand("$root/`a`b`c'''/x", &m);
        assert!(p && !t.contains('\u{1}'), "{t:?}");
    }
}

#[cfg(test)]
mod setroot_tests {
    use super::*;
    use crate::links::project::{resolve, Project};

    const MARKERS: [&str; 9] = [".here", ".project", ".git", "DESCRIPTION", "LICENSE", "README.md", "project.toml", "manifest.toml", "pyproject.toml"];

    /// A made-up project's files written to a new folder, and every script's references.
    fn project(files: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf, HashMap<PathBuf, Vec<FileRef>>) {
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
        let out = resolve(&Project::new(&root, &paths, &read), None);
        (dir, root, out)
    }

    fn of(out: &HashMap<PathBuf, Vec<FileRef>>, name: &str) -> Vec<(String, bool)> {
        out.iter().find(|(k, _)| k.ends_with(name)).map(|(_, v)| v.iter().map(|r| (r.target.clone(), r.partial)).collect()).unwrap_or_default()
    }

    fn slash(p: &Path) -> String {
        p.to_string_lossy().replace('\\', "/")
    }

    /// `setroot, more` in `code/main.do` finds the root by its README, and the folders it sets
    /// reach the do-files the master runs.
    #[test]
    fn globals_reach_the_do_files_run() {
        let (_d, root, out) = project(&[
            ("README.md", "x"),
            ("code/main.do", "setroot, more verbose\ndo \"${code}/clean.do\"\nlog using \"${log}/main.log\"\n"),
            ("code/clean.do", "use \"${data}/raw.dta\"\nsave \"${temp}/x.dta\", replace\ngraph export \"$figures/f1.png\"\n"),
        ]);
        let r = slash(&root);
        assert_eq!(of(&out, "main.do"), [(format!("{r}/code/clean.do"), false), (format!("{r}/log/main.log"), false)]);
        assert_eq!(of(&out, "clean.do"), [(format!("{r}/data/raw.dta"), false), (format!("{r}/temp/x.dta"), false), (format!("{r}/output/figures/f1.png"), false)]);
    }

    /// A do-file run without arguments has `1' empty, so its `if` is decided; with one, that one.
    #[test]
    fn arguments_a_master_gives_a_do_file() {
        let (_d, _root, out) = project(&[
            ("code/main.do", "global grid_out \"../out\"\ndo grid.do\ndo grid.do nosole\n"),
            ("code/grid.do", "local variant \"`1'\"\nif \"`variant'\" == \"nosole\" global out \"${grid_out}/grid_nosole\"\nelse global out \"${grid_out}/grid\"\nsave \"${out}/r.dta\", replace\n"),
        ]);
        let got = of(&out, "grid.do");
        assert!(got.contains(&("../out/grid/r.dta".into(), false)), "{got:?}");
        assert!(got.contains(&("../out/grid_nosole/r.dta".into(), false)), "{got:?}");
    }

    /// The marker two folders up, a `.git` folder, and the root's own globals only, without `more`.
    #[test]
    fn a_marker_two_folders_up() {
        let (d, root, _) = project(&[("code/stata/main.do", "")]);
        std::fs::create_dir_all(root.join(".git")).unwrap();
        let src = "qui setroot\nuse \"$root/data/a.dta\"\nuse \"$data/b.dta\"\n";
        std::fs::write(root.join("code/stata/main.do"), src).unwrap();
        let files = vec![root.join("code/stata/main.do")];
        let read = |p: &Path| std::fs::read_to_string(p).ok();
        let out = resolve(&Project::new(&root, &files, &read), None);
        let got = of(&out, "main.do");
        assert_eq!(got[0], (format!("{}/data/a.dta", slash(&root)), false));
        assert!(got[1].1, "{got:?}");
        drop(d);
    }

    /// `search()` replaces the markers: the nearest folder with one of those given is the root,
    /// though a README is nearer.
    #[test]
    fn search_names_the_markers() {
        let (_d, root, out) = project(&[
            ("study.marker", ""),
            ("paper/README.md", ""),
            ("paper/code/main.do", "setroot, sea(\"study.marker\") more\nuse \"$input/a.dta\"\n"),
        ]);
        assert_eq!(of(&out, "main.do"), [(format!("{}/input/a.dta", slash(&root)), false)]);
    }

    /// With `local`, the root is the do-file's local `root`, not a global.
    #[test]
    fn local_sets_a_local() {
        let (_d, root, out) = project(&[("LICENSE", ""), ("code/main.do", "setroot, loc\nuse \"`root'/a.dta\"\nuse \"$root/b.dta\"\n")]);
        let got = of(&out, "main.do");
        assert_eq!(got[0], (format!("{}/a.dta", slash(&root)), false));
        assert!(got[1].1, "{got:?}");
    }

    /// No marker anywhere up: nothing is set, and paths built on the globals stay unknown.
    #[test]
    fn no_marker_sets_nothing() {
        let (_d, _root, out) = project(&[("code/main.do", "setroot, search(frds_made_up_marker_none) more\nuse \"$data/a.dta\"\nuse \"$root/b.dta\"\n")]);
        assert!(of(&out, "main.do").iter().all(|(t, p)| *p && t.starts_with('$')), "{:?}", of(&out, "main.do"));
        // With the usual markers too, where no folder above the temporary one has one.
        let (_d, root, out) = project(&[("code/main.do", "setroot, more\nuse \"$data/a.dta\"\n")]);
        if root.ancestors().any(|d| MARKERS.iter().any(|m| d.join(m).exists())) {
            return;
        }
        assert!(of(&out, "main.do").iter().all(|(_, p)| *p), "{:?}", of(&out, "main.do"));
    }

    /// `add()` makes a marker and stops: it sets nothing.
    #[test]
    fn add_sets_nothing() {
        let (_d, _root, out) = project(&[("README.md", ""), ("main.do", "setroot, add(.here)\nuse \"$root/a.dta\"\n")]);
        assert!(of(&out, "main.do").iter().all(|(_, p)| *p));
    }
}
