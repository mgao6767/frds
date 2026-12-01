//! Pattern rules for Stata do-files.

use std::collections::HashMap;

use super::{Access, FileRef};

/// Join `///` continuations and remove comments, keeping each command on the
/// line where it starts.
pub(crate) fn logical_lines(src: &str) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    let mut in_block = false;
    let mut pending: Option<(u32, String)> = None;
    for (i, raw) in src.lines().enumerate() {
        let mut line = String::new();
        let mut chars = raw.chars().peekable();
        let mut quote = false;
        let mut prev_space = true;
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
                break; // `//` and `///` comments run to the end of the line
            }
            prev_space = c.is_whitespace();
            line.push(c);
        }
        let continues = raw.trim_end().ends_with("///");
        let start = (i + 1) as u32;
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

/// Expand `$name`, `${name}` and `` `name' `` using known macros.
fn expand(s: &str, macros: &HashMap<String, String>) -> (String, bool) {
    let mut out = String::new();
    let mut partial = false;
    let b: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == '$' {
            let (name, next) = if b.get(i + 1) == Some(&'{') {
                let end = b[i + 2..].iter().position(|&c| c == '}').map(|p| i + 2 + p);
                match end {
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
        } else if c == '`' {
            match b[i + 1..].iter().position(|&c| c == '\'') {
                Some(p) => {
                    let name: String = b[i + 1..i + 1 + p].iter().collect();
                    match macros.get(&format!("`{name}")) {
                        Some(v) => out.push_str(v),
                        None => {
                            partial = true;
                            out.push_str(&format!("`{name}'"));
                        }
                    }
                    i += p + 2;
                }
                None => {
                    out.push(c);
                    i += 1;
                }
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    (out, partial)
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

/// One `{ ... }` block: whether it runs on this computer (as far as frds
/// can tell), and whether that is uncertain.
#[derive(Clone, Copy)]
struct Block {
    runs: bool,
    uncertain: bool,
    /// For if/else chains: whether an earlier branch was taken (None: unknown).
    taken: Option<bool>,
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
    let end = s.find(|c: char| c.is_whitespace() || "=!<>{".contains(c)).unwrap_or(s.len());
    (s[..end].to_string(), &s[end..])
}

/// A condition such as `"`c(username)'" == "adrian"`: whether it holds, if
/// frds can tell, and the text after it.
fn condition<'a>(s: &'a str, macros: &HashMap<String, String>) -> (Option<bool>, &'a str) {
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

#[cfg(test)]
pub fn extract(src: &str) -> Vec<FileRef> {
    extract_on(src, None)
}

/// With `machine`, `c(username)`, `c(hostname)`, `c(os)` and `: env` are
/// answered from this computer, so conditions on them can be decided.
pub fn extract_on(src: &str, machine: Option<&super::Machine>) -> Vec<FileRef> {
    let mut macros: HashMap<String, String> = HashMap::new();
    if let Some(m) = machine {
        for (k, v) in [("username", &m.user), ("hostname", &m.host), ("os", &m.os)] {
            macros.insert(format!("`c({k})"), v.clone());
        }
    }
    let mut base: Option<String> = None;
    let mut temps: Vec<String> = Vec::new();
    let mut out = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    // The block just closed, for an `else` that follows it.
    let mut closed: Option<Block> = None;

    for (line, text) in logical_lines(src) {
        let mut text = text;
        if let Some(m) = machine {
            text = env_re().replace_all(&text, |c: &regex::Captures| m.var(&c[1]).unwrap_or_default().replace('\\', "/")).into_owned();
        }
        // Blocks: `}` closes one; `if ... {`, `else {` and loops open one.
        let mut cmd = text.trim();
        while let Some(r) = cmd.strip_prefix('}') {
            closed = blocks.pop();
            cmd = r.trim_start();
        }
        let parent = blocks.last().copied().unwrap_or(Block { runs: true, uncertain: false, taken: None });
        let opens = cmd.ends_with('{');
        let mut uncertain = parent.uncertain;
        let mut cmd_text: &str = cmd;
        let head = cmd.split_whitespace().next().unwrap_or("");
        if head == "else" {
            let prev = closed.take().unwrap_or(Block { runs: true, uncertain: true, taken: None });
            let after = cmd["else".len()..].trim_start();
            let (v, _) = match after.strip_prefix("if ") {
                Some(c) => condition(c, &macros),
                None => (Some(true), ""),
            };
            let v = match prev.taken {
                Some(true) => Some(false),
                Some(false) => v,
                None => None,
            };
            blocks.push(Block {
                runs: parent.runs && v != Some(false),
                uncertain: parent.uncertain || v.is_none(),
                taken: match (prev.taken, v) {
                    (Some(true), _) | (_, Some(true)) => Some(true),
                    (Some(false), Some(false)) => Some(false),
                    _ => None,
                },
            });
            continue;
        }
        if head == "if" {
            let (v, rest) = condition(&cmd[2..], &macros);
            if opens {
                blocks.push(Block { runs: parent.runs && v != Some(false), uncertain: parent.uncertain || v.is_none(), taken: v });
                continue;
            }
            // `if cond command` on one line.
            if v == Some(false) || v.is_none() && rest.trim().is_empty() {
                continue;
            }
            uncertain |= v.is_none();
            cmd_text = rest.trim();
        } else if opens {
            // foreach, forvalues, while, program blocks: run, as far as frds knows.
            blocks.push(Block { runs: parent.runs, uncertain: parent.uncertain, taken: None });
            cmd_text = cmd.trim_end_matches('{').trim_end();
        }
        if !parent.runs {
            continue;
        }

        let cmd = strip_prefixes(cmd_text);
        let ws = words(cmd);
        let Some(first) = ws.first().map(|s| s.as_str()) else { continue };
        let rest = &ws[1..];

        // Macro definitions: global name "value" / local name value
        let is_global = is_abbrev(first, "global", 2);
        let is_local = is_abbrev(first, "local", 3);
        let env_def = machine.is_some() && rest.len() >= 3 && rest[1] == ":" && rest[2] == "env";
        if (is_global || is_local) && rest.len() >= 2 && ((rest[1] != "=" && rest[1] != ":") || env_def) {
            let key = if is_global { format!("${}", rest[0]) } else { format!("`{}", rest[0]) };
            // Set in a branch frds cannot decide: its value is unknown here.
            if uncertain {
                macros.remove(&key);
                continue;
            }
            let value = if env_def {
                machine.and_then(|m| m.var(rest.get(3).map(|s| s.as_str()).unwrap_or(""))).unwrap_or_default().replace('\\', "/")
            } else {
                expand(&rest[1..].iter().map(|w| unquote(w)).collect::<Vec<_>>().join(" "), &macros).0
            };
            macros.insert(key, value);
            continue;
        }

        // Temporary files live only while the do-file runs.
        if first == "tempfile" {
            temps.extend(before_comma(rest).iter().map(|n| format!("`{n}'")));
            continue;
        }

        // The files, how they are used, and the extension Stata adds when there is none.
        let (files, access, ext): (Vec<String>, Access, Option<&str>) = if first == "cd" {
            if let Some(dir) = rest.first() {
                let (dir, _) = expand(&unquote(dir), &macros);
                base = Some(match &base {
                    Some(b) if !super::is_absolute(&dir) => super::join_parts(&[b.clone(), dir]),
                    _ => dir,
                });
            }
            continue;
        } else if matches!(first, "do" | "run" | "include") {
            // Running another do-file reads it.
            (before_comma(rest).iter().take(1).cloned().collect(), Access::Read, Some("do"))
        } else if is_abbrev(first, "use", 1) {
            (using_or_first(rest, false), Access::Read, Some("dta"))
        } else if is_abbrev(first, "append", 2) {
            // append using a b c
            (using_or_first(rest, true), Access::Read, Some("dta"))
        } else if is_abbrev(first, "merge", 3) || first == "joinby" || first == "cross" {
            (using_only(rest), Access::Read, Some("dta"))
        } else if is_abbrev(first, "save", 2) || first == "saveold" {
            (before_comma(rest).iter().take(1).cloned().collect(), Access::Write, Some("dta"))
        } else if first == "import" && rest.len() > 1 {
            (using_or_first(&rest[1..], false), Access::Read, None)
        } else if first == "export" && rest.len() > 1 {
            (using_only(&rest[1..]), Access::Write, None)
        } else if matches!(first, "insheet" | "infile" | "infix") {
            (using_only(rest), Access::Read, None)
        } else if matches!(first, "outsheet" | "esttab" | "estout" | "outreg2" | "outreg" | "texsave" | "putdocx") {
            (using_only(rest), Access::Write, None)
        } else if matches!(
            (first, rest.first().map(|s| s.as_str())),
            ("graph" | "gr", Some("export")) | ("putexcel", Some("set")) | ("log", Some("using"))
        ) {
            (before_comma(&rest[1..]).iter().take(1).cloned().collect(), Access::Write, None)
        } else {
            continue;
        };

        for f in files {
            if temps.iter().any(|t| f.contains(t.as_str())) {
                continue;
            }
            let (target, partial) = expand(&unquote(&f), &macros);
            let target = match ext {
                Some(e) => with_ext(target, e),
                None => target,
            };
            out.push(FileRef { access, line, target, base: base.clone(), partial });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(src: &str) -> Vec<(Access, u32, String, bool)> {
        extract(src).into_iter().map(|r| (r.access, r.line, r.target, r.partial)).collect()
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
