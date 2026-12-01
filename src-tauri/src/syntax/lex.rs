//! Hand-written readers for SQL, Julia and shell scripts. Their tree-sitter
//! grammars would add about 21 MB to the app for what a lexer finds well:
//! comments, and a few kinds of definition.

use std::ops::Range;
use std::sync::OnceLock;

use regex::Regex;

use super::{split_comments, Def, DefKind, Reading};
use crate::links::line_of;

/// Comment and string ranges, found by one pass over the text.
struct Lexed {
    comments: Vec<Range<usize>>,
    strings: Vec<Range<usize>>,
}

impl Lexed {
    /// The text with comments and string contents blanked, lines kept.
    fn code_only(&self, src: &str) -> String {
        let mut all: Vec<Range<usize>> = self.comments.iter().chain(&self.strings).cloned().collect();
        all.sort_by_key(|r| r.start);
        split_comments(src, &all).0
    }
}

/// The end of a quoted run starting at `i` (on the quote), past the closing
/// quote; a backslash escapes when `escapes`, a doubled quote always does.
fn quoted(b: &[u8], i: usize, q: u8, escapes: bool) -> usize {
    let mut j = i + 1;
    while j < b.len() {
        if escapes && b[j] == b'\\' {
            j += 2;
            continue;
        }
        if b[j] == q {
            if b.get(j + 1) == Some(&q) && !escapes {
                j += 2;
                continue;
            }
            return j + 1;
        }
        j += 1;
    }
    b.len()
}

fn line_end(b: &[u8], i: usize) -> usize {
    b[i..].iter().position(|&c| c == b'\n').map_or(b.len(), |p| i + p)
}

// --- SQL ---------------------------------------------------------------------

fn lex_sql(src: &str) -> Lexed {
    let b = src.as_bytes();
    let (mut comments, mut strings) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < b.len() {
        match (b[i], b.get(i + 1)) {
            (b'-', Some(b'-')) => {
                let e = line_end(b, i);
                comments.push(i..e);
                i = e;
            }
            (b'/', Some(b'*')) => {
                let e = src[i + 2..].find("*/").map_or(b.len(), |p| i + 2 + p + 2);
                comments.push(i..e);
                i = e;
            }
            (b'\'', _) => {
                let e = quoted(b, i, b'\'', false);
                strings.push(i..e);
                i = e;
            }
            // Quoted names stay: they are names, not text.
            (b'"', _) => i = quoted(b, i, b'"', false),
            _ => i += 1,
        }
    }
    Lexed { comments, strings }
}

const SQL_CLAUSES: &[&str] = &[
    "select", "from", "join", "where", "group", "order", "having", "on", "using", "limit", "window", "qualify", "union", "values", "set", "into",
    "returning", "pivot", "unpivot",
];

/// Tables and views an SQL script creates, and the columns its SELECTs name
/// with `AS` (not table aliases, not `CAST(x AS type)`).
fn sql_defs(src: &str, code: &str) -> Vec<Def> {
    let b = code.as_bytes();
    let mut tokens: Vec<(usize, String)> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80 {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] >= 0x80) {
                i += 1;
            }
            tokens.push((s, code[s..i].to_string()));
        } else if c == b'"' {
            let e = quoted(b, i, b'"', false);
            tokens.push((i, code[i + 1..e.saturating_sub(1).max(i + 1)].replace("\"\"", "\"")));
            i = e;
        } else {
            if !c.is_ascii_whitespace() {
                tokens.push((i, (c as char).to_string()));
            }
            i += 1;
        }
    }
    let is_name = |t: &str| t.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_');
    let mut out = Vec::new();
    // Per open parenthesis: the word before it, and the clause inside it.
    let mut stack: Vec<(String, String)> = vec![(String::new(), String::new())];
    let mut k = 0;
    while k < tokens.len() {
        let t = tokens[k].1.to_ascii_lowercase();
        match t.as_str() {
            "(" => {
                let before = if k > 0 { tokens[k - 1].1.to_ascii_lowercase() } else { String::new() };
                stack.push((before, String::new()));
            }
            ")" => {
                if stack.len() > 1 {
                    stack.pop();
                }
            }
            "create" => {
                let mut j = k + 1;
                let skip = ["or", "replace", "temp", "temporary", "materialized", "unlogged", "local", "global"];
                while j < tokens.len() && skip.contains(&tokens[j].1.to_ascii_lowercase().as_str()) {
                    j += 1;
                }
                if j < tokens.len() && matches!(tokens[j].1.to_ascii_lowercase().as_str(), "table" | "view") {
                    j += 1;
                    while j < tokens.len() && matches!(tokens[j].1.to_ascii_lowercase().as_str(), "if" | "not" | "exists") {
                        j += 1;
                    }
                    // `schema.name`: the last part is the table.
                    while j + 2 < tokens.len() && tokens[j + 1].1 == "." {
                        j += 2;
                    }
                    if let Some((at, name)) = tokens.get(j) {
                        if is_name(name) {
                            out.push(Def { name: name.clone(), kind: DefKind::Table, line: line_of(src, *at) });
                        }
                    }
                }
            }
            "as" => {
                let top = stack.last().unwrap();
                let in_cast = matches!(top.0.as_str(), "cast" | "try_cast");
                if let Some((at, name)) = tokens.get(k + 1) {
                    let lower = name.to_ascii_lowercase();
                    if !in_cast && top.1 == "select" && is_name(name) && !SQL_CLAUSES.contains(&lower.as_str()) && lower != "with" {
                        out.push(Def { name: name.clone(), kind: DefKind::Column, line: line_of(src, *at) });
                    }
                }
            }
            w if SQL_CLAUSES.contains(&w) => stack.last_mut().unwrap().1 = w.to_string(),
            _ => {}
        }
        k += 1;
    }
    out
}

pub(super) fn read_sql(src: &str) -> Reading {
    let lexed = lex_sql(src);
    let defs = sql_defs(src, &lexed.code_only(src));
    Reading { comments: lexed.comments, defs }
}

// --- Julia -------------------------------------------------------------------

fn lex_julia(src: &str) -> Lexed {
    let b = src.as_bytes();
    let (mut comments, mut strings) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'#' if b.get(i + 1) == Some(&b'=') => {
                // `#= ... =#`, which may nest.
                let (s, mut depth) = (i, 0);
                while i < b.len() {
                    if b[i..].starts_with(b"#=") {
                        depth += 1;
                        i += 2;
                    } else if b[i..].starts_with(b"=#") {
                        depth -= 1;
                        i += 2;
                        if depth == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
                comments.push(s..i);
            }
            b'#' => {
                let e = line_end(b, i);
                comments.push(i..e);
                i = e;
            }
            b'"' if b[i..].starts_with(b"\"\"\"") => {
                let e = src[i + 3..].find("\"\"\"").map_or(b.len(), |p| i + 3 + p + 3);
                strings.push(i..e);
                i = e;
            }
            b'"' => {
                let e = quoted(b, i, b'"', true);
                strings.push(i..e);
                i = e;
            }
            // A character literal, unless the quote transposes what precedes it.
            b'\'' if i == 0 || !(b[i - 1].is_ascii_alphanumeric() || matches!(b[i - 1], b'_' | b')' | b']' | b'\'')) => {
                let e = quoted(b, i, b'\'', true).min(line_end(b, i));
                strings.push(i..e);
                i = e.max(i + 1);
            }
            _ => i += 1,
        }
    }
    Lexed { comments, strings }
}

fn julia_res() -> &'static [(Regex, DefKind)] {
    static RES: OnceLock<Vec<(Regex, DefKind)>> = OnceLock::new();
    RES.get_or_init(|| {
        [
            (r"^\s*function\s+(?:[\w.]+\.)?(\w+!?)\s*[({]", DefKind::Function),
            (r"^\s*(\w+!?)\s*\([^=]*\)\s*=[^=]", DefKind::Function),
            (r"^\s*\w+\.(\w+)\s*=[^=]", DefKind::Column),
            (r"\[\s*[!:]\s*,\s*:(\w+)\s*\]\s*=[^=]", DefKind::Column),
        ]
        .into_iter()
        .map(|(re, k)| (Regex::new(re).unwrap(), k))
        .collect()
    })
}

pub(super) fn read_julia(src: &str) -> Reading {
    let lexed = lex_julia(src);
    Reading { defs: line_defs(&lexed.code_only(src), julia_res()), comments: lexed.comments }
}

// --- Shell -------------------------------------------------------------------

fn lex_shell(src: &str) -> Lexed {
    let b = src.as_bytes();
    let (mut comments, mut strings) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            // `#` starts a comment only at the start of a word: not `$#` or `${#x}`.
            b'#' if i == 0 || b[i - 1].is_ascii_whitespace() || b[i - 1] == b';' => {
                let e = line_end(b, i);
                comments.push(i..e);
                i = e;
            }
            b'\'' => {
                let e = src[i + 1..].find('\'').map_or(b.len(), |p| i + 1 + p + 1);
                strings.push(i..e);
                i = e;
            }
            b'"' => {
                let e = quoted(b, i, b'"', true);
                strings.push(i..e);
                i = e;
            }
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
    Lexed { comments, strings }
}

fn shell_res() -> &'static [(Regex, DefKind)] {
    static RES: OnceLock<Vec<(Regex, DefKind)>> = OnceLock::new();
    RES.get_or_init(|| {
        [(r"^\s*function\s+([\w.:-]+)", DefKind::Function), (r"^\s*([\w.:-]+)\s*\(\s*\)", DefKind::Function)]
            .into_iter()
            .map(|(re, k)| (Regex::new(re).unwrap(), k))
            .collect()
    })
}

pub(super) fn read_shell(src: &str) -> Reading {
    let lexed = lex_shell(src);
    Reading { defs: line_defs(&lexed.code_only(src), shell_res()), comments: lexed.comments }
}

/// Definitions matched line by line; the first pattern that matches a line wins.
fn line_defs(code: &str, res: &[(Regex, DefKind)]) -> Vec<Def> {
    let mut out = Vec::new();
    for (n, line) in code.lines().enumerate() {
        if let Some((c, kind)) = res.iter().find_map(|(re, k)| re.captures(line).map(|c| (c, *k))) {
            out.push(Def { name: c[1].to_string(), kind, line: n as u32 + 1 });
        }
    }
    out
}
