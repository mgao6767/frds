//! Reading scripts by their syntax: where the comments are, and what a
//! script defines (functions, programs, tables) or sets (dataset columns).
//!
//! Python, R, SQL, Julia and shell scripts are parsed with tree-sitter.
//! Stata has no tree-sitter grammar mature and licensed for use, so Stata and
//! LaTeX are read by small hand-written lexers behind the same interface.
//! Nothing here fails: a file that does not parse is all code with no
//! definitions.

use std::collections::HashSet;
use std::ops::{ControlFlow, Range};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use serde::Serialize;
use streaming_iterator::StreamingIterator;
use tree_sitter::{Language, Parser, Query, QueryCursor};

use crate::links::stata;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Stata,
    Python,
    R,
    Sql,
    Julia,
    Shell,
    Tex,
}

/// The language of a script, from its name. Notebooks count as Python: their
/// code cells are what is read.
pub fn lang_of(path: &Path) -> Option<Lang> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match ext.as_str() {
        "do" | "ado" => Lang::Stata,
        "py" | "ipynb" => Lang::Python,
        "r" => Lang::R,
        "sql" => Lang::Sql,
        "jl" => Lang::Julia,
        "sh" | "bash" | "zsh" => Lang::Shell,
        "tex" | "sty" | "cls" => Lang::Tex,
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DefKind {
    Function,
    Class,
    /// A Stata program.
    Program,
    /// A table or view an SQL script creates.
    Table,
    /// A dataset column the script creates or sets.
    Column,
    /// A column the script changes (Stata `replace`, `+=`).
    Change,
    /// A name given a value in the script: an assignment, a parameter, a
    /// loop variable or an import's alias.
    Variable,
    /// A Stata macro: `local`, `global`, `tempfile` and loop variables.
    Macro,
}

impl DefKind {
    pub fn as_str(self) -> &'static str {
        match self {
            DefKind::Function => "function",
            DefKind::Class => "class",
            DefKind::Program => "program",
            DefKind::Table => "table",
            DefKind::Column => "column",
            DefKind::Change => "change",
            DefKind::Variable => "variable",
            DefKind::Macro => "macro",
        }
    }

    /// Kinds that only matter inside the script, left out of search.
    pub const LOCAL: &'static str = "('variable', 'macro')";
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Def {
    pub name: String,
    pub kind: DefKind,
    /// 1-based.
    pub line: u32,
}

#[derive(Debug, Default)]
pub struct Reading {
    /// Byte ranges of comments, in order and not overlapping.
    pub comments: Vec<Range<usize>>,
    pub defs: Vec<Def>,
}

/// How long one file may take to parse; anything slower is read as all code.
const BUDGET: Duration = Duration::from_secs(2);

pub fn read(lang: Lang, src: &str) -> Reading {
    let mut r = match lang {
        Lang::Stata => read_stata(src),
        Lang::Tex => Reading { comments: tex_comments(src), defs: Vec::new() },
        Lang::Sql => {
            let mut r = read_tree(lang, src);
            for t in sql_tables(src, &r.comments) {
                if !r.defs.iter().any(|d| d.kind == DefKind::Table && d.line == t.line) {
                    r.defs.push(t);
                }
            }
            r.defs.sort_by_key(|d| d.line);
            r
        }
        _ => read_tree(lang, src),
    };
    r.comments.sort_by_key(|c| c.start);
    // Merge overlaps, e.g. a docstring inside a captured statement.
    let mut merged: Vec<Range<usize>> = Vec::new();
    for c in r.comments {
        match merged.last_mut() {
            Some(m) if c.start <= m.end => m.end = m.end.max(c.end),
            _ => merged.push(c),
        }
    }
    r.comments = merged;
    // Quoted names, as SQL allows: "Label Name".
    for d in &mut r.defs {
        if d.name.len() >= 2 && (d.name.starts_with('"') && d.name.ends_with('"') || d.name.starts_with('`') && d.name.ends_with('`')) {
            d.name = d.name[1..d.name.len() - 1].to_string();
        }
    }
    r.defs.retain(|d| !d.name.is_empty() && !d.name.starts_with('.'));
    r.defs.dedup();
    r
}

/// The source with comments blanked out, and the comments with everything
/// else blanked out. Line breaks stay in both, so line numbers still match
/// the file.
pub fn split_comments(src: &str, comments: &[Range<usize>]) -> (String, String) {
    let mut code = String::with_capacity(src.len());
    let mut notes = String::with_capacity(src.len());
    let mut at = 0;
    for c in comments {
        let (s, e) = (c.start.min(src.len()), c.end.min(src.len()));
        if s < at || !src.is_char_boundary(s) || !src.is_char_boundary(e) {
            continue;
        }
        code.push_str(&src[at..s]);
        notes.push_str(&blank(&src[at..s]));
        code.push_str(&blank(&src[s..e]));
        notes.push_str(&src[s..e]);
        at = e;
    }
    code.push_str(&src[at..]);
    notes.push_str(&blank(&src[at..]));
    (code, notes)
}

/// Tables and views an SQL script creates, found by pattern in its code.
/// tree-sitter-sequel does not parse `CREATE OR REPLACE TABLE`, common in
/// DuckDB scripts, and reads names such as `out` as keywords.
fn sql_tables(src: &str, comments: &[Range<usize>]) -> Vec<Def> {
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(
            r#"(?i)\bcreate\s+(?:or\s+replace\s+)?(?:(?:temp|temporary)\s+)?(?:table|view)\s+(?:if\s+not\s+exists\s+)?((?:"[^"\n]+"|\w+)(?:\s*\.\s*(?:"[^"\n]+"|\w+))*)"#,
        )
        .unwrap()
    });
    let code = split_comments(src, comments).0;
    re.captures_iter(&code)
        .filter_map(|c| {
            let m = c.get(1)?;
            let last = m.as_str().rsplit('.').next()?.trim().trim_matches('"');
            Some(Def { name: last.to_string(), kind: DefKind::Table, line: crate::links::line_of(&code, m.start()) })
        })
        .collect()
}

/// Spaces in place of text, keeping line breaks.
fn blank(s: &str) -> String {
    s.chars().map(|c| if c == '\n' || c == '\r' { c } else { ' ' }).collect()
}

// --- tree-sitter -------------------------------------------------------------

/// Captures name what a match is: `@comment`, or a `DefKind` such as
/// `@function`. Captures starting with `_` only serve predicates.
const PYTHON: &str = r#"
(comment) @comment
(expression_statement . (string) @comment .)
(function_definition name: (identifier) @function)
(class_definition name: (identifier) @class)
(assignment left: (subscript subscript: (string (string_content) @column)))
(augmented_assignment left: (subscript subscript: (string (string_content) @change)))
(call function: (attribute attribute: (identifier) @_m)
      arguments: (argument_list (keyword_argument name: (identifier) @column))
      (#eq? @_m "assign"))
(call function: (attribute attribute: (identifier) @_m)
      arguments: (argument_list (keyword_argument name: (identifier) @_k
                                                  value: (dictionary (pair value: (string (string_content) @column)))))
      (#eq? @_m "rename") (#eq? @_k "columns"))
(assignment left: (identifier) @variable)
(assignment left: [(pattern_list (identifier) @variable) (tuple_pattern (identifier) @variable)])
(for_statement left: (identifier) @variable)
(for_statement left: [(pattern_list (identifier) @variable) (tuple_pattern (identifier) @variable)])
(parameters (identifier) @variable)
(parameters (default_parameter name: (identifier) @variable))
(parameters (typed_parameter . (identifier) @variable))
(parameters (typed_default_parameter name: (identifier) @variable))
(aliased_import alias: (identifier) @variable)
(import_statement name: (dotted_name . (identifier) @variable))
"#;

const R: &str = r#"
(comment) @comment
(binary_operator lhs: (identifier) @function operator: ["<-" "=" "<<-"] rhs: (function_definition))
(binary_operator lhs: (extract_operator operator: "$" rhs: (identifier) @column) operator: ["<-" "=" "<<-"])
(binary_operator lhs: (subset2 arguments: (arguments argument: (argument value: (string content: (string_content) @column))))
                 operator: ["<-" "=" "<<-"])
(binary_operator lhs: (identifier) @column operator: ":=")
(call function: [(identifier) @_f (namespace_operator rhs: (identifier) @_f)]
      arguments: (arguments argument: (argument name: (identifier) @column))
      (#any-of? @_f "mutate" "transmute" "summarise" "summarize" "rename" "add_column"))
(binary_operator lhs: (identifier) @variable operator: ["<-" "=" "<<-"])
(binary_operator operator: ["->" "->>"] rhs: (identifier) @variable)
(for_statement variable: (identifier) @variable)
(parameters (parameter name: (identifier) @variable))
"#;

const SQL: &str = include_str!("queries/sql.scm");
const JULIA: &str = include_str!("queries/julia.scm");
const SHELL: &str = include_str!("queries/shell.scm");

struct Grammar {
    language: Language,
    query: Query,
}

fn grammar(lang: Lang) -> Option<&'static Grammar> {
    fn make(language: Language, source: &str) -> Option<Grammar> {
        match Query::new(&language, source) {
            Ok(query) => Some(Grammar { language, query }),
            Err(e) => {
                // A query the grammar rejects is a bug here; tests catch it.
                eprintln!("syntax query failed: {e}");
                None
            }
        }
    }
    static PY: OnceLock<Option<Grammar>> = OnceLock::new();
    static RR: OnceLock<Option<Grammar>> = OnceLock::new();
    static SQ: OnceLock<Option<Grammar>> = OnceLock::new();
    static JL: OnceLock<Option<Grammar>> = OnceLock::new();
    static SH: OnceLock<Option<Grammar>> = OnceLock::new();
    match lang {
        Lang::Python => PY.get_or_init(|| make(tree_sitter_python::LANGUAGE.into(), PYTHON)).as_ref(),
        Lang::R => RR.get_or_init(|| make(tree_sitter_r::LANGUAGE.into(), R)).as_ref(),
        Lang::Sql => SQ.get_or_init(|| make(tree_sitter_sequel::LANGUAGE.into(), SQL)).as_ref(),
        Lang::Julia => JL.get_or_init(|| make(tree_sitter_julia::LANGUAGE.into(), JULIA)).as_ref(),
        Lang::Shell => SH.get_or_init(|| make(tree_sitter_bash::LANGUAGE.into(), SHELL)).as_ref(),
        Lang::Stata | Lang::Tex => None,
    }
}

fn read_tree(lang: Lang, src: &str) -> Reading {
    let mut out = Reading::default();
    let Some(g) = grammar(lang) else { return out };
    let mut parser = Parser::new();
    if parser.set_language(&g.language).is_err() {
        return out;
    }
    let bytes = src.as_bytes();
    let start = Instant::now();
    let mut progress = |_: &tree_sitter::ParseState| {
        if start.elapsed() > BUDGET {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let options = tree_sitter::ParseOptions::new().progress_callback(&mut progress);
    let tree = parser.parse_with_options(&mut |i, _| if i < bytes.len() { &bytes[i..] } else { &[] as &[u8] }, None, Some(options));
    let Some(tree) = tree else { return out };

    let names = g.query.capture_names();
    let mut cursor = QueryCursor::new();
    let mut matches = cursor.matches(&g.query, tree.root_node(), bytes);
    while let Some(m) = matches.next() {
        for c in m.captures {
            let name = names[c.index as usize];
            let node = c.node;
            let kind = match name {
                "comment" => {
                    out.comments.push(node.byte_range());
                    continue;
                }
                "function" => DefKind::Function,
                "class" => DefKind::Class,
                "table" => DefKind::Table,
                "column" => DefKind::Column,
                "change" => DefKind::Change,
                "variable" => DefKind::Variable,
                _ => continue,
            };
            if let Ok(text) = node.utf8_text(bytes) {
                out.defs.push(Def { name: text.to_string(), kind, line: node.start_position().row as u32 + 1 });
            }
        }
    }
    // `f <- function(x)` is a function, not also a variable.
    let named: HashSet<(String, u32)> =
        out.defs.iter().filter(|d| d.kind != DefKind::Variable).map(|d| (d.name.clone(), d.line)).collect();
    out.defs.retain(|d| d.kind != DefKind::Variable || !named.contains(&(d.name.clone(), d.line)));
    out.defs.sort_by_key(|d| d.line);
    out
}

// --- Stata -------------------------------------------------------------------

/// Comments in a do-file: `*` at the start of a command, `//` and `///` after
/// a space, and `/* */`, which may nest.
fn stata_comments(src: &str) -> Vec<Range<usize>> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut depth = 0;
    let mut block_start = 0;
    let mut quote = false;
    // Whether only spaces precede `i` on its line (and the line is not a continuation).
    let mut line_start = true;
    let mut continued = false;
    while i < b.len() {
        let c = b[i];
        let next = b.get(i + 1).copied();
        if depth > 0 {
            if c == b'/' && next == Some(b'*') {
                depth += 1;
                i += 2;
            } else if c == b'*' && next == Some(b'/') {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    out.push(block_start..i);
                }
            } else {
                i += 1;
            }
            continue;
        }
        if c == b'\n' {
            quote = false;
            line_start = !continued;
            continued = false;
            i += 1;
            continue;
        }
        if !quote && c == b'/' && next == Some(b'*') {
            depth = 1;
            block_start = i;
            i += 2;
            continue;
        }
        if !quote && c == b'/' && next == Some(b'/') && (i == 0 || b[i - 1].is_ascii_whitespace()) {
            let end = src[i..].find('\n').map_or(b.len(), |e| i + e);
            let text = src[i..end].trim_end();
            continued = text.starts_with("///");
            out.push(i..end);
            i = end;
            continue;
        }
        if !quote && c == b'*' && line_start {
            let end = src[i..].find('\n').map_or(b.len(), |e| i + e);
            out.push(i..end);
            i = end;
            continue;
        }
        if c == b'"' {
            quote = !quote;
        }
        if !c.is_ascii_whitespace() {
            line_start = false;
        }
        i += 1;
    }
    if depth > 0 {
        out.push(block_start..b.len());
    }
    out
}

const STATA_TYPES: &[&str] = &["byte", "int", "long", "float", "double", "strl"];

/// The variable a `gen`-like command names: `[type] name[:label] = ...`.
fn assigned(rest: &str) -> Option<String> {
    let mut words = rest.split(|c: char| c.is_whitespace() || c == '=').filter(|w| !w.is_empty());
    let mut w = words.next()?;
    let lw = w.to_ascii_lowercase();
    if STATA_TYPES.contains(&lw.as_str()) || (lw.starts_with("str") && lw[3..].chars().all(|c| c.is_ascii_digit())) {
        w = words.next()?;
    }
    let name = w.split(':').next()?;
    stata_name(name).then(|| name.to_string())
}

fn stata_name(s: &str) -> bool {
    let mut cs = s.chars();
    cs.next().is_some_and(|c| c.is_alphabetic() || c == '_') && cs.all(|c| c.is_alphanumeric() || c == '_')
}

fn read_stata(src: &str) -> Reading {
    let mut defs = Vec::new();
    for (line, text) in stata::logical_lines(src) {
        let mut cmd = stata::strip_prefixes(&text).trim_start_matches('}').trim_start();
        // `by group:` and `bysort group:` run the command for each group.
        let head = cmd.split(|c: char| c.is_whitespace() || c == ':').next().unwrap_or("");
        if stata::is_abbrev(head, "bysort", 3) || head == "by" {
            if let Some(i) = cmd.find(':') {
                cmd = stata::strip_prefixes(&cmd[i + 1..]);
            }
        }
        let mut words = cmd.splitn(2, char::is_whitespace);
        let head = words.next().unwrap_or("").to_ascii_lowercase();
        let rest = words.next().unwrap_or("").trim();
        let def = |kind, name: String| Def { name, kind, line };
        if stata::is_abbrev(&head, "generate", 1) || head == "egen" || head == "clonevar" {
            defs.extend(assigned(rest).map(|n| def(DefKind::Column, n)));
        } else if head == "replace" {
            defs.extend(assigned(rest).map(|n| def(DefKind::Change, n)));
        } else if stata::is_abbrev(&head, "rename", 3) {
            let rest = rest.split(',').next().unwrap_or("");
            if let Some(close) = rest.find(')') {
                // `rename (a b) (c d)`: the second group holds the new names.
                let new = rest[close + 1..].trim().trim_start_matches('(').trim_end_matches(')');
                defs.extend(new.split_whitespace().filter(|w| stata_name(w)).map(|w| def(DefKind::Column, w.to_string())));
            } else if let [_, new] = rest.split_whitespace().collect::<Vec<_>>()[..] {
                if stata_name(new) {
                    defs.push(def(DefKind::Column, new.to_string()));
                }
            }
        } else if stata::is_abbrev(&head, "program", 3) {
            let mut ws = rest.split(|c: char| c.is_whitespace() || c == ',').filter(|w| !w.is_empty());
            let mut name = ws.next().unwrap_or("");
            if stata::is_abbrev(name, "define", 3) {
                name = ws.next().unwrap_or("");
            }
            let reserved = ["drop", "dir", "list", "describe"];
            if stata_name(name) && !reserved.iter().any(|r| stata::is_abbrev(name, r, 2)) {
                defs.push(def(DefKind::Program, name.to_string()));
            }
        } else if stata::is_abbrev(&head, "local", 3) || stata::is_abbrev(&head, "global", 2) {
            // `local name ...`, `local ++i`, `global name: ...`
            let name = rest.trim_start_matches(['+', '-']).split(|c: char| c.is_whitespace() || c == '=' || c == ':').next().unwrap_or("");
            if stata_name(name) {
                defs.push(def(DefKind::Macro, name.to_string()));
            }
        } else if matches!(head.as_str(), "tempvar" | "tempname" | "tempfile") {
            defs.extend(rest.split_whitespace().filter(|w| stata_name(w)).map(|w| def(DefKind::Macro, w.to_string())));
        } else if head == "foreach" || stata::is_abbrev(&head, "forvalues", 4) {
            let name = rest.split(|c: char| c.is_whitespace() || c == '=').next().unwrap_or("");
            if stata_name(name) {
                defs.push(def(DefKind::Macro, name.to_string()));
            }
        }
    }
    Reading { comments: stata_comments(src), defs }
}

// --- LaTeX -------------------------------------------------------------------

/// `%` to the end of the line, unless escaped as `\%`.
fn tex_comments(src: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut offset = 0;
    for line in src.split_inclusive('\n') {
        let b = line.as_bytes();
        let mut i = 0;
        while i < b.len() {
            match b[i] {
                b'\\' => i += 2,
                b'%' => {
                    out.push(offset + i..offset + line.trim_end_matches(['\n', '\r']).len());
                    break;
                }
                _ => i += 1,
            }
        }
        offset += line.len();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defs(lang: Lang, src: &str) -> Vec<(String, &'static str, u32)> {
        read(lang, src).defs.into_iter().map(|d| (d.name, d.kind.as_str(), d.line)).collect()
    }

    fn comments(lang: Lang, src: &str) -> Vec<String> {
        read(lang, src).comments.into_iter().map(|r| src[r].to_string()).collect()
    }

    fn d(name: &str, kind: &'static str, line: u32) -> (String, &'static str, u32) {
        (name.to_string(), kind, line)
    }

    #[test]
    fn every_query_compiles() {
        for lang in [Lang::Python, Lang::R, Lang::Sql, Lang::Julia, Lang::Shell] {
            assert!(grammar(lang).is_some(), "{lang:?}");
        }
    }

    #[test]
    fn python() {
        let src = "# load\nimport pandas as pd\n\"\"\"Module notes.\"\"\"\ndef clean(df):\n    '''Drop bad rows.'''\n    df['ret_lag'] = df.ret.shift()  # lag\n    df['ret'] += 1\n    return df.assign(size=1, bm=2).rename(columns={'a': 'lev'})\nclass Model:\n    pass\nx = 'not # a comment'\n";
        assert_eq!(comments(Lang::Python, src), ["# load", "\"\"\"Module notes.\"\"\"", "'''Drop bad rows.'''", "# lag"]);
        assert_eq!(
            defs(Lang::Python, src),
            [
                d("pd", "variable", 2),
                d("clean", "function", 4),
                d("df", "variable", 4),
                d("ret_lag", "column", 6),
                d("ret", "change", 7),
                d("size", "column", 8),
                d("bm", "column", 8),
                d("lev", "column", 8),
                d("Model", "class", 9),
                d("x", "variable", 11),
            ]
        );
    }

    #[test]
    fn r() {
        let src = "# setup\nclean <- function(df) df\ndf$ret_lag <- lag(df$ret)\ndf[['size']] <- 1\ndf <- dplyr::mutate(df, bm = 2, .by = id)\ndt[, lev := 3]\nif (df$x == 1) 2\ndf %>% rename(new = old)\n";
        assert_eq!(comments(Lang::R, src), ["# setup"]);
        assert_eq!(
            defs(Lang::R, src),
            [
                d("clean", "function", 2),
                d("df", "variable", 2),
                d("ret_lag", "column", 3),
                d("size", "column", 4),
                d("df", "variable", 5),
                d("bm", "column", 5),
                d("lev", "column", 6),
                d("new", "column", 8),
            ]
        );
    }

    #[test]
    fn sql() {
        let src = "-- monthly\nCREATE TABLE m AS SELECT avg(ret) AS mret /* mean */ FROM t;\nCREATE VIEW v AS SELECT 1 AS one;\n";
        assert_eq!(comments(Lang::Sql, src), ["-- monthly", "/* mean */"]);
        assert_eq!(defs(Lang::Sql, src), [d("m", "table", 2), d("mret", "column", 2), d("v", "table", 3), d("one", "column", 3)]);
    }

    #[test]
    fn julia_and_shell() {
        let src = "# a\nfunction f(x)\n  x\nend\ng(x) = 1\ndf.lev = 1\ndf[!, :bm] = 2\n#= b =#\n";
        assert_eq!(comments(Lang::Julia, src), ["# a", "#= b =#"]);
        assert_eq!(defs(Lang::Julia, src), [d("f", "function", 2), d("g", "function", 5), d("lev", "column", 6), d("bm", "column", 7)]);
        let src = "# run all\nbuild() { make; }\necho '# not'\n";
        assert_eq!(comments(Lang::Shell, src), ["# run all"]);
        assert_eq!(defs(Lang::Shell, src), [d("build", "function", 2)]);
    }

    #[test]
    fn stata() {
        let src = "* clean Compustat\nuse \"a//b.dta\", clear // load\ngen double lev = lt / at\nbysort gvkey: egen mlev = mean(lev)\nreplace lev = 0 if lev < 0 /* floor\n  at zero */\nrename at assets\nren (lt sale) (liab revt)\ncap program drop winsor\nprogram define winsor\n  gen `1'_w = `1'\nend\nqui g byte big = /// size\n  assets > 10\nclonevar lev2 = lev\n";
        assert_eq!(comments(Lang::Stata, src), ["* clean Compustat", "// load", "/* floor\n  at zero */", "/// size"]);
        assert_eq!(
            defs(Lang::Stata, src),
            [
                d("lev", "column", 3),
                d("mlev", "column", 4),
                d("lev", "change", 5),
                d("assets", "column", 7),
                d("liab", "column", 8),
                d("revt", "column", 8),
                d("winsor", "program", 10),
                d("big", "column", 13),
                d("lev2", "column", 15),
            ]
        );
        // A `*` after a continuation is multiplication, not a comment.
        assert!(comments(Lang::Stata, "gen x = a ///\n* b\n").iter().all(|c| !c.starts_with('*')));
        // Nested block comments.
        assert_eq!(comments(Lang::Stata, "/* a /* b */ c */ gen y = 1\n"), ["/* a /* b */ c */"]);
    }

    #[test]
    fn what_only_looks_like_code_is_skipped() {
        // SQL: casts, table aliases, CTE names and text are not columns.
        let src = "WITH m AS (SELECT CAST(x AS INTEGER) AS xi FROM t AS a)\nSELECT 'b -- as c' AS \"Label Name\", (SELECT 1 AS one) AS sub FROM m AS mm JOIN s AS ss ON true;\nCREATE OR REPLACE TEMP TABLE IF NOT EXISTS db.main.out AS SELECT 1;\n";
        assert!(comments(Lang::Sql, src).is_empty());
        assert_eq!(
            defs(Lang::Sql, src),
            [d("xi", "column", 1), d("Label Name", "column", 2), d("one", "column", 2), d("sub", "column", 2), d("out", "table", 3)]
        );
        // DuckDB's CREATE OR REPLACE, which the grammar does not parse, and a
        // column named without AS, which only a grammar can tell from an alias.
        assert_eq!(
            defs(Lang::Sql, "CREATE OR REPLACE TABLE out AS\nSELECT avg(ret) mret FROM t;\n-- create table not_this\n"),
            [d("out", "table", 1), d("mret", "column", 2)]
        );
        // Letters of several bytes in comments and text do not shift lines.
        let src = format!("-- {}\nSELECT 'São Paulo' AS city;\n/* {} */ CREATE TABLE t AS\nSELECT 1 AS n;\n", "é".repeat(40), "ü".repeat(40));
        assert_eq!(defs(Lang::Sql, &src), [d("city", "column", 2), d("t", "table", 3), d("n", "column", 4)]);
        // Julia: `#` in a string, transposes, nested block comments.
        let src = "s = \"# no\"\nm = x' * y'\n#= a #= b =# c =#\nf!(x) = x\nif a == b end\n";
        assert_eq!(comments(Lang::Julia, src), ["#= a #= b =# c =#"]);
        assert_eq!(defs(Lang::Julia, src), [d("s", "variable", 1), d("m", "variable", 2), d("f!", "function", 4)]);
        // Shell: `$#`, `${#x}` and quoted `#` are not comments.
        let src = "n=$# m=${#x} s='# no' t=\"a#b\" # yes\n";
        assert_eq!(comments(Lang::Shell, src), ["# yes"]);
    }

    /// Names given a value, for going to where a variable was set.
    #[test]
    fn variables() {
        let src = "import numpy as np, os.path
from a import b as c
a, (b, e) = 1, (2, 3)
for i, j in x:
    pass
def f(p, q=1, *rest, r: int, s: int = 2):
    t += 1
";
        assert_eq!(
            defs(Lang::Python, src),
            [
                d("np", "variable", 1),
                d("os", "variable", 1),
                d("c", "variable", 2),
                d("a", "variable", 3),
                d("i", "variable", 4),
                d("j", "variable", 4),
                d("f", "function", 6),
                d("p", "variable", 6),
                d("q", "variable", 6),
                d("r", "variable", 6),
                d("s", "variable", 6),
            ]
        );
        let src = "x = 1
2 -> y
for (k in 1:3) k
f <- function(a, b = 2) a
";
        assert_eq!(defs(Lang::R, src), [d("x", "variable", 1), d("y", "variable", 2), d("k", "variable", 3), d("f", "function", 4), d("a", "variable", 4), d("b", "variable", 4)]);
        let src = "DIR=/tmp
export OUT=x
for f in *.csv; do echo $f; done
";
        assert_eq!(defs(Lang::Shell, src), [d("DIR", "variable", 1), d("OUT", "variable", 2), d("f", "variable", 3)]);
        let src = "local controls size lev
gl root \"C:/data\"
local ++i
tempfile a b
foreach v of varlist x y {
forv k = 1/3 {
loc n: word count `controls'
";
        assert_eq!(
            defs(Lang::Stata, src),
            [
                d("controls", "macro", 1),
                d("root", "macro", 2),
                d("i", "macro", 3),
                d("a", "macro", 4),
                d("b", "macro", 4),
                d("v", "macro", 5),
                d("k", "macro", 6),
                d("n", "macro", 7),
            ]
        );
    }

    #[test]
    fn tex() {
        assert_eq!(comments(Lang::Tex, "50\\% of firms % why\n%all\n"), ["% why", "%all"]);
    }

    #[test]
    fn comments_split_out_keep_lines() {
        let src = "x = 1  # one\n# two\ny = 2\n";
        let r = read(Lang::Python, src);
        let (code, notes) = split_comments(src, &r.comments);
        assert_eq!(code.lines().collect::<Vec<_>>(), ["x = 1       ", "     ", "y = 2"]);
        assert_eq!(notes.lines().map(str::trim).collect::<Vec<_>>(), ["# one", "# two", ""]);
        assert_eq!(code.len(), src.len());
    }

    #[test]
    fn broken_and_deep_files_are_read_safely() {
        // Unbalanced code still gives its comments.
        assert_eq!(comments(Lang::Python, "def f(:\n  # note\n"), ["# note"]);
        // Deep nesting on a small stack, as on an indexing thread.
        let deep = format!("x = {}1{}\n# end\n", "(".repeat(5000), ")".repeat(5000));
        let r = std::thread::Builder::new().stack_size(2 << 20).spawn(move || read(Lang::Python, &deep).comments.len()).unwrap().join().unwrap();
        assert_eq!(r, 1);
        assert!(read(Lang::R, "").defs.is_empty());
    }
}
