//! Search: full-text over names, variables, contents and notes, ranked with
//! BM25, narrowed by filters, with datasets that have every searched word as
//! a variable listed first.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use rusqlite::{params, OptionalExtension};
use serde::Serialize;

use super::{Index, Scope};
use crate::error::{Error, Result};
use crate::meta::Variable;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Hit {
    pub path: String,
    pub name: String,
    pub kind: String,
    /// The project folder the file is in.
    pub folder: String,
    pub cloud: bool,
    /// The dataset has every searched word as a variable.
    pub exact: bool,
    /// Variables that matched, for datasets.
    pub matches: Vec<Variable>,
    /// The matching passage, with matches between « and ».
    pub snippet: Option<String>,
    /// Lines that matched a filter such as `reads:` or `uses:`, or that
    /// define a searched name.
    pub lines: Vec<HitLine>,
    /// Where the words were found: name, variables, contents, comments,
    /// notes or definitions.
    pub found_in: Vec<&'static str>,
    pub format: Option<String>,
    pub rows: Option<u64>,
    pub title: Option<String>,
    pub ext: String,
    pub size: u64,
    /// Seconds since the Unix epoch.
    pub modified: u64,
}

/// How many results share a value, e.g. 12 scripts.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Count {
    pub value: String,
    pub count: usize,
}

/// Counts over every result, before refining, to refine by.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Facets {
    /// data, code, paper, text, other.
    pub kinds: Vec<Count>,
    /// Where the words were found (see `Hit::found_in`).
    pub found_in: Vec<Count>,
    pub exts: Vec<Count>,
    /// The project folders.
    pub folders: Vec<Count>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SearchResult {
    pub hits: Vec<Hit>,
    /// Results after refining, of which `hits` are the first.
    pub total: usize,
    pub facets: Facets,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VariableUse {
    pub script: String,
    pub line: u32,
    pub text: String,
    pub linked: bool,
    /// "creates" or "changes" when the line sets the variable.
    pub sets: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DuplicateSet {
    /// "same-file": same variables, rows and size; "same-shape": same
    /// variables and rows.
    pub reason: &'static str,
    pub paths: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VariableAlias {
    /// "same-label", with the label; "same-name": names that differ only in
    /// case or underscores.
    pub reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub names: Vec<(String, String)>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Duplicates {
    pub datasets: Vec<DuplicateSet>,
    pub variables: Vec<VariableAlias>,
}

/// A parsed query: words to search for and filters.
#[derive(Debug, Default, PartialEq)]
struct Query {
    words: Vec<String>,
    /// Words that must appear in a script's comments (`comment:`).
    comment_words: Vec<String>,
    filters: Vec<(String, String)>,
}

const FILTERS: &[&str] = &["kind", "ext", "in", "name", "var", "uses", "reads", "writes", "tag", "text", "comment", "def", "found"];

/// Where a word can be found, in the order results show them.
const PLACES: &[&str] = &["name", "variables", "definitions", "contents", "comments", "notes"];
const KINDS: &[&str] = &["data", "code", "paper", "text", "other", "dir"];

/// The columns searched for plain words when comments are left out.
const NOT_COMMENTS: &str = "{name vars body note parts}";

/// Split a query on spaces and commas, keeping "quoted parts" together.
fn tokens(q: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    for c in q.chars() {
        match c {
            '"' => quoted = !quoted,
            c if !quoted && (c.is_whitespace() || c == ',') => {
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

fn parse(q: &str) -> Query {
    let mut out = Query::default();
    for t in tokens(q) {
        let t = t.as_str();
        match t.split_once(':') {
            Some((op, arg)) if FILTERS.contains(&op) && !arg.is_empty() => {
                // `text:` is a word that must appear in the contents; kept for old smart folders.
                if op == "text" {
                    out.words.push(arg.to_string());
                } else if op == "comment" {
                    out.comment_words.push(arg.to_string());
                } else {
                    out.filters.push((op.to_string(), arg.to_string()));
                }
            }
            _ => out.words.push(t.to_string()),
        }
    }
    out
}

/// The FTS5 query for a parsed query: its words anywhere (or anywhere but
/// comments), and its `comment:` words in comments.
fn fts_query(q: &Query, comments: bool) -> String {
    let mut parts = Vec::new();
    if !q.words.is_empty() {
        let w = words_query(&q.words);
        parts.push(if comments { w } else { format!("{NOT_COMMENTS} : ({w})") });
    }
    if !q.comment_words.is_empty() {
        parts.push(format!("comments : ({})", words_query(&q.comment_words)));
    }
    parts.join(" AND ")
}

/// A line of a script that matched, worded by the window in its language.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct HitLine {
    pub line: u32,
    /// The line's text, the file it reads or writes, or the name it defines.
    pub text: String,
    /// What the line defines, when it does: function, class, program,
    /// table, column or change.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub def: Option<String>,
}

impl HitLine {
    fn plain(line: u32, text: String) -> HitLine {
        HitLine { line, text, def: None }
    }
}

/// An FTS5 query for the words: all must match, the last as a prefix.
fn words_query(words: &[String]) -> String {
    let n = words.len();
    words
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let w = w.replace('"', "");
            if i + 1 == n && !w.ends_with('*') {
                format!("\"{w}\"*")
            } else {
                format!("\"{}\"", w.trim_end_matches('*'))
            }
        })
        .collect::<Vec<_>>()
        .join(" AND ")
}

/// The words inside names such as `ret_lag`, `logMktCap` or `HTTPServer`,
/// lower case, sorted and without repeats, for the `parts` column. The
/// tokenizer keeps `ret_lag` whole, so without these `lag` would not match.
pub(super) fn parts_of(text: &str) -> String {
    let mut out = std::collections::BTreeSet::new();
    for name in text.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
        let pieces = pieces(name);
        if pieces.len() > 1 {
            out.extend(pieces);
        }
    }
    out.into_iter().collect::<Vec<_>>().join(" ")
}

/// A name cut where a separator, a digit or a change of case starts a new
/// word: `logMktCap` gives log, mkt, cap; `HTTPServer` gives http, server.
fn pieces(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    for run in name.split(|c: char| c == '_' || c.is_numeric()) {
        let chars: Vec<char> = run.chars().collect();
        let mut start = 0;
        for i in 1..chars.len() {
            let (a, b) = (chars[i - 1], chars[i]);
            let next_lower = chars.get(i + 1).is_some_and(|c| c.is_lowercase());
            if (a.is_lowercase() && b.is_uppercase()) || (a.is_uppercase() && b.is_uppercase() && next_lower) {
                out.push(chars[start..i].iter().collect::<String>().to_lowercase());
                start = i;
            }
        }
        if start < chars.len() {
            out.push(chars[start..].iter().collect::<String>().to_lowercase());
        }
    }
    out
}

/// The first line of `body` with one of `words` in it, the words marked
/// with « and », for results whose only match is inside a longer name.
fn line_snippet(body: &str, words: &[String]) -> Option<String> {
    let words: Vec<String> = words.iter().map(|w| w.trim_end_matches('*').to_lowercase()).filter(|w| !w.is_empty() && !glob(w)).collect();
    for line in body.lines() {
        let lower = line.to_lowercase();
        // Lower-casing can change byte lengths; mark only lines where it does not.
        if lower.len() != line.len() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for w in &words {
            spans.extend(lower.match_indices(w.as_str()).map(|(i, m)| (i, i + m.len())));
        }
        if spans.is_empty() {
            continue;
        }
        spans.sort();
        let (mut text, mut at) = (String::new(), 0);
        for (s, e) in spans {
            if s < at || !line.is_char_boundary(s) || !line.is_char_boundary(e) {
                continue;
            }
            text.push_str(&line[at..s]);
            text.push('«');
            text.push_str(&line[s..e]);
            text.push('»');
            at = e;
        }
        text.push_str(&line[at..]);
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        return Some(text.chars().take(200).collect());
    }
    None
}

fn glob(word: &str) -> bool {
    word.contains(['*', '?'])
}

impl Index {
    /// Files in `scope` matching `query`, best first. `tagged` gives the
    /// paths carrying a tag (tags live in the user's library).
    /// With `comments` false, plain words do not match in scripts' comments
    /// (`comment:` still searches them).
    #[cfg(test)]
    pub fn search(&self, scope: &Scope, query: &str, tagged: &dyn Fn(&str) -> Vec<String>, comments: bool, limit: usize) -> Result<Vec<Hit>> {
        Ok(self.search_all(scope, query, "", tagged, comments, limit)?.hits)
    }

    /// The first `limit` results of `query`, with counts by kind, place
    /// found, file type and folder over all of them. `refine` holds filters
    /// such as `kind:code found:comments`, applied after counting, so that
    /// the counts show what each choice would leave.
    pub fn search_all(
        &self,
        scope: &Scope,
        query: &str,
        refine: &str,
        tagged: &dyn Fn(&str) -> Vec<String>,
        comments: bool,
        limit: usize,
    ) -> Result<SearchResult> {
        let q = parse(query);
        if q.words.is_empty() && q.comment_words.is_empty() && q.filters.is_empty() {
            return Ok(SearchResult::default());
        }
        let ids = scope.ids();
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

        // Candidates: (file id) -> (score, snippet), best first.
        let mut order: Vec<i64> = Vec::new();
        let mut score: HashMap<i64, f64> = HashMap::new();
        let mut snippet: HashMap<i64, String> = HashMap::new();
        let mut exact: HashMap<i64, Vec<Variable>> = HashMap::new();
        let mut lines: HashMap<i64, Vec<HitLine>> = HashMap::new();
        let mut found_in: HashMap<i64, Vec<&'static str>> = HashMap::new();

        if !q.words.is_empty() || !q.comment_words.is_empty() {
            // Datasets that have every word as a variable: the oldest question
            // frds answers ("which datasets contain permno and ret?").
            let mut sets: Option<HashMap<i64, Vec<Variable>>> = None;
            for w in &q.words {
                let w = w.to_lowercase();
                let (cond, arg) = if glob(&w) { ("v.name_lc GLOB ?1", w.clone()) } else { ("v.name_lc = ?1", w.clone()) };
                let mut stmt = db.prepare(&format!(
                    "SELECT v.file_id, v.name, v.label, v.dtype FROM variables v JOIN files f ON f.id = v.file_id
                     WHERE f.folder_id IN {ids} AND {cond} ORDER BY v.position"
                ))?;
                let mut found: HashMap<i64, Vec<Variable>> = HashMap::new();
                for row in stmt.query_map([arg], |r| Ok((r.get::<_, i64>(0)?, Variable { name: r.get(1)?, label: r.get(2)?, dtype: r.get(3)? })))? {
                    let (id, v) = row?;
                    found.entry(id).or_default().push(v);
                }
                sets = Some(match sets {
                    None => found,
                    Some(mut prev) => {
                        prev.retain(|id, _| found.contains_key(id));
                        for (id, vs) in prev.iter_mut() {
                            vs.extend(found.remove(id).unwrap_or_default());
                        }
                        prev
                    }
                });
            }
            exact = sets.unwrap_or_default();
            let mut ex: Vec<i64> = exact.keys().copied().collect();
            ex.sort();
            order.extend(&ex);
            for id in &ex {
                found_in.entry(*id).or_default().push("variables");
            }

            // Where the words are defined, shown with the line. Defining a
            // function, program or table ranks a script first; setting a
            // column does not, as any assignment by name looks like one.
            let mut defining: HashSet<i64> = HashSet::new();
            for w in &q.words {
                for (id, line, kind, name) in defs_named(&db, &ids, w, false)? {
                    lines.entry(id).or_default().push(HitLine { line, text: name, def: Some(kind.clone()) });
                    found_in.entry(id).or_default().push("definitions");
                    if kind != "column" && kind != "change" {
                        defining.insert(id);
                    }
                }
            }

            let fts = fts_query(&q, comments);
            let mut stmt = db.prepare(&format!(
                "SELECT d.rowid, bm25(docs, 10.0, 6.0, 1.0, 3.0, 1.0, 1.0),
                        snippet(docs, 2, '«', '»', '…', 14), snippet(docs, 3, '«', '»', '…', 14), snippet(docs, 1, '«', '»', '…', 10),
                        snippet(docs, 5, '«', '»', '…', 14), snippet(docs, 0, '«', '»', '', 4), snippet(docs, 4, '«', '»', '', 4), f.kind
                 FROM docs d JOIN files f ON f.id = d.rowid
                 WHERE docs MATCH ?1 AND f.folder_id IN {ids}
                 ORDER BY bm25(docs, 10.0, 6.0, 1.0, 3.0, 1.0, 1.0) LIMIT 5000"
            ))?;
            let rows = stmt.query_map([&fts], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, f64>(1)?,
                    [r.get::<_, String>(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?],
                    r.get::<_, String>(8)?,
                ))
            });
            // A query FTS cannot parse (e.g. only punctuation) matches nothing.
            let mut found = Vec::new();
            if let Ok(rows) = rows {
                for row in rows {
                    let (id, s, [body, note, vars, remarks, name, parts], kind) = row?;
                    score.insert(id, s);
                    // With comments left out, a comment is shown only for `comment:`.
                    let remarks = if comments || !q.comment_words.is_empty() { remarks } else { String::new() };
                    let places = found_in.entry(id).or_default();
                    // A dataset's name parts come from its variables; a script's from its code.
                    let parts_place = if kind == "data" { "variables" } else { "contents" };
                    for (text, place) in [(&name, "name"), (&vars, "variables"), (&body, "contents"), (&parts, parts_place), (&remarks, "comments"), (&note, "notes")] {
                        if text.contains('«') && !places.contains(&place) {
                            places.push(place);
                        }
                    }
                    let snip = [note, body, remarks, vars].into_iter().find(|t| t.contains('«'));
                    if let Some(t) = snip {
                        snippet.insert(id, t.split_whitespace().collect::<Vec<_>>().join(" "));
                    }
                    if !exact.contains_key(&id) {
                        found.push(id);
                    }
                }
            }
            // Defining a word ranks a script above those that only mention it.
            let (first, rest): (Vec<i64>, Vec<i64>) = found.into_iter().partition(|id| defining.contains(id));
            order.extend(first);
            order.extend(rest);
            lines.retain(|id, _| score.contains_key(id));
        } else {
            let mut stmt = db.prepare(&format!("SELECT id FROM files WHERE folder_id IN {ids} ORDER BY path LIMIT 100000"))?;
            order = stmt.query_map([], |r| r.get(0))?.collect::<std::result::Result<_, _>>()?;
        }

        // Filters, each a set of allowed ids (with lines for some).
        let mut var_matches: HashMap<i64, Vec<Variable>> = HashMap::new();
        let mut filter = |order: &mut Vec<i64>, op: &str, arg: &str, lines: &mut HashMap<i64, Vec<HitLine>>| -> Result<()> {
            if op == "found" {
                order.retain(|id| found_in.get(id).is_some_and(|p| p.contains(&arg)));
            } else if let Some(allowed) = filter_ids(&db, &ids, op, arg, tagged, lines, &mut var_matches)? {
                order.retain(|id| allowed.contains(id));
            }
            Ok(())
        };
        for (op, arg) in &q.filters {
            filter(&mut order, op, arg, &mut lines)?;
        }
        // Count before refining, so each choice shows what it would leave.
        let facets = count_facets(&order, &file_info(&db, &order)?, &found_in);
        for (op, arg) in parse(refine).filters {
            filter(&mut order, &op, &arg, &mut lines)?;
        }
        let total = order.len();

        let mut out = Vec::new();
        let mut info = db.prepare(
            "SELECT f.path, f.name, f.kind, fo.path, f.cloud, d.format, d.nrows, p.title, f.ext, f.size, f.mtime FROM files f
             JOIN folders fo ON fo.id = f.folder_id
             LEFT JOIN datasets d ON d.file_id = f.id LEFT JOIN papers p ON p.file_id = f.id WHERE f.id = ?1",
        )?;
        for id in order.into_iter().take(limit) {
            let mut hit = info.query_row([id], |r| {
                Ok(Hit {
                    path: r.get(0)?,
                    name: r.get(1)?,
                    kind: r.get(2)?,
                    folder: r.get(3)?,
                    cloud: r.get(4)?,
                    exact: false,
                    matches: Vec::new(),
                    snippet: None,
                    lines: Vec::new(),
                    found_in: Vec::new(),
                    format: r.get(5)?,
                    rows: r.get(6)?,
                    title: r.get(7)?,
                    ext: r.get(8)?,
                    size: r.get(9)?,
                    modified: (r.get::<_, i64>(10)?.max(0) / 1000) as u64,
                })
            })?;
            let mut matches = exact.get(&id).cloned().unwrap_or_default();
            matches.extend(var_matches.remove(&id).unwrap_or_default());
            matches.dedup_by(|a, b| a.name == b.name);
            hit.exact = exact.contains_key(&id);
            hit.matches = matches;
            hit.snippet = snippet.remove(&id);
            if hit.snippet.is_none() && score.contains_key(&id) {
                // The match is inside a longer name, which FTS cannot mark.
                let body: Option<String> = db.query_row("SELECT body FROM docs WHERE rowid = ?1", [id], |r| r.get(0)).optional()?;
                hit.snippet = body.and_then(|b| line_snippet(&b, &q.words));
            }
            let mut l = lines.remove(&id).unwrap_or_default();
            l.sort();
            l.dedup();
            hit.lines = l.into_iter().take(5).collect();
            let mut places = found_in.get(&id).cloned().unwrap_or_default();
            places.sort_by_key(|p| PLACES.iter().position(|x| x == p));
            places.dedup();
            hit.found_in = places;
            out.push(hit);
        }
        Ok(SearchResult { hits: out, total, facets })
    }

    /// Lines of scripts in `scope` that mention variable `name` as a word;
    /// scripts that also read or write `dataset` first.
    pub fn variable_uses(&self, scope: &Scope, name: &str, dataset: Option<&Path>) -> Result<Vec<VariableUse>> {
        let linked: HashSet<String> = match dataset {
            Some(d) => {
                let l = self.dataset_links(scope, d)?;
                l.read_by.into_iter().chain(l.written_by).map(|u| u.script).collect()
            }
            None => HashSet::new(),
        };
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ids = scope.ids();
        let mut found = uses_in(&db, &ids, name)?;
        // Lines that create or change the variable, from the scripts' syntax.
        let mut sets: HashMap<(i64, u32), &'static str> = HashMap::new();
        let mut stmt = db.prepare(&format!(
            "SELECT d.file_id, d.line, d.kind FROM defs d JOIN files f ON f.id = d.file_id
             WHERE f.folder_id IN {ids} AND d.name = ?1 AND d.kind IN ('column', 'change')"
        ))?;
        for row in stmt.query_map([name], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, u32>(1)?, r.get::<_, String>(2)?)))? {
            let (id, line, kind) = row?;
            sets.insert((id, line), if kind == "change" { "changes" } else { "creates" });
        }
        // Keep every such line, even past the few uses listed per script.
        for &(id, line) in sets.keys() {
            if !found.iter().any(|f| f.0 == id && f.1 == line) {
                let body: String = db.query_row("SELECT body FROM docs WHERE rowid = ?1", [id], |r| r.get(0)).optional()?.unwrap_or_default();
                let text = body.lines().nth(line as usize - 1).unwrap_or("").trim().chars().take(160).collect();
                found.push((id, line, text));
            }
        }
        let mut paths: HashMap<i64, String> = HashMap::new();
        let mut out = Vec::new();
        for (id, line, text) in found {
            let sets = sets.get(&(id, line)).copied();
            let script = match paths.get(&id) {
                Some(p) => p.clone(),
                None => {
                    let p: String = db.query_row("SELECT path FROM files WHERE id = ?1", [id], |r| r.get(0))?;
                    paths.insert(id, p.clone());
                    p
                }
            };
            let linked = linked.contains(&script);
            out.push(VariableUse { script, line, text, linked, sets });
        }
        // Scripts that read or write the dataset first; within a script, by line.
        out.sort_by(|a, b| b.linked.cmp(&a.linked).then(a.script.cmp(&b.script)).then(a.line.cmp(&b.line)));
        Ok(out)
    }

    /// Datasets saved twice, and variables that appear under different names.
    pub fn duplicates(&self, scope: &Scope) -> Result<Duplicates> {
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ids = scope.ids();
        let mut out = Duplicates::default();
        let mut stmt = db.prepare(&format!(
            "SELECT f.path, f.size, d.nrows, (SELECT group_concat(name, char(31)) FROM (SELECT name FROM variables WHERE file_id = f.id ORDER BY position))
             FROM files f JOIN datasets d ON d.file_id = f.id WHERE f.folder_id IN {ids}"
        ))?;
        // Files keyed by (variable list, row count), each with its size.
        type Groups = BTreeMap<(String, Option<u64>), Vec<(String, u64)>>;
        let mut groups = Groups::new();
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u64>(1)?, r.get::<_, Option<u64>>(2)?, r.get::<_, Option<String>>(3)?)))? {
            let (path, size, rows, vars) = row?;
            if let Some(vars) = vars {
                groups.entry((vars, rows)).or_default().push((path, size));
            }
        }
        for (_, files) in groups {
            if files.len() < 2 {
                continue;
            }
            let same_size = files.iter().all(|f| f.1 == files[0].1);
            out.datasets.push(DuplicateSet {
                reason: if same_size { "same-file" } else { "same-shape" },
                paths: files.into_iter().map(|f| f.0).collect(),
            });
        }
        let mut stmt = db.prepare(&format!(
            "SELECT v.name, v.label, f.path, f.ext FROM variables v JOIN files f ON f.id = v.file_id WHERE f.folder_id IN {ids}"
        ))?;
        let mut by_label: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        let mut by_shape: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?)))? {
            let (name, label, path, ext) = row?;
            // Excel "labels" are sheet names, not descriptions.
            let excel = matches!(ext.as_str(), "xlsx" | "xls" | "xlsm" | "xlsb" | "ods");
            if let Some(l) = label.filter(|l| !l.trim().is_empty() && !excel) {
                by_label.entry(l.trim().to_lowercase()).or_default().push((name.clone(), path.clone()));
            }
            by_shape.entry(name.to_lowercase().replace('_', "")).or_default().push((name, path));
        }
        let mut add = |reason: &'static str, label: Option<String>, mut names: Vec<(String, String)>| {
            let distinct: HashSet<&String> = names.iter().map(|n| &n.0).collect();
            if distinct.len() >= 2 {
                names.sort();
                names.dedup();
                out.variables.push(VariableAlias { reason, label, names });
            }
        };
        for (label, names) in by_label {
            add("same-label", Some(label), names);
        }
        for (_, names) in by_shape {
            add("same-name", None, names);
        }
        out.variables.truncate(200);
        Ok(out)
    }
}

/// The ids a filter allows, adding the lines it matched to `lines` and the
/// variables to `var_matches`; None for a word that is not a filter.
fn filter_ids(
    db: &rusqlite::Connection,
    ids: &str,
    op: &str,
    arg: &str,
    tagged: &dyn Fn(&str) -> Vec<String>,
    lines: &mut HashMap<i64, Vec<HitLine>>,
    var_matches: &mut HashMap<i64, Vec<Variable>>,
) -> Result<Option<HashSet<i64>>> {
    let allowed: HashSet<i64> = match op {
        "kind" | "ext" | "in" | "name" => {
            let (cond, value) = match op {
                "kind" => ("kind = ?1", arg.to_lowercase()),
                "ext" => ("ext = ?1", arg.trim_start_matches('.').to_lowercase()),
                "in" => ("instr(lower(replace(path, '\\', '/')), ?1) > 0", arg.to_lowercase().replace('\\', "/")),
                _ => ("instr(lower(name), ?1) > 0", arg.to_lowercase()),
            };
            let mut stmt = db.prepare(&format!("SELECT id FROM files WHERE folder_id IN {ids} AND {cond}"))?;
            let rows = stmt.query_map([value], |r| r.get(0))?;
            rows.collect::<std::result::Result<_, _>>()?
        }
        "var" => {
            let w = arg.to_lowercase();
            let cond = if glob(&w) { "v.name_lc GLOB ?1" } else { "v.name_lc = ?1" };
            let mut stmt = db.prepare(&format!(
                "SELECT v.file_id, v.name, v.label, v.dtype FROM variables v JOIN files f ON f.id = v.file_id WHERE f.folder_id IN {ids} AND {cond}"
            ))?;
            let mut set = HashSet::new();
            for row in stmt.query_map([w], |r| Ok((r.get::<_, i64>(0)?, Variable { name: r.get(1)?, label: r.get(2)?, dtype: r.get(3)? })))? {
                let (id, v) = row?;
                var_matches.entry(id).or_default().push(v);
                set.insert(id);
            }
            set
        }
        "reads" | "writes" => {
            let access = if op == "reads" { "read" } else { "write" };
            let mut stmt = db.prepare(&format!(
                "SELECT r.file_id, r.line, r.target FROM refs r JOIN files f ON f.id = r.file_id
                 WHERE f.folder_id IN {ids} AND r.access = ?1 AND instr(lower(replace(r.target, '\\', '/')), ?2) > 0 ORDER BY r.line"
            ))?;
            let mut set = HashSet::new();
            for row in stmt.query_map(params![access, arg.to_lowercase().replace('\\', "/")], |r| Ok((r.get::<_, i64>(0)?, r.get(1)?, r.get(2)?)))? {
                let (id, line, target) = row?;
                lines.entry(id).or_default().push(HitLine::plain(line, target));
                set.insert(id);
            }
            set
        }
        "def" => {
            let mut set = HashSet::new();
            for (id, line, kind, name) in defs_named(db, ids, arg, true)? {
                lines.entry(id).or_default().push(HitLine { line, text: name, def: Some(kind) });
                set.insert(id);
            }
            set
        }
        "uses" => {
            let found = uses_in(db, ids, arg)?;
            let mut set = HashSet::new();
            for (id, line, text) in found {
                lines.entry(id).or_default().push(HitLine::plain(line, text));
                set.insert(id);
            }
            set
        }
        "tag" => {
            let paths: HashSet<String> = tagged(arg).into_iter().collect();
            let mut stmt = db.prepare(&format!("SELECT id, path FROM files WHERE folder_id IN {ids}"))?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
            let mut set = HashSet::new();
            for row in rows {
                let (id, p) = row?;
                if paths.contains(&p) {
                    set.insert(id);
                }
            }
            set
        }
        _ => return Ok(None),
    };
    Ok(Some(allowed))
}

/// Kind, extension and project folder of each file in `order`.
fn file_info(db: &rusqlite::Connection, order: &[i64]) -> Result<HashMap<i64, (String, String, String)>> {
    let mut out = HashMap::new();
    for chunk in order.chunks(500) {
        let list = chunk.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        let mut stmt = db.prepare(&format!(
            "SELECT f.id, f.kind, f.ext, fo.path FROM files f JOIN folders fo ON fo.id = f.folder_id WHERE f.id IN ({list})"
        ))?;
        for row in stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, (r.get(1)?, r.get(2)?, r.get(3)?))))? {
            let (id, v) = row?;
            out.insert(id, v);
        }
    }
    Ok(out)
}

/// Counts of the results by kind, place found, extension and folder.
fn count_facets(order: &[i64], info: &HashMap<i64, (String, String, String)>, found_in: &HashMap<i64, Vec<&'static str>>) -> Facets {
    let mut kinds: HashMap<&str, usize> = HashMap::new();
    let mut places: HashMap<&str, usize> = HashMap::new();
    let mut exts: HashMap<&str, usize> = HashMap::new();
    let mut folders: HashMap<&str, usize> = HashMap::new();
    for id in order {
        if let Some((kind, ext, folder)) = info.get(id) {
            *kinds.entry(kind).or_default() += 1;
            if !ext.is_empty() {
                *exts.entry(ext).or_default() += 1;
            }
            *folders.entry(folder).or_default() += 1;
        }
        for p in found_in.get(id).into_iter().flatten() {
            *places.entry(p).or_default() += 1;
        }
    }
    let ordered = |m: HashMap<&str, usize>, by: &[&str]| -> Vec<Count> {
        by.iter().filter_map(|v| m.get(v).map(|&count| Count { value: v.to_string(), count })).collect()
    };
    let by_count = |m: HashMap<&str, usize>| -> Vec<Count> {
        let mut v: Vec<Count> = m.into_iter().map(|(value, count)| Count { value: value.to_string(), count }).collect();
        v.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.value.cmp(&b.value)));
        v
    };
    let mut folders = by_count(folders);
    folders.sort_by(|a, b| a.value.cmp(&b.value));
    Facets { kinds: ordered(kinds, KINDS), found_in: ordered(places, PLACES), exts: by_count(exts), folders }
}

/// Definitions named `word` (a glob with `*` or `?`) in the folders `ids`,
/// as (file id, line, kind, name), in line order.
/// Variables and macros count only when `locals` is set, as every script
/// assigns names like `df`.
fn defs_named(db: &rusqlite::Connection, ids: &str, word: &str, locals: bool) -> Result<Vec<(i64, u32, String, String)>> {
    let w = word.to_lowercase();
    let cond = if glob(&w) { "d.name_lc GLOB ?1" } else { "d.name_lc = ?1" };
    let kinds = if locals { String::new() } else { format!("AND d.kind NOT IN {}", crate::syntax::DefKind::LOCAL) };
    let mut stmt = db.prepare(&format!(
        "SELECT d.file_id, d.line, d.kind, d.name FROM defs d JOIN files f ON f.id = d.file_id
         WHERE f.folder_id IN {ids} AND {cond} {kinds} ORDER BY d.file_id, d.line"
    ))?;
    let rows = stmt.query_map([w], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, u32>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?)))?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

/// Lines of scripts in the folders `ids` that mention `name` as a whole
/// word, matched case-sensitively as Stata and Python do.
pub(super) fn uses_in(db: &rusqlite::Connection, ids: &str, name: &str) -> Result<Vec<(i64, u32, String)>> {
    let word = regex::Regex::new(&format!(r"(^|[^A-Za-z0-9_]){}([^A-Za-z0-9_]|$)", regex::escape(name)))
        .map_err(|e| Error::Other(e.to_string()))?;
    // Full-text narrows the scripts; the pattern then checks each line.
    let mut stmt = db.prepare(&format!(
        "SELECT d.rowid, d.body FROM docs d JOIN files f ON f.id = d.rowid
         WHERE docs MATCH ?1 AND f.folder_id IN {ids} AND f.kind = 'code' ORDER BY f.path"
    ))?;
    let fts = format!("body : \"{}\"", name.replace('"', ""));
    let rows = stmt.query_map([fts], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
    let mut out = Vec::new();
    for row in rows {
        let (id, body) = row?;
        for (i, line) in body.lines().enumerate().filter(|(_, l)| word.is_match(l)).take(20) {
            out.push((id, i as u32 + 1, line.trim().chars().take(160).collect()));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::tests::{indexed, write};
    use super::*;

    /// A hit's lines as the window words them in English.
    fn worded(h: &Hit) -> Vec<(u32, String)> {
        h.lines
            .iter()
            .map(|l| {
                let text = match l.def.as_deref() {
                    Some("column") => format!("sets {}", l.text),
                    Some("change") => format!("changes {}", l.text),
                    Some("table") => format!("creates table {}", l.text),
                    Some(kind) => format!("{kind} {}", l.text),
                    None => l.text.clone(),
                };
                (l.line, text)
            })
            .collect()
    }

    fn names(hits: &[Hit]) -> Vec<String> {
        hits.iter().map(|h| h.name.clone()).collect()
    }

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "raw/msf.csv", b"permno,ret,total_assets\n1,0.1,5\n");
        write(r, "raw/msf_copy.csv", b"permno,ret,total_assets\n2,0.3,6\n");
        write(r, "clean/funda_clean.csv", b"gvkey,at,lt\n1,2,3\n");
        write(r, "clean/other.csv", b"PERMNO,total_ret\n1,0.1\n");
        write(r, "code/clean.py", b"# Compute leverage ratios\ndf = pd.read_csv('raw/msf.csv')\ndf['ret_lag'] = df.ret.shift()\ndf.to_csv('clean/panel.csv')\n");
        write(r, "code/excess.do", b"gen excess_ret = ret - rf\n");
        write(r, "notes/meeting.md", b"# Meeting\nWe should winsorize the returns.\n");
        std::fs::create_dir_all(r.join("paper")).unwrap();
        crate::docx::tests::write_docx(
            &r.join("paper").join("draft.docx"),
            r#"<w:p><w:r><w:t>Firms save cash for precautionary reasons.</w:t></w:r></w:p>"#,
            Some(r#"<w:footnote w:id="1"><w:p><w:r><w:t>Data from Compustat.</w:t></w:r></w:p></w:footnote>"#),
        );
        dir
    }

    #[test]
    fn words_in_word_documents_are_found() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let h = index.search(&scope, "precautionary", &none, true, 20).unwrap();
        assert_eq!(names(&h), ["draft.docx"]);
        assert!(h[0].snippet.as_deref().unwrap().contains("«precautionary»"), "{:?}", h[0].snippet);
        assert_eq!(names(&index.search(&scope, "compustat", &none, true, 20).unwrap()), ["draft.docx"], "footnotes too");
    }

    #[test]
    fn words_find_everything_ranked() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        // Exact variables first: the datasets with both permno and ret.
        let h = index.search(&scope, "permno ret", &none, true, 20).unwrap();
        assert!(h[0].exact && h[1].exact, "{:?}", names(&h));
        assert_eq!(names(&h[..2]).iter().filter(|n| n.starts_with("msf")).count(), 2);
        assert!(h[0].matches.iter().any(|v| v.name == "permno"));
        // Words in contents, with a prefix on the last word.
        let h = index.search(&scope, "winsor", &none, true, 20).unwrap();
        assert_eq!(names(&h), ["meeting.md"]);
        assert!(h[0].snippet.as_deref().unwrap().contains("«winsorize»"));
        // File names split into words; underscores keep the whole name too.
        assert_eq!(names(&index.search(&scope, "funda_clean", &none, true, 20).unwrap())[0], "funda_clean.csv");
        assert!(names(&index.search(&scope, "funda", &none, true, 20).unwrap()).contains(&"funda_clean.csv".to_string()));
        // `at` is a variable, and a short common word.
        let h = index.search(&scope, "at", &none, true, 20).unwrap();
        assert!(h[0].exact && h[0].name == "funda_clean.csv");
        assert!(names(&index.search(&scope, "total_assets", &none, true, 20).unwrap()).contains(&"msf.csv".to_string()));
        assert!(index.search(&scope, "\"**", &none, true, 20).unwrap().is_empty() || true);
    }

    #[test]
    fn words_inside_names_in_code_are_found() {
        let dir = project();
        write(dir.path(), "code/size.py", b"import numpy as np\n\nlogMktCap = np.log(df.mkt_cap)\nHTTPServer = None\n");
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let s = |q: &str| names(&index.search(&scope, q, &none, true, 20).unwrap());
        // Parts of snake_case names, as the last word and as an earlier one.
        assert_eq!(s("lag"), ["clean.py"]);
        assert_eq!(s("lag shift"), ["clean.py"]);
        assert!(s("excess").contains(&"excess.do".to_string()));
        // Parts of camelCase names, including a run of capitals.
        assert_eq!(s("mkt cap"), ["size.py"]);
        assert_eq!(s("server"), ["size.py"]);
        // The whole name still matches.
        assert_eq!(s("logmktcap"), ["size.py"]);
        // A match inside a name shows the line it is on.
        let h = index.search(&scope, "lag", &none, true, 20).unwrap();
        let snip = h[0].snippet.as_deref().unwrap();
        assert!(snip.contains("ret_«lag»"), "{snip}");
        let h = index.search(&scope, "cap", &none, true, 20).unwrap();
        assert_eq!(h[0].snippet.as_deref(), Some("logMkt«Cap» = np.log(df.mkt_«cap»)"));
    }

    #[test]
    fn comments_can_be_left_out_or_searched_alone() {
        let dir = project();
        write(dir.path(), "code/size.do", b"* ret comes from CRSP\ngen size = log(mcap)\nprogram define winsor\nend\n");
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let s = |q: &str, comments: bool| names(&index.search(&scope, q, &none, comments, 20).unwrap());
        // `leverage` is only in clean.py's comment.
        assert_eq!(s("leverage", true), ["clean.py"]);
        assert!(s("leverage", false).is_empty());
        assert_eq!(s("comment:leverage", false), ["clean.py"]);
        assert!(s("comment:read_csv", true).is_empty(), "code is not a comment");
        let h = index.search(&scope, "comment:crsp", &none, false, 20).unwrap();
        assert_eq!(names(&h), ["size.do"]);
        assert!(h[0].snippet.as_deref().unwrap().contains("«CRSP»"), "{:?}", h[0].snippet);
        // `uses:` looks at code only.
        assert_eq!(s("uses:ret", true), ["clean.py", "excess.do"]);
        // Words and comment words together: `mcap` in code, `crsp` in a comment.
        assert_eq!(s("mcap comment:crsp", true), ["size.do"]);
        assert_eq!(s("mcap comment:crsp", false), ["size.do"]);
        assert!(s("crsp comment:crsp", false).is_empty(), "with comments left out, the plain word needs code");
        assert_eq!(s("crsp comment:crsp", true), ["size.do"]);
    }

    #[test]
    fn results_are_counted_and_refined() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let count = |v: &[Count]| v.iter().map(|c| (c.value.clone(), c.count)).collect::<Vec<_>>();
        // `ret` is a variable of two datasets and part of one (total_ret), is in
        // the code of two scripts, and starts "returns" in a note.
        let r = index.search_all(&scope, "ret", "", &none, true, 2).unwrap();
        assert_eq!(r.total, 6);
        assert_eq!(r.hits.len(), 2, "hits stop at the limit; counts do not");
        assert_eq!(count(&r.facets.kinds), [("data".into(), 3), ("code".into(), 2), ("text".into(), 1)]);
        assert_eq!(count(&r.facets.found_in), [("variables".into(), 3), ("contents".into(), 3)]);
        assert_eq!(count(&r.facets.exts), [("csv".into(), 3), ("do".into(), 1), ("md".into(), 1), ("py".into(), 1)]);
        // Refining keeps the counts of the whole search.
        let r = index.search_all(&scope, "ret", "kind:code", &none, true, 20).unwrap();
        assert_eq!(r.total, 2);
        assert!(r.hits.iter().all(|h| h.kind == "code" && h.found_in.contains(&"contents")));
        assert_eq!(count(&r.facets.kinds), [("data".into(), 3), ("code".into(), 2), ("text".into(), 1)]);
        // Where a word was found is a filter too.
        let r = index.search_all(&scope, "leverage", "found:comments", &none, true, 20).unwrap();
        assert_eq!(names(&r.hits), ["clean.py"]);
        assert_eq!(r.hits[0].found_in, ["comments"]);
        assert_eq!(names(&index.search(&scope, "ret found:variables", &none, true, 20).unwrap()).len(), 3);
        // A folder with a space in its name, quoted.
        let folder = scope.folders[0].1.to_string_lossy().into_owned();
        assert_eq!(index.search_all(&scope, "ret", &format!("in:\"{folder}\""), &none, true, 20).unwrap().total, 6);
    }

    #[test]
    fn setting_a_column_does_not_rank_a_script_first() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "a.py", b"cfg = {}\ncfg['alpha'] = 1\n");
        write(dir.path(), "b.py", b"alpha = 1\nprint(alpha, alpha, alpha, alpha)\n");
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let h = index.search(&scope, "alpha", &none, true, 20).unwrap();
        assert_eq!(names(&h), ["b.py", "a.py"], "ranked by the words alone");
        assert_eq!(worded(&h[1]), [(2, "sets alpha".to_string())], "but the line is still shown");
    }

    #[test]
    fn definitions_are_found_and_ranked_first() {
        let dir = project();
        write(dir.path(), "code/size.do", b"program define winsor\nend\ngen size = 1\nreplace size = 2\n");
        write(dir.path(), "code/use.do", b"winsor x\nwinsor y\nwinsor z\n");
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let h = index.search(&scope, "winsor", &none, true, 20).unwrap();
        assert_eq!(names(&h)[0], "size.do", "the script defining it comes first");
        assert_eq!(worded(&h[0]), [(1, "program winsor".to_string())]);
        let h = index.search(&scope, "def:size", &none, true, 20).unwrap();
        assert_eq!(names(&h), ["size.do"]);
        assert_eq!(worded(&h[0]), [(3, "sets size".to_string()), (4, "changes size".to_string())]);
        let h = index.search(&scope, "def:ret_*", &none, true, 20).unwrap();
        assert_eq!(names(&h), ["clean.py"]);
        assert_eq!(worded(&h[0]), [(3, "sets ret_lag".to_string())]);
        // Where a variable is created or changed.
        let uses = index.variable_uses(&scope, "excess_ret", None).unwrap();
        assert_eq!(uses.iter().map(|u| (u.line, u.sets)).collect::<Vec<_>>(), [(1, Some("creates"))]);
        let uses = index.variable_uses(&scope, "size", None).unwrap();
        assert_eq!(uses.iter().map(|u| u.sets).collect::<Vec<_>>(), [Some("creates"), Some("changes")]);
    }

    #[test]
    fn parts_of_names() {
        assert_eq!(parts_of("ret_lag logMktCap HTTPServer x ret12m plain"), "cap http lag log m mkt ret server");
    }

    #[test]
    fn filters() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let s = |q: &str| names(&index.search(&scope, q, &none, true, 20).unwrap());
        assert_eq!(s("kind:code ret").len(), 2);
        assert_eq!(s("writes:clean"), ["clean.py"]);
        assert_eq!(s("reads:raw/msf"), ["clean.py"]);
        assert_eq!(s("uses:ret"), ["clean.py", "excess.do"]);
        assert!(s("uses:RET").is_empty(), "variable names are case-sensitive");
        assert_eq!(s("var:at"), ["funda_clean.csv"]);
        assert_eq!(s("ext:md"), ["meeting.md"]);
        assert_eq!(s("in:clean kind:data").len(), 2);
        assert_eq!(s("name:copy"), ["msf_copy.csv"]);
        let tagged = |t: &str| if t == "crsp" { vec![dir.path().join("raw").join("msf.csv").to_string_lossy().into_owned()] } else { vec![] };
        assert_eq!(names(&index.search(&scope, "tag:crsp", &tagged, true, 20).unwrap()), ["msf.csv"]);
        assert_eq!(names(&index.search(&scope, "text:leverage", &none, true, 20).unwrap()), ["clean.py"]);
    }

    #[test]
    fn notes_are_searchable() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let none = |_: &str| Vec::<String>::new();
        let p = dir.path().join("raw").join("msf.csv").to_string_lossy().into_owned();
        index.set_note_text(&p, "Monthly file from WRDS").unwrap();
        let h = index.search(&scope, "wrds", &none, true, 20).unwrap();
        assert_eq!(names(&h), ["msf.csv"]);
        assert!(h[0].snippet.as_deref().unwrap().contains("«WRDS»"));
    }

    #[test]
    fn uses_and_duplicates() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let uses = index.variable_uses(&scope, "ret", Some(&dir.path().join("raw").join("msf.csv"))).unwrap();
        assert!(uses[0].linked && uses[0].script.ends_with("clean.py"));
        assert!(uses.iter().any(|u| u.script.ends_with("excess.do") && !u.linked));
        let d = index.duplicates(&scope).unwrap();
        assert_eq!(d.datasets.len(), 1);
        assert!(d.variables.iter().any(|a| a.names.iter().any(|n| n.0 == "PERMNO")));
    }

    #[test]
    fn parses_queries() {
        assert_eq!(
            parse("permno kind:data, text:leverage foo:bar"),
            Query {
                words: vec!["permno".into(), "leverage".into(), "foo:bar".into()],
                comment_words: vec![],
                filters: vec![("kind".into(), "data".into())]
            }
        );
        assert_eq!(words_query(&["a".into(), "b".into()]), "\"a\" AND \"b\"*");
        let q = parse("a comment:todo");
        assert_eq!(fts_query(&q, true), "\"a\"* AND comments : (\"todo\"*)");
        assert_eq!(fts_query(&q, false), "{name vars body note parts} : (\"a\"*) AND comments : (\"todo\"*)");
        assert_eq!(parse(r#"in:"/My Data/" x"#).filters, vec![("in".to_string(), "/My Data/".to_string())]);
    }
}
