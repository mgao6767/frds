//! frds's own tools for AI agents, over the MCP endpoint `blueprint.rs` serves (Settings ▸ Agents).
//!
//! An agent can write and change a project's code; frds is where the researcher checks what that did.
//! These tools give the agent the same view: what the project holds, how each file is made and what it
//! feeds, what a change would make out of date, what is out of date or broken now, and a dataset's
//! columns. They need no licence and no plugin, read the index frds already keeps, and write nothing.
//! frds Pro's tools (Data check, Compare) and Blueprint's are listed beside them when there.
//!
//! Each tool is a function of the index, the project's scope and its folders, so it is tested
//! without the window; `call` resolves the agent's paths inside the open project first.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::store::{Index, NodeKind, ProjectGraph, Scope};
use crate::*;

/// How many entries a list in an answer holds; the total is always given.
const MOST: usize = 200;

/// The tools frds answers itself, free of a licence.
const FREE: [&str; 6] = ["project_summary", "project_health", "file_lineage", "change_impact", "dataset_schema", "changes_since_mark"];
/// Those that need frds Pro.
const PRO: [&str; 2] = ["compare_datasets", "check_dataset"];
/// Rows of each kind an answer shows.
const FIRST_ROWS: usize = 20;

/// Whether frds answers this tool itself (else Blueprint does, when it is there).
pub(crate) fn is_ours(name: &str) -> bool {
    FREE.contains(&name) || PRO.contains(&name)
}

/// What an agent is told when it connects: what frds is for, and the project.
pub(crate) fn instructions(folders: &[String]) -> String {
    let project = match folders {
        [] => "No project is open in frds: ask the user to open one, then call the tools again.".to_string(),
        [one] => format!("The project open in frds: {one}."),
        many => format!("The project open in frds has these folders: {}.", many.join("; ")),
    };
    format!(
        "frds indexes a research project (scripts in Stata, SAS, R, Python, SQL and LaTeX, and datasets in any format) and \
         knows which script reads and writes which file. Use its tools to check your work on the project: before changing a \
         script, call change_impact on it to see what it feeds; after, call project_health to see what is now out of date or \
         broken, file_lineage to see how a file is made, and changes_since_mark to see everything changed since frds marked \
         the project (it marks it when an agent connects). Paths are relative to the project's folder (or absolute inside it). \
         The tools read only; frds changes nothing in the project. {project}"
    )
}

fn path_arg(description: &str) -> Value {
    json!({ "type": "object", "properties": { "path": { "type": "string", "description": description } }, "required": ["path"], "additionalProperties": false })
}

/// frds's tools, as `tools/list` gives them.
pub(crate) fn tools() -> Vec<Value> {
    let none = json!({ "type": "object", "properties": {}, "additionalProperties": false });
    let read_only = json!({ "readOnlyHint": true, "openWorldHint": false });
    [
        ("project_summary", "What the open project holds: its folders, how many files, datasets, scripts and links between them, and how many outputs are out of date, links broken and datasets unused.", none.clone()),
        ("project_health", "What needs attention now: outputs older than the script or data that make them (stale, with why), files scripts read that do not exist (broken links), datasets no script reads or writes, and path macros frds could not work out.", none),
        ("file_lineage", "How a file is made and what it feeds. For a dataset or output: the scripts that write it (with what they read) and the scripts that read it (with what they write). For a script: what it reads and writes, line by line.", path_arg("A file of the project, e.g. data/clean/panel.dta or code/02_build.do")),
        ("change_impact", "What a change to this file would affect: every script downstream that would need to run again, in order, and every output it would change. Call it before editing a script or dataset.", path_arg("The script or dataset about to change")),
        ("compare_datasets", "frds Pro. Two datasets compared row by row, in any formats frds reads (a .dta against its .parquet copy, an old version against a new one): rows on each side, how rows were paired (key columns found or given), rows only on one side, rows whose values changed with the first changes shown, and columns added, dropped or retyped with how many values of each changed. Numbers are equal within the tolerance. Use it to check what a change to a script did to the data it writes.", json!({ "type": "object", "properties": {
            "left": { "type": "string", "description": "The older or reference dataset" },
            "right": { "type": "string", "description": "The newer dataset" },
            "key": { "type": "array", "items": { "type": "string" }, "description": "Columns that pick out one row on both sides (e.g. [\"gvkey\", \"fyear\"]); found when left out" },
            "tolerance": { "type": "number", "description": "Numbers closer than this are equal: relative above 1, absolute below. Default 1e-6; 0 compares exactly" },
        }, "required": ["left", "right"], "additionalProperties": false })),
        ("check_dataset", "frds Pro. Data check: reads a dataset (a sample spread across a large file) and finds what is likely wrong or worth checking: codes standing for missing (-99, 9999), values at a bound or off scale (a unit changed), repeated keys or rows, gaps and level shifts in a panel, text variants and misspellings, placeholder dates, numbers stored as text, leading zeros lost. Each finding has its kind (glossed), weight (3 likely an error, 2 worth checking, 1 context), column, rows affected, example rows and, where one condition picks them out, that condition in SQL. A dataset with repeated rows has no key, so it is not read as a panel. Use it on data a script just wrote.", path_arg("A dataset of the project")),
        ("changes_since_mark", "What changed in the project since frds marked it (it marks a project when an agent connects, unless the changes since the last mark are still to be reviewed; the user can mark it again): scripts and other files changed (lines added and removed), added or removed; datasets whose rows or columns changed; outputs out of date since then. Newest first. The user reviews the same list on frds's Changes page.", json!({ "type": "object", "properties": {}, "additionalProperties": false })),
        ("dataset_schema", "A dataset's format, row count when known, label and columns (name, type, label), read from the file's header without loading it. Works for Stata, SAS, SPSS, Excel, Parquet, CSV, Feather and R files.", path_arg("A dataset of the project")),
    ]
    .into_iter()
    .map(|(name, description, schema)| json!({ "name": name, "description": description, "inputSchema": schema, "annotations": read_only }))
    .collect()
}

/// The answer to `tools/call` for one of frds's tools: its result as JSON text, or an error said so.
pub(crate) fn call(s: &App, name: &str, args: &Value, licensed: bool) -> Value {
    let folders = s.folders();
    let scope = s.indexer.scope();
    let out = if folders.is_empty() {
        Err("No project is open in frds: ask the user to open one.".to_string())
    } else if PRO.contains(&name) && !licensed {
        Err(format!("{name} is part of frds Pro. The user can enter a licence key in frds, Settings ▸ frds Pro; the other frds tools need none."))
    } else if name == "compare_datasets" {
        compare(s, &folders, args)
    } else if name == "check_dataset" {
        check(s, &folders, args)
    } else if name == "changes_since_mark" {
        s.current().map_err(|e| e.to_string()).and_then(|id| crate::commands::index::changes_by_role(s, id).map_err(|e| e.to_string())).map(|c| since(c.as_ref(), &folders))
    } else {
        // A file written again with what it held at the mark (an edit taken back) makes nothing out of date.
        let as_at = s.current().map(|id| s.marks.taken_back(id)).unwrap_or_default();
        run((&s.index, &scope, &as_at), &folders, name, args, &|p| resolve(s, &folders, p), &|p| schema(s, p))
    };
    match out {
        Ok(v) => json!({ "content": [{ "type": "text", "text": serde_json::to_string_pretty(&v).unwrap_or_default() }], "isError": false }),
        Err(e) => json!({ "content": [{ "type": "text", "text": e }], "isError": true }),
    }
}

/// The changes since the mark, for an agent: paths relative, lists capped.
fn since(c: Option<&crate::marks::Changes>, folders: &[String]) -> Value {
    let Some(c) = c else {
        return json!({ "marked": false, "note": "frds has no mark of this project yet. It takes one when an agent connects, once the project has been read; the user can also mark it on the Changes page." });
    };
    let rel = |p: &str| relative(folders, p);
    let list = |group: &str| -> Vec<Value> {
        c.changes
            .iter()
            .filter(|x| x.group == group)
            .map(|x| {
                let mut v = json!({ "path": rel(&x.path), "what": x.what, "when": x.time });
                if let Some((a, r)) = x.lines {
                    v["linesAdded"] = json!(a);
                    v["linesRemoved"] = json!(r);
                }
                if let Some((before, after)) = x.rows {
                    v["rows"] = json!({ "before": before, "after": after });
                }
                for (k, l) in [("columnsAdded", &x.columns_added), ("columnsDropped", &x.columns_dropped)] {
                    if !l.is_empty() {
                        v[k] = json!(l);
                    }
                }
                if !x.columns_retyped.is_empty() {
                    v["columnsRetyped"] = json!(x.columns_retyped.iter().map(|(n, a, b)| json!({ "column": n, "before": a, "after": b })).collect::<Vec<_>>());
                }
                if let Some(r) = &x.row_shift {
                    v["rowsAboutAdded"] = json!(r.added);
                    v["rowsAboutDropped"] = json!(r.dropped);
                    if let Some(n) = r.changed {
                        v["rowsAboutChanged"] = json!(n);
                        v["rowKey"] = json!(r.key);
                    }
                }
                if !x.columns_changed.is_empty() {
                    v["columnsSummaryChanged"] = json!(x.columns_changed);
                }
                if let Some(n) = x.row_shift.as_ref().and_then(|r| r.repeated) {
                    v["rowsAboutRepeated"] = json!(n);
                }
                if x.counting {
                    v["stillCounting"] = json!(true);
                }
                if let Some(b) = &x.because {
                    v["because"] = json!(rel(b));
                    if x.upstream {
                        v["madeFromAStaleFile"] = json!(true);
                    }
                }
                v
            })
            .collect()
    };
    json!({
        "marked": true,
        "about": "markedAt and each when are times in milliseconds since 1970 (when: the file's time now, or for an output out of date the time of what is newer than it). A file written again with what it held at the mark is not a change",
        "markedAt": c.taken,
        "outOfDateAlreadyAtMark": json!({ "total": c.already_stale, "about": "outputs that were out of date before the mark: not listed here as changes, see project_health" }),
        "markedWhen": if c.why.is_empty() { "the user marked it".to_string() } else { format!("{} connected", c.why) },
        "datasetsRead": match c.reading { Some((done, all)) => json!(format!("frds is still reading the datasets as they were at the mark ({done} of {all}); ask again later for rows added and dropped")), None if c.printed == 0 => json!("datasets are compared by size and time only: the user can have frds read them at each mark in Settings ▸ Changes"), None => json!(true) },
        "scripts": capped(list("scripts"), "scripts added, removed or changed since the mark"),
        "data": capped(list("data"), "datasets added, removed or changed since the mark (rowsAbout*: rows added, dropped and, by rowKey, changed, counted about from filters kept at the mark; columnsSummaryChanged: each column's missing values, distinct values, min, max and mean before and after; rowsAboutRepeated: rows now repeating another, or its key; stillCounting: being read, ask again later)"),
        "outputs": capped(list("outputs"), "tables, figures and other outputs added, removed or changed since the mark"),
        "documents": capped(list("documents"), "papers, notes and other documents added, removed or changed since the mark"),
        "outOfDate": capped(list("stale"), "outputs out of date since the mark: run the scripts that write them again (madeFromAStaleFile: made from a file that is itself out of date)"),
        "otherFiles": capped(list("other"), "other files added, removed or changed since the mark"),
    })
}

/// One tool's answer. `resolve` turns the agent's path into a file of the project; `schema` reads a dataset's header.
fn run(
    (index, scope, as_at): (&Index, &Scope, &HashMap<String, i64>),
    folders: &[String],
    name: &str,
    args: &Value,
    resolve: &dyn Fn(&str) -> std::result::Result<PathBuf, String>,
    schema: &dyn Fn(&Path) -> std::result::Result<Value, String>,
) -> std::result::Result<Value, String> {
    let e = |x: crate::error::Error| x.to_string();
    let path = || -> std::result::Result<PathBuf, String> {
        let p = args.get("path").and_then(Value::as_str).filter(|p| !p.trim().is_empty()).ok_or("Give a path: a file of the project.")?;
        resolve(p.trim())
    };
    let rel = |p: &str| relative(folders, p);
    match name {
        "project_summary" => {
            let s = index.summary(scope).map_err(e)?;
            let g = index.graph_as(scope, as_at).map_err(e)?;
            Ok(json!({
                "about": "counts of the project's files: datasets; variables (the columns of all datasets together); scripts (code in any language, LaTeX sources among them); papers (PDF files: articles, compiled papers and figures); links (a script reading or writing a file); stale (outputs out of date), brokenLinks and unusedDatasets are listed by project_health",
                "folders": folders,
                "files": s.files, "datasets": s.datasets, "variables": s.variables, "scripts": s.scripts, "papers": s.papers,
                "links": s.links, "onlyInTheCloud": s.cloud,
                "stale": g.stale.len(), "brokenLinks": g.broken.len(), "unusedDatasets": g.orphans.len(),
                "unavailableFolders": s.unavailable,
            }))
        }
        "project_health" => {
            let g = index.graph_as(scope, as_at).map_err(e)?;
            let vars = index.unresolved_vars(scope).map_err(e)?;
            let stale: Vec<Value> = g
                .stale
                .iter()
                .map(|x| if x.upstream { json!({ "path": rel(&x.path), "because": rel(&x.because), "madeFromAStaleFile": true }) } else { json!({ "path": rel(&x.path), "because": rel(&x.because), "newerBySeconds": x.newer_by }) })
                .collect();
            let broken: Vec<Value> = g.broken.iter().map(|b| json!({ "script": rel(&b.script), "line": b.line, "reads": b.target })).collect();
            let orphans: Vec<Value> = g.orphans.iter().map(|o| json!(rel(o))).collect();
            let vars: Vec<Value> = vars.iter().map(|v| json!({ "name": v.name, "uses": v.uses, "example": { "script": rel(&v.script), "line": v.line, "path": v.target }, "suggestion": v.suggestion })).collect();
            Ok(json!({
                "stale": capped(stale, "outputs older than what makes them: run the scripts that write them again. because is the script or input that is newer (by newerBySeconds), or with madeFromAStaleFile the out-of-date file this one is made from. A file written again with what it held at the mark (an edit taken back) makes nothing out of date"),
                "brokenLinks": capped(broken, "files scripts read that do not exist and no script writes"),
                "unusedDatasets": capped(orphans, "datasets no script reads or writes"),
                "unresolvedPathMacros": capped(vars, "path macros or variables frds could not work out; links through them are unknown"),
            }))
        }
        "file_lineage" => {
            let p = path()?;
            let g = index.graph_as(scope, as_at).map_err(e)?;
            Ok(lineage(&g, &p, &rel))
        }
        "change_impact" => {
            let p = path()?;
            let g = index.graph_as(scope, as_at).map_err(e)?;
            Ok(impact(&g, &p, &rel))
        }
        "dataset_schema" => {
            let p = path()?;
            let mut v = schema(&p)?;
            v["path"] = json!(rel(&p.to_string_lossy()));
            Ok(v)
        }
        _ => Err(format!("frds has no tool {name}")),
    }
}

/// A list cut to `MOST`, with its total and what it is.
fn capped(list: Vec<Value>, what: &str) -> Value {
    let total = list.len();
    json!({ "total": total, "about": what, "shown": list.into_iter().take(MOST).collect::<Vec<_>>() })
}

/// A path as the agent should use it: relative to the project's folder, with `/`; the folder's name first when the
/// project has several. A path outside them (a database, a file another project has) is kept as it is, as is one
/// in a folder whose name another of the project's has too: the name would not say which.
fn relative(folders: &[String], p: &str) -> String {
    let name = |f: &str| Path::new(f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    for f in folders {
        if let Ok(r) = Path::new(p).strip_prefix(f) {
            let r = r.to_string_lossy().replace('\\', "/");
            if folders.len() < 2 {
                return r;
            }
            let own = name(f);
            if folders.iter().filter(|g| name(g).eq_ignore_ascii_case(&own)).count() > 1 {
                return p.replace('\\', "/");
            }
            return format!("{own}/{r}");
        }
    }
    p.to_string()
}

fn kind(k: NodeKind) -> &'static str {
    match k {
        NodeKind::Dataset => "dataset",
        NodeKind::Script => "script",
        NodeKind::File => "file",
        NodeKind::Missing => "missing",
        NodeKind::Source => "database",
    }
}

/// What a node is, to an agent. A LaTeX file is in the graph as scripts are (it reads the tables and figures it
/// includes and writes its PDF), but it is a paper to compile, not a script to run.
/// A LaTeX file a script writes (a table) is an output; a PDF a paper is compiled to is a paper.
fn node_kind(g: &ProjectGraph, n: &crate::store::GraphNode) -> &'static str {
    let by_id = |id: &str| g.nodes.iter().find(|x| x.id == id);
    let written_by = |test: &dyn Fn(&crate::store::GraphNode) -> bool| g.edges.iter().any(|e| e.write && e.to == n.id && by_id(&e.from).is_some_and(test));
    if n.kind == NodeKind::Script && latex(n) {
        if written_by(&runs) { "output" } else { "paper" }
    } else if matches!(n.kind, NodeKind::File | NodeKind::Missing) && written_by(&|w| latex(w)) {
        "paper"
    } else if n.kind == NodeKind::File && written_by(&runs) {
        "output"
    } else {
        kind(n.kind)
    }
}

fn latex(n: &crate::store::GraphNode) -> bool {
    Path::new(&n.path).extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("tex") || e.eq_ignore_ascii_case("ltx"))
}

/// Whether a node is a script that is run (not a LaTeX source).
fn runs(n: &crate::store::GraphNode) -> bool {
    n.kind == NodeKind::Script && !latex(n)
}

/// A node's path. A file no script was found to make is known only as the script names it: it is placed beside
/// the script that names it, as the script would have it.
fn place(g: &ProjectGraph, nodes: &HashMap<&str, &crate::store::GraphNode>, n: &crate::store::GraphNode) -> String {
    if n.kind == NodeKind::Missing && Path::new(&n.path).is_relative() {
        let beside = g.edges.iter().find(|e| e.to == n.id || e.from == n.id).and_then(|e| nodes.get(if e.to == n.id { e.from.as_str() } else { e.to.as_str() }));
        if let Some(dir) = beside.and_then(|s| Path::new(&s.path).parent()) {
            return dir.join(&n.path).to_string_lossy().into_owned();
        }
    }
    n.path.clone()
}

/// How a file is made and what it feeds, from the graph (whose edges run input → script → output, and from a
/// script to the script that runs it).
fn lineage(g: &ProjectGraph, p: &Path, rel: &dyn Fn(&str) -> String) -> Value {
    let id = crate::store::path_key_of(&p.to_string_lossy());
    let nodes: HashMap<&str, &crate::store::GraphNode> = g.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let show = |id: &str| nodes.get(id).map(|n| json!({ "path": rel(&place(g, &nodes, n)), "kind": node_kind(g, n) })).unwrap_or(json!({ "path": id }));
    let is_script = |id: &str| nodes.get(id).is_some_and(|n| runs(n));
    fn into<'a>(g: &'a ProjectGraph, id: &'a str) -> impl Iterator<Item = &'a crate::store::GraphEdge> {
        g.edges.iter().filter(move |e| e.to == id)
    }
    fn out_of<'a>(g: &'a ProjectGraph, id: &'a str) -> impl Iterator<Item = &'a crate::store::GraphEdge> {
        g.edges.iter().filter(move |e| e.from == id)
    }
    // Whether the file is out of date: false, or why.
    let stale = g.stale.iter().find(|s| crate::store::path_key_of(&s.path) == id).map(|s| json!({ "because": rel(&s.because), "madeFromAStaleFile": s.upstream })).unwrap_or(json!(false));
    let Some(node) = nodes.get(id.as_str()) else {
        return json!({ "path": rel(&p.to_string_lossy()), "note": "No script in the project reads or writes this file." });
    };
    let at = |e: &crate::store::GraphEdge, other: &str| {
        let mut v = show(other);
        v["line"] = json!(e.line);
        if !e.certain {
            v["guessed"] = json!(true);
        }
        v
    };
    let named = |id: &str| nodes.get(id).map(|n| rel(&place(g, &nodes, n))).unwrap_or_else(|| id.to_string());
    if node.kind == NodeKind::Script {
        let me = runs(node);
        // A script joined to a script is one running the other: the edge runs from the one run to the one that runs it.
        let reads: Vec<Value> = into(g, &id).filter(|e| !(me && is_script(&e.from))).map(|e| at(e, &e.from)).collect();
        let runs_these: Vec<Value> = into(g, &id).filter(|e| me && is_script(&e.from)).map(|e| at(e, &e.from)).collect();
        let writes: Vec<Value> = out_of(g, &id).filter(|e| !is_script(&e.to)).map(|e| at(e, &e.to)).collect();
        let run_by: Vec<Value> = out_of(g, &id).filter(|e| is_script(&e.to)).map(|e| at(e, &e.to)).collect();
        let mut v = json!({
            "path": rel(&node.path), "kind": node_kind(g, node),
            "reads": capped(reads, if me { "files the script reads, by line" } else { "files the paper includes, by line" }),
            "writes": capped(writes, if me { "files the script writes, by line" } else { "what the paper is compiled to" }),
            "stale": stale,
        });
        if !runs_these.is_empty() {
            v["runs"] = capped(runs_these, "scripts this one runs, by its line");
        }
        if !run_by.is_empty() {
            v["runBy"] = capped(run_by, "scripts that run this one, by their line");
        }
        return v;
    }
    let written_by: Vec<Value> = into(g, &id)
        .map(|e| {
            let mut v = at(e, &e.from);
            v["reads"] = json!(into(g, &e.from).filter(|r| !is_script(&r.from)).map(|r| named(&r.from)).collect::<Vec<_>>());
            v
        })
        .collect();
    let read_by: Vec<Value> = out_of(g, &id)
        .map(|e| {
            let mut v = at(e, &e.to);
            v["writes"] = json!(out_of(g, &e.to).filter(|w| !is_script(&w.to)).map(|w| named(&w.to)).collect::<Vec<_>>());
            v
        })
        .collect();
    if written_by.is_empty() && read_by.is_empty() {
        return json!({ "path": rel(&place(g, &nodes, node)), "kind": node_kind(g, node), "note": "No script in the project reads or writes this file." });
    }
    json!({
        "path": rel(&place(g, &nodes, node)), "kind": node_kind(g, node),
        "writtenBy": capped(written_by, "scripts that write it, each with what it reads"),
        "readBy": capped(read_by, "scripts that read it, or papers that include it, each with what it writes"),
        "stale": stale,
    })
}

/// Everything downstream of a file: the scripts to run again, in an order that runs each after what it reads; the
/// scripts that run some of those (a master script), which could be run instead; and the files that would change,
/// papers to compile again among them.
fn impact(g: &ProjectGraph, p: &Path, rel: &dyn Fn(&str) -> String) -> Value {
    let start = crate::store::path_key_of(&p.to_string_lossy());
    let nodes: HashMap<&str, &crate::store::GraphNode> = g.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let Some(first) = nodes.get(start.as_str()) else {
        return json!({ "path": rel(&p.to_string_lossy()), "note": "No script in the project reads or writes this file, so a change to it affects nothing frds can see." });
    };
    let is_script = |id: &str| nodes.get(id).is_some_and(|n| runs(n));
    let mut next: HashMap<&str, Vec<&str>> = HashMap::new();
    for e in &g.edges {
        next.entry(e.from.as_str()).or_default().push(e.to.as_str());
    }
    // What is reached, breadth first.
    let mut reached: HashSet<&str> = HashSet::new();
    let mut queue = VecDeque::from([start.as_str()]);
    while let Some(n) = queue.pop_front() {
        for &m in next.get(n).map(Vec::as_slice).unwrap_or(&[]) {
            if m != start && reached.insert(m) {
                queue.push_back(m);
            }
        }
    }
    // A script reached only because it runs others (a master script) is not one more step: it is another way to run them.
    let runner = |s: &str| g.edges.iter().any(|e| e.to == s && is_script(&e.from)) && !g.edges.iter().any(|e| e.to == s && !is_script(&e.from));
    let mut runners: Vec<&str> = reached.iter().copied().filter(|n| is_script(n) && runner(n)).collect();
    runners.sort_by_key(|s| nodes.get(s).map(|n| n.path.to_lowercase()));
    // Scripts in an order that runs each after the scripts making its inputs (Kahn's, within what is reached).
    let scripts: Vec<&str> = reached.iter().copied().filter(|n| is_script(n) && !runner(n)).collect();
    let before = |s: &str| -> HashSet<&str> {
        // The reached scripts that write a file this one reads.
        g.edges
            .iter()
            .filter(|e| e.to == s)
            .flat_map(|e| g.edges.iter().filter(|w| w.to == e.from && scripts.contains(&w.from.as_str())).map(|w| w.from.as_str()).collect::<Vec<_>>())
            .filter(|x| *x != s)
            .collect()
    };
    let mut waiting: Vec<(&str, HashSet<&str>)> = scripts.iter().map(|s| (*s, before(s))).collect();
    waiting.sort_by_key(|(s, _)| nodes.get(s).map(|n| n.path.to_lowercase()));
    let mut order: Vec<&str> = Vec::new();
    while !waiting.is_empty() {
        let ready = waiting.iter().position(|(_, deps)| deps.iter().all(|d| order.contains(d))).unwrap_or(0);
        order.push(waiting.remove(ready).0);
    }
    let shown = |id: &str| nodes.get(id).map(|n| rel(&place(g, &nodes, n))).unwrap_or_else(|| id.to_string());
    // A script that is itself changed is the first to run again.
    if runs(first) {
        order.insert(0, start.as_str());
    }
    let mut outputs: Vec<(String, &'static str)> = reached.iter().filter_map(|n| nodes.get(n).filter(|x| !runs(x)).map(|x| (rel(&place(g, &nodes, x)), node_kind(g, x)))).collect();
    outputs.sort();
    let mut v = json!({
        "path": rel(&first.path), "kind": node_kind(g, first),
        "runAgain": capped(order.into_iter().map(|s| json!(shown(s))).collect(), "scripts to run again, in order: the script itself when it is the one changed, then those downstream, each after the scripts it depends on"),
        "changes": capped(outputs.into_iter().map(|(p, k)| json!({ "path": p, "kind": k })).collect(), "files those scripts write, and papers to compile again"),
    });
    if !runners.is_empty() {
        v["orRun"] = capped(runners.into_iter().map(|s| json!(shown(s))).collect(), "scripts that run some of these themselves: running one does those steps");
    }
    v
}

/// The agent's path as a file of the open project: relative to one of its folders, or absolute inside one. A file
/// that does not exist yet (an output no script has made) is taken as named, inside the project's first folder.
fn resolve(s: &App, folders: &[String], given: &str) -> std::result::Result<PathBuf, String> {
    let p = Path::new(given);
    // A share that is not part of the project is refused before the disk is asked about it: asking would reach for the share.
    if crate::links::on_network(p) && !folders.iter().any(|f| crate::links::is_under(p, Path::new(f))) {
        return Err(outside(given));
    }
    // With several folders frds names each path by its folder (`relative`): that name is taken back here.
    let tries: Vec<PathBuf> = if p.is_absolute() { vec![p.to_path_buf()] } else { named(folders, p).into_iter().chain(folders.iter().map(|f| Path::new(f).join(p))).collect() };
    for t in &tries {
        if let Ok(found) = crate::commands::files::in_project(s, t) {
            return Ok(found);
        }
    }
    if tries.iter().any(|t| t.exists()) {
        return Err(outside(given));
    }
    not_yet(folders, given)
}

/// A path that starts with the name of one of the project's several folders, as a path inside that folder.
fn named(folders: &[String], p: &Path) -> Option<PathBuf> {
    let mut parts = p.components();
    let std::path::Component::Normal(first) = parts.next()? else { return None };
    let rest = parts.as_path();
    if folders.len() < 2 || rest.as_os_str().is_empty() {
        return None;
    }
    let first = first.to_string_lossy();
    folders.iter().find(|f| Path::new(f).file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(&first))).map(|f| Path::new(f).join(rest))
}

fn outside(given: &str) -> String {
    format!("{given} is outside the project open in frds; only its files can be asked about.")
}

/// A path to a file that does not exist: plain names under a folder of the project, never `..` or another drive.
fn not_yet(folders: &[String], given: &str) -> std::result::Result<PathBuf, String> {
    use std::path::Component;
    let p = Path::new(given);
    if p.is_absolute() {
        return folders.iter().find(|f| p.starts_with(f) && p.components().all(|c| !matches!(c, Component::ParentDir))).map(|_| p.to_path_buf()).ok_or_else(|| outside(given));
    }
    if p.components().all(|c| matches!(c, Component::Normal(_))) {
        Ok(named(folders, p).unwrap_or_else(|| Path::new(&folders[0]).join(p)))
    } else {
        Err(outside(given))
    }
}

/// Two datasets of the project compared (frds Pro), with a cache of its own and the files let go after.
fn compare(s: &App, folders: &[String], args: &Value) -> std::result::Result<Value, String> {
    static KEPT: std::sync::OnceLock<crate::compare_data::Cache> = std::sync::OnceLock::new();
    let side = |k: &str| -> std::result::Result<PathBuf, String> {
        let p = args.get(k).and_then(Value::as_str).filter(|p| !p.trim().is_empty()).ok_or(format!("Give {k}: a dataset of the project."))?;
        let p = resolve(s, folders, p.trim())?;
        if !p.exists() {
            return Err(format!("{} does not exist.", relative(folders, &p.to_string_lossy())));
        }
        s.gate(&p, false).map_err(|e| e.to_string())?;
        Ok(p)
    };
    let (a, b) = (side("left")?, side("right")?);
    let key = args.get("key").and_then(Value::as_array).map(|k| k.iter().filter_map(|c| c.as_str().map(str::to_string)).collect::<Vec<_>>()).filter(|k| !k.is_empty());
    let tolerance = match args.get("tolerance").and_then(Value::as_f64) {
        Some(t) if t <= 0.0 => None,
        Some(t) => Some(t),
        None => Some(frds_pro_compare::data::DEFAULT_TOLERANCE),
    };
    let o = frds_pro_compare::data::DataOptions { tolerance, key, ..Default::default() };
    let kept = KEPT.get_or_init(crate::compare_data::apart);
    let result = crate::compare_data::pair(&s.engine, &a, &b, &o, kept, None);
    if let Ok(p) = &result {
        crate::compare_data::forget(&s.engine, kept, &[p.id]);
    }
    for f in [&a, &b] {
        s.engine.release(&crate::engine::named(f));
    }
    let p = result.map_err(|e| e.to_string())?;
    Ok(compared(&p, &relative(folders, &a.to_string_lossy()), &relative(folders, &b.to_string_lossy())))
}

/// For a workbook, the sheet read, under `key`: what reads an open file reads the sheet shown in
/// frds, which a person may have chosen and which may not be the first sheet Blueprint reads.
fn name_sheet(v: &mut Value, key: &str, sheet: Option<&str>) {
    let Some(sheet) = sheet else { return };
    if let Some(o) = v.as_object_mut() {
        o.insert(key.to_string(), json!(sheet));
        o.entry("sheetNote").or_insert(json!(
            "A workbook: the sheet read is the one shown in frds now, which may not be its first; dataset_schema lists every sheet's columns, each labelled with its sheet, and Blueprint reads the first sheet with rows."
        ));
    }
}

/// A dataset of the project checked (frds Pro): a sample's check, at once, the file let go after.
fn check(s: &App, folders: &[String], args: &Value) -> std::result::Result<Value, String> {
    let given = args.get("path").and_then(Value::as_str).filter(|p| !p.trim().is_empty()).ok_or("Give a path: a dataset of the project.")?;
    let p = resolve(s, folders, given.trim())?;
    if !p.exists() {
        return Err(format!("{} does not exist.", relative(folders, &p.to_string_lossy())));
    }
    s.gate(&p, false).map_err(|e| e.to_string())?;
    let result = crate::pro::check_now(&s.engine, &p, s.settings.get().memory_bytes());
    s.engine.release(&crate::engine::named(&p));
    let (plan, read, total, e, sheet) = result.map_err(|e| match e.to_string().as_str() {
        "no-numbers" => "frds found no columns it can check in this file.".to_string(),
        other => other.to_string(),
    })?;
    let mut v = checked(&relative(folders, &p.to_string_lossy()), &plan, read, total, &e);
    name_sheet(&mut v, "sheet", sheet.as_deref());
    Ok(v)
}

/// What each kind of finding means, for an agent (the app words them for people, in the Data check plugin).
fn gloss(kind: &str) -> &'static str {
    match kind {
        "missing-code" => "a value that stands for missing (e.g. -99, 9999) mixed in with real values",
        "at-bound" => "values piled up at a limit: top- or bottom-coded, or a cap",
        "off-scale" => "values on another scale from the rest (a unit or a decimal point changed)",
        "text-variants" => "the same text written several ways (case, spaces, punctuation)",
        "misspelt" => "rare text values close to a common one: likely misspellings",
        "numbers-as-text" => "a text column whose values are numbers",
        "identical" => "two columns that hold the same values",
        "constant" => "a column with one value throughout",
        "placeholder-date" => "a date used as a placeholder (1900-01-01, 9999-12-31)",
        "missing-stretch" => "a run of missing values in a series",
        "mostly-missing" => "a column that is nearly all missing",
        "thin-periods" => "periods with far fewer rows than the rest",
        "gaps" => "periods missing inside an entity's series",
        "level-shift" => "a series that jumps to another level and stays there",
        "values" => "values far from the rest of their series or column (outliers, sign flips, spikes)",
        "rows" => "rows unlike the others",
        "repeated-keys" => "rows sharing a key that should pick out one row",
        "repeated-rows" => "rows repeated exactly",
        "order" => "rows breaking an order other rows keep between two columns (low above high)",
        "carried-forward" => "values copied forward from earlier periods",
        "zeros-lost" => "codes whose leading zeros were lost (a ZIP or CUSIP read as a number)",
        "crowded-periods" => "periods with many more rows than the rest",
        "frequency-change" => "a series whose frequency changes (yearly, then quarterly)",
        "out-of-order" => "rows out of time order within an entity",
        "not-constant" => "a value that should be fixed for an entity (its industry, say) changing",
        "total" => "a column that should be the sum of others and is not",
        "mixed-frequencies" => "entities at different frequencies in one panel",
        _ => "",
    }
}

/// A check as an agent reads it: what the dataset is, then the findings, most likely errors first.
fn checked(path: &str, plan: &frds_pro_engine::Plan, read: usize, total: u64, e: &frds_pro_engine::Examined) -> Value {
    let mut issues: Vec<&frds_pro_engine::checks::Issue> = e.issues.iter().collect();
    issues.sort_by(|a, b| b.weight.cmp(&a.weight).then(b.count.cmp(&a.count)));
    let shown: Vec<Value> = issues
        .iter()
        .map(|i| {
            json!({
                "kind": i.kind, "means": gloss(i.kind), "weight": i.weight, "column": i.column, "rows": i.count,
                "exampleRows": i.rows.iter().take(5).map(|r| r + 1).collect::<Vec<_>>(),
                "details": i.p, "condition": i.condition,
            })
        })
        .collect();
    let shape = &plan.shape;
    json!({
        "path": path,
        "rowsRead": read, "rowsInFile": total,
        "dataset": { "kind": shape.kind, "entity": shape.entity, "time": shape.time, "frequency": shape.frequency, "key": shape.key },
        "findings": capped(shown, "what was found, most likely errors first. rows: how many rows the finding is about. exampleRows count from 1; row numbers inside details count from 0. condition is DuckDB SQL picking the rows out, null where no single condition does. details are the check's own numbers, as the Data check in frds shows them (e.g. flagged: values it marked; top: the most extreme)"),
        "note": if (read as u64) < total { "A sample of rows spread across the file was checked; the Data check in frds can check every row." } else { "Every row was checked." },
    })
}

/// A comparison as an agent reads it.
fn compared(p: &crate::compare_data::DataPair, left: &str, right: &str) -> Value {
    use frds_pro_compare::data::ColChange;
    let names = |c: ColChange| -> Vec<&str> { p.columns.iter().filter(|x| x.pairing.change == c).map(|x| x.pairing.name.as_str()).collect() };
    let retyped: Vec<Value> = p
        .columns
        .iter()
        .filter(|x| x.pairing.change == ColChange::Retyped)
        .map(|x| json!({ "name": x.pairing.name, "from": x.pairing.left.as_ref().map(|c| &c.dtype), "to": x.pairing.right.as_ref().map(|c| &c.dtype) }))
        .collect();
    let mut values: Vec<(&str, u64)> = p.columns.iter().filter_map(|x| x.changed.filter(|n| *n > 0).map(|n| (x.pairing.name.as_str(), n))).collect();
    values.sort_by_key(|v| std::cmp::Reverse(v.1));
    // Changed rows: the key's values, then each changed column's left, right and whether it differs.
    let keys = p.key.as_ref().map_or(0, Vec::len);
    let changed_rows: Vec<Value> = p
        .changed
        .rows
        .iter()
        .take(FIRST_ROWS)
        .map(|r| {
            let key: serde_json::Map<String, Value> = p.changed_columns.iter().take(keys).zip(r).map(|(n, v)| (n.clone(), json!(v))).collect();
            let mut changes = serde_json::Map::new();
            for (i, n) in p.changed_columns.iter().skip(keys).enumerate() {
                let at = keys + i * 3;
                if r.get(at + 2).is_some_and(Option::is_some) {
                    changes.insert(n.clone(), json!({ "from": r.get(at), "to": r.get(at + 1) }));
                }
            }
            json!({ "key": key, "changes": changes })
        })
        .collect();
    let side_rows = |cols: &[String], rows: &crate::compare_data::Rows| -> Value {
        let shown: Vec<Value> = rows.rows.iter().take(FIRST_ROWS).map(|r| Value::Object(cols.iter().zip(r).map(|(n, v)| (n.clone(), json!(v))).collect())).collect();
        json!({ "total": rows.total, "first": shown })
    };
    let notes: Vec<&str> = p
        .notes
        .iter()
        .map(|n| match n {
            crate::compare_data::Note::NoKey => "No columns pick out one row on both sides, so whole rows were compared: a changed row counts as one row only on the left and one only on the right.",
            crate::compare_data::Note::KeyRepeats => "The key given repeats on a side, so whole rows were compared instead.",
            crate::compare_data::Note::NothingPaired => "A key was found but no row on one side met a row on the other: check the key, or the two files are of different things.",
        })
        .collect();
    let mut v = json!({
        "left": left, "right": right,
        "rows": { "left": p.left_rows, "right": p.right_rows },
        "pairedBy": p.key, "keyGiven": p.key_chosen,
        "tolerance": p.tolerance,
        "counts": { "same": p.counts.same, "changed": p.counts.changed, "onlyLeft": p.counts.only_left, "onlyRight": p.counts.only_right },
        "columns": { "added": names(ColChange::Added), "dropped": names(ColChange::Dropped), "retyped": retyped, "relabelled": names(ColChange::Relabelled) },
        "valuesChanged": values.into_iter().map(|(n, c)| json!({ "column": n, "rows": c })).collect::<Vec<_>>(),
        "changedRows": { "total": p.changed.total, "first": changed_rows },
        "onlyLeft": side_rows(&p.left_columns, &p.only_left),
        "onlyRight": side_rows(&p.right_columns, &p.only_right),
        "notes": notes,
    });
    name_sheet(&mut v, "leftSheet", p.left_sheet.as_deref());
    name_sheet(&mut v, "rightSheet", p.right_sheet.as_deref());
    v
}

/// A dataset's header, never downloading a file that is only in the cloud; else what the index knows of it.
fn schema(s: &App, p: &Path) -> std::result::Result<Value, String> {
    let from_file = s.gate(p, false).ok().and_then(|()| crate::engine::offline_connection().ok()).and_then(|c| crate::meta::read(p, &c).ok());
    let m = match from_file {
        Some(m) => m,
        None => s.index.dataset(p).map_err(|e| e.to_string())?.map(|(m, _)| m).ok_or_else(|| {
            if crate::cloud::is_online_only(p) {
                "The file is only in the cloud and frds has not read it; it downloads nothing for an agent.".to_string()
            } else {
                "frds cannot read this file as a dataset.".to_string()
            }
        })?,
    };
    Ok(json!({
        "format": m.format, "rows": m.rows, "label": m.label,
        "columns": m.variables.iter().map(|v| json!({ "name": v.name, "type": v.dtype, "label": v.label })).collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::{indexed, write};

    /// A made-up project: raw data cleaned by one script, a panel built from it by another, a table from the panel.
    fn project() -> (tempfile::TempDir, Index, Scope, Vec<String>) {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "data/raw.csv", b"firm,year,x\n1,2020,3\n");
        write(r, "code/01_clean.py", b"import pandas as pd\ndf = pd.read_csv('data/raw.csv')\ndf.to_csv('data/clean.csv')\n");
        write(r, "code/02_panel.py", b"import pandas as pd\ndf = pd.read_csv('data/clean.csv')\ndf.to_csv('data/panel.csv')\nopen('missing/notes.csv').read()\n");
        write(r, "code/03_table.py", b"import pandas as pd\ndf = pd.read_csv('data/panel.csv')\ndf.to_csv('output/table1.csv')\n");
        write(r, "data/clean.csv", b"firm,year,x\n1,2020,3\n");
        write(r, "data/panel.csv", b"firm,year,x\n1,2020,3\n");
        write(r, "data/unused.csv", b"a\n1\n");
        let (index, scope) = indexed(&[r]);
        let folders = vec![r.to_string_lossy().into_owned()];
        (dir, index, scope, folders)
    }

    fn ask(index: &Index, scope: &Scope, folders: &[String], name: &str, args: Value) -> std::result::Result<Value, String> {
        let root = PathBuf::from(&folders[0]);
        let resolve = |p: &str| -> std::result::Result<PathBuf, String> {
            let f = root.join(p);
            if f.exists() { Ok(f) } else { not_yet(folders, p) }
        };
        run((index, scope, &HashMap::new()), folders, name, &args, &resolve, &|_| Ok(json!({ "columns": [] })))
    }

    #[test]
    fn lists_its_tools_read_only_and_knows_them() {
        let t = tools();
        assert_eq!(t.len(), FREE.len() + PRO.len());
        assert!(t.iter().all(|x| x["annotations"]["readOnlyHint"] == true && x["inputSchema"]["type"] == "object"));
        assert!(FREE.iter().all(|n| is_ours(n)));
        assert!(!is_ours("describe_dataset") && !is_ours("add_step"), "Blueprint's tools stay Blueprint's");
        assert!(instructions(&["/p".into()]).contains("/p"));
        assert!(instructions(&[]).contains("No project is open"));
    }

    #[test]
    fn changes_since_the_mark_by_kind_with_relative_paths() {
        use crate::marks::{Change, Changes};
        let folders = vec!["/p".to_string()];
        assert_eq!(since(None, &folders)["marked"], false);
        let c = Changes {
            taken: 1,
            why: "Claude Code".into(),
            kept_bytes: 10,
            changes: vec![
                Change { path: "/p/code/clean.do".into(), group: "scripts", what: "changed", time: 3, lines: Some((4, 1)), ..Default::default() },
                Change { path: "/p/data/panel.dta".into(), group: "data", what: "changed", time: 2, rows: Some((Some(400), Some(390))), columns_added: vec!["w".into()], columns_retyped: vec![("id".into(), "int".into(), "str".into())], ..Default::default() },
                Change { path: "/p/out/t1.csv".into(), group: "stale", what: "stale", time: 3, because: Some("/p/code/clean.do".into()), ..Default::default() },
            ],
            ..Default::default()
        };
        let v = since(Some(&c), &folders);
        assert_eq!(v["markedWhen"], "Claude Code connected");
        assert_eq!(v["scripts"]["shown"][0], json!({ "path": "code/clean.do", "what": "changed", "when": 3, "linesAdded": 4, "linesRemoved": 1 }));
        let d = &v["data"]["shown"][0];
        assert_eq!((d["rows"]["before"].clone(), d["rows"]["after"].clone(), d["columnsAdded"][0].clone()), (json!(400), json!(390), json!("w")));
        assert_eq!(d["columnsRetyped"][0]["after"], "str");
        assert_eq!(v["outOfDate"]["shown"][0]["because"], "code/clean.do");
        assert_eq!(v["otherFiles"]["total"], 0);
    }

    #[test]
    fn summary_and_health_on_a_made_up_project() {
        let (_d, index, scope, folders) = project();
        let s = ask(&index, &scope, &folders, "project_summary", json!({})).unwrap();
        assert_eq!(s["scripts"], 3);
        assert_eq!(s["brokenLinks"], 1);
        let h = ask(&index, &scope, &folders, "project_health", json!({})).unwrap();
        assert_eq!(h["brokenLinks"]["shown"][0]["script"], "code/02_panel.py");
        assert_eq!(h["brokenLinks"]["shown"][0]["reads"], "missing/notes.csv");
        assert!(h["unusedDatasets"]["shown"].as_array().unwrap().iter().any(|x| x == "data/unused.csv"));
    }

    #[test]
    fn lineage_of_a_dataset_and_of_a_script() {
        let (_d, index, scope, folders) = project();
        let l = ask(&index, &scope, &folders, "file_lineage", json!({ "path": "data/clean.csv" })).unwrap();
        assert_eq!(l["kind"], "dataset");
        assert_eq!(l["writtenBy"]["shown"][0]["path"], "code/01_clean.py");
        assert_eq!(l["writtenBy"]["shown"][0]["reads"][0], "data/raw.csv");
        assert_eq!(l["readBy"]["shown"][0]["path"], "code/02_panel.py");
        assert_eq!(l["readBy"]["shown"][0]["writes"][0], "data/panel.csv");
        let s = ask(&index, &scope, &folders, "file_lineage", json!({ "path": "code/03_table.py" })).unwrap();
        assert_eq!(s["kind"], "script");
        assert_eq!(s["reads"]["shown"][0]["path"], "data/panel.csv");
        assert_eq!(s["writes"]["shown"][0]["path"], "output/table1.csv");
        let unmade = ask(&index, &scope, &folders, "file_lineage", json!({ "path": "output/table1.csv" })).unwrap();
        assert_eq!((unmade["kind"].as_str(), unmade["writtenBy"]["shown"][0]["path"].as_str()), (Some("missing"), Some("code/03_table.py")));
        let none = ask(&index, &scope, &folders, "file_lineage", json!({ "path": "data/unused.csv" })).unwrap();
        assert!(none["note"].as_str().unwrap().contains("No script"));
    }

    #[test]
    fn a_change_upstream_reaches_every_script_after_it_in_order() {
        let (_d, index, scope, folders) = project();
        let i = ask(&index, &scope, &folders, "change_impact", json!({ "path": "code/01_clean.py" })).unwrap();
        let order: Vec<&str> = i["runAgain"]["shown"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
        assert_eq!(order, ["code/01_clean.py", "code/02_panel.py", "code/03_table.py"], "the changed script first");
        let changed: Vec<&str> = i["changes"]["shown"].as_array().unwrap().iter().map(|x| x["path"].as_str().unwrap()).collect();
        assert!(changed.contains(&"data/clean.csv") && changed.contains(&"output/table1.csv") && !changed.contains(&"data/raw.csv"));
        let last = ask(&index, &scope, &folders, "change_impact", json!({ "path": "code/03_table.py" })).unwrap();
        assert_eq!(last["runAgain"]["shown"], json!(["code/03_table.py"]), "only itself");
    }

    #[test]
    fn a_master_script_runs_the_others_and_a_paper_is_not_a_script() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "data/raw.dta", b"x");
        write(r, "code/01_clean.do", b"use \"data/raw.dta\", clear\nsave \"data/clean.dta\", replace\n");
        write(r, "code/02_table.do", b"use \"data/clean.dta\", clear\nesttab using \"output/table1.tex\", replace\n");
        write(r, "code/00_master.do", b"do \"code/01_clean.do\"\ndo \"code/02_table.do\"\n");
        write(r, "output/table1.tex", b"\\begin{tabular}{l}x\\end{tabular}\n");
        write(r, "paper/main.tex", b"\\documentclass{article}\n\\begin{document}\n\\input{../output/table1}\n\\end{document}\n");
        let (index, scope) = indexed(&[r]);
        let folders = vec![r.to_string_lossy().into_owned()];
        let names = |v: &Value| -> Vec<String> { v["shown"].as_array().map(|a| a.iter().map(|x| x["path"].as_str().or(x.as_str()).unwrap_or("").to_string()).collect()).unwrap_or_default() };
        // The script writes its table; the master runs it, which is not the script writing the master.
        let l = ask(&index, &scope, &folders, "file_lineage", json!({ "path": "code/02_table.do" })).unwrap();
        assert_eq!(l["kind"], "script");
        assert!(names(&l["writes"]).iter().all(|p| !p.ends_with("00_master.do")), "{l}");
        assert_eq!(names(&l["runBy"]), ["code/00_master.do"], "{l}");
        let m = ask(&index, &scope, &folders, "file_lineage", json!({ "path": "code/00_master.do" })).unwrap();
        assert_eq!(names(&m["runs"]), ["code/01_clean.do", "code/02_table.do"], "{m}");
        // A LaTeX file is a paper.
        let t = ask(&index, &scope, &folders, "file_lineage", json!({ "path": "paper/main.tex" })).unwrap();
        assert_eq!(t["kind"], "paper", "{t}");
        // A change to the cleaning script: the table's script to run again, the master as another way, the paper among what changes.
        let i = ask(&index, &scope, &folders, "change_impact", json!({ "path": "code/01_clean.do" })).unwrap();
        assert_eq!(names(&i["runAgain"]), ["code/01_clean.do", "code/02_table.do"], "{i}");
        // A table a script writes in LaTeX is an output, and the PDF a paper compiles to is a paper, beside it.
        let kind_of = |p: &str| i["changes"]["shown"].as_array().unwrap().iter().find(|x| x["path"] == p).map(|x| x["kind"].as_str().unwrap().to_string());
        assert_eq!(kind_of("output/table1.tex").as_deref(), Some("output"), "{i}");
        assert_eq!(kind_of("paper/main.pdf").as_deref(), Some("paper"), "{i}");
        assert_eq!(names(&i["orRun"]), ["code/00_master.do"], "{i}");
        let changed = names(&i["changes"]);
        assert!(changed.contains(&"output/table1.tex".to_string()) && changed.iter().all(|p| !p.ends_with(".do")), "{i}");
    }

    #[test]
    fn paths_are_asked_for_and_kept_inside_the_project() {
        let (_d, index, scope, folders) = project();
        assert!(ask(&index, &scope, &folders, "file_lineage", json!({})).unwrap_err().contains("Give a path"));
        assert!(ask(&index, &scope, &folders, "file_lineage", json!({ "path": "../elsewhere.csv" })).unwrap_err().contains("outside the project"));
        assert!(ask(&index, &scope, &folders, "file_lineage", json!({ "path": "/elsewhere/x.csv" })).unwrap_err().contains("outside the project"));
        assert!(ask(&index, &scope, &folders, "file_lineage", json!({ "path": "nowhere.csv" })).unwrap()["note"].as_str().unwrap().contains("No script"));
        assert!(ask(&index, &scope, &folders, "no_such_tool", json!({})).unwrap_err().contains("no tool"));
        assert_eq!(relative(&folders, &format!("{}{}data{}x.csv", folders[0], std::path::MAIN_SEPARATOR, std::path::MAIN_SEPARATOR)), "data/x.csv");
        assert_eq!(relative(&folders, "db:comp.funda"), "db:comp.funda");
    }

    #[test]
    fn a_path_named_by_its_folder_comes_back_to_that_folder() {
        let dir = tempfile::tempdir().unwrap();
        let (code, data) = (dir.path().join("code"), dir.path().join("data"));
        let folders = vec![code.to_string_lossy().into_owned(), data.to_string_lossy().into_owned()];
        let given = relative(&folders, &data.join("raw").join("x.csv").to_string_lossy());
        assert_eq!(given, "data/raw/x.csv");
        assert_eq!(named(&folders, Path::new(&given)), Some(data.join("raw").join("x.csv")));
        assert_eq!(not_yet(&folders, "data/out.csv").unwrap(), data.join("out.csv"), "a file not made yet, in the folder named");
        assert_eq!(not_yet(&folders, "other/out.csv").unwrap(), code.join("other").join("out.csv"));
        // One folder gives paths without its name, and none is taken off.
        assert_eq!(named(&folders[..1], Path::new("code/x.do")), None);
        assert_eq!(named(&folders, Path::new("data")), None);
    }

    #[test]
    fn every_kind_of_finding_is_glossed() {
        for k in ["missing-code", "at-bound", "off-scale", "text-variants", "misspelt", "numbers-as-text", "identical", "constant", "placeholder-date", "missing-stretch", "mostly-missing", "thin-periods", "gaps", "level-shift", "values", "rows", "repeated-keys", "repeated-rows", "order", "carried-forward", "zeros-lost", "crowded-periods", "frequency-change", "out-of-order", "not-constant", "total", "mixed-frequencies"] {
            assert!(!gloss(k).is_empty(), "{k}");
        }
    }

    #[test]
    fn a_check_finds_a_missing_code() {
        let dir = tempfile::tempdir().unwrap();
        let engine = crate::engine::Engine::new(&dir.path().join("spill")).unwrap();
        let mut csv = String::from("firm,year,sales\n");
        for f in 0..60 {
            for y in 2000..2020 {
                let v = if f % 7 == 0 && y == 2010 { -99.0 } else { 100.0 + f as f64 * 3.0 + (y - 2000) as f64 * 1.7 + ((f * y) % 13) as f64 };
                csv.push_str(&format!("{f},{y},{v}\n"));
            }
        }
        let p = write(dir.path(), "panel.csv", csv.as_bytes());
        let (plan, read, total, e, sheet) = crate::pro::check_now(&engine, &p, 1 << 30).unwrap();
        assert_eq!(sheet, None, "not a workbook");
        let v = checked("panel.csv", &plan, read, total, &e);
        assert_eq!(v["rowsInFile"], 1200);
        assert_eq!(v["note"], "Every row was checked.");
        let kinds: Vec<&str> = v["findings"]["shown"].as_array().unwrap().iter().map(|f| f["kind"].as_str().unwrap()).collect();
        assert!(kinds.contains(&"missing-code"), "{v:#}");
        let f = v["findings"]["shown"].as_array().unwrap().iter().find(|f| f["kind"] == "missing-code").unwrap();
        assert_eq!((f["column"].as_str(), f["rows"].as_u64()), (Some("sales"), Some(9)));
    }

    #[test]
    fn a_comparison_says_what_changed_in_the_data() {
        let dir = tempfile::tempdir().unwrap();
        let engine = crate::engine::Engine::new(&dir.path().join("spill")).unwrap();
        // Firm 3 dropped, firm 4 added, firm 2's x changed, firm 1's y within the tolerance, a column added.
        let a = write(dir.path(), "old.csv", b"firm,year,x,y\n1,2020,1.0,0.5\n2,2020,2.0,0.5\n3,2020,3.0,0.5\n");
        let b = write(dir.path(), "new.csv", b"firm,year,x,y,z\n1,2020,1.0,0.5000000001,a\n2,2020,2.5,0.5,b\n4,2020,4.0,0.5,c\n");
        let kept = crate::compare_data::apart();
        let o = frds_pro_compare::data::DataOptions { tolerance: Some(frds_pro_compare::data::DEFAULT_TOLERANCE), ..Default::default() };
        let p = crate::compare_data::pair(&engine, &a, &b, &o, &kept, None).unwrap();
        assert!(p.id > 1 << 39, "numbered apart from the tabs' comparisons");
        let v = compared(&p, "old.csv", "new.csv");
        assert_eq!(v["pairedBy"], json!(["firm"]));
        assert_eq!(v["counts"], json!({ "same": 1, "changed": 1, "onlyLeft": 1, "onlyRight": 1 }));
        assert_eq!(v["columns"]["added"], json!(["z"]));
        assert_eq!(v["valuesChanged"], json!([{ "column": "x", "rows": 1 }]));
        assert_eq!(v["changedRows"]["first"][0]["key"]["firm"], "2");
        assert_eq!(v["changedRows"]["first"][0]["changes"]["x"]["to"], "2.5");
        assert_eq!(v["onlyLeft"]["first"][0]["firm"], "3");
        assert_eq!(v["onlyRight"]["first"][0]["firm"], "4");
        crate::compare_data::forget(&engine, &kept, &[p.id]);
    }

    /// A workbook shown at another sheet than its first: a check and a comparison read the sheet
    /// shown, and say which, so that an agent can tell it from the first sheet Blueprint reads.
    #[test]
    fn a_check_and_a_comparison_name_the_sheet_they_read() {
        let dir = tempfile::tempdir().unwrap();
        let engine = crate::engine::Engine::new(&dir.path().join("spill")).unwrap();
        let fixture = crate::meta::tests::fixture("crsp.xlsx");
        let (a, b) = (dir.path().join("a.xlsx"), dir.path().join("b.xlsx"));
        std::fs::copy(&fixture, &a).unwrap();
        std::fs::copy(&fixture, &b).unwrap();

        // b shown at its second sheet, in a tab that holds it open.
        crate::meta::excel::choose(&b, "notes");
        assert_eq!(engine.open_held(&b).unwrap().sheet.as_deref(), Some("notes"));
        let kept = crate::compare_data::apart();
        let p = crate::compare_data::pair(&engine, &a, &b, &frds_pro_compare::data::DataOptions::default(), &kept, None).unwrap();
        assert_eq!((p.left_sheet.as_deref(), p.right_sheet.as_deref()), (Some("firms"), Some("notes")));
        let v = compared(&p, "a.xlsx", "b.xlsx");
        assert_eq!((v["leftSheet"].as_str(), v["rightSheet"].as_str()), (Some("firms"), Some("notes")));
        assert!(v["sheetNote"].as_str().is_some_and(|n| n.contains("shown in frds")));
        crate::compare_data::forget(&engine, &kept, &[p.id]);

        // A check of a's first sheet names it; a file that is not a workbook names none.
        let (_, _, _, _, sheet) = crate::pro::check_now(&engine, &a, 1 << 30).unwrap();
        assert_eq!(sheet.as_deref(), Some("firms"));
        let mut v = json!({});
        name_sheet(&mut v, "sheet", None);
        assert_eq!(v, json!({}));
        engine.close(&b).unwrap();
    }
}
