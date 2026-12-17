//! A replication manifest: the project's data, code and outputs as Markdown,
//! for the README a journal's data editor asks for. It is shown and copied,
//! never written into the project.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use crate::error::Result;
use crate::store::{NodeKind, ProjectGraph};
use crate::store::{Index, Scope};
use crate::t;

/// How deep an output's chain of scripts is followed back.
const MAX_DEPTH: usize = 8;

/// The manifest. `source` names the database a dataset comes from, from its
/// path and columns, when frds can tell (frds Pro); otherwise it is left to fill in.
pub fn render(index: &Index, scope: &Scope, source: &dyn Fn(&str, &[String]) -> Option<String>) -> Result<String> {
    let g = index.graph(scope)?;
    let shown = |p: &str| md(&relative(scope, p));
    let kind: HashMap<&str, NodeKind> = g.nodes.iter().map(|n| (n.id.as_str(), n.kind)).collect();
    let path: HashMap<&str, &str> = g.nodes.iter().map(|n| (n.id.as_str(), n.path.as_str())).collect();
    let is_script = |id: &str| kind.get(id) == Some(&NodeKind::Script);
    // Writes go from a script to a file, reads from a file to a script; a script
    // running another is left out of both.
    let mut writers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut writes: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut reads: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    // A script that runs another (a master do-file), or a LaTeX file that includes one.
    let mut runs: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for e in &g.edges {
        if e.write {
            writers.entry(e.to.as_str()).or_default().insert(e.from.as_str());
            writes.entry(e.from.as_str()).or_default().insert(e.to.as_str());
        } else if !is_script(&e.from) {
            reads.entry(e.to.as_str()).or_default().insert(e.from.as_str());
        } else {
            runs.entry(e.to.as_str()).or_default().insert(e.from.as_str());
        }
    }
    let names = |ids: Option<&BTreeSet<&str>>| -> String {
        ids.map(|s| s.iter().map(|id| format!("`{}`", shown(path[id]))).collect::<Vec<_>>().join(", ")).unwrap_or_default()
    };

    let mut out = String::new();
    out.push_str(&format!("# {}\n\n{}\n\n", t!("manifest.title"), t!("manifest.intro")));

    // Data.
    out.push_str(&format!("## {}\n\n", t!("manifest.data")));
    let mut datasets: Vec<_> = g.nodes.iter().filter(|n| n.kind == NodeKind::Dataset).collect();
    datasets.sort_by_key(|d| relative(scope, &d.path));
    if datasets.is_empty() {
        out.push_str(&format!("{}\n\n", t!("manifest.none")));
    } else {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} |\n|---|---|---:|---:|---|---|\n",
            t!("manifest.col.file"),
            t!("manifest.col.format"),
            t!("manifest.col.rows"),
            t!("manifest.col.variables"),
            t!("manifest.col.madeBy"),
            t!("manifest.col.source")
        ));
        for d in datasets {
            let meta = index.dataset(Path::new(&d.path)).ok().flatten().map(|(m, _)| m);
            let columns: Vec<String> = meta.as_ref().map(|m| m.variables.iter().map(|v| v.name.clone()).collect()).unwrap_or_default();
            let made = match writers.get(d.id.as_str()) {
                Some(w) => names(Some(w)),
                None => t!("manifest.rawInput"),
            };
            out.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} |\n",
                shown(&d.path),
                meta.as_ref().map(|m| md(&m.format)).unwrap_or_default(),
                meta.as_ref().and_then(|m| m.rows).map(|r| r.to_string()).unwrap_or_default(),
                meta.as_ref().map(|m| m.variables.len().to_string()).unwrap_or_default(),
                made,
                source(&d.path, &columns).map(|s| md(&s)).unwrap_or_default()
            ));
        }
        out.push('\n');
    }

    // Databases read from outside the project (WRDS's libraries, say), with the scripts that read them.
    let mut sources: Vec<_> = g.nodes.iter().filter(|n| n.kind == NodeKind::Source).collect();
    sources.sort_by(|a, b| a.path.cmp(&b.path));
    if !sources.is_empty() {
        out.push_str(&format!("{}\n\n", t!("manifest.databases")));
        for d in sources {
            let mut by: Vec<String> = g.edges.iter().filter(|e| e.from == d.id).map(|e| format!("`{}`", shown(path[e.to.as_str()]))).collect();
            by.sort();
            by.dedup();
            out.push_str(&format!("- `{}`: {}\n", d.path, by.join(", ")));
        }
        out.push('\n');
    }

    // Code, each script after the scripts that make what it reads.
    out.push_str(&format!("## {}\n\n", t!("manifest.code")));
    let scripts: Vec<&str> = g.nodes.iter().filter(|n| n.kind == NodeKind::Script).map(|n| n.id.as_str()).collect();
    let order = run_order(&scripts, &reads, &writers, &path);
    if order.is_empty() {
        out.push_str(&format!("{}\n\n", t!("manifest.none")));
    }
    for (i, s) in order.iter().enumerate() {
        let mut parts = Vec::new();
        if let Some(r) = runs.get(s) {
            let tex = path[s].to_lowercase().ends_with(".tex");
            parts.push(if tex { t!("manifest.includes", files = names(Some(r))) } else { t!("manifest.runs", files = names(Some(r))) });
        }
        if let Some(r) = reads.get(s) {
            parts.push(t!("manifest.reads", files = names(Some(r))));
        }
        if let Some(w) = writes.get(s) {
            parts.push(t!("manifest.writes", files = names(Some(w))));
        }
        let what = if parts.is_empty() { String::new() } else { format!(": {}", parts.join("; ")) };
        out.push_str(&format!("{}. `{}`{}\n", i + 1, shown(path[s]), what));
    }
    if !order.is_empty() {
        out.push('\n');
    }

    // Tables, figures and other outputs, each with how it is made.
    out.push_str(&format!("## {}\n\n", t!("manifest.outputs")));
    let mut outputs: Vec<&str> =
        writers.keys().copied().filter(|id| kind.get(id) != Some(&NodeKind::Dataset)).collect();
    outputs.sort_by_key(|id| relative(scope, path[id]));
    if outputs.is_empty() {
        out.push_str(&format!("{}\n\n", t!("manifest.none")));
    }
    for o in &outputs {
        let missing = if kind.get(o) == Some(&NodeKind::Missing) { format!(" ({})", t!("manifest.notMade")) } else { String::new() };
        let chain = chain_of(o, &writers, &reads, &path, &shown, 0, &mut BTreeSet::new());
        out.push_str(&format!("- `{}`{}: {}\n", shown(path[o]), missing, chain));
    }
    if !outputs.is_empty() {
        out.push('\n');
    }

    // What to look at before submitting.
    out.push_str(&format!("## {}\n\n", t!("manifest.check")));
    check(&mut out, &g, scope);
    Ok(out)
}

fn check(out: &mut String, g: &ProjectGraph, scope: &Scope) {
    let shown = |p: &str| md(&relative(scope, p));
    if g.broken.is_empty() && g.orphans.is_empty() && g.stale.is_empty() {
        out.push_str(&format!("{}\n", t!("manifest.allClear")));
        return;
    }
    if !g.broken.is_empty() {
        out.push_str(&format!("{}\n\n", t!("manifest.broken")));
        for b in &g.broken {
            out.push_str(&format!("- `{}`, {}: `{}`\n", shown(&b.script), t!("manifest.line", n = b.line), md(&b.target)));
        }
        out.push('\n');
    }
    if !g.orphans.is_empty() {
        out.push_str(&format!("{}\n\n", t!("manifest.orphans")));
        for o in &g.orphans {
            out.push_str(&format!("- `{}`\n", shown(o)));
        }
        out.push('\n');
    }
    if !g.stale.is_empty() {
        out.push_str(&format!("{}\n\n", t!("manifest.stale")));
        for s in &g.stale {
            let why = if s.upstream {
                t!("manifest.staleUpstream", file = shown(&s.because))
            } else {
                t!("manifest.staleOlder", file = shown(&s.because))
            };
            out.push_str(&format!("- `{}`: {}\n", shown(&s.path), why));
        }
        out.push('\n');
    }
}

/// The scripts in an order to run them: each after those that write what it reads,
/// by path where nothing decides; scripts caught in a loop come last, by path.
fn run_order<'a>(
    scripts: &[&'a str],
    reads: &BTreeMap<&str, BTreeSet<&'a str>>,
    writers: &BTreeMap<&str, BTreeSet<&'a str>>,
    path: &HashMap<&str, &str>,
) -> Vec<&'a str> {
    let mut before: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    for s in scripts {
        let mut needs = BTreeSet::new();
        for f in reads.get(s).into_iter().flatten() {
            for w in writers.get(f).into_iter().flatten() {
                if w != s {
                    needs.insert(*w);
                }
            }
        }
        before.insert(s, needs);
    }
    let mut left: Vec<&str> = scripts.to_vec();
    left.sort_by_key(|s| path[s].to_lowercase());
    let mut done: BTreeSet<&str> = BTreeSet::new();
    let mut order = Vec::new();
    while !left.is_empty() {
        let ready = left.iter().position(|s| before[s].iter().all(|b| done.contains(b) || !scripts.contains(b)));
        let i = ready.unwrap_or(0);
        let s = left.remove(i);
        done.insert(s);
        order.push(s);
    }
    order
}

/// How an output is made: the scripts that write it and, for each, what it reads
/// and how that is made, back to files no script makes.
fn chain_of(
    id: &str,
    writers: &BTreeMap<&str, BTreeSet<&str>>,
    reads: &BTreeMap<&str, BTreeSet<&str>>,
    path: &HashMap<&str, &str>,
    shown: &dyn Fn(&str) -> String,
    depth: usize,
    seen: &mut BTreeSet<String>,
) -> String {
    let Some(ws) = writers.get(id) else { return t!("manifest.rawInput") };
    if depth >= MAX_DEPTH || !seen.insert(id.to_string()) {
        return "…".into();
    }
    ws.iter()
        .map(|w| {
            let inputs: Vec<String> = reads
                .get(w)
                .into_iter()
                .flatten()
                .map(|f| {
                    let sub = if writers.contains_key(f) { format!(" ({})", chain_of(f, writers, reads, path, shown, depth + 1, seen)) } else { String::new() };
                    format!("`{}`{}", shown(path[f]), sub)
                })
                .collect();
            if inputs.is_empty() {
                t!("manifest.madeBy", script = shown(path[w]))
            } else {
                t!("manifest.madeByFrom", script = shown(path[w]), files = inputs.join(", "))
            }
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// A path relative to the project folder that holds it, with `/`; with
/// several folders, under that folder's name.
fn relative(scope: &Scope, p: &str) -> String {
    let path = Path::new(p);
    let best = scope.folders.iter().filter(|(_, f)| path.starts_with(f)).max_by_key(|(_, f)| f.as_os_str().len());
    match best {
        Some((_, f)) => {
            let rel = path.strip_prefix(f).unwrap_or(path).to_string_lossy().replace('\\', "/");
            if scope.folders.len() > 1 {
                format!("{}/{}", f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), rel)
            } else {
                rel
            }
        }
        None => p.replace('\\', "/"),
    }
}

/// Text safe in a Markdown table cell and in code spans.
fn md(s: &str) -> String {
    s.replace('|', "\\|").replace('`', "'")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::tests::{indexed, write};

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "raw/a.csv", b"permno,ret\n1,0.1\n2,0.2\n");
        write(r, "raw/unused.csv", b"x\n1\n");
        write(r, "code/reg.do", b"import delimited using clean/b.csv\nesttab using out/t1.tex, replace\ngraph export out/f1.png\n");
        write(r, "code/clean.py", b"pd.read_csv('raw/a.csv').to_csv('clean/b.csv')\n");
        write(r, "clean/b.csv", b"permno,ret\n1,0.1\n");
        write(r, "out/t1.tex", b"\\begin{tabular}\\end{tabular}");
        dir
    }

    #[test]
    fn lists_data_code_outputs_and_checks() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let m = render(&index, &scope, &|_, _| None).unwrap();
        for h in ["## Data", "## Code", "## Tables, figures and other outputs", "## Check before submitting"] {
            assert!(m.contains(h), "{h} missing:\n{m}");
        }
        // Scripts in an order to run them.
        let clean = m.find("1. `code/clean.py`").unwrap_or_else(|| panic!("{m}"));
        assert!(m[clean..].contains("2. `code/reg.do`"), "{m}");
        // A CSV's rows are not in its header, so they are left blank.
        assert!(m.contains("| `raw/a.csv` | CSV |  | 2 | raw input |"), "{m}");
        assert!(m.contains("| `clean/b.csv` |") && m.contains("`code/clean.py` |"), "{m}");
        let t1 = m.lines().find(|l| l.starts_with("- `out/t1.tex`")).unwrap();
        assert!(t1.contains("`code/reg.do`") &&t1.contains("`clean/b.csv`") && t1.contains("`code/clean.py`") && t1.contains("`raw/a.csv`"), "{t1}");
        assert!(m.lines().any(|l| l.starts_with("- `out/f1.png` (not found)")), "{m}");
        assert!(m.contains("- `raw/unused.csv`"), "an orphan is listed:\n{m}");
    }

    #[test]
    fn a_master_script_says_what_it_runs() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "raw/a.csv", b"x\n1\n");
        write(r, "clean.do", b"import delimited using raw/a.csv\nsave b.dta, replace\n");
        write(r, "master.do", b"do clean.do\n");
        let (index, scope) = indexed(&[r]);
        let m = render(&index, &scope, &|_, _| None).unwrap();
        assert!(m.lines().any(|l| l.contains("`master.do`: runs `clean.do`")), "{m}");
    }

    #[test]
    fn the_source_is_filled_when_known() {
        let dir = project();
        let (index, scope) = indexed(&[dir.path()]);
        let m = render(&index, &scope, &|p, cols| (p.ends_with("a.csv") && cols.contains(&"permno".to_string())).then(|| "CRSP".to_string())).unwrap();
        assert!(m.contains("| raw input | CRSP |"), "{m}");
    }

    #[test]
    fn paths_name_their_folder_when_there_are_several() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        write(a.path(), "x.csv", b"a\n1\n");
        write(b.path(), "y.csv", b"a\n1\n");
        let (index, scope) = indexed(&[a.path(), b.path()]);
        let m = render(&index, &scope, &|_, _| None).unwrap();
        let name = |d: &tempfile::TempDir| d.path().file_name().unwrap().to_string_lossy().into_owned();
        assert!(m.contains(&format!("`{}/x.csv`", name(&a))) && m.contains(&format!("`{}/y.csv`", name(&b))), "{m}");
    }
}
