//! Following one column through the project: the datasets that have it, the
//! scripts that set, change or use it, and the reads and writes between them.
//!
//! Columns are matched by name, ignoring case. A rename starts a new name.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use rusqlite::OptionalExtension;
use serde::Serialize;

use super::graph::{path_key, GraphNode, NodeKind, ProjectGraph};
use super::search::uses_in;
use super::{Index, Scope};
use crate::error::Result;

#[derive(Debug, Clone, Serialize)]
pub struct ColumnTouch {
    pub script: String,
    pub line: u32,
    /// "sets", "changes" or "uses".
    pub how: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ColumnLineage {
    pub name: String,
    /// The datasets that have the column, the scripts that touch it, and the
    /// links between them. A link through a script that never names the
    /// column is uncertain: it may drop the column.
    pub graph: ProjectGraph,
    /// Every line that sets, changes or uses the column, by script then line.
    pub touches: Vec<ColumnTouch>,
}

impl Index {
    pub fn column_lineage(&self, scope: &Scope, name: &str) -> Result<ColumnLineage> {
        let full = self.graph(scope)?;
        let lc = name.to_lowercase();
        let ids = scope.ids();
        let (has, touches) = {
            let db = self.db.lock().unwrap();

            // The datasets with the column, and every spelling of its name.
            let mut has: HashSet<String> = HashSet::new();
            let mut spellings: HashSet<String> = HashSet::from([name.to_string()]);
            let mut stmt = db.prepare(&format!(
                "SELECT f.path, v.name FROM variables v JOIN files f ON f.id = v.file_id WHERE f.folder_id IN {ids} AND v.name_lc = ?1"
            ))?;
            for row in stmt.query_map([&lc], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
                let (path, spelled) = row?;
                has.insert(path_key(Path::new(&path)));
                spellings.insert(spelled);
            }

            // Lines that set or change it, then lines that mention it.
            let mut touches: BTreeMap<(String, u32), ColumnTouch> = BTreeMap::new();
            let body_line = |id: i64, line: u32| -> Result<String> {
                let body: Option<String> = db.query_row("SELECT body FROM docs WHERE rowid = ?1", [id], |r| r.get(0)).optional()?;
                Ok(body
                    .unwrap_or_default()
                    .lines()
                    .nth(line as usize - 1)
                    .unwrap_or("")
                    .trim()
                    .chars()
                    .take(160)
                    .collect())
            };
            let mut stmt = db.prepare(&format!(
                "SELECT f.id, f.path, d.line, d.kind, d.name FROM defs d JOIN files f ON f.id = d.file_id
             WHERE f.folder_id IN {ids} AND d.name_lc = ?1 AND d.kind IN ('column', 'change')"
            ))?;
            let sets: Vec<(i64, String, u32, String, String)> = stmt
                .query_map([&lc], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?
                .collect::<std::result::Result<_, _>>()?;
            for (id, script, line, kind, spelled) in sets {
                spellings.insert(spelled);
                let how = if kind == "change" { "changes" } else { "sets" };
                touches.insert(
                    (script.clone(), line),
                    ColumnTouch {
                        script,
                        line,
                        how,
                        text: body_line(id, line)?,
                    },
                );
            }
            let mut paths: HashMap<i64, String> = HashMap::new();
            for spelled in &spellings {
                for (id, line, text) in uses_in(&db, &ids, spelled)? {
                    let script = match paths.get(&id) {
                        Some(p) => p.clone(),
                        None => {
                            let p: String = db.query_row("SELECT path FROM files WHERE id = ?1", [id], |r| r.get(0))?;
                            paths.insert(id, p.clone());
                            p
                        }
                    };
                    touches.entry((script.clone(), line)).or_insert(ColumnTouch {
                        script,
                        line,
                        how: "uses",
                        text,
                    });
                }
            }
            (has, touches)
        };

        // Scripts that name the column, and what each does with it.
        let mut named: HashMap<String, Vec<&ColumnTouch>> = HashMap::new();
        for t in touches.values() {
            named.entry(path_key(Path::new(&t.script))).or_default().push(t);
        }
        let sets_it = |id: &str| named.get(id).is_some_and(|ts| ts.iter().any(|t| t.how != "uses"));
        // Scripts that carry it along without naming it: read and write datasets that have it.
        let reads_it: HashSet<&str> = full.edges.iter().filter(|e| has.contains(&e.from)).map(|e| e.to.as_str()).collect();
        let writes_it: HashSet<&str> = full.edges.iter().filter(|e| has.contains(&e.to)).map(|e| e.from.as_str()).collect();
        let carries = |id: &str| !named.contains_key(id) && reads_it.contains(id) && writes_it.contains(id);
        let script_in = |id: &str| named.contains_key(id) || carries(id);

        let mut keep: HashSet<String> = has.clone();
        let mut graph = ProjectGraph::default();
        for e in &full.edges {
            let kept = if has.contains(&e.from) && script_in(&e.to) {
                Some(e.certain && named.contains_key(&e.to))
            } else if script_in(&e.from) && has.contains(&e.to) {
                Some(e.certain && named.contains_key(&e.from))
            } else if sets_it(&e.from) && !has.contains(&e.to) {
                // An output of a script that sets the column, whose columns frds does not know.
                let unknown = full.nodes.iter().any(|n| n.id == e.to && matches!(n.kind, NodeKind::Missing | NodeKind::File));
                unknown.then_some(false)
            } else {
                None
            };
            if let Some(certain) = kept {
                keep.insert(e.from.clone());
                keep.insert(e.to.clone());
                graph.edges.push(super::graph::GraphEdge { certain, ..e.clone() });
            }
        }
        keep.extend(named.keys().cloned());
        for n in &full.nodes {
            if !keep.contains(&n.id) {
                continue;
            }
            let (note, line) = match named.get(&n.id) {
                Some(ts) => (Some(describe(ts)), ts.iter().find(|t| t.how != "uses").or(ts.first()).map(|t| t.line)),
                None if has.contains(&n.id) => (Some(format!("has {name}")), None),
                None if n.kind == NodeKind::Script => (Some(format!("passes {name} on without naming it")), None),
                None => (None, None),
            };
            graph.nodes.push(GraphNode { note, line, ..n.clone() });
        }
        Ok(ColumnLineage {
            name: name.to_string(),
            graph,
            touches: touches.into_values().collect(),
        })
    }

    /// Distinct names of dataset columns, and of columns scripts set, that
    /// start with `prefix` (ignoring case), shortest first.
    pub fn column_names(&self, scope: &Scope, prefix: &str, limit: usize) -> Result<Vec<String>> {
        let db = self.db.lock().unwrap();
        let ids = scope.ids();
        let pattern = format!("{}*", prefix.to_lowercase().replace(['*', '?', '['], ""));
        let mut stmt = db.prepare(&format!(
            "SELECT name FROM (
                 SELECT v.name AS name, v.name_lc AS lc FROM variables v JOIN files f ON f.id = v.file_id WHERE f.folder_id IN {ids} AND v.name_lc GLOB ?1
                 UNION ALL
                 SELECT d.name, d.name_lc FROM defs d JOIN files f ON f.id = d.file_id WHERE f.folder_id IN {ids} AND d.kind IN ('column', 'change') AND d.name_lc GLOB ?1
             ) GROUP BY lc ORDER BY length(lc), lc LIMIT ?2"
        ))?;
        let rows = stmt.query_map(rusqlite::params![pattern, limit as i64], |r| r.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }
}

/// "sets at 7 · uses on 3 lines".
fn describe(ts: &[&ColumnTouch]) -> String {
    let lines = |how: &str| ts.iter().filter(|t| t.how == how).map(|t| t.line.to_string()).collect::<Vec<_>>();
    let mut parts = Vec::new();
    for how in ["sets", "changes"] {
        let l = lines(how);
        if !l.is_empty() {
            parts.push(format!("{how} at {}", l.join(", ")));
        }
    }
    let uses = lines("uses").len();
    if uses > 0 {
        parts.push(format!("uses on {uses} line{}", if uses == 1 { "" } else { "s" }));
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::super::tests::{indexed, write};

    fn file(path: &str) -> String {
        path.rsplit(['/', '\\']).next().unwrap().to_string()
    }

    #[test]
    fn a_column_is_followed_through_scripts() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "raw/msf.csv", b"permno,ret\n1,0.1\n");
        write(r, "clean/panel.csv", b"permno,ret,ret_lag\n1,0.1,0\n");
        write(r, "out/copy.csv", b"permno,ret,ret_lag\n1,0.1,0\n");
        write(
            r,
            "code/clean.py",
            b"import pandas as pd\ndf = pd.read_csv('raw/msf.csv')\ndf['ret_lag'] = df.ret.shift()\ndf.to_csv('clean/panel.csv')\n",
        );
        write(r, "code/model.do", b"import delimited using \"clean/panel.csv\", clear\nreg ret ret_lag\n");
        write(
            r,
            "code/copy.py",
            b"import pandas as pd\npd.read_csv('clean/panel.csv').to_csv('out/copy.csv')\n",
        );
        write(r, "code/other.py", b"print('ret_lag')\nret_lag = 1\n");
        let (index, scope) = indexed(&[r]);

        let c = index.column_lineage(&scope, "ret_lag").unwrap();
        let node = |name: &str| c.graph.nodes.iter().find(|n| file(&n.path) == name).cloned();
        let mut names: Vec<String> = c.graph.nodes.iter().map(|n| file(&n.path)).collect();
        names.sort();
        assert_eq!(
            names,
            ["clean.py", "copy.csv", "copy.py", "model.do", "other.py", "panel.csv"],
            "msf.csv has no ret_lag"
        );
        assert_eq!(node("clean.py").unwrap().note.as_deref(), Some("sets at 3"));
        assert_eq!(node("clean.py").unwrap().line, Some(3));
        assert_eq!(node("panel.csv").unwrap().note.as_deref(), Some("has ret_lag"));
        assert_eq!(node("copy.py").unwrap().note.as_deref(), Some("passes ret_lag on without naming it"));
        let edge = |a: &str, b: &str| {
            c.graph.edges.iter().find(|e| {
                let n = |id: &str| c.graph.nodes.iter().find(|n| n.id == id).map(|n| file(&n.path)).unwrap_or_default();
                n(&e.from) == a && n(&e.to) == b
            })
        };
        assert!(edge("clean.py", "panel.csv").unwrap().certain);
        assert!(edge("panel.csv", "model.do").unwrap().certain);
        assert!(!edge("panel.csv", "copy.py").unwrap().certain, "copy.py never names it");
        assert!(edge("msf.csv", "clean.py").is_none());
        // Every line, in order.
        let lines: Vec<(String, u32, &str)> = c.touches.iter().map(|t| (file(&t.script), t.line, t.how)).collect();
        assert_eq!(
            lines,
            [("clean.py".into(), 3, "sets"), ("model.do".into(), 2, "uses"), ("other.py".into(), 1, "uses"), ("other.py".into(), 2, "uses")]
        );

        // Names for the picker: dataset columns and columns scripts set.
        assert_eq!(index.column_names(&scope, "RET", 10).unwrap(), ["ret", "ret_lag"]);
    }
}
