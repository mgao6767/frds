//! Go to definition: where a name is defined anywhere in the project.

use std::path::Path;

use serde::Serialize;

use super::graph::path_key;
use super::{Index, Scope};
use crate::error::Result;

#[derive(Debug, Clone, Serialize)]
pub struct DefSite {
    pub path: String,
    pub line: u32,
    /// function, class, program, table, column or change.
    pub kind: String,
    pub name: String,
}

impl Index {
    /// Where `name` is defined, best first: the same spelling before other
    /// cases; functions, programs and tables before columns set; and, seen
    /// from the script `from`, that script, then the files it reads or
    /// writes, then its folder, then the rest of the project.
    pub fn definitions(&self, scope: &Scope, name: &str, from: Option<&Path>) -> Result<Vec<DefSite>> {
        let near: Vec<String> = match from {
            Some(f) => {
                let l = self.script_links(scope, f)?;
                l.reads.into_iter().chain(l.writes).filter_map(|u| u.path).map(|p| path_key(Path::new(&p))).collect()
            }
            None => Vec::new(),
        };
        let here = from.map(path_key);
        let folder = from.and_then(|f| f.parent()).map(path_key);
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare(&format!(
            "SELECT f.path, d.line, d.kind, d.name FROM defs d JOIN files f ON f.id = d.file_id
             WHERE f.folder_id IN {} AND d.name_lc = ?1",
            scope.ids()
        ))?;
        let rows = stmt.query_map([name.to_lowercase()], |r| Ok(DefSite { path: r.get(0)?, line: r.get(1)?, kind: r.get(2)?, name: r.get(3)? }))?;
        let mut out: Vec<DefSite> = rows.collect::<std::result::Result<_, _>>()?;
        let rank = |d: &DefSite| {
            let key = path_key(Path::new(&d.path));
            let place = if Some(&key) == here.as_ref() {
                0
            } else if near.contains(&key) {
                1
            } else if Path::new(&d.path).parent().map(path_key) == folder {
                2
            } else {
                3
            };
            (d.name != name, matches!(d.kind.as_str(), "column" | "change"), place)
        };
        out.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.path.cmp(&b.path)).then(a.line.cmp(&b.line)));
        out.truncate(50);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{indexed, write};

    fn file(p: &str) -> &str {
        p.rsplit(['/', '\\']).next().unwrap()
    }

    #[test]
    fn definitions_are_found_nearest_first() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "code/util.do", b"program define winsor\nend\n");
        write(r, "lib/winsor.do", b"program define winsor\nend\nprogram define Winsor\nend\n");
        let main = write(r, "code/main.do", b"do \"lib/winsor.do\"\nwinsor x\ngen winsor = 1\n");
        write(r, "other/x.py", b"def winsor(x):\n    return x\n");
        let (index, scope) = indexed(&[r]);
        let sites = index.definitions(&scope, "winsor", Some(&main)).unwrap();
        let got: Vec<(&str, u32, &str)> = sites.iter().map(|d| (file(&d.path), d.line, d.kind.as_str())).collect();
        assert_eq!(
            got,
            [
                ("winsor.do", 1, "program"), // a file main.do runs
                ("util.do", 1, "program"),   // the same folder
                ("x.py", 1, "function"),
                ("main.do", 3, "column"),    // setting a column comes after real definitions
                ("winsor.do", 3, "program"), // another spelling comes last
            ]
        );
        assert!(index.definitions(&scope, "nothing", None).unwrap().is_empty());
    }
}
