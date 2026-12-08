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
    /// Where `name` is defined, seen from `line` of the script `from`.
    ///
    /// A function, program, class or table that script defines is the one
    /// answer, and so is the last place before `line` where the script gives
    /// the name a value (a variable, macro or column). Otherwise every
    /// definition in the project, best first: the same spelling before other
    /// cases; functions, programs and tables, then columns, then variables;
    /// and that script, the files it reads or writes, its folder, then the
    /// rest of the project.
    pub fn definitions(&self, scope: &Scope, name: &str, from: Option<&Path>, line: Option<u32>) -> Result<Vec<DefSite>> {
        let mut all = self.all_definitions(scope, name, from)?;
        if let Some(here) = from.map(path_key) {
            let mut mine: Vec<DefSite> = all.iter().filter(|d| d.name == name && path_key(Path::new(&d.path)) == here).cloned().collect();
            mine.sort_by_key(|d| d.line);
            let above = |d: &DefSite| line.is_none_or(|l| d.line <= l);
            // A function or program here: the nearest one above, or the first.
            let real: Vec<&DefSite> = mine.iter().filter(|d| tier(&d.kind) == 0).collect();
            if let Some(d) = real.iter().rev().find(|d| above(d)).or(real.first()) {
                return Ok(vec![(*d).clone()]);
            }
            // The value it has at `line`: the last assignment above, preferring
            // where it was created to where it was changed.
            if line.is_some() {
                let set: Vec<&DefSite> = mine.iter().filter(|d| tier(&d.kind) > 0 && above(d)).collect();
                if let Some(d) = set.iter().rev().find(|d| d.kind != "change").or(set.last()) {
                    return Ok(vec![(*d).clone()]);
                }
            }
        }
        all.truncate(50);
        Ok(all)
    }

    fn all_definitions(&self, scope: &Scope, name: &str, from: Option<&Path>) -> Result<Vec<DefSite>> {
        let near: Vec<String> = match from {
            Some(f) => {
                let l = self.script_links(scope, f)?;
                l.reads.into_iter().chain(l.writes).filter_map(|u| u.path).map(|p| path_key(Path::new(&p))).collect()
            }
            None => Vec::new(),
        };
        let here = from.map(path_key);
        let folder = from.and_then(|f| f.parent()).map(path_key);
        let db = self.db.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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
            (d.name != name, tier(&d.kind), place)
        };
        out.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.path.cmp(&b.path)).then(a.line.cmp(&b.line)));
        Ok(out)
    }
}

/// Functions, programs, classes and tables first, then columns, then
/// variables and macros.
fn tier(kind: &str) -> u8 {
    match kind {
        "column" | "change" => 1,
        "variable" | "macro" => 2,
        _ => 0,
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
        let sites = index.definitions(&scope, "winsor", Some(&main), None).unwrap();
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
        assert!(index.definitions(&scope, "nothing", None, None).unwrap().is_empty());
    }

    #[test]
    fn a_name_set_in_the_same_script_goes_to_its_value_there() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        write(r, "lib.py", b"def load():
    pass
df = 0
");
        let main = write(
            r,
            "main.py",
            b"import pandas as pd
df = pd.read_csv('a.csv')
print(df)
df = df.dropna()
print(df)
def load():
    pass
load()
",
        );
        let (index, scope) = indexed(&[r]);
        let at = |name: &str, line| -> Vec<(String, u32)> {
            index.definitions(&scope, name, Some(&main), Some(line)).unwrap().into_iter().map(|d| (file(&d.path).to_string(), d.line)).collect()
        };
        assert_eq!(at("df", 3), [("main.py".to_string(), 2)]);
        assert_eq!(at("df", 5), [("main.py".to_string(), 4)]);
        assert_eq!(at("pd", 4), [("main.py".to_string(), 1)]);
        // A function defined here wins over one elsewhere, even below the use.
        assert_eq!(at("load", 1), [("main.py".to_string(), 6)]);
        // Used before any assignment here: the project's definitions.
        assert_eq!(at("df", 1), [("main.py".to_string(), 2), ("main.py".to_string(), 4), ("lib.py".to_string(), 3)]);
    }
}
