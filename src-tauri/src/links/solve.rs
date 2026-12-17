//! Working out a path's unknown folder from the files there are, as a person reading the
//! scripts would: `${out}/grid.dta`, `{AT}/firms.sas7bdat`, `f"{base}/styles.css"`.
//!
//! Each path whose leading part frds could not follow is matched, from its file name upward,
//! against every file in the project and every file a script there writes (a suffix match: the
//! folders where the rest of the path is). Each match proposes a value for the unknown. The paths
//! one script builds on the same unknown must all agree on it, as the equations of a type checker
//! must: the value most of them fit is taken when at least two fit it and no other value fits as
//! many. Failing that, the datasets that fit are weighed by how many of their columns the script
//! names, and a lone fit is taken when the rest of the path says enough to be sure of it. The
//! value found then completes every path on that unknown, including files not made yet.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::{placeholder_re, Access, FileRef};

/// Places one unknown may stand for, past which it says too little.
const MOST_PLACES: usize = 50;

/// Columns a dataset and a script must share for that to say which dataset it reads.
const LEAST_COLUMNS: usize = 3;

/// Why an unknown folder was taken to be the one it was: kept with each link it completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// So many of the script's paths on that unknown are files there.
    Agree(usize),
    /// The dataset there has so many of the columns the script names.
    Columns(usize),
    /// The only place in the project the rest of the path is.
    Only,
}

/// Columns shared past which the dataset is taken as surely the one read.
const SURE_COLUMNS: usize = 5;

impl Reason {
    /// Whether the link is taken as known: paths that agree, and a dataset with many of the
    /// script's columns, are sure; a lone fit, or a few columns, is only suggested.
    pub fn sure(self) -> bool {
        match self {
            Reason::Agree(_) => true,
            Reason::Columns(n) => n >= SURE_COLUMNS,
            Reason::Only => false,
        }
    }

    /// As stored with the link and told in the app: `agree:3`, `columns:5`, `only`.
    pub fn code(self) -> String {
        match self {
            Reason::Agree(n) => format!("agree:{n}"),
            Reason::Columns(n) => format!("columns:{n}"),
            Reason::Only => "only".into(),
        }
    }
}

/// What a guess may draw on: the project's files and those its scripts write, lower case with
/// `/`, and the columns of the datasets among them, where they have been read.
pub(crate) struct Ground<'a> {
    files: Vec<(String, PathBuf)>,
    by_name: HashMap<String, Vec<usize>>,
    columns: &'a dyn Fn(&Path) -> Option<Vec<String>>,
    /// Whether a guess wanted the columns of a dataset not yet read.
    pub wanted: std::cell::Cell<bool>,
}

impl<'a> Ground<'a> {
    pub fn new(files: impl IntoIterator<Item = PathBuf>, columns: &'a dyn Fn(&Path) -> Option<Vec<String>>) -> Self {
        let mut seen = HashSet::new();
        let files: Vec<(String, PathBuf)> =
            files.into_iter().map(|f| (f.to_string_lossy().replace('\\', "/").to_lowercase(), f)).filter(|(k, _)| seen.insert(k.clone())).collect();
        let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, (k, _)) in files.iter().enumerate() {
            by_name.entry(k.rsplit('/').next().unwrap_or(k).to_string()).or_default().push(i);
        }
        Ground { files, by_name, columns, wanted: Default::default() }
    }

    /// The folders the leading unknown of a path may stand for: where `rest` (`tables/t1.tex`,
    /// `data_{y}.dta`) is, below them.
    fn places(&self, rest: &str) -> Vec<PathBuf> {
        let rest = rest.to_lowercase();
        let depth = rest.split('/').filter(|p| !p.is_empty()).count();
        let name = rest.rsplit('/').next().unwrap_or(&rest);
        let suffix = format!("/{rest}");
        let hits: Vec<&PathBuf> = if placeholder_re().is_match(&rest) {
            let mut re = String::from("/");
            let mut tail = rest.as_str();
            while let Some(m) = placeholder_re().find(tail) {
                re.push_str(&regex::escape(&tail[..m.start()]));
                re.push_str("[^/]*");
                tail = &tail[m.end()..];
            }
            re.push_str(&regex::escape(tail));
            re.push('$');
            let Ok(re) = regex::Regex::new(&re) else { return vec![] };
            self.files.iter().filter(|(k, _)| k.ends_with(tail) && re.is_match(k)).map(|(_, f)| f).collect()
        } else {
            self.by_name.get(name).into_iter().flatten().map(|&i| &self.files[i]).filter(|(k, _)| k.ends_with(&suffix)).map(|(_, f)| f).collect()
        };
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for h in hits {
            if let Some(d) = h.ancestors().nth(depth) {
                if seen.insert(super::fold(d)) {
                    out.push(d.to_path_buf());
                }
            }
        }
        if out.len() > MOST_PLACES {
            out.clear();
        }
        out
    }

    /// How many of a dataset's columns a script names (rare ones: short or common names say little).
    fn shared_columns(&self, dataset: &Path, words: &HashSet<String>) -> Option<usize> {
        if !crate::meta::is_dataset(dataset) {
            return Some(0);
        }
        let Some(cols) = (self.columns)(dataset) else {
            self.wanted.set(true);
            return None;
        };
        Some(cols.iter().map(|c| c.to_lowercase()).filter(|c| c.len() > 2 && !COMMON.contains(&c.as_str()) && words.contains(c)).count())
    }
}

/// Column names too common to tell datasets apart.
const COMMON: &[&str] = &[
    "year", "month", "date", "day", "quarter", "qtr", "yr", "time", "name", "value", "type", "code", "var", "obs", "count", "total", "mean", "sum",
    "_merge", "index", "level", "group", "label", "weight", "flag", "unnamed: 0", "level_0",
];

/// The words of a script, lower case: the columns it may name.
pub(crate) fn words(src: &str) -> HashSet<String> {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| regex::Regex::new(r"[A-Za-z_][A-Za-z0-9_]*").unwrap());
    re.find_iter(src).map(|m| m.as_str().to_lowercase()).collect()
}

/// A target's leading unknown and the path after it: `${out}/grid.dta` → ("out", "grid.dta").
fn leading(target: &str) -> Option<(String, &str)> {
    let c = placeholder_re().captures(target).filter(|c| c.get(0).unwrap().start() == 0)?;
    let name = (1..=4).find_map(|i| c.get(i))?.as_str().to_string();
    let rest = target[c.get(0).unwrap().end()..].strip_prefix(['/', '\\'])?;
    // A glob's own placeholder is not one value, and `..` after an unknown is no folder below it.
    let usable = name != "glob" && !rest.is_empty() && !rest.split(['/', '\\']).any(|p| p == ".." || p == ".");
    usable.then_some((name, rest))
}

/// What the rest of a path says on its own: a folder in it, or a long, particular file name.
fn says_enough(rest: &str) -> bool {
    let rest = rest.replace('\\', "/");
    if rest.contains('/') && !rest.split('/').next().is_some_and(|d| placeholder_re().is_match(d)) {
        return true;
    }
    let name = rest.rsplit('/').next().unwrap_or(&rest);
    let stem = name.rsplit_once('.').map_or(name, |(s, _)| s);
    !placeholder_re().is_match(stem) && stem.chars().filter(|c| c.is_alphanumeric()).count() >= 8 && stem.contains(|c: char| c.is_ascii_digit() || c == '_')
}

/// What one unknown, in the paths one script builds on it, stands for, if frds can tell.
/// `paths` are each path's access and the rest after the unknown.
pub(crate) fn decide(paths: &[(Access, &str)], ground: &Ground, words: &dyn Fn() -> std::rc::Rc<HashSet<String>>) -> Option<(PathBuf, Reason)> {
    let fits: Vec<Vec<PathBuf>> = paths.iter().map(|(_, rest)| ground.places(&rest.replace('\\', "/"))).collect();
    // Agreement: how many paths fit each place.
    let mut count: HashMap<Vec<String>, (PathBuf, usize)> = HashMap::new();
    for f in &fits {
        for d in f {
            count.entry(super::fold(d)).or_insert_with(|| (d.clone(), 0)).1 += 1;
        }
    }
    let mut ranked: Vec<&(PathBuf, usize)> = count.values().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let first = ranked.first()?;
    let second = ranked.get(1).map_or(0, |s| s.1);
    if first.1 >= 2 && first.1 > second {
        return Some((first.0.clone(), Reason::Agree(first.1)));
    }
    // The columns of the datasets read there.
    let words = words();
    let mut scored: Vec<(usize, &PathBuf)> = Vec::new();
    for place in ranked.iter().map(|x| &x.0) {
        let mut shared = 0;
        for (_, rest) in paths.iter().filter(|(a, _)| *a == Access::Read) {
            if placeholder_re().is_match(rest) {
                continue;
            }
            shared += ground.shared_columns(&place.join(rest), &words).unwrap_or(0);
        }
        scored.push((shared, place));
    }
    scored.sort_by_key(|s| std::cmp::Reverse(s.0));
    if let Some(&(best, place)) = scored.first() {
        let next = scored.get(1).map_or(0, |s| s.0);
        if best >= LEAST_COLUMNS && best >= 2 * next.max(1) {
            return Some((place.clone(), Reason::Columns(best)));
        }
    }
    // The one place there is, when the path says enough on its own.
    if ranked.len() == 1 && paths.iter().zip(&fits).any(|((_, rest), f)| !f.is_empty() && says_enough(rest)) {
        return Some((first.0.clone(), Reason::Only));
    }
    None
}

/// Work out the leading unknowns of one script's paths, completing the paths on each one found.
/// The reasons, by the index of the path completed.
pub(crate) fn solve_script(refs: &mut [FileRef], ground: &Ground, src: Option<&str>) -> HashMap<usize, Reason> {
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, r) in refs.iter().enumerate() {
        if let Some((name, _)) = r.partial.then(|| leading(&r.target)).flatten() {
            groups.entry(name).or_default().push(i);
        }
    }
    let cache: std::cell::OnceCell<std::rc::Rc<HashSet<String>>> = Default::default();
    let words = || cache.get_or_init(|| std::rc::Rc::new(src.map(words).unwrap_or_default())).clone();
    let mut out = HashMap::new();
    let mut names: Vec<&String> = groups.keys().collect();
    names.sort();
    for name in names {
        let at = &groups[name];
        let paths: Vec<(Access, String)> = at.iter().filter_map(|&i| leading(&refs[i].target).map(|(_, rest)| (refs[i].access, rest.to_string()))).collect();
        let view: Vec<(Access, &str)> = paths.iter().map(|(a, r)| (*a, r.as_str())).collect();
        // A guess not sure stays a question: the app suggests it as the unknown's value to set.
        let Some((place, reason)) = decide(&view, ground, &words).filter(|(_, why)| why.sure()) else { continue };
        let base = place.to_string_lossy().replace('\\', "/");
        for (&i, (_, rest)) in at.iter().zip(&paths) {
            let r = &mut refs[i];
            r.target = format!("{base}/{}", rest.replace('\\', "/"));
            r.base = None;
            // Other unknowns in the rest (a loop's value in the name) are for matching to find.
            r.partial = placeholder_re().is_match(rest);
            out.insert(i, reason);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(access: Access, t: &str) -> FileRef {
        FileRef { access, line: 1, target: t.into(), base: None, partial: true }
    }

    fn ground<'a>(files: &[&str], columns: &'a dyn Fn(&Path) -> Option<Vec<String>>) -> Ground<'a> {
        Ground::new(files.iter().map(PathBuf::from), columns)
    }

    const NONE: &dyn Fn(&Path) -> Option<Vec<String>> = &|_| None;

    /// Two paths on `$out` found in one folder settle it, and a third, not made yet, goes there too.
    #[test]
    fn paths_that_agree_settle_the_unknown() {
        let g = ground(&["/p/paper/tables/grid/grid.log", "/p/paper/tables/grid/grid_results.dta", "/p/old/grid.log"], NONE);
        let mut refs = vec![r(Access::Write, "${out}/grid.log"), r(Access::Write, "${out}/grid_results.dta"), r(Access::Write, "${out}/grid_desc.dta")];
        let why = solve_script(&mut refs, &g, None);
        assert_eq!(refs.iter().map(|r| (r.target.as_str(), r.partial)).collect::<Vec<_>>(), [
            ("/p/paper/tables/grid/grid.log", false),
            ("/p/paper/tables/grid/grid_results.dta", false),
            ("/p/paper/tables/grid/grid_desc.dta", false),
        ]);
        assert_eq!(why[&2], Reason::Agree(2));
    }

    /// Two places that fit as well as each other: left unknown.
    #[test]
    fn a_tie_is_left_unknown() {
        let g = ground(&["/p/a/x.dta", "/p/b/x.dta"], NONE);
        let mut refs = vec![r(Access::Read, "{d}/x.dta")];
        assert!(solve_script(&mut refs, &g, None).is_empty());
        assert!(refs[0].partial && refs[0].target == "{d}/x.dta");
    }

    /// Of two datasets with one name, the one with the columns the script names.
    #[test]
    fn the_dataset_with_the_scripts_columns() {
        let cols = |p: &Path| -> Option<Vec<String>> {
            let names: &[&str] = if p.starts_with("/p/clean") { &["gvkey", "leverage", "roa_w", "sales_g", "tangib", "year"] } else { &["permno", "ret"] };
            Some(names.iter().map(|s| s.to_string()).collect())
        };
        let g = ground(&["/p/clean/firms.dta", "/p/raw/firms.dta"], &cols);
        let src = "use \"$d/firms.dta\"\nreg leverage roa_w sales_g tangib i.year, cluster(gvkey)\n";
        let mut refs = vec![r(Access::Read, "$d/firms.dta")];
        let why = solve_script(&mut refs, &g, Some(src));
        assert_eq!((refs[0].target.as_str(), refs[0].partial), ("/p/clean/firms.dta", false));
        assert_eq!(why[&0], Reason::Columns(5));
    }

    /// Columns not read yet: asked for, so the links are worked out again once they are.
    #[test]
    fn columns_not_read_yet_are_asked_for() {
        let g = ground(&["/p/clean/firms.dta", "/p/raw/firms.dta"], NONE);
        let mut refs = vec![r(Access::Read, "$d/firms.dta")];
        assert!(solve_script(&mut refs, &g, Some("reg y x")).is_empty());
        assert!(g.wanted.get());
    }

    /// The only place a particular path is: a likely value, suggested rather than taken; a common
    /// name alone is not even that.
    #[test]
    fn the_only_place_is_suggested() {
        let g = ground(&["/p/data/cleaned/collars_2019.csv", "/p/out/data.csv"], NONE);
        let w = std::rc::Rc::new(HashSet::new());
        let words = || w.clone();
        let place = decide(&[(Access::Read, "collars_2019.csv")], &g, &words);
        assert_eq!(place, Some((PathBuf::from("/p/data/cleaned"), Reason::Only)));
        assert!(!Reason::Only.sure());
        assert_eq!(decide(&[(Access::Read, "data.csv")], &g, &words), None);
        let mut refs = vec![r(Access::Read, "{FULL}/collars_2019.csv")];
        assert!(solve_script(&mut refs, &g, None).is_empty());
        assert_eq!(refs[0].target, "{FULL}/collars_2019.csv");
    }

    /// A loop's value in the name stays for matching, in the folder now known.
    #[test]
    fn a_name_with_a_loop_value_keeps_it() {
        let g = ground(&["/p/out/t1.tex", "/p/out/t2.tex", "/p/out/summary.tex"], NONE);
        let mut refs = vec![r(Access::Write, "{o}/summary.tex"), r(Access::Write, "{o}/t1.tex"), r(Access::Write, "{o}/t{k}.tex")];
        solve_script(&mut refs, &g, None);
        assert_eq!((refs[2].target.as_str(), refs[2].partial), ("/p/out/t{k}.tex", true));
    }

    /// A glob, a bare unknown and `..` after one are not guessed at.
    #[test]
    fn what_is_not_guessed() {
        assert!(leading("{glob}/x.csv").is_none());
        assert!(leading("${outfile}").is_none());
        assert!(leading("{d}/../x.csv").is_none());
        assert_eq!(leading("${out}/a/b.dta"), Some(("out".into(), "a/b.dta")));
    }
}
