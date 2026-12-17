//! How well the files scripts read and write are found, over folders of real
//! projects: a measurement, not a test of right and wrong.
//!
//! `FRDS_LINK_AUDIT=<folder>` holds one project per subfolder (replication
//! packages, say). Each reference is counted by what became of it:
//!
//! - `found`: a place it may point to exists;
//! - `tail`: none does, but a file in the project ends with its literal tail
//!   (as the lineage graph links it, marked uncertain);
//! - `dir`: a write to a folder that exists (its file is made when it runs);
//! - `missing`: fully worked out, and nothing there (data not shipped, an
//!   output not made yet, or worked out wrong);
//! - `partial`: something in it could not be worked out.
//!
//! Every reference goes to `<folder>/links.tsv` to read through.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::{candidates, extract_on, language_of, tail_matches, Access, FileRef};

#[derive(Default, Debug, Clone, Copy)]
struct Counts {
    found: usize,
    tail: usize,
    dir: usize,
    missing: usize,
    partial: usize,
}

impl Counts {
    fn total(&self) -> usize {
        self.found + self.tail + self.dir + self.missing + self.partial
    }
    fn add(&mut self, o: Counts) {
        self.found += o.found;
        self.tail += o.tail;
        self.dir += o.dir;
        self.missing += o.missing;
        self.partial += o.partial;
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || name == "node_modules" || name == "__pycache__" {
            continue;
        }
        if p.is_dir() {
            walk(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// The references of every script of one project, each with what became of it.
type Resolver<'a> = &'a dyn Fn(&Path, &[PathBuf]) -> super::Located;

pub(crate) fn project(root: &Path, resolve: Resolver) -> Vec<(PathBuf, FileRef, &'static str)> {
    let mut files = Vec::new();
    walk(root, &mut files);
    let mut by_name: HashMap<String, Vec<&PathBuf>> = HashMap::new();
    for f in &files {
        by_name.entry(super::file_name_key(&f.to_string_lossy())).or_default().push(f);
    }
    let mut out = Vec::new();
    for (script, r) in resolve(root, &files) {
        let tail = || by_name.get(&super::file_name_key(&r.target)).is_some_and(|fs| fs.iter().any(|f| tail_matches(&r.target, f)));
        let exists = || candidates(&r, &script, root).iter().any(|c| !super::on_network(c) && c.exists());
        // A database outside the project (WRDS's `comp.funda`), as the lineage shows it.
        let state = if r.access == Access::Read && !exists() && super::database(&r.target).is_some() {
            "source"
        } else if r.partial {
            // The lineage links a path unknown only at its start by its tail, and a file found by
            // matching an unknown part, both marked uncertain.
            if tail() || candidates(&r, &script, root).iter().any(|c| !super::on_network(c) && c.exists()) {
                "tail"
            } else {
                "partial"
            }
        } else {
            let cands: Vec<PathBuf> = candidates(&r, &script, root).into_iter().filter(|c| !super::on_network(c)).collect();
            if cands.iter().any(|c| c.exists()) {
                "found"
            } else if by_name.get(&super::file_name_key(&r.target)).is_some_and(|fs| fs.iter().any(|f| tail_matches(&r.target, f))) {
                "tail"
            } else if r.access == Access::Write && cands.iter().any(|c| c.parent().is_some_and(|d| d.is_dir())) {
                "dir"
            } else {
                "missing"
            }
        };
        out.push((script, r, state));
    }
    out
}

/// Each script on its own, as frds reads them.
pub(crate) fn each_script(_root: &Path, files: &[PathBuf]) -> Vec<(PathBuf, FileRef)> {
    let mut out = Vec::new();
    for f in files {
        let Some(lang) = language_of(f) else { continue };
        let Ok(bytes) = std::fs::read(f) else { continue };
        let src = String::from_utf8_lossy(&bytes);
        for r in extract_on(lang, &src, None) {
            out.push((f.clone(), r));
        }
    }
    out
}

/// The project read as a whole, as frds now reads it.
pub(crate) fn whole_project(root: &Path, files: &[PathBuf]) -> Vec<(PathBuf, FileRef)> {
    let read = |p: &Path| std::fs::read(p).ok().map(|b| String::from_utf8_lossy(&b).into_owned());
    let p = super::project::Project::new(root, files, &read);
    // As the app reads it with "Use this computer's details" on: `FRDS_LINK_AUDIT_MACHINE=1`.
    let machine = std::env::var("FRDS_LINK_AUDIT_MACHINE").is_ok().then(super::Machine::current);
    super::project::resolve(&p, machine.as_ref()).into_iter().flat_map(|(f, refs)| refs.into_iter().map(move |r| (f.clone(), r))).collect()
}

/// One project, read only: `FRDS_LINK_AUDIT_ONE=<project>` and
/// `FRDS_LINK_AUDIT_OUT=<file.tsv>` for every reference and what became of it.
#[test]
#[ignore]
fn link_audit_one() {
    let (Ok(root), Ok(out)) = (std::env::var("FRDS_LINK_AUDIT_ONE"), std::env::var("FRDS_LINK_AUDIT_OUT")) else { return };
    let root = PathBuf::from(root);
    let mut tsv = String::from("script\tline\taccess\tstate\ttarget\n");
    let mut c: HashMap<&str, usize> = HashMap::new();
    for (script, r, state) in project(&root, &whole_project) {
        *c.entry(state).or_default() += 1;
        let rel = script.strip_prefix(&root).unwrap_or(&script).to_string_lossy().replace('\\', "/");
        tsv.push_str(&format!("{rel}\t{}\t{}\t{state}\t{}\n", r.line, r.access.as_str(), r.target.replace(['\t', '\n'], " ")));
    }
    std::fs::write(out, tsv).unwrap();
    println!("{c:?}");
}

#[test]
#[ignore]
fn link_audit() {
    let Ok(dir) = std::env::var("FRDS_LINK_AUDIT") else { return };
    let dir = PathBuf::from(dir);
    let mut tsv = String::from("project\tscript\tline\taccess\tstate\ttarget\n");
    let mut by_lang: HashMap<String, Counts> = HashMap::new();
    let mut all = Counts::default();
    let mut projects = Vec::new();
    let mut slow: Vec<(String, f64)> = Vec::new();
    for group in std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.path().is_dir()) {
        for p in std::fs::read_dir(group.path()).unwrap().flatten().filter(|e| e.path().is_dir()) {
            projects.push(p.path());
        }
    }
    projects.sort();
    for root in &projects {
        let name = root.file_name().unwrap().to_string_lossy().to_string();
        let t = std::time::Instant::now();
        eprintln!("project {name}");
        let how: Resolver = if std::env::var("FRDS_LINK_AUDIT_EACH").is_ok() { &each_script } else { &whole_project };
        for (script, r, state) in project(root, how) {
            let lang = script.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            let c = by_lang.entry(format!("{lang} {}", r.access.as_str())).or_default();
            let one = Counts {
                found: (state == "found") as usize,
                tail: (state == "tail") as usize,
                dir: (state == "dir") as usize,
                missing: (state == "missing") as usize,
                partial: (state == "partial") as usize,
            };
            c.add(one);
            all.add(one);
            let rel = script.strip_prefix(root).unwrap_or(&script).to_string_lossy().replace('\\', "/");
            tsv.push_str(&format!("{name}\t{rel}\t{}\t{}\t{state}\t{}\n", r.line, r.access.as_str(), r.target.replace(['\t', '\n'], " ")));
        }
        slow.push((name, t.elapsed().as_secs_f64()));
    }
    std::fs::write(dir.join("links.tsv"), tsv).unwrap();
    for (n, s) in slow.iter().filter(|(_, s)| *s > 2.0) {
        println!("slow: {n} {s:.1}s");
    }
    let pct = |n: usize, t: usize| if t == 0 { 0.0 } else { 100.0 * n as f64 / t as f64 };
    let mut keys: Vec<_> = by_lang.keys().cloned().collect();
    keys.sort();
    println!("{:<14} {:>6} {:>7} {:>6} {:>6} {:>8} {:>8}", "", "refs", "found", "tail", "dir", "missing", "partial");
    for k in keys.iter().chain(std::iter::once(&"all".to_string())) {
        let c = if k == "all" { all } else { by_lang[k] };
        let t = c.total();
        println!("{k:<14} {t:>6} {:>6.0}% {:>5.0}% {:>5.0}% {:>7.0}% {:>7.0}%", pct(c.found, t), pct(c.tail, t), pct(c.dir, t), pct(c.missing, t), pct(c.partial, t));
    }
    println!("{} projects", projects.len());
}

/// How long the link pass takes over a whole folder at once, as the index runs it.
#[test]
#[ignore]
fn link_pass_time() {
    let Ok(dir) = std::env::var("FRDS_LINK_AUDIT") else { return };
    let root = PathBuf::from(dir);
    let mut files = Vec::new();
    walk(&root, &mut files);
    let scripts = files.iter().filter(|f| language_of(f).is_some()).count();
    let t = std::time::Instant::now();
    let refs = whole_project(&root, &files);
    println!("{} files, {scripts} scripts: {} references in {:.1} s", files.len(), refs.len(), t.elapsed().as_secs_f64());
}
