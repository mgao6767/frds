//! Pattern rules for Julia scripts.

use std::sync::OnceLock;

use regex::Regex;

use super::python::{path_argument, Env};
use super::{balanced, line_of, split_args, Access, FileRef};

use Access::{Read, Write};

/// Function name, access, position of the path among positional arguments.
const RULES: &[(&str, Access, usize)] = &[
    ("CSV.read", Read, 0),
    ("CSV.File", Read, 0),
    ("CSV.Rows", Read, 0),
    ("Arrow.Table", Read, 0),
    ("Parquet.read_parquet", Read, 0),
    ("Parquet2.Dataset", Read, 0),
    ("XLSX.readxlsx", Read, 0),
    ("XLSX.readtable", Read, 0),
    ("ReadStatTables.readstat", Read, 0),
    ("readstat", Read, 0),
    ("readdlm", Read, 0),
    ("load", Read, 0),
    ("CSV.write", Write, 0),
    ("Arrow.write", Write, 0),
    ("Parquet.write_parquet", Write, 0),
    ("XLSX.writetable", Write, 0),
    ("writedlm", Write, 0),
    ("savefig", Write, 0),
    ("save", Write, 0),
];

const PATH_KEYWORDS: &[&str] = &["file", "path", "filename"];

fn call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let names: Vec<String> = RULES.iter().map(|r| regex::escape(r.0)).collect();
        Regex::new(&format!(r"(?:^|[^A-Za-z0-9_.])({})\s*\(", names.join("|"))).unwrap()
    })
}

fn assignment_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^[ \t]*(?:const[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*([^=\n].*)$").unwrap())
}

/// Remove `#` comments, and turn Julia's `"$x/$(y).csv"` interpolation into the
/// `f"{x}/{y}.csv"` form the shared evaluator understands; `joinpath` becomes
/// `os.path.join`.
fn prepare(src: &str) -> String {
    static STR: OnceLock<Regex> = OnceLock::new();
    static INTERP: OnceLock<Regex> = OnceLock::new();
    let string = STR.get_or_init(|| Regex::new(r#""(?:[^"\\]|\\.)*""#).unwrap());
    let interp = INTERP.get_or_init(|| Regex::new(r"\$\(([A-Za-z_][A-Za-z0-9_]*)\)|\$([A-Za-z_][A-Za-z0-9_]*)").unwrap());
    let mut out = String::new();
    for line in src.lines() {
        let mut quote = false;
        let mut end = line.len();
        for (i, c) in line.char_indices() {
            if c == '"' {
                quote = !quote;
            } else if c == '#' && !quote {
                end = i;
                break;
            }
        }
        out.push_str(&line[..end]);
        out.push('\n');
    }
    let out = string.replace_all(&out, |c: &regex::Captures| {
        let s = &c[0];
        if s.contains('$') {
            format!("f{}", interp.replace_all(s, |m: &regex::Captures| format!("{{{}}}", m.get(1).or(m.get(2)).unwrap().as_str())))
        } else {
            s.to_string()
        }
    });
    out.replace("joinpath(", "os.path.join(")
}

#[cfg(test)]
pub fn extract(src: &str) -> Vec<FileRef> {
    extract_on(src, None)
}

pub fn extract_on(src: &str, machine: Option<&super::Machine>) -> Vec<FileRef> {
    let src = prepare(src);
    let mut env = Env::new(machine);
    let mut assignments: Vec<(usize, String, String)> = assignment_re()
        .captures_iter(&src)
        .map(|c| (c.get(0).unwrap().start(), c[1].to_string(), c[2].trim().to_string()))
        .collect();
    assignments.reverse();

    let mut out = Vec::new();
    for m in call_re().captures_iter(&src) {
        let name = m.get(1).unwrap();
        while assignments.last().is_some_and(|(at, _, _)| *at < name.start()) {
            let (_, var, expr) = assignments.pop().unwrap();
            if let Some((v, false)) = env.eval(&expr) {
                env.vars.insert(var, v);
            }
        }
        let open = m.get(0).unwrap().end() - 1;
        let Some(inner) = balanced(&src, open) else { continue };
        let args = split_args(inner);
        let (_, access, position) = RULES.iter().find(|r| r.0 == name.as_str()).unwrap();
        let Some(arg) = path_argument(&args, *position, PATH_KEYWORDS) else { continue };
        let Some((target, partial)) = env.eval(&arg) else { continue };
        if partial && target.starts_with('{') && !target.contains(['/', '\\', '.']) {
            continue;
        }
        out.push(FileRef { access: *access, line: line_of(&src, name.start()), target, base: None, partial });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_writes() {
        let src = r#"using CSV, DataFrames
const DATA = "data"
raw = joinpath(DATA, "raw")
msf = CSV.read(joinpath(raw, "msf.csv"), DataFrame)
names = DataFrame(CSV.File("$raw/names.csv"))
# CSV.read("commented.csv", DataFrame)
CSV.write("$(DATA)/clean/panel.csv", msf)
savefig("figures/f1.pdf")
"#;
        let got: Vec<_> = extract(src).into_iter().map(|r| (r.access, r.line, r.target)).collect();
        assert_eq!(
            got,
            [
                (Read, 4, "data/raw/msf.csv".to_string()),
                (Read, 5, "data/raw/names.csv".to_string()),
                (Write, 7, "data/clean/panel.csv".to_string()),
                (Write, 8, "figures/f1.pdf".to_string()),
            ]
        );
    }
}
