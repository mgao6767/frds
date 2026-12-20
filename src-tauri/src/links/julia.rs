//! Pattern rules for Julia scripts.

use std::sync::OnceLock;

use regex::Regex;

use super::{Access, FileRef};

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
    ("include", Read, 0),
    ("cd", Read, 0),
];

const PATH_KEYWORDS: &[&str] = &["file", "path", "filename"];

fn call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| super::call_regex(RULES))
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
    super::extract_calls(&src, machine, RULES, PATH_KEYWORDS, call_re(), assignment_re(), &["cd"], &[], &std::collections::HashMap::new(), &super::keyword_branches(&src))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn targets(src: &str) -> Vec<String> {
        extract(src).into_iter().map(|r| r.target).collect()
    }

    #[test]
    fn the_scripts_own_folder_and_the_working_folder() {
        assert_eq!(targets("df = CSV.read(joinpath(@__DIR__, \"..\", \"data\", \"x.csv\"), DataFrame)\n"), ["./../data/x.csv"]);
        assert_eq!(targets("df = CSV.read(joinpath(pwd(), \"data\", \"x.csv\"), DataFrame)\n"), ["./data/x.csv"]);
    }

    /// A folder picked by a setting frds cannot know, read as if it holds and as if not; files
    /// listed and read in a loop.
    #[test]
    fn a_switch_both_ways_and_listed_files_in_a_loop() {
        let src = "using CSV, DataFrames\nif get(ENV, \"SAMPLE\", \"\") == \"whole\"\n    clean = \"data/clean/whole\"\nelse\n    clean = \"data/clean/pilot\"\nend\nfirms = CSV.read(joinpath(clean, \"firms.csv\"), DataFrame)\n";
        let holds = {
            let _a = crate::links::python::Assume::new(true);
            targets(src)
        };
        let not = {
            let _a = crate::links::python::Assume::new(false);
            targets(src)
        };
        assert_eq!(holds, ["data/clean/whole/firms.csv"]);
        assert_eq!(not, ["data/clean/pilot/firms.csv"]);
        let src = "using Glob\nfiles = glob(\"*.csv\", \"raw\")\nfor f in files\n    d = CSV.read(f, DataFrame)\nend\n";
        assert_eq!(targets(src), ["raw/{glob}.csv"]);
    }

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

#[cfg(test)]
mod cd_tests {
    use super::*;

    #[test]
    fn cd_moves_later_paths() {
        let r = extract("cd(\"C:/proj\")\ninclude(\"setup.jl\")\ndf = CSV.read(\"raw/a.csv\", DataFrame)\n");
        assert_eq!(r.iter().map(|r| (r.target.as_str(), r.base.as_deref())).collect::<Vec<_>>(), [("setup.jl", Some("C:/proj")), ("raw/a.csv", Some("C:/proj"))]);
    }
}
