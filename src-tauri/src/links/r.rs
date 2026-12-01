//! Pattern rules for R scripts.

use std::sync::OnceLock;

use regex::Regex;

use super::python::{path_argument, Env};
use super::{balanced, line_of, split_args, Access, FileRef};

use Access::{Read, Write};

/// Function name, access, position of the path among positional arguments.
const RULES: &[(&str, Access, usize)] = &[
    ("read.csv", Read, 0),
    ("read.csv2", Read, 0),
    ("read.table", Read, 0),
    ("read.delim", Read, 0),
    ("read.dta", Read, 0),
    ("read_csv", Read, 0),
    ("read_csv2", Read, 0),
    ("read_tsv", Read, 0),
    ("read_delim", Read, 0),
    ("read_rds", Read, 0),
    ("readRDS", Read, 0),
    ("fread", Read, 0),
    ("read_dta", Read, 0),
    ("read_stata", Read, 0),
    ("read_sav", Read, 0),
    ("read_spss", Read, 0),
    ("read_sas", Read, 0),
    ("read_xpt", Read, 0),
    ("read_excel", Read, 0),
    ("read_xlsx", Read, 0),
    ("read.xlsx", Read, 0),
    ("read_parquet", Read, 0),
    ("read_feather", Read, 0),
    ("read_fst", Read, 0),
    ("open_dataset", Read, 0),
    ("load", Read, 0),
    ("write.csv", Write, 1),
    ("write.csv2", Write, 1),
    ("write.table", Write, 1),
    ("write_csv", Write, 1),
    ("write_tsv", Write, 1),
    ("write_delim", Write, 1),
    ("write_rds", Write, 1),
    ("saveRDS", Write, 1),
    ("fwrite", Write, 1),
    ("write_dta", Write, 1),
    ("write_sav", Write, 1),
    ("write_xlsx", Write, 1),
    ("write.xlsx", Write, 1),
    ("write_parquet", Write, 1),
    ("write_feather", Write, 1),
    ("write_fst", Write, 1),
    ("ggsave", Write, 0),
    ("save", Write, usize::MAX), // only `file =`
    ("sink", Write, 0),
];

const PATH_KEYWORDS: &[&str] = &["file", "path", "filename", "input", "sink", "x_path"];

fn call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let names: Vec<String> = RULES.iter().map(|r| regex::escape(r.0)).collect();
        Regex::new(&format!(r"(?:^|[^A-Za-z0-9_.])({})\s*\(", names.join("|"))).unwrap()
    })
}

fn assignment_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^[ \t]*([A-Za-z_.][A-Za-z0-9_.]*)[ \t]*(?:<-|=)[ \t]*(.+)$").unwrap())
}

fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let mut quote: Option<char> = None;
        let mut end = line.len();
        for (i, c) in line.char_indices() {
            match quote {
                Some(q) if c == q => quote = None,
                Some(_) => {}
                None if c == '"' || c == '\'' => quote = Some(c),
                None if c == '#' => {
                    end = i;
                    break;
                }
                None => {}
            }
        }
        out.push_str(&line[..end]);
        out.push('\n');
    }
    out
}

#[cfg(test)]
pub fn extract(src: &str) -> Vec<FileRef> {
    extract_on(src, None)
}

pub fn extract_on(src: &str, machine: Option<&super::Machine>) -> Vec<FileRef> {
    let src = strip_comments(src);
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
        let src = r#"library(data.table)
data_dir <- "data"
msf <- fread(file.path(data_dir, "raw", "msf.csv"))
funda <- haven::read_dta(here("raw", "funda.dta"))
write.csv(msf, "out/msf.csv", row.names = FALSE)
saveRDS(funda, file = paste0(data_dir, "/clean/funda.rds"))
ggsave("figures/f1.pdf", width = 6)
save(a, b, file = "out/objs.RData")
# read_csv("commented.csv")
"#;
        let got: Vec<_> = extract(src).into_iter().map(|r| (r.access, r.line, r.target)).collect();
        assert_eq!(
            got,
            [
                (Read, 3, "data/raw/msf.csv".to_string()),
                (Read, 4, "./raw/funda.dta".to_string()),
                (Write, 5, "out/msf.csv".to_string()),
                (Write, 6, "data/clean/funda.rds".to_string()),
                (Write, 7, "figures/f1.pdf".to_string()),
                (Write, 8, "out/objs.RData".to_string()),
            ]
        );
    }
}
