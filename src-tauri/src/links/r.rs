//! Pattern rules for R scripts.

use std::sync::OnceLock;

use regex::Regex;

use super::{Access, FileRef};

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
    ("source", Read, 0),
    ("sys.source", Read, 0),
    ("setwd", Read, 0),
    ("st_read", Read, 0),
    ("read_sf", Read, 0),
    ("st_write", Write, 1),
    ("pdf", Write, 0),
    ("png", Write, 0),
    ("write_lines", Write, 1),
    ("writeLines", Write, 1),
    ("readLines", Read, 0),
    ("read_lines", Read, 0),
    ("stargazer", Write, usize::MAX), // only `out =`
    ("modelsummary", Write, usize::MAX), // only `output =`
    ("etable", Write, usize::MAX), // only `file =`
];

const PATH_KEYWORDS: &[&str] = &["file", "path", "filename", "input", "sink", "x_path", "out", "output", "con", "dsn"];

fn call_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| super::call_regex(RULES))
}

fn assignment_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^[ \t]*([A-Za-z_.][A-Za-z0-9_.]*)[ \t]*(?:<-|=)[ \t]*(.+)$").unwrap())
}

#[cfg(test)]
pub fn extract(src: &str) -> Vec<FileRef> {
    extract_on(src, None)
}

pub fn extract_on(src: &str, machine: Option<&super::Machine>) -> Vec<FileRef> {
    extract_in(src, machine, &std::collections::HashMap::new())
}

/// With the values of names set by the scripts it `source`s.
pub(crate) fn extract_in(src: &str, machine: Option<&super::Machine>, known: &std::collections::HashMap<String, String>) -> Vec<FileRef> {
    let src = super::strip_hash_comments(src);
    let refs = super::extract_calls(&src, machine, RULES, PATH_KEYWORDS, call_re(), assignment_re(), &["setwd"], &["%>%", "|>"], known, &super::brace_branches(&src));
    // `output = "latex"` names a format, not a file: a file written has a folder or an extension.
    refs.into_iter().filter(|r| r.access == Access::Read || r.partial || r.target.contains(['.', '/', '\\'])).collect()
}

/// The values a script's top-level names hold once it has run.
pub(crate) fn vars(src: &str, machine: Option<&super::Machine>, known: &std::collections::HashMap<String, String>) -> std::collections::HashMap<String, String> {
    super::script_vars(&super::strip_hash_comments(src), machine, assignment_re(), known, super::brace_branches)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn targets(src: &str) -> Vec<String> {
        extract(src).into_iter().map(|r| r.target).collect()
    }

    #[test]
    fn the_project_and_working_folder_by_their_calls() {
        assert_eq!(targets("df <- read_csv(here::here(\"data\", \"x.csv\"))\n"), ["./data/x.csv"]);
        assert_eq!(targets("df <- read.csv(file.path(getwd(), \"data\", \"x.csv\"))\n"), ["./data/x.csv"]);
    }

    /// A folder picked by a setting frds cannot know: read as if it holds, and as if not.
    #[test]
    fn a_switch_is_read_both_ways() {
        let src = "if (Sys.getenv(\"SAMPLE\") == \"whole\") {\n  clean <- \"data/clean/whole\"\n} else {\n  clean <- \"data/clean/pilot\"\n}\ndf <- read.csv(file.path(clean, \"firms.csv\"))\n";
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
        // The names a sourced paths script sets, both ways too.
        let paths = "if (Sys.getenv(\"SAMPLE\") == \"whole\") {\n  clean <- \"data/clean/whole\"\n} else {\n  clean <- \"data/clean/pilot\"\n}\n";
        let _a = crate::links::python::Assume::new(true);
        assert_eq!(vars(paths, None, &Default::default()).get("clean").map(String::as_str), Some("data/clean/whole"));
    }

    /// Files listed, then read in a loop or by `lapply`.
    #[test]
    fn listed_files_read_in_a_loop() {
        let src = "files <- list.files(\"raw\", pattern = \"\\\\.csv$\", full.names = TRUE)\ndfs <- lapply(files, read.csv)\nfor (f in files) {\n  d <- read_csv(f)\n}\nall <- purrr::map_dfr(files, ~ readr::read_csv(.x))\ndtas <- Sys.glob(\"raw/*.dta\")\nfor (f in dtas) x <- read_dta(f)\n";
        let got = targets(src);
        assert_eq!(got.iter().filter(|t| *t == "raw/{glob}.csv").count(), 3, "{got:?}");
        assert!(got.contains(&"raw/{glob}.dta".to_string()), "{got:?}");
    }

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

#[cfg(test)]
mod more_tests {
    use super::*;

    #[test]
    fn setwd_glue_and_source() {
        let src = "setwd(\"C:/proj\")\nsource(\"code/paths.R\")\nd <- read.csv(\"raw/a.csv\")\nwrite.csv(d, file = \"out/b.csv\")\nstargazer(m, out = \"tables/t1.tex\")\n";
        let got: Vec<(Access, String, Option<String>)> = extract(src).into_iter().map(|r| (r.access, r.target, r.base)).collect();
        let base = Some("C:/proj".to_string());
        assert_eq!(
            got,
            [
                (Access::Read, "code/paths.R".to_string(), base.clone()),
                (Access::Read, "raw/a.csv".to_string(), base.clone()),
                (Access::Write, "out/b.csv".to_string(), base.clone()),
                (Access::Write, "tables/t1.tex".to_string(), base),
            ]
        );
        // Names a sourced script set.
        let known: std::collections::HashMap<String, String> = vars("data_dir <- \"D:/d\"\nf <- function() { x <- 1 }\n", None, &Default::default());
        let r = extract_in("read.csv(file.path(data_dir, \"x.csv\"))\n", None, &known);
        assert_eq!(r[0].target, "D:/d/x.csv");
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;

    #[test]
    fn formats_are_not_files() {
        let got: Vec<String> = extract("modelsummary(m, output = \"latex\")\nmodelsummary(m, output = \"tables/t2.tex\")\n").into_iter().map(|r| r.target).collect();
        assert_eq!(got, ["tables/t2.tex"]);
    }

    /// A data frame piped in is the first argument: the path is the first one written.
    #[test]
    fn piped_writes() {
        let src = "df %>% write_csv(\"out/clean.csv\")\ndf |> saveRDS(\"m.rds\")\nres %>%\n  data.table::fwrite(\"x.csv\")\nwrite_csv(df, \"y.csv\")\n";
        let got: Vec<(Access, String)> = extract(src).into_iter().map(|r| (r.access, r.target)).collect();
        assert_eq!(got, [(Write, "out/clean.csv".to_string()), (Write, "m.rds".to_string()), (Write, "x.csv".to_string()), (Write, "y.csv".to_string())]);
    }
}
