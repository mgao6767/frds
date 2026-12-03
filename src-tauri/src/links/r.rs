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
];

const PATH_KEYWORDS: &[&str] = &["file", "path", "filename", "input", "sink", "x_path"];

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
    super::extract_calls(&super::strip_hash_comments(src), machine, RULES, PATH_KEYWORDS, call_re(), assignment_re())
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
