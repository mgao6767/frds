//! Pattern rules for SQL scripts: DuckDB file reads, COPY, and MySQL's
//! LOAD DATA and INTO OUTFILE.

use std::sync::OnceLock;

use regex::Regex;

use super::{line_of, Access, FileRef};

/// Blank out `--` and `/* */` comments, keeping offsets and line numbers.
fn strip_comments(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = src.as_bytes().to_vec();
    let mut i = 0;
    let mut quote = false;
    while i < b.len() {
        if b[i] == b'\'' {
            quote = !quote;
            i += 1;
        } else if !quote && b[i] == b'-' && b.get(i + 1) == Some(&b'-') {
            while i < b.len() && b[i] != b'\n' {
                out[i] = b' ';
                i += 1;
            }
        } else if !quote && b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                if b[i] != b'\n' {
                    out[i] = b' ';
                }
                i += 1;
            }
            for _ in 0..2 {
                if i < b.len() {
                    out[i] = b' ';
                    i += 1;
                }
            }
        } else {
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn rules() -> &'static [(Regex, Access)] {
    static R: OnceLock<Vec<(Regex, Access)>> = OnceLock::new();
    R.get_or_init(|| {
        let re = |s: &str| Regex::new(s).unwrap();
        vec![
            (re(r"(?i)\b(?:FROM|JOIN)\s+'([^']+)'"), Access::Read),
            (re(r"(?i)\bread_\w+\s*\(\s*'([^']+)'"), Access::Read),
            (re(r"(?i)\bCOPY\s+[\w.]+(?:\s*\([^)]*\))?\s+FROM\s+'([^']+)'"), Access::Read),
            (re(r"(?i)\bLOAD\s+DATA\s+(?:LOCAL\s+)?INFILE\s+'([^']+)'"), Access::Read),
            (re(r"(?i)\bCOPY\b[^;]*?\bTO\s+'([^']+)'"), Access::Write),
            (re(r"(?i)\bINTO\s+OUTFILE\s+'([^']+)'"), Access::Write),
        ]
    })
}

pub fn extract(src: &str) -> Vec<FileRef> {
    let src = strip_comments(src);
    let mut out = Vec::new();
    for (re, access) in rules() {
        for c in re.captures_iter(&src) {
            let m = c.get(1).unwrap();
            let target = m.as_str();
            // A COPY ... FROM 'x' also matches the FROM rule; keep one.
            if !target.contains('.') || out.iter().any(|r: &FileRef| r.target == target && r.line == line_of(&src, m.start())) {
                continue;
            }
            out.push(FileRef { access: *access, line: line_of(&src, m.start()), target: target.to_string(), base: None, partial: target.contains('*') });
        }
    }
    out.sort_by_key(|r| r.line);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_and_writes() {
        let src = "-- SELECT * FROM 'commented.csv'\n\
                   CREATE TABLE m AS SELECT * FROM 'raw/msf.parquet' JOIN read_csv('raw/names.csv') USING (permno);\n\
                   COPY firms FROM 'raw/firms.csv' (HEADER);\n\
                   COPY (SELECT * FROM m) TO 'clean/panel.parquet' (FORMAT parquet);\n\
                   /* COPY x TO 'no.csv' */\n\
                   SELECT * FROM 'raw/crsp_*.csv';\n";
        let got: Vec<_> = extract(src).into_iter().map(|r| (r.access, r.line, r.target)).collect();
        assert_eq!(
            got,
            [
                (Access::Read, 2, "raw/msf.parquet".to_string()),
                (Access::Read, 2, "raw/names.csv".to_string()),
                (Access::Read, 3, "raw/firms.csv".to_string()),
                (Access::Write, 4, "clean/panel.parquet".to_string()),
                (Access::Read, 6, "raw/crsp_*.csv".to_string()),
            ]
        );
    }
}
