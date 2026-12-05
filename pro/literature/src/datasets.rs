//! Which databases a dataset comes from: by the WRDS library path it sits
//! in, by its file name, and by the identifying columns it has. A panel
//! built from several (Compustat merged with CRSP) is each of them.

use serde::Serialize;

use crate::catalogue::databases;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Identity {
    pub database: String,
    pub name: String,
    pub family: String,
    /// The table, when it is known.
    pub table: Option<String>,
    pub table_name: Option<String>,
    /// What told it: the path, the file name, the columns.
    pub evidence: Vec<String>,
}

fn norm(p: &str) -> String {
    p.replace('\\', "/").to_lowercase()
}

/// The databases a dataset comes from, strongest first.
pub fn identify(path: &str, columns: &[String]) -> Vec<Identity> {
    let path = norm(path);
    let file = path.rsplit('/').next().unwrap_or(&path);
    let stem = file.split('.').next().unwrap_or(file);
    let cols: std::collections::HashSet<String> = columns.iter().map(|c| c.to_lowercase()).collect();
    let mut out: Vec<(u32, Identity)> = Vec::new();
    for d in databases() {
        let mut best: Option<(u32, &crate::catalogue::Table, Vec<String>)> = None;
        for t in &d.tables {
            let mut score = 0;
            let mut why = Vec::new();
            if let Some(p) = t.paths.iter().find(|p| path.contains(&norm(p))) {
                score += 3;
                why.push(format!("path {p}"));
            }
            if t.stems.iter().any(|s| s == stem) {
                score += 2;
                why.push(format!("file name {stem}"));
            }
            if !t.columns.is_empty() && t.columns.iter().all(|c| cols.contains(c)) {
                score += 2;
                why.push(format!("columns {}", t.columns.join(", ")));
            }
            if score > 0 && best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, t, why));
            }
        }
        if let Some((score, t, why)) = best {
            if score >= 2 {
                out.push((
                    score,
                    Identity { database: d.id.clone(), name: d.name.clone(), family: d.family.clone(), table: Some(t.id.clone()), table_name: Some(t.name.clone()), evidence: why },
                ));
            }
        }
    }
    out.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.name.cmp(&b.1.name)));
    out.into_iter().map(|(_, i)| i).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cols(c: &[&str]) -> Vec<String> {
        c.iter().map(|s| s.to_string()).collect()
    }

    fn tables(path: &str, c: &[&str]) -> Vec<(String, Option<String>)> {
        identify(path, &cols(c)).into_iter().map(|i| (i.database, i.table)).collect()
    }

    #[test]
    fn by_path_name_and_columns() {
        assert_eq!(tables("D:/wrds/crsp/sasdata/a_stock/msf.sas7bdat", &[]), [("crsp".into(), Some("msf".into()))]);
        assert_eq!(tables("data/crsp_msf.parquet", &["permno", "date", "ret"]), [("crsp".into(), Some("msf".into()))]);
        assert_eq!(tables("raw/funda.dta", &[]), [("compustat".into(), Some("funda".into()))]);
        assert_eq!(tables("panel.dta", &["gvkey", "fyear", "at", "sale"]), [("compustat".into(), Some("funda".into()))]);
        assert_eq!(tables("forecasts.csv", &["ticker", "fpedats", "meanest", "statpers"]), [("ibes".into(), Some("statsum".into()))]);
        // A panel built from both.
        let both = tables("merged.dta", &["gvkey", "fyear", "permno", "ret", "at"]);
        assert!(both.contains(&("compustat".into(), Some("funda".into()))) && both.contains(&("crsp".into(), Some("msf".into()))), "{both:?}");
        assert!(tables("results/table1.csv", &["coef", "se"]).is_empty());
        // One identifier alone is not enough.
        assert!(tables("x.dta", &["gvkey"]).is_empty());
    }
}
