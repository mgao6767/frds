//! Two datasets compared: which columns each has, and the SQL that pairs
//! their rows and says which values changed. The app runs the SQL on DuckDB
//! (src-tauri/src/compare_data.rs); what is here needs no database, so it is
//! tested on its own.
//!
//! Rows are paired by a key, the fewest shared columns that pick out one row
//! on both sides; without one, rows are compared as whole records. Numbers
//! are equal when exact or, with a tolerance, when they differ by at most
//! that much of the larger (or, below 1, by that much); missing equals
//! missing.

use serde::{Deserialize, Serialize};

/// A column of one side, as the app read it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Col {
    pub name: String,
    pub dtype: String,
    pub label: Option<String>,
}

/// How two datasets are compared.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DataOptions {
    /// None compares numbers exactly; else the tolerance (see the module).
    pub tolerance: Option<f64>,
    /// The columns pairing rows; None finds them.
    pub key: Option<Vec<String>>,
    /// Text compared without regard to case, or to space at either end.
    pub ignore_case: bool,
    pub ignore_space: bool,
}

/// The tolerance offered at first: float noise, as when a Stata float is read
/// beside the double it was saved from, is well within it.
pub const DEFAULT_TOLERANCE: f64 = 1e-6;

/// What happened to a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ColChange {
    Same,
    Added,
    Dropped,
    /// Its type changed (a number became text, a float a double).
    Retyped,
    /// Only its label changed.
    Relabelled,
}

/// How a shared column's values are compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Compared {
    Number,
    Time,
    Text,
}

/// A column of either side, matched by name.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Pairing {
    pub name: String,
    pub left: Option<Col>,
    pub right: Option<Col>,
    pub change: ColChange,
    /// How its values are compared, when both sides have it.
    pub compared: Option<Compared>,
}

fn upper(d: &str) -> String {
    d.trim().to_ascii_uppercase()
}

/// A number, by DuckDB's type names and Stata's, SPSS's and SAS's as frds reports them.
pub fn is_number(dtype: &str) -> bool {
    let d = upper(dtype);
    matches!(
        d.as_str(),
        "TINYINT" | "SMALLINT" | "INTEGER" | "INT" | "BIGINT" | "HUGEINT" | "UTINYINT" | "USMALLINT" | "UINTEGER" | "UBIGINT" | "UHUGEINT" | "FLOAT" | "REAL" | "DOUBLE" | "BYTE" | "LONG" | "NUMERIC" | "BOOLEAN"
    ) || d.starts_with("DECIMAL")
        || d.starts_with("NUMERIC(")
}

/// A date or time.
pub fn is_time(dtype: &str) -> bool {
    let d = upper(dtype);
    d == "DATE" || d.starts_with("TIMESTAMP") || d == "DATETIME"
}

/// A number held in 32 bits, as Stata's and Parquet's floats are.
fn is_single(dtype: &str) -> bool {
    matches!(upper(dtype).as_str(), "FLOAT" | "REAL" | "FLOAT4")
}

/// The digits before and after the point a type holds exactly: whole numbers and
/// decimals. None for floats, and for types wider than DuckDB's decimals.
fn exact_digits(dtype: &str) -> Option<(u8, u8)> {
    let d = upper(dtype);
    match d.as_str() {
        "TINYINT" | "UTINYINT" | "BYTE" => Some((3, 0)),
        "SMALLINT" | "USMALLINT" => Some((5, 0)),
        "INTEGER" | "INT" | "UINTEGER" | "LONG" => Some((10, 0)),
        "BIGINT" => Some((19, 0)),
        "UBIGINT" => Some((20, 0)),
        "HUGEINT" => Some((38, 0)),
        _ => {
            let (width, scale) = d.strip_prefix("DECIMAL(")?.strip_suffix(')')?.split_once(',')?;
            let (width, scale) = (width.trim().parse::<u8>().ok()?, scale.trim().parse::<u8>().ok()?);
            Some((width.checked_sub(scale)?, scale))
        }
    }
}

/// The type that holds both sides' values exactly, where there is one: a double
/// runs whole numbers past 2^53 together, so two IDs of 19 digits would be equal.
fn exact_type(l: &str, r: &str) -> Option<String> {
    let ((a, s), (b, t)) = (exact_digits(l)?, exact_digits(r)?);
    let (whole, scale) = (a.max(b), s.max(t));
    if scale == 0 {
        Some("HUGEINT".into())
    } else {
        (whole + scale <= 38).then(|| format!("DECIMAL({}, {scale})", whole + scale))
    }
}

/// Whole numbers on both sides: they carry no rounding for a tolerance to allow.
fn both_whole(p: &Pairing) -> bool {
    let whole = |c: &Option<Col>| c.as_ref().and_then(|c| exact_digits(&c.dtype)).is_some_and(|d| d.1 == 0);
    whole(&p.left) && whole(&p.right)
}

fn kind_of(l: &str, r: &str) -> Compared {
    if is_number(l) && is_number(r) {
        Compared::Number
    } else if is_time(l) && is_time(r) {
        Compared::Time
    } else {
        Compared::Text
    }
}

/// The same type for a reader: any two numbers alike, whatever each format
/// calls them (SPSS keeps whole numbers as doubles, Stata as long); text
/// alike; a date is not a time of day.
fn same_type(l: &str, r: &str) -> bool {
    let class = |d: &str| -> Option<u8> {
        let u = upper(d);
        if is_number(d) {
            Some(0)
        } else if u.starts_with("STR") || u == "VARCHAR" || u == "TEXT" || u == "BLOB" {
            Some(1)
        } else if u.starts_with("TIMESTAMP") || u == "DATETIME" {
            Some(2)
        } else if u == "DATE" {
            Some(3)
        } else {
            None
        }
    };
    upper(l) == upper(r) || matches!((class(l), class(r)), (Some(x), Some(y)) if x == y)
}

/// The columns of both sides, matched by name: exactly, else regardless of
/// case. Left's order, then those only on the right.
pub fn pair_columns(left: &[Col], right: &[Col]) -> Vec<Pairing> {
    let mut used = vec![false; right.len()];
    let mut out = Vec::new();
    for l in left {
        let at = right.iter().enumerate().position(|(i, r)| !used[i] && r.name == l.name).or_else(|| right.iter().enumerate().position(|(i, r)| !used[i] && r.name.eq_ignore_ascii_case(&l.name)));
        match at {
            Some(i) => {
                used[i] = true;
                let r = &right[i];
                let change = if !same_type(&l.dtype, &r.dtype) {
                    ColChange::Retyped
                } else if l.label.as_deref().unwrap_or("") != r.label.as_deref().unwrap_or("") {
                    ColChange::Relabelled
                } else {
                    ColChange::Same
                };
                out.push(Pairing { name: l.name.clone(), left: Some(l.clone()), right: Some(r.clone()), change, compared: Some(kind_of(&l.dtype, &r.dtype)) });
            }
            None => out.push(Pairing { name: l.name.clone(), left: Some(l.clone()), right: None, change: ColChange::Dropped, compared: None }),
        }
    }
    for (i, r) in right.iter().enumerate() {
        if !used[i] {
            out.push(Pairing { name: r.name.clone(), left: None, right: Some(r.clone()), change: ColChange::Added, compared: None });
        }
    }
    out
}

/// A SQL identifier.
pub fn ident(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// Names that usually identify a row's entity or its time, most telling first.
const ID_WORDS: &[&str] = &[
    "id", "permno", "permco", "gvkey", "cusip", "ncusip", "cik", "ticker", "isin", "sedol", "firm", "company", "bank", "fund", "country", "state", "county", "fips", "code", "pid", "hhid", "person",
    "household", "iso", "symbol", "name",
];
const TIME_WORDS: &[&str] = &["date", "datadate", "time", "year", "fyear", "month", "quarter", "qtr", "week", "day", "period", "yyyymm", "t"];

/// How much a column's name says it is part of a key: lower is likelier.
pub fn key_rank(name: &str) -> u8 {
    let n = name.to_ascii_lowercase();
    let parts: Vec<&str> = n.split(|c: char| !c.is_ascii_alphanumeric()).filter(|p| !p.is_empty()).collect();
    let has = |words: &[&str]| words.contains(&n.as_str()) || parts.iter().any(|p| words.contains(p)) || words.iter().any(|w| w.len() >= 4 && n.ends_with(w));
    if has(ID_WORDS) {
        0
    } else if has(TIME_WORDS) {
        1
    } else {
        2
    }
}

/// Shared columns worth trying as a key, in the order to try them: by name,
/// then by how many distinct values each has (`distinct`, from the left side).
/// Text and numbers only; a key compared across a number and text is still tried.
pub fn key_candidates(cols: &[Pairing], distinct: &dyn Fn(&str) -> u64, rows: u64) -> Vec<String> {
    let mut c: Vec<(u8, u64, String)> = cols
        .iter()
        .filter(|p| p.left.is_some() && p.right.is_some())
        // A measure kept as a fraction is never a key; an ID or a year kept as a double may be.
        .filter(|p| {
            let d = &p.left.as_ref().unwrap().dtype;
            !is_single(d) && (!upper(d).starts_with("DOUBLE") || key_rank(&p.name) < 2)
        })
        .map(|p| (key_rank(&p.name), distinct(&p.name), p.name.clone()))
        // A column with one value picks out nothing.
        .filter(|(_, d, _)| *d > 1 || rows <= 1)
        .collect();
    c.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    c.into_iter().map(|x| x.2).collect()
}

/// Sets of key columns to try, in order: those whose columns are all named
/// as IDs, then as IDs and times, then the rest; within each, single
/// columns, then pairs, then threes, among the first candidates. Each only
/// if its columns' distinct values could be enough (counted roughly, so a
/// tenth short still is, or half for columns whose names all say they make a key together). So a firm and a date are
/// tried before a column of text that happens to differ on every row.
pub fn key_tries(cands: &[String], distinct: &dyn Fn(&str) -> u64, rows: u64) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();
    // Distinct values are estimated, so a few short on each column (39 firms and 9 years for 40 and 10) can leave a
    // set short of the rows: columns whose names all say they make a key need only half the rows together, as trying them settles it.
    let enough = |set: &[&String]| set.iter().map(|c| distinct(c).max(1) as f64).product::<f64>() >= rows as f64 * if set.len() > 1 && set.iter().all(|c| key_rank(c) < 2) { 0.5 } else { 0.9 };
    for a in cands.iter().take(8) {
        if enough(&[a]) {
            out.push(vec![a.clone()]);
        }
    }
    let top: Vec<&String> = cands.iter().take(6).collect();
    for i in 0..top.len() {
        for j in i + 1..top.len() {
            if enough(&[top[i], top[j]]) {
                out.push(vec![top[i].clone(), top[j].clone()]);
            }
        }
    }
    let top: Vec<&String> = cands.iter().take(5).collect();
    for i in 0..top.len() {
        for j in i + 1..top.len() {
            for k in j + 1..top.len() {
                if enough(&[top[i], top[j], top[k]]) {
                    out.push(vec![top[i].clone(), top[j].clone(), top[k].clone()]);
                }
            }
        }
    }
    out.sort_by_key(|set| set.iter().map(|c| key_rank(c)).max().unwrap_or(2));
    out
}

/// A column's value as compared, from table alias `t`.
fn value(t: &str, p: &Pairing, side_left: bool, o: &DataOptions) -> String {
    let c = if side_left { p.left.as_ref() } else { p.right.as_ref() }.expect("a shared column");
    let col = format!("{t}.{}", ident(&c.name));
    let other = if side_left { p.right.as_ref() } else { p.left.as_ref() }.expect("a shared column");
    match p.compared {
        Some(Compared::Number) => {
            // Exactly as stored: at the narrower of the two precisions, so a
            // float saved again as a double is not a change.
            if o.tolerance.is_none() && (is_single(&c.dtype) || is_single(&other.dtype)) {
                // A double too large for a float is then missing, so it differs from any float.
                format!("TRY_CAST({col} AS FLOAT)")
            } else if let Some(exact) = exact_type(&c.dtype, &other.dtype).filter(|_| o.tolerance.is_none()) {
                format!("CAST({col} AS {exact})")
            } else {
                format!("CAST({col} AS DOUBLE)")
            }
        }
        Some(Compared::Time) => format!("CAST({col} AS TIMESTAMP)"),
        _ => {
            let mut v = format!("CAST({col} AS VARCHAR)");
            if o.ignore_space {
                v = format!("trim({v})");
            }
            if o.ignore_case {
                v = format!("lower({v})");
            }
            v
        }
    }
}

/// A shared column's value as compared when whole rows are: exactly as
/// stored, text with the options; from alias `t` (`a` for the left side).
pub fn whole_sql(t: &str, p: &Pairing, side_left: bool, o: &DataOptions) -> String {
    let exact = DataOptions { tolerance: None, ..o.clone() };
    value(t, p, side_left, &exact)
}

/// SQL true when a shared column's two values are the same, from aliases `a` and `b`.
pub fn same_sql(p: &Pairing, o: &DataOptions) -> String {
    // A tolerance is for rounding, which whole numbers have none of; and one of nothing is exact.
    let exact = both_whole(p) || o.tolerance.is_some_and(|t| t.is_nan() || t <= 0.0);
    let o = &DataOptions { tolerance: o.tolerance.filter(|_| !exact), ..o.clone() };
    let (l, r) = (value("a", p, true, o), value("b", p, false, o));
    match (p.compared, o.tolerance) {
        (Some(Compared::Number), Some(t)) => {
            let t = if t.is_finite() { t } else { 0.0 };
            // A number against a missing value is a change: the difference is unknown, so not within.
            // So is one against infinity or NaN, whose share of the larger is no bound.
            format!("(({l}) IS NOT DISTINCT FROM ({r}) OR coalesce(isfinite({l}) AND isfinite({r}) AND abs(({l}) - ({r})) <= {t:e} * greatest(1.0, abs({l}), abs({r})), false))")
        }
        _ => format!("(({l}) IS NOT DISTINCT FROM ({r}))"),
    }
}

/// A key column's value for pairing rows, from alias `t`: numbers on both
/// sides as numbers, else as text, so an ID kept as a number on one side
/// and as text on the other still pairs when written alike; text with the options.
pub fn key_sql(t: &str, p: &Pairing, side_left: bool, o: &DataOptions) -> String {
    let c = if side_left { p.left.as_ref() } else { p.right.as_ref() }.expect("a shared column");
    let col = format!("{t}.{}", ident(&c.name));
    let (l, r) = (&p.left.as_ref().unwrap().dtype, &p.right.as_ref().unwrap().dtype);
    if is_number(l) && is_number(r) {
        format!("CAST({col} AS {})", exact_type(l, r).unwrap_or_else(|| "DOUBLE".into()))
    } else if is_time(l) && is_time(r) {
        format!("CAST({col} AS TIMESTAMP)")
    } else if is_number(&c.dtype) {
        // 10107.0 and 10107 written alike.
        format!("regexp_replace(CAST({col} AS VARCHAR), '\\.0+$', '')")
    } else if o.ignore_case {
        format!("lower(trim(CAST({col} AS VARCHAR)))")
    } else {
        format!("trim(CAST({col} AS VARCHAR))")
    }
}

/// A value of a shared column, compared as `whole_sql` gives it (column `c`), as text to show:
/// a whole number without a decimal point.
pub fn shown_sql(c: &str, p: &Pairing) -> String {
    match p.compared {
        Some(Compared::Number) if !both_whole(p) => format!("CASE WHEN {c} = trunc({c}) AND abs({c}) < 1e15 THEN CAST(CAST({c} AS BIGINT) AS VARCHAR) ELSE CAST({c} AS VARCHAR) END"),
        _ => format!("CAST({c} AS VARCHAR)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn col(name: &str, dtype: &str) -> Col {
        Col { name: name.into(), dtype: dtype.into(), label: None }
    }

    #[test]
    fn columns_matched_by_name() {
        let l = [col("permno", "long"), col("date", "DATE"), col("ret", "float"), col("Gone", "VARCHAR"), col("x", "DOUBLE")];
        let mut ret_label = col("ret", "FLOAT");
        ret_label.label = Some("Return".into());
        let r = [col("PERMNO", "BIGINT"), col("date", "DATE"), ret_label, col("x", "VARCHAR"), col("new", "DOUBLE")];
        let p = pair_columns(&l, &r);
        let got: Vec<(&str, ColChange)> = p.iter().map(|p| (p.name.as_str(), p.change)).collect();
        assert_eq!(got, [("permno", ColChange::Same), ("date", ColChange::Same), ("ret", ColChange::Relabelled), ("Gone", ColChange::Dropped), ("x", ColChange::Retyped), ("new", ColChange::Added)]);
        // A float saved as a double is still a number.
        assert_eq!(pair_columns(&[col("x", "float")], &[col("x", "DOUBLE")])[0].change, ColChange::Same);
        assert_eq!(pair_columns(&[col("d", "DATE")], &[col("d", "TIMESTAMP")])[0].change, ColChange::Retyped);
        assert_eq!(p[0].compared, Some(Compared::Number));
        assert_eq!(p[1].compared, Some(Compared::Time));
        assert_eq!(p[4].compared, Some(Compared::Text));
    }

    #[test]
    fn a_float_against_a_double_is_compared_as_stored() {
        let p = &pair_columns(&[col("x", "float")], &[col("x", "DOUBLE")])[0];
        let exact = same_sql(p, &DataOptions::default());
        assert!(exact.contains("TRY_CAST") && exact.contains("AS FLOAT"), "{exact}");
        // A time of day is compared as text, not cast to a timestamp.
        assert_eq!(pair_columns(&[col("t", "TIME")], &[col("t", "TIME")])[0].compared, Some(Compared::Text));
        let within = same_sql(p, &DataOptions { tolerance: Some(1e-6), ..Default::default() });
        assert!(within.contains("AS DOUBLE") && within.contains("1e-6"), "{within}");
    }

    #[test]
    fn whole_numbers_and_decimals_are_compared_and_paired_exactly() {
        let pair = |l: &str, r: &str| pair_columns(&[col("id", l)], &[col("id", r)]).remove(0);
        let o = DataOptions { tolerance: Some(1e-6), ..Default::default() };
        for (l, r, held) in [("BIGINT", "BIGINT", "HUGEINT"), ("long", "BIGINT", "HUGEINT")] {
            let p = pair(l, r);
            // A tolerance too: it allows for rounding, and whole numbers have none.
            for s in [same_sql(&p, &o), same_sql(&p, &DataOptions::default()), key_sql("a", &p, true, &o), whole_sql("a", &p, true, &o)] {
                assert!(s.contains(held) && !s.contains("DOUBLE"), "{l} {r}: {s}");
            }
        }
        let p = pair("DECIMAL(18,2)", "DECIMAL(12,4)");
        assert!(key_sql("a", &p, true, &o).contains("DECIMAL(20, 4)"));
        assert!(same_sql(&p, &o).contains("1e-6"), "decimals keep the tolerance");
        // No decimal holds both, and a float has no exact form to share.
        assert!(key_sql("a", &pair("DECIMAL(38,0)", "DECIMAL(38,10)"), true, &o).contains("DOUBLE"));
        assert!(key_sql("a", &pair("BIGINT", "DOUBLE"), true, &o).contains("DOUBLE"));
    }

    #[test]
    fn keys_tried_ids_and_times_first() {
        let cols = pair_columns(
            &[col("ret", "DOUBLE"), col("date", "DATE"), col("permno", "BIGINT"), col("exchcd", "BIGINT")],
            &[col("ret", "DOUBLE"), col("date", "DATE"), col("permno", "BIGINT"), col("exchcd", "BIGINT")],
        );
        let distinct = |c: &str| match c {
            "permno" => 100,
            "date" => 120,
            "exchcd" => 3,
            _ => 11_000,
        };
        let cands = key_candidates(&cols, &distinct, 12_000);
        assert_eq!(cands, ["permno", "date", "exchcd"], "a measure kept as a double is not tried");
        let tries = key_tries(&cands, &distinct, 12_000);
        assert_eq!(tries[0], ["permno", "date"], "no single column is enough");
        // A column of text unique by chance comes after a firm and a date.
        let cols = pair_columns(&[col("permno", "BIGINT"), col("date", "DATE"), col("tag", "VARCHAR")], &[col("permno", "BIGINT"), col("date", "DATE"), col("tag", "VARCHAR")]);
        let distinct = |c: &str| match c {
            "permno" => 3,
            "date" => 2,
            _ => 4,
        };
        let cands = key_candidates(&cols, &distinct, 4);
        assert_eq!(key_tries(&cands, &distinct, 4)[0], ["permno", "date"]);
    }

    #[test]
    fn text_options_and_ids_across_types() {
        let p = &pair_columns(&[col("name", "VARCHAR")], &[col("name", "str20")])[0];
        assert_eq!(p.change, ColChange::Same);
        let s = same_sql(p, &DataOptions { ignore_case: true, ignore_space: true, ..Default::default() });
        assert!(s.contains("lower(trim("), "{s}");
        let id = &pair_columns(&[col("gvkey", "BIGINT")], &[col("gvkey", "VARCHAR")])[0];
        assert!(key_sql("a", id, true, &DataOptions::default()).contains("regexp_replace"));
        assert!(key_sql("b", id, false, &DataOptions::default()).starts_with("trim("));
    }
}
