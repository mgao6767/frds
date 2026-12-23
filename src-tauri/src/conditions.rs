//! Conditions written for the person: the SQL that picks the rows with a value the grid shows, put in the
//! filter box when they click on it, where it can be read and changed. Follow writes its own with the same
//! functions, so what it counts and what the filter box picks are the same rows.

use crate::engine::{ident, literal};

/// Words DuckDB gives a meaning of their own in some place: a column of that name is quoted.
const RESERVED: &str = " all analyse analyze and anti any array as asc asof asymmetric at authorization between bigint binary bit boolean both by case cast char character check coalesce collate collation column columns concurrently constraint create cross dec decimal default deferrable desc describe distinct do else end except exists extract false fetch float for foreign freeze from full generated glob group grouping grouping_id having ilike in initially inner inout int integer intersect interval into is isnull join lambda lateral leading left like limit map national natural nchar none not notnull null nullif numeric offset on only or order out outer overlaps overlay pivot pivot_longer pivot_wider placing position positional precision primary qualify real references returning right row select semi setof show similar smallint some struct substring summarize symmetric table tablesample then time timestamp to trailing treat trim true try_cast union unique unpack unpivot using values varchar variadic verbose when where window with xmlattributes xmlconcat xmlelement xmlexists xmlforest xmlnamespaces xmlparse xmlpi xmlroot xmlserialize xmltable ";

/// The filter box's new text: `existing`, and only the rows where `column` is `value`, or all but those.
#[tauri::command]
pub(crate) fn filter_condition(existing: String, column: String, dtype: String, value: Option<String>, exclude: bool) -> String {
    add(&existing, &is_value(&column, &dtype, value.as_deref(), exclude))
}

/// A column's name in SQL: as it is when it is a plain word, else quoted.
fn name(column: &str) -> String {
    let plain = column.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') && column.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if plain && !RESERVED.contains(&format!(" {} ", column.to_ascii_lowercase())) {
        column.to_string()
    } else {
        ident(column)
    }
}

/// The condition that `column` holds `value` as the grid shows it, or that it does not: rows whose value is
/// missing are among the others.
fn is_value(column: &str, dtype: &str, value: Option<&str>, exclude: bool) -> String {
    let c = name(column);
    let Some(v) = value else {
        return format!("{c} IS {}NULL", if exclude { "NOT " } else { "" });
    };
    let is = if exclude { "IS DISTINCT FROM" } else { "=" };
    match value_sql(dtype, v) {
        Some(sql) => format!("{c} {is} {sql}"),
        // Other types (times, lists, identifiers), and text no value of this type is written as: as it is shown.
        None => format!("CAST({c} AS VARCHAR) {is} {}", literal(v)),
    }
}

/// The condition that `column` holds the same value as another dataset's column, which shows it as `value` and is
/// `numeric` or not: compared as numbers when the column is one, or when one is a number and the other is text that
/// reads as one (`001004` and `1004`); text against text must be the same. A day kept as a time is shown with a midnight,
/// which a column of days does not have, and text may be written either way.
pub(crate) fn same_value(column: &str, dtype: &str, value: &str, numeric: bool) -> String {
    if let Some(day) = midnight(value) {
        match dtype.to_ascii_uppercase().as_str() {
            "DATE" => return is_value(column, dtype, Some(day), false),
            "VARCHAR" => return format!("{} IN ({}, {})", name(column), literal(day), literal(value)),
            _ => {}
        }
    }
    let Some(n) = Number::read(value).filter(|_| numeric && dtype.eq_ignore_ascii_case("VARCHAR")) else {
        return is_value(column, dtype, Some(value), false);
    };
    let c = name(column);
    let same = format!("TRY_CAST({c} AS DOUBLE) = {}", n.double(value));
    match n.whole() {
        // More digits than a DOUBLE keeps: neighbours would be the same number.
        Some(w) if digits(&w) > 15 && digits(&w) <= 38 => format!("{same} AND TRY_CAST({c} AS HUGEINT) = {w}"),
        _ => same,
    }
}

/// The day of a date and time at midnight.
fn midnight(value: &str) -> Option<&str> {
    let (day, time) = value.rsplit_once([' ', 'T'])?;
    let fraction = time.strip_prefix("00:00:00")?;
    let none = fraction.is_empty() || fraction.strip_prefix('.').is_some_and(|f| !f.is_empty() && f.bytes().all(|b| b == b'0'));
    (none && is_moment(day, "DATE")).then_some(day)
}

/// Whether a DuckDB type is a number: not a date, a time or true and false, which only compute as numbers.
pub(crate) fn is_number(dtype: &str) -> bool {
    let t = dtype.to_ascii_uppercase();
    is_whole(&t) || t.starts_with("DECIMAL") || matches!(t.as_str(), "FLOAT" | "REAL" | "DOUBLE")
}

fn is_whole(t: &str) -> bool {
    matches!(t, "TINYINT" | "SMALLINT" | "INTEGER" | "BIGINT" | "HUGEINT" | "UTINYINT" | "USMALLINT" | "UINTEGER" | "UBIGINT" | "UHUGEINT")
}

/// `value` as SQL of the column's type; none when the type is shown some other way, or no value of it is written so.
fn value_sql(dtype: &str, value: &str) -> Option<String> {
    let t = dtype.to_ascii_uppercase();
    let v = value.trim();
    if t == "VARCHAR" {
        return Some(literal(value));
    }
    if is_whole(&t) {
        // Numbers past a HUGEINT's 38 digits are read by DuckDB as a DOUBLE, which is not exact.
        let most = if t == "UHUGEINT" { 18 } else { 38 };
        return Number::read(v)?.whole().filter(|n| digits(n) <= most);
    }
    if matches!(t.as_str(), "DOUBLE" | "FLOAT" | "REAL") {
        let low = v.to_ascii_lowercase();
        if matches!(low.as_str(), "nan" | "inf" | "-inf") {
            return Some(format!("CAST('{low}' AS {t})"));
        }
        let n = Number::read(v)?;
        // 0.1 kept in 32 bits is not 0.1: it is compared with what 0.1 is in 32 bits.
        let short = t != "DOUBLE" && v.parse::<f32>().ok().map(f64::from) != v.parse::<f64>().ok();
        return Some(if short { format!("CAST('{v}' AS {t})") } else { n.double(v) });
    }
    if let Some(size) = t.strip_prefix("DECIMAL(").and_then(|s| s.strip_suffix(')')) {
        let (width, scale) = size.split_once(',')?;
        let (width, scale): (usize, usize) = (width.trim().parse().ok()?, scale.trim().parse().ok()?);
        let n = Number::read(v)?.plain()?;
        // A value with more decimals than the column would be rounded to one that is there.
        if n.fraction.len() > scale || n.int.len() > width - scale.min(width) {
            return None;
        }
        let text = n.text();
        return Some(if width <= 18 && digits(&text) <= 15 { text } else { format!("CAST('{text}' AS {t})") });
    }
    if t == "BOOLEAN" {
        return match v.to_ascii_lowercase().as_str() {
            "true" | "t" => Some("true".into()),
            "false" | "f" => Some("false".into()),
            _ => None,
        };
    }
    if t == "DATE" || t.starts_with("TIMESTAMP") {
        if !matches!(v, "infinity" | "-infinity") && !is_moment(v, &t) {
            return None;
        }
        return Some(if t == "DATE" || t == "TIMESTAMP" { format!("{t} '{v}'") } else { format!("CAST('{v}' AS {t})") });
    }
    None
}

fn digits(s: &str) -> usize {
    s.bytes().filter(u8::is_ascii_digit).count()
}

/// Whether text is a date, or a date and time, that DuckDB reads as type `t`.
fn is_moment(v: &str, t: &str) -> bool {
    static MOMENT: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"^(\d{4,6})-(\d\d)-(\d\d)( \(BC\))?(?:[ T]([01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d{1,9})?)?)?( \(BC\))?([+-]\d\d(?::\d\d)?)?$").expect("a pattern"));
    let Some(m) = MOMENT.captures(v) else { return false };
    let part = |i: usize| m[i].parse::<u32>().unwrap_or(0);
    let (y, month, day) = (part(1), part(2), part(3));
    // The year before 1 is 1 BC, which is year 0 in counting leap years.
    let y = if m.get(4).or(m.get(6)).is_some() { y.wrapping_sub(1) } else { y };
    let days = match month {
        2 if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        1..=12 => 31,
        _ => 0,
    };
    (1..=days).contains(&day) && (t != "DATE" || m.get(5).is_none()) && (m.get(7).is_none() || t.ends_with("TIME ZONE"))
}

/// A number as text writes it.
struct Number {
    negative: bool,
    /// Without leading zeros.
    int: String,
    /// Without trailing zeros.
    fraction: String,
    exponent: i32,
}

impl Number {
    fn read(text: &str) -> Option<Number> {
        let t = text.trim();
        let (negative, t) = match t.as_bytes().first()? {
            b'-' => (true, &t[1..]),
            b'+' => (false, &t[1..]),
            _ => (false, t),
        };
        let (mantissa, exponent) = t.split_once(['e', 'E']).map_or((t, Some(0)), |(m, e)| (m, e.parse().ok()));
        let (int, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        if int.is_empty() && fraction.is_empty() || !int.bytes().chain(fraction.bytes()).all(|b| b.is_ascii_digit()) {
            return None;
        }
        t.parse::<f64>().ok().filter(|f| f.is_finite())?;
        Some(Number { negative, int: int.trim_start_matches('0').to_string(), fraction: fraction.trim_end_matches('0').to_string(), exponent: exponent? })
    }

    /// The same without an exponent, if it needs few zeros for that.
    fn plain(mut self) -> Option<Number> {
        if self.exponent.abs() > 40 {
            return None;
        }
        for _ in 0..self.exponent.abs() {
            if self.exponent > 0 {
                self.int.push(if self.fraction.is_empty() { '0' } else { self.fraction.remove(0) });
            } else {
                self.fraction.insert(0, self.int.pop().unwrap_or('0'));
            }
        }
        Some(Number { int: self.int.trim_start_matches('0').to_string(), fraction: self.fraction.trim_end_matches('0').to_string(), exponent: 0, ..self })
    }

    /// Written without an exponent (of a number that has none).
    fn text(&self) -> String {
        let int = if self.int.is_empty() { "0" } else { &self.int };
        let sign = if self.negative && !(self.int.is_empty() && self.fraction.is_empty()) { "-" } else { "" };
        if self.fraction.is_empty() { format!("{sign}{int}") } else { format!("{sign}{int}.{}", self.fraction) }
    }

    /// A whole number, or none.
    fn whole(&self) -> Option<String> {
        let n = Number { int: self.int.clone(), fraction: self.fraction.clone(), ..*self }.plain()?;
        n.fraction.is_empty().then(|| n.text())
    }

    /// The number as SQL for a DOUBLE, `shown` being how it was written. DuckDB reads up to 15 digits with a
    /// decimal point exactly; more, or an exponent, are read as a DOUBLE from the start.
    fn double(&self, shown: &str) -> String {
        let n = Number { int: self.int.clone(), fraction: self.fraction.clone(), ..*self };
        match n.plain().map(|n| n.text()) {
            Some(t) if digits(&t) <= 15 => t,
            _ => format!("CAST('{}' AS DOUBLE)", shown.trim()),
        }
    }
}

/// `existing` and `condition` as one condition. What was there is put in parentheses unless it is certainly a chain
/// of conditions joined by AND, and one already in that chain is not added again.
fn add(existing: &str, condition: &str) -> String {
    let e = existing.trim();
    if e.is_empty() || e == condition {
        return condition.to_string();
    }
    match chain(e) {
        Some(parts) if parts.contains(&condition) => e.to_string(),
        Some(_) => format!("{e} AND {condition}"),
        None => format!("({e}) AND {condition}"),
    }
}

/// The conditions `e` joins by AND; none when it has an OR outside parentheses, or anything here is not sure of.
fn chain(e: &str) -> Option<Vec<&str>> {
    let b = e.as_bytes();
    let (mut parts, mut start, mut i) = (Vec::new(), 0, 0);
    // How deep in parentheses, in CASE ... END, and how many BETWEENs wait for their AND.
    let (mut depth, mut cases, mut between) = (0usize, 0usize, 0usize);
    while i < b.len() {
        match b[i] {
            q @ (b'\'' | b'"') => {
                // A doubled quote inside ends one piece of text and begins the next, which comes to the same.
                i += 1 + b[i + 1..].iter().position(|&c| c == q)?;
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.checked_sub(1)?,
            // Statements, dollar quotes, comments, and `->`, which binds looser than AND.
            b';' | b'$' => return None,
            b'-' if matches!(b.get(i + 1), Some(b'-' | b'>')) => return None,
            b'/' if b.get(i + 1) == Some(&b'*') => return None,
            c if c.is_ascii_alphabetic() || c == b'_' || c >= 128 => {
                let end = i + b[i..].iter().position(|&c| !(c.is_ascii_alphanumeric() || c == b'_' || c >= 128)).unwrap_or(b.len() - i);
                let word = e[i..end].to_ascii_uppercase();
                // Text with backslashes in it, as in E'it\'s', ends elsewhere.
                if word == "LAMBDA" || word == "E" && b.get(end) == Some(&b'\'') {
                    return None;
                }
                if depth == 0 {
                    match word.as_str() {
                        "CASE" => cases += 1,
                        "END" => cases = cases.checked_sub(1)?,
                        _ if cases > 0 => {}
                        "OR" => return None,
                        "BETWEEN" => between += 1,
                        "AND" if between > 0 => between -= 1,
                        "AND" => {
                            parts.push(e[start..i].trim());
                            start = end;
                        }
                        _ => {}
                    }
                }
                i = end;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    parts.push(e[start..].trim());
    (depth == 0 && cases == 0 && between == 0 && parts.iter().all(|p| !p.is_empty())).then_some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use duckdb::Connection;

    fn db() -> Connection {
        crate::engine::offline_connection().unwrap()
    }

    fn rows(c: &Connection, sql: &str) -> Vec<i64> {
        let mut s = c.prepare(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let r = s.query_map([], |r| r.get(0)).unwrap_or_else(|e| panic!("{sql}: {e}")).collect::<Result<_, _>>();
        r.unwrap_or_else(|e| panic!("{sql}: {e}"))
    }

    /// Every value as the grid shows it picks its own rows, and leaves out exactly those.
    #[test]
    fn each_value_picks_its_own_rows_in_every_type() {
        let c = db();
        let types: &[(&str, &[&str])] = &[
            ("TINYINT", &["-128", "0", "127"]),
            ("SMALLINT", &["-32768", "2834"]),
            ("INTEGER", &["-2147483648", "10107", "2147483647"]),
            ("BIGINT", &["-9223372036854775808", "9223372036854775806", "9223372036854775807", "1004"]),
            ("HUGEINT", &["-170141183460469231731687303715884105727", "170141183460469231731687303715884105726", "170141183460469231731687303715884105727", "12345678901234567890123456789012345678", "5"]),
            ("UTINYINT", &["0", "255"]),
            ("USMALLINT", &["65535"]),
            ("UINTEGER", &["4294967295"]),
            ("UBIGINT", &["18446744073709551614", "18446744073709551615", "7"]),
            ("UHUGEINT", &["340282366920938463463374607431768211454", "340282366920938463463374607431768211455", "7"]),
            ("FLOAT", &["0.1", "0.10000001", "0.5", "-3.4e38", "1e-40", "16777216", "nan", "inf", "-inf", "123456.79", "0"]),
            ("DOUBLE", &["0.1", "0.30000000000000004", "0.3", "0.12345678901234568", "0.12345678901234566", "1e300", "5e-324", "-1e-7", "9007199254740993", "9007199254740992", "1e15", "1e16", "nan", "inf", "-inf", "-2.5", "0"]),
            ("DECIMAL(4,1)", &["-999.9", "0.1", "2"]),
            ("DECIMAL(18,3)", &["123456789012345.678", "123456789012345.679", "-0.001", "12.5"]),
            ("DECIMAL(38,10)", &["1234567890123456789012345678.0123456789", "1234567890123456789012345678.0123456788", "0.5"]),
            ("DECIMAL(38,0)", &["99999999999999999999999999999999999999", "99999999999999999999999999999999999998"]),
            ("DATE", &["1999-12-31", "2000-02-29", "0044-03-15 (BC)", "12024-01-01", "infinity", "-infinity"]),
            ("TIMESTAMP", &["1999-12-31 00:00:00", "1999-12-31 23:59:59.123456", "1999-12-31 23:59:59.123457", "0044-03-15 (BC) 01:02:03", "infinity"]),
            ("TIMESTAMP_S", &["1999-12-31 23:59:59"]),
            ("TIMESTAMP_MS", &["1999-12-31 23:59:59.123", "1999-12-31 23:59:59.124"]),
            ("TIMESTAMP_NS", &["1999-12-31 23:59:59.123456789", "1999-12-31 23:59:59.123456788"]),
            ("TIMESTAMP WITH TIME ZONE", &["1999-12-31 23:59:59+00", "1999-12-31 23:59:59.5+00"]),
            ("TIME", &["12:30:00", "12:30:00.5"]),
            ("INTERVAL", &["1 day", "2 months"]),
            ("BOOLEAN", &["true", "false"]),
            ("VARCHAR", &["", " ", "it's", "say \"hi\"", "2834", "02834", "NULL", "a%b", "中文", "line\nbreak", "back\\slash", "-- x", "$$"]),
            ("UUID", &["47183823-2574-4bfd-b411-99ed177d3e43"]),
            ("BLOB", &["ab", "\\x00\\xFF"]),
            ("INTEGER[]", &["[1, 2]", "[]"]),
            ("STRUCT(a INTEGER, b VARCHAR)", &["{'a': 1, 'b': x}"]),
            ("ENUM('low', 'it''s')", &["low", "it's"]),
            ("JSON", &["{\"a\":1}", "\"x\""]),
        ];
        for (n, (ty, values)) in types.iter().enumerate() {
            let t = format!("t{n}");
            c.execute_batch(&format!("CREATE TABLE {t} (i INTEGER, \"the x\" {ty}); INSERT INTO {t} VALUES (-1, NULL)")).unwrap();
            for (i, v) in values.iter().enumerate() {
                c.execute_batch(&format!("INSERT INTO {t} VALUES ({i}, CAST({} AS {ty}))", literal(v))).unwrap_or_else(|e| panic!("{ty} {v}: {e}"));
            }
            let dtype: String = c.query_row(&format!("SELECT column_type FROM (DESCRIBE {t}) WHERE column_name = 'the x'"), [], |r| r.get(0)).unwrap();
            let shown: Vec<(i64, Option<String>)> = {
                let mut s = c.prepare(&format!("SELECT i, CAST(\"the x\" AS VARCHAR) FROM {t} ORDER BY i")).unwrap();
                let r = s.query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap().collect::<Result<_, _>>().unwrap();
                r
            };
            for (_, v) in &shown {
                let same: Vec<i64> = shown.iter().filter(|(_, x)| x == v).map(|x| x.0).collect();
                let other: Vec<i64> = shown.iter().filter(|(_, x)| x != v).map(|x| x.0).collect();
                for (exclude, want) in [(false, same), (true, other)] {
                    let f = is_value("the x", &dtype, v.as_deref(), exclude);
                    assert_eq!(rows(&c, &format!("SELECT i FROM {t} WHERE ({f}) ORDER BY i")), want, "{dtype}: {f}");
                }
            }
        }
    }

    #[test]
    fn conditions_read_as_a_person_would_write_them() {
        let is = |c: &str, t: &str, v: &str| is_value(c, t, Some(v), false);
        assert_eq!(is("sic", "BIGINT", "2834"), "sic = 2834");
        assert_eq!(is("ret", "DOUBLE", "0.05"), "ret = 0.05");
        assert_eq!(is("ret", "DOUBLE", "1004.0"), "ret = 1004");
        assert_eq!(is("date", "DATE", "1999-12-31"), "date = DATE '1999-12-31'");
        assert_eq!(is("Firm Name", "VARCHAR", "Moody's"), "\"Firm Name\" = 'Moody''s'");
        assert_eq!(is("a\"b", "BOOLEAN", "true"), "\"a\"\"b\" = true");
        assert_eq!(is_value("sic", "BIGINT", Some("2834"), true), "sic IS DISTINCT FROM 2834");
        assert_eq!(is_value("sic", "BIGINT", None, false), "sic IS NULL");
        assert_eq!(is_value("order", "BIGINT", None, true), "\"order\" IS NOT NULL");
        // As a large CSV file writes a number, which its grid shows as it is.
        assert_eq!(is("gvkey", "BIGINT", "001004"), "gvkey = 1004");
    }

    #[test]
    fn a_column_named_as_any_keyword_can_be_filtered() {
        let c = db();
        let words: Vec<String> = {
            let mut s = c.prepare("SELECT DISTINCT keyword_name FROM duckdb_keywords()").unwrap();
            let r = s.query_map([], |r| r.get(0)).unwrap().collect::<Result<_, _>>().unwrap();
            r
        };
        assert!(words.len() > 300);
        for w in words {
            c.execute_batch(&format!("CREATE OR REPLACE TABLE k AS SELECT 1 AS i, 5 AS {}", ident(&w))).unwrap();
            assert_eq!(rows(&c, &format!("SELECT i FROM k WHERE ({})", is_value(&w, "INTEGER", Some("5"), false))), [1], "{w}");
            assert!(rows(&c, &format!("SELECT i FROM k WHERE ({})", is_value(&w, "INTEGER", None, false))).is_empty(), "{w}");
        }
    }

    #[test]
    fn a_condition_joins_what_was_there() {
        let n = "sic = 2834";
        assert_eq!(add("  ", n), n);
        assert_eq!(add(n, n), n);
        for plain in ["ret > 0", "a = 'x OR y'", "\"a OR b\" = 1", "x BETWEEN 1 AND 5", "(a OR b) AND c", "CASE WHEN a OR b THEN c END", "name = 'it''s'", "ord = 1"] {
            assert_eq!(add(plain, n), format!("{plain} AND {n}"));
        }
        for unsure in ["a OR b", "a or b", "a = 1 -- x", "a /* x */", "a = 'x", "(a", "a)", "j->'a'", "a = $$x$$", "a = E'it\\'s' OR b", "a;", "a AND"] {
            assert_eq!(add(unsure, n), format!("({unsure}) AND {n}"));
        }
        // Already there, whatever is beside it; but not when only a part of an OR.
        for there in ["ret > 0 AND sic = 2834", "sic = 2834 and x BETWEEN 1 AND 5", "(a OR b) AND sic = 2834 AND c"] {
            assert_eq!(add(there, n), there);
        }
        assert_eq!(add("a OR sic = 2834", n), "(a OR sic = 2834) AND sic = 2834");
        assert_eq!(filter_condition("ret > 0".into(), "sic".into(), "BIGINT".into(), None, true), "ret > 0 AND sic IS NOT NULL");
    }

    #[test]
    fn values_of_two_datasets_are_compared_as_numbers_when_either_is_one() {
        let c = db();
        let picks = |dtype: &str, values: &[&str], value: &str, numeric: bool| -> Vec<String> {
            let list = values.iter().map(|v| format!("(CAST({} AS {dtype}))", literal(v))).collect::<Vec<_>>().join(", ");
            let f = same_value("k", dtype, value, numeric);
            let mut s = c.prepare(&format!("SELECT CAST(k AS VARCHAR) FROM (VALUES {list}, (NULL)) t(k) WHERE ({f})")).unwrap_or_else(|e| panic!("{f}: {e}"));
            let r = s.query_map([], |r| r.get(0)).unwrap_or_else(|e| panic!("{f}: {e}")).collect::<Result<_, _>>();
            r.unwrap_or_else(|e| panic!("{f}: {e}"))
        };
        let text = &["001004", "1004", "1004.0", "1004.5", "1004A", "", "10040"][..];
        assert_eq!(picks("VARCHAR", text, "1004", true), ["001004", "1004", "1004.0"]);
        assert_eq!(picks("VARCHAR", text, "1004.0", true), ["001004", "1004", "1004.0"]);
        assert_eq!(picks("VARCHAR", text, "1004", false), ["1004"]);
        assert_eq!(picks("VARCHAR", text, "001004", false), ["001004"]);
        assert_eq!(picks("VARCHAR", text, "", false), [""]);
        assert_eq!(picks("BIGINT", &["1004", "1005"], "001004", false), ["1004"]);
        assert_eq!(picks("BIGINT", &["1004", "1005"], "1004.0", true), ["1004"]);
        for none in ["1004.5", "AAPL", "", "nan", "1e400", "99999999999999999999999999999999999999999"] {
            assert!(picks("BIGINT", &["1004", "1005"], none, true).is_empty(), "{none}");
        }
        assert!(picks("TINYINT", &["100"], "2834", true).is_empty());
        assert!(picks("UBIGINT", &["1"], "-1", true).is_empty());
        assert_eq!(picks("DOUBLE", &["1004", "0.1"], "001004", false), ["1004.0"]);
        assert_eq!(picks("DOUBLE", &["1004", "0.1"], "0.1", true), ["0.1"]);
        assert_eq!(picks("FLOAT", &["1004", "0.1"], "0.1", true), ["0.1"]);
        // Rounded to the column's decimals it would be there; it is not.
        assert!(picks("DECIMAL(10,2)", &["0.13"], "0.125", true).is_empty());
        assert_eq!(picks("VARCHAR", &["12345678901234567", "12345678901234568"], "12345678901234567", true), ["12345678901234567"]);
        assert_eq!(picks("DATE", &["1999-12-31"], "1999-12-31", false), ["1999-12-31"]);
        assert!(picks("DATE", &["1999-12-31"], "1999-02-30", false).is_empty());
        assert_eq!(picks("TIMESTAMP", &["1999-12-31 00:00:00"], "1999-12-31", false), ["1999-12-31 00:00:00"]);
        // And back: the day of a midnight, but not of another time.
        let days = &["1999-12-31", "2000-01-01"][..];
        for midnight in ["1999-12-31 00:00:00", "1999-12-31T00:00:00", "1999-12-31 00:00:00.000"] {
            assert_eq!(picks("DATE", days, midnight, false), ["1999-12-31"], "{midnight}");
            assert_eq!(picks("VARCHAR", days, midnight, false), ["1999-12-31"], "{midnight}");
        }
        assert_eq!(picks("VARCHAR", &["1999-12-31 00:00:00", "1999-12-31 00:00:01"], "1999-12-31 00:00:00", false), ["1999-12-31 00:00:00"]);
        assert!(picks("DATE", days, "1999-12-31 09:30:00", false).is_empty());
        assert!(picks("VARCHAR", days, "1999-12-31 09:30:00", false).is_empty());
        assert_eq!(picks("DATE", &["0044-03-15 (BC)", "1999-12-31"], "0044-03-15 (BC) 00:00:00", false), ["0044-03-15 (BC)"]);
    }
}
