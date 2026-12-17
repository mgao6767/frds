//! The other columns: how a pair of values compares, by the kind of column.
//! Missing on either side is always `None`, which counts for nothing.

use serde::{Deserialize, Serialize};

/// A column's values.
#[derive(Debug, Clone)]
pub enum Values {
    Text(Vec<Option<String>>),
    Number(Vec<Option<f64>>),
}

impl Values {
    pub fn len(&self) -> usize {
        match self {
            Values::Text(v) => v.len(),
            Values::Number(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The value as text: a whole number without its ".0".
    pub fn text(&self, i: usize) -> Option<String> {
        match self {
            Values::Text(v) => v[i].as_ref().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
            Values::Number(v) => v[i].filter(|x| x.is_finite()).map(|x| if x.fract() == 0.0 && x.abs() < 1e15 { format!("{}", x as i64) } else { format!("{x}") }),
        }
    }

    /// The value as a number.
    pub fn number(&self, i: usize) -> Option<f64> {
        match self {
            Values::Number(v) => v[i].filter(|x| x.is_finite()),
            Values::Text(v) => v[i].as_ref().and_then(|s| s.trim().replace(',', "").parse::<f64>().ok()).filter(|x| x.is_finite()),
        }
    }
}

/// How a pair of columns is compared.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Compare {
    /// The same after case and spaces: yes or no.
    Exact,
    /// A code that names one firm (CUSIP, ISIN, a tax number), compared at the
    /// length both sides have, so an 8-character CUSIP meets a 9-character one.
    Identifier,
    /// A code read by its leading digits (SIC, NAICS, a postcode): the same at
    /// the finest level both have, the same first three, first two, or not.
    Code,
    /// A size (assets, sales, employees): the ratio of the two after the units
    /// are put right, cut at `levels` (the default 1.1, 2 and 10 times).
    Ratio {
        #[serde(default = "default_ratio")]
        levels: Vec<f64>,
        /// Powers of ten between the two columns, A over B; found from the
        /// names that match exactly when not given.
        #[serde(default)]
        offset: Option<f64>,
    },
    /// Free text beside the name (a description, an address, authors): how
    /// many of its words the two share.
    Text,
    /// The numbers and codes in a name ("Fund II", "Trust 2014", a model
    /// number): the same, some shared, or different, when both have one.
    Numbers,
    /// A place (a state, country or city): the same or not, state and country
    /// names read as their codes.
    Place,
    /// When a firm was about: years written "1995/2003" (or one year, or
    /// dates whose year leads). Overlapping, within `gap` years, or apart.
    Period {
        #[serde(default = "default_gap")]
        gap: f64,
    },
}

fn default_gap() -> f64 {
    3.0
}

fn default_ratio() -> Vec<f64> {
    vec![1.1, 2.0, 10.0]
}

impl Compare {
    /// The labels of the levels, from agreement down.
    pub fn labels(&self) -> Vec<String> {
        match self {
            Compare::Exact | Compare::Identifier | Compare::Place => vec!["the same".into(), "different".into()],
            Compare::Code => vec!["the same".into(), "the same first three".into(), "the same first two".into(), "different".into()],
            Compare::Numbers => vec!["the same".into(), "some shared".into(), "different".into()],
            Compare::Text => vec!["most of the shorter's words shared".into(), "many shared".into(), "a few shared".into(), "hardly any shared".into()],
            Compare::Period { gap } => vec!["overlapping".into(), format!("within {gap} years"), "A's years before B's".into(), "A's years after B's".into()],
            Compare::Ratio { levels, .. } => {
                let mut l: Vec<String> = levels.iter().map(|x| format!("within {}", times(*x))).collect();
                l.push(format!("more than {} apart", times(*levels.last().unwrap_or(&10.0))));
                l
            }
        }
    }
}

fn times(x: f64) -> String {
    if x < 2.0 {
        format!("{:.0}%", (x - 1.0) * 100.0)
    } else {
        format!("{x}×")
    }
}

/// A column made ready for comparing: the text normalised once.
pub enum Prepared {
    Text(Vec<Option<String>>),
    Number(Vec<Option<f64>>),
    Span(Vec<Option<(f64, f64)>>),
    /// Each value's words, sorted, without repeats.
    Words(Vec<Option<Vec<String>>>),
}

/// A period's first and last year from text such as "1995/2003", "1995-2003",
/// "1995" or "1995-03-01/2003-12-31".
pub fn span(s: &str) -> Option<(f64, f64)> {
    // Four digits, or eight read as a date (19950331).
    let years: Vec<f64> = s
        .split(|c: char| !c.is_ascii_digit())
        .filter(|t| t.len() == 4 || t.len() == 8)
        .filter_map(|t| t[..4].parse::<f64>().ok())
        .filter(|y| (1800.0..=2200.0).contains(y))
        .collect();
    let lo = years.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = years.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (lo.is_finite()).then_some((lo, hi))
}

pub fn prepare(compare: &Compare, v: &Values) -> Prepared {
    let n = v.len();
    match compare {
        Compare::Ratio { .. } => Prepared::Number((0..n).map(|i| v.number(i).filter(|x| *x > 0.0).map(f64::log10)).collect()),
        // A short ID read as a number ("10107.0", "001690") is that number.
        Compare::Exact => Prepared::Text((0..n).map(|i| v.text(i).map(|s| whole(&s).map_or_else(|| s.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" "), String::from))).collect()),
        Compare::Identifier => Prepared::Text(
            (0..n)
                .map(|i| {
                    v.text(i)
                        .map(|s| {
                            let s = whole(&s).unwrap_or(&s).to_string();
                            s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_uppercase()
                        })
                        .filter(|s| !s.is_empty() && s.chars().any(|c| c != '0'))
                })
                .collect(),
        ),
        // "2834.0", as a number written out, is 2834.
        Compare::Code => Prepared::Text(
            (0..n)
                .map(|i| {
                    v.text(i)
                        .map(|s| {
                            let s = s.trim();
                            let s = s.split_once('.').map_or(s, |(i, f)| if !f.is_empty() && f.bytes().all(|b| b == b'0') { i } else { s });
                            s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>()
                        })
                        .filter(|s| !s.is_empty() && s.chars().any(|c| c != '0'))
                })
                .collect(),
        ),
        Compare::Place => Prepared::Text((0..n).map(|i| v.text(i).map(|s| place(&s))).collect()),
        Compare::Numbers => Prepared::Words((0..n).map(|i| v.text(i).map(|s| numbers(&s))).collect()),
        Compare::Text => Prepared::Words(
            (0..n)
                .map(|i| {
                    v.text(i)
                        .map(|s| {
                            let mut w: Vec<String> = s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|t| t.len() >= 2).map(String::from).collect();
                            w.sort();
                            w.dedup();
                            w
                        })
                        .filter(|w| !w.is_empty())
                })
                .collect(),
        ),
        Compare::Period { .. } => Prepared::Span((0..n).map(|i| v.text(i).and_then(|s| span(&s))).collect()),
    }
}

/// An ID written as a whole number, as a SAS number cast to text or a code
/// that lost or kept its leading zeros: "10107.0" and "001690" are "10107"
/// and "1690". `None` for anything else (a CUSIP with letters, "12.5").
fn whole(s: &str) -> Option<&str> {
    let s = s.trim();
    let s = s.split_once('.').map_or(Some(s), |(i, f)| (!f.is_empty() && f.bytes().all(|b| b == b'0')).then_some(i))?;
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let t = s.trim_start_matches('0');
    Some(if t.is_empty() { "0" } else { t })
}

/// The level a pair of values falls in, or `None` when either is missing.
pub fn level(compare: &Compare, a: &Prepared, i: usize, b: &Prepared, j: usize, offset: f64) -> Option<u8> {
    match (compare, a, b) {
        (Compare::Ratio { levels, .. }, Prepared::Number(x), Prepared::Number(y)) => {
            let d = (x[i]? - y[j]? - offset).abs();
            let l = levels.iter().position(|cut| d <= cut.log10() + 1e-12).unwrap_or(levels.len());
            Some(l as u8)
        }
        (Compare::Identifier, Prepared::Text(x), Prepared::Text(y)) => {
            let (p, q) = (x[i].as_deref()?, y[j].as_deref()?);
            let n = p.len().min(q.len()).max(6.min(p.len().max(q.len())));
            Some(if p.len() >= n && q.len() >= n && p[..n] == q[..n] { 0 } else { 1 })
        }
        (Compare::Code, Prepared::Text(x), Prepared::Text(y)) => {
            let (p, q) = (x[i].as_deref()?, y[j].as_deref()?);
            let common = p.bytes().zip(q.bytes()).take_while(|(a, b)| a == b).count();
            let finest = p.len().min(q.len());
            Some(if common >= finest { 0 } else if common >= 3 { 1 } else if common >= 2 { 2 } else { 3 })
        }
        (Compare::Period { gap }, Prepared::Span(x), Prepared::Span(y)) => period_level(*gap, x[i], y[j]),
        (Compare::Numbers, Prepared::Words(x), Prepared::Words(y)) => {
            let (p, q) = (x[i].as_ref()?, y[j].as_ref()?);
            match (p.is_empty(), q.is_empty()) {
                // A number on one side only says little: renamed firms gain
                // and lose them.
                (true, _) | (_, true) => None,
                _ if p == q => Some(0),
                _ if p.iter().any(|w| q.binary_search(w).is_ok()) => Some(1),
                _ => Some(2),
            }
        }
        (Compare::Text, Prepared::Words(x), Prepared::Words(y)) => {
            let (p, q) = (x[i].as_ref()?, y[j].as_ref()?);
            let both = p.iter().filter(|w| q.binary_search(w).is_ok()).count();
            // Of the shorter text's words: a description runs long on one
            // side and short on the other.
            let share = both as f64 / p.len().min(q.len()) as f64;
            Some(if share >= 0.6 { 0 } else if share >= 0.4 { 1 } else if share >= 0.2 { 2 } else { 3 })
        }
        (_, Prepared::Text(x), Prepared::Text(y)) => Some(if x[i].as_deref()? == y[j].as_deref()? { 0 } else { 1 }),
        _ => None,
    }
}

/// The words of a name that hold a digit, or are Roman numerals from II up,
/// upper case, leading zeros dropped, sorted.
pub fn numbers(s: &str) -> Vec<String> {
    const ROMAN: [&str; 11] = ["ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"];
    let mut w: Vec<String> = s
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().any(|c| c.is_ascii_digit()) || ROMAN.contains(&t.to_lowercase().as_str()))
        .map(|t| {
            let t = t.to_uppercase();
            let k = t.trim_start_matches('0');
            if k.is_empty() { "0".to_string() } else { k.to_string() }
        })
        .collect();
    w.sort();
    w.dedup();
    w
}

/// Two periods: overlapping, within `gap` years, or apart, A's before B's or
/// after (which say different things: a firm's record may start late, while
/// a deal after a firm ended is hard to explain).
pub fn period_level(gap: f64, a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> Option<u8> {
    let ((a0, a1), (b0, b1)) = (a?, b?);
    let apart = (b0 - a1).max(a0 - b1);
    Some(if apart <= 0.0 {
        0
    } else if apart <= gap {
        1
    } else if a1 < b0 {
        2
    } else {
        3
    })
}

/// A place as a code where one is known: US states and countries.
fn place(s: &str) -> String {
    let t = s.trim().to_lowercase().replace('.', "");

    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    crate::knowledge::lookup(&crate::knowledge::get().vocab.places, &t).map(str::to_string).unwrap_or(t)
}

#[cfg(test)]
mod tests {

    use super::*;

    fn one(c: &Compare, a: Values, b: Values, offset: f64) -> Option<u8> {
        level(c, &prepare(c, &a), 0, &prepare(c, &b), 0, offset)
    }

    fn t(s: &str) -> Values {
        Values::Text(vec![Some(s.into())])
    }

    #[test]
    fn columns_compare_by_their_kind() {
        let r = Compare::Ratio { levels: default_ratio(), offset: None };
        assert_eq!(one(&r, Values::Number(vec![Some(105.0)]), Values::Number(vec![Some(100.0)]), 0.0), Some(0));
        assert_eq!(one(&r, Values::Number(vec![Some(150.0)]), Values::Number(vec![Some(100.0)]), 0.0), Some(1));
        assert_eq!(one(&r, Values::Number(vec![Some(150_000.0)]), Values::Number(vec![Some(100.0)]), 3.0), Some(1));
        assert_eq!(one(&r, Values::Number(vec![None]), Values::Number(vec![Some(100.0)]), 0.0), None);
        assert_eq!(one(&Compare::Identifier, t("03783310"), t("037833100"), 0.0), Some(0));
        let p = Compare::Period { gap: 3.0 };
        assert_eq!(one(&p, t("1995/2003"), t("2001-2010"), 0.0), Some(0));
        assert_eq!(one(&p, t("1995/2003"), t("2005"), 0.0), Some(1));
        assert_eq!(one(&p, t("1995-03-01/1999-12-31"), t("2010/2020"), 0.0), Some(2));
        assert_eq!(one(&p, t("2010/2020"), t("1990/1995"), 0.0), Some(3));
        assert_eq!(one(&p, t("n/a"), t("2010"), 0.0), None);
        assert_eq!(one(&Compare::Identifier, t("03783310"), t("037833109"), 0.0), Some(0));
        assert_eq!(one(&Compare::Identifier, t("03783310"), t("594918104"), 0.0), Some(1));
        assert_eq!(one(&Compare::Code, t("2834"), t("283"), 0.0), Some(0));
        assert_eq!(one(&Compare::Code, t("2834"), t("2836"), 0.0), Some(1));
        assert_eq!(one(&Compare::Code, t("2834.0"), t("2836"), 0.0), Some(1));
        assert_eq!(one(&Compare::Code, t("3990.0"), t("3990"), 0.0), Some(0));
        assert_eq!(one(&Compare::Code, t("2834"), t("2911"), 0.0), Some(3));
        assert_eq!(one(&Compare::Numbers, t("Alpha Fund II"), t("ALPHA FUND II LP"), 0.0), Some(0));
        assert_eq!(one(&Compare::Numbers, t("Alpha Fund II"), t("Alpha Fund III"), 0.0), Some(2));
        assert_eq!(one(&Compare::Numbers, t("Alpha Fund"), t("Alpha Fund 2014"), 0.0), None);
        assert_eq!(one(&Compare::Numbers, t("Alpha Fund"), t("Alpha Holdings"), 0.0), None);
        assert_eq!(one(&Compare::Text, t("Sony Turntable Belt Drive"), t("sony belt drive turntable black"), 0.0), Some(0));
        assert_eq!(one(&Compare::Text, t("Sony Turntable"), t("Bose speaker"), 0.0), Some(3));
        assert_eq!(one(&Compare::Place, t("California"), t("CA"), 0.0), Some(0));
        assert_eq!(one(&Compare::Code, Values::Number(vec![Some(2834.0)]), t("2834"), 0.0), Some(0));
    }

    #[test]
    fn an_id_read_as_a_number_meets_the_same_id_as_text() {
        let id = Compare::Identifier;
        assert_eq!(one(&id, t("10107.0"), t("10107"), 0.0), Some(0));
        assert_eq!(one(&id, t("001690"), t("1690"), 0.0), Some(0));
        assert_eq!(one(&id, t("001690.00"), Values::Number(vec![Some(1690.0)]), 0.0), Some(0));
        assert_eq!(one(&id, t("10107.0"), t("10108"), 0.0), Some(1));
        assert_eq!(one(&id, t("0.0"), t("0"), 0.0), None);
        // Letters keep the ID as written, leading zeros and all.
        assert_eq!(one(&id, t("00206R102"), t("00206R10"), 0.0), Some(0));
        assert_eq!(one(&id, t("00206R102"), t("206R102"), 0.0), Some(1));
        assert_eq!(one(&Compare::Exact, t("10107.0"), t("10107"), 0.0), Some(0));
        assert_eq!(one(&Compare::Exact, t("001690"), t("1690"), 0.0), Some(0));
        assert_eq!(one(&Compare::Exact, t("New  York"), t("new york"), 0.0), Some(0));
    }
}
