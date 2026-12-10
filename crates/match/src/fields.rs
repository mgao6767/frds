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
    /// A place (a state, country or city): the same or not, state and country
    /// names read as their codes.
    Place,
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
}

pub fn prepare(compare: &Compare, v: &Values) -> Prepared {
    let n = v.len();
    match compare {
        Compare::Ratio { .. } => Prepared::Number((0..n).map(|i| v.number(i).filter(|x| *x > 0.0).map(f64::log10)).collect()),
        Compare::Exact => Prepared::Text((0..n).map(|i| v.text(i).map(|s| s.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" "))).collect()),
        Compare::Identifier => Prepared::Text(
            (0..n)
                .map(|i| v.text(i).map(|s| s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_uppercase()).filter(|s| !s.is_empty() && s.chars().any(|c| c != '0')))
                .collect(),
        ),
        Compare::Code => Prepared::Text((0..n).map(|i| v.text(i).map(|s| s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>()).filter(|s| !s.is_empty() && s.chars().any(|c| c != '0'))).collect()),
        Compare::Place => Prepared::Text((0..n).map(|i| v.text(i).map(|s| place(&s))).collect()),
    }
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
        (_, Prepared::Text(x), Prepared::Text(y)) => Some(if x[i].as_deref()? == y[j].as_deref()? { 0 } else { 1 }),
        _ => None,
    }
}

/// A place as a code where one is known: US states and a few countries.
fn place(s: &str) -> String {
    let t = s.trim().to_lowercase().replace('.', "");
    const STATES: &[(&str, &str)] = &[
        ("alabama", "al"), ("alaska", "ak"), ("arizona", "az"), ("arkansas", "ar"), ("california", "ca"), ("colorado", "co"),
        ("connecticut", "ct"), ("delaware", "de"), ("district of columbia", "dc"), ("florida", "fl"), ("georgia", "ga"),
        ("hawaii", "hi"), ("idaho", "id"), ("illinois", "il"), ("indiana", "in"), ("iowa", "ia"), ("kansas", "ks"),
        ("kentucky", "ky"), ("louisiana", "la"), ("maine", "me"), ("maryland", "md"), ("massachusetts", "ma"),
        ("michigan", "mi"), ("minnesota", "mn"), ("mississippi", "ms"), ("missouri", "mo"), ("montana", "mt"),
        ("nebraska", "ne"), ("nevada", "nv"), ("new hampshire", "nh"), ("new jersey", "nj"), ("new mexico", "nm"),
        ("new york", "ny"), ("north carolina", "nc"), ("north dakota", "nd"), ("ohio", "oh"), ("oklahoma", "ok"),
        ("oregon", "or"), ("pennsylvania", "pa"), ("rhode island", "ri"), ("south carolina", "sc"), ("south dakota", "sd"),
        ("tennessee", "tn"), ("texas", "tx"), ("utah", "ut"), ("vermont", "vt"), ("virginia", "va"), ("washington", "wa"),
        ("west virginia", "wv"), ("wisconsin", "wi"), ("wyoming", "wy"), ("puerto rico", "pr"),
        ("united states", "usa"), ("united states of america", "usa"), ("us", "usa"), ("united kingdom", "gbr"),
        ("uk", "gbr"), ("great britain", "gbr"), ("canada", "can"), ("germany", "deu"), ("france", "fra"), ("japan", "jpn"),
        ("china", "chn"), ("switzerland", "che"), ("netherlands", "nld"), ("australia", "aus"),
    ];
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    STATES.iter().find(|(k, _)| *k == t).map(|(_, v)| v.to_string()).unwrap_or(t)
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
        assert_eq!(one(&Compare::Identifier, t("03783310"), t("037833109"), 0.0), Some(0));
        assert_eq!(one(&Compare::Identifier, t("03783310"), t("594918104"), 0.0), Some(1));
        assert_eq!(one(&Compare::Code, t("2834"), t("283"), 0.0), Some(0));
        assert_eq!(one(&Compare::Code, t("2834"), t("2836"), 0.0), Some(1));
        assert_eq!(one(&Compare::Code, t("2834"), t("2911"), 0.0), Some(3));
        assert_eq!(one(&Compare::Place, t("California"), t("CA"), 0.0), Some(0));
        assert_eq!(one(&Compare::Code, Values::Number(vec![Some(2834.0)]), t("2834"), 0.0), Some(0));
    }
}
