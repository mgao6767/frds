//! What a column means: identifiers known by their header and their values.

use super::get;

/// A column meaning, as the base pack lists it.
#[derive(Debug)]
pub struct Meaning {
    pub id: &'static str,
    pub headers: Vec<&'static str>,
    pub check: &'static str,
    /// "exact" or "identifier".
    pub compare: &'static str,
    /// The check alone is enough: a check digit.
    pub strict: bool,
    /// The same value names other firms over time.
    pub changes_hands: bool,
    /// How steady a key it is for remembered matches (1 the steadiest);
    /// none if it is not one.
    pub memory_rank: Option<u32>,
    /// The share of true links on which two such columns agree.
    pub agree: Option<f64>,
}

/// Whether one value passes a check.
pub fn passes(check: &str, v: &str) -> bool {
    let v = v.trim();
    match check {
        "cusip" => cusip(v),
        "isin" => isin(v),
        "lei" => lei(v),
        "ticker" => {
            let b = v.as_bytes();
            // Letters on American exchanges, digits on some Asian ones.
            (1..=8).contains(&b.len()) && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'.' || *c == b'-')
        }
        _ => {
            let Some((kind, range)) = check.split_once(':') else { return false };
            let Some((lo, hi)) = range.split_once('-') else { return false };
            let (Ok(lo), Ok(hi)) = (lo.parse::<i64>(), hi.parse::<i64>()) else { return false };
            let w = v.strip_suffix(".0").unwrap_or(v);
            if w.is_empty() || !w.bytes().all(|c| c.is_ascii_digit()) {
                return false;
            }
            match kind {
                "digits" => (lo..=hi).contains(&(w.len() as i64)),
                "int" => w.parse::<i64>().is_ok_and(|x| (lo..=hi).contains(&x)),
                _ => false,
            }
        }
    }
}

/// A CUSIP: nine characters with a right check digit, or the first eight or
/// six (issuer) without one.
fn cusip(v: &str) -> bool {
    let b = v.as_bytes();
    let ok = |c: &u8| c.is_ascii_digit() || c.is_ascii_uppercase() || b"*@#".contains(c);
    match b.len() {
        6 | 8 => b.iter().all(ok) && b.iter().any(|c| c.is_ascii_digit()),
        9 => {
            if !b.iter().all(ok) || !b[8].is_ascii_digit() {
                return false;
            }
            let mut sum = 0u32;
            for (i, c) in b[..8].iter().enumerate() {
                let mut x = match c {
                    b'0'..=b'9' => (c - b'0') as u32,
                    b'A'..=b'Z' => (c - b'A') as u32 + 10,
                    b'*' => 36,
                    b'@' => 37,
                    _ => 38,
                };
                if i % 2 == 1 {
                    x *= 2;
                }
                sum += x / 10 + x % 10;
            }
            (10 - sum % 10) % 10 == (b[8] - b'0') as u32
        }
        _ => false,
    }
}

/// Letters as numbers (A = 10) for ISIN and LEI.
fn digits(v: &str) -> Option<String> {
    let mut s = String::new();
    for c in v.chars() {
        match c {
            '0'..='9' => s.push(c),
            'A'..='Z' => s.push_str(&(c as u32 - 'A' as u32 + 10).to_string()),
            _ => return None,
        }
    }
    Some(s)
}

/// An ISIN: two letters, nine characters, a Luhn check digit.
fn isin(v: &str) -> bool {
    let b = v.as_bytes();
    if b.len() != 12 || !b[0].is_ascii_uppercase() || !b[1].is_ascii_uppercase() || !b[11].is_ascii_digit() {
        return false;
    }
    let Some(d) = digits(v) else { return false };
    let mut sum = 0;
    for (i, c) in d.bytes().rev().enumerate() {
        let mut x = (c - b'0') as u32;
        if i % 2 == 1 {
            x *= 2;
        }
        sum += x / 10 + x % 10;
    }
    sum % 10 == 0
}

/// An LEI: twenty characters whose number is 1 modulo 97.
fn lei(v: &str) -> bool {
    if v.len() != 20 {
        return false;
    }
    let Some(d) = digits(v) else { return false };
    d.bytes().fold(0u32, |r, c| (r * 10 + (c - b'0') as u32) % 97) == 1
}

/// What a column means, if one of the meanings in use fits: most values
/// pass its check, and its header says so or the check is strict.
pub fn meaning(header: &str, sample: &[&str]) -> Option<&'static Meaning> {
    meaning_in(get(), header, sample)
}

/// What a column means under the knowledge `k`.
pub fn meaning_in<'k>(k: &'k super::Knowledge, header: &str, sample: &[&str]) -> Option<&'k Meaning> {
    if sample.is_empty() {
        return None;
    }
    let h = header.trim().to_lowercase().replace([' ', '-'], "_");
    let words: Vec<&str> = h.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let named = |m: &Meaning| m.headers.iter().any(|x| *x == h || words.contains(x));
    k.meanings.iter().find(|m| {
        let share = |f: &dyn Fn(&str) -> bool| sample.iter().filter(|v| f(v)).count() as f64 / sample.len() as f64;
        // Strictly: a check digit that holds (a CUSIP's first six or eight
        // characters carry none).
        let strictly = |v: &str| passes(m.check, v) && !(m.check == "cusip" && v.trim().len() != 9);
        (named(m) && share(&|v| passes(m.check, v)) >= 0.8) || (m.strict && share(&strictly) >= 0.95)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifiers_are_known_by_their_check_digits_and_headers() {
        assert!(cusip("037833100") && !cusip("037833101") && cusip("03783310") && cusip("594918"));
        assert!(isin("US0378331005") && !isin("US0378331006"));
        assert!(lei("5493001KJTIIGC8Y1R12") && !lei("5493001KJTIIGC8Y1R13"));
        assert_eq!(meaning("CUSIP", &["037833100", "594918104"]).map(|m| m.id), Some("cusip"));
        assert_eq!(meaning("id", &["037833100", "594918104"]).map(|m| m.id), Some("cusip"));
        assert_eq!(meaning("ticker", &["AAPL", "MSFT", "BRK.B"]).map(|m| m.id), Some("ticker"));
        assert_eq!(meaning("code", &["AAPL", "MSFT"]).map(|m| m.id), None);
        assert_eq!(meaning("permno", &["10107", "14593.0"]).map(|m| m.id), Some("permno"));
        assert_eq!(meaning("gvkey", &["001690", "12141"]).map(|m| m.id), Some("gvkey"));
        assert_eq!(meaning("gvkey", &["001690", "012141"]).map(|m| m.id), Some("gvkey"));
    }
}
