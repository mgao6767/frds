//! Text: one value written several ways, rare spellings near a common one,
//! numbers kept as text, and codes padded with zeros that lost them.

use super::*;

static NUMBER_TEXT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[\s$€£¥(+-]*[0-9][0-9,]*\.?[0-9]*\s*%?\)?\s*$").unwrap());

/// Whether text reads as a number: 1,234.5, (12), $3, 45%.
pub fn number_text(s: &str) -> bool {
    NUMBER_TEXT.is_match(s)
}

fn normal(s: &str) -> String {
    let lower = s.trim().to_lowercase();
    let spaced = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    // A hyphen inside a word is a way of writing it (`non-profit`, `nonprofit`); one at an end is part of the value:
    // the ratings `BBB` and `BBB-` are two.
    let chars: Vec<char> = spaced.chars().collect();
    let inside = |i: usize| i > 0 && chars[i - 1].is_alphanumeric() && chars.get(i + 1).is_some_and(|c| c.is_alphanumeric());
    chars.iter().enumerate().filter(|&(i, c)| !matches!(c, '.' | ',' | '_' | '\'' | '"') && (*c != '-' || !inside(i))).map(|(_, c)| *c).collect()
}

/// Whether two values differ only in a sign at an end, as a rating's notches do (`CCC`, `CCC-`, `CCC+`): each is a
/// value of its own however rare, not the other misspelt.
fn notches(a: &str, b: &str) -> bool {
    let bare = |s: &str| s.trim_matches(['+', '-']).to_string();
    bare(a) == bare(b)
}

/// Edit distance in UTF-16 units, given up past `most`.
fn distance(a: &str, b: &str, most: usize) -> usize {
    let a: Vec<u16> = a.encode_utf16().collect();
    let b: Vec<u16> = b.encode_utf16().collect();
    if a.len().abs_diff(b.len()) > most {
        return most + 1;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        let mut low = i;
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
            low = low.min(cur[j]);
        }
        if low > most {
            return most + 1;
        }
        prev = cur;
    }
    prev[b.len()]
}

fn utf16_len(s: &str) -> usize {
    s.encode_utf16().count()
}

/// Text written several ways, rare spellings close to a common value, and numbers kept as text.
pub fn text_checks(name: &str, texts: &[Option<String>]) -> Vec<Issue> {
    let mut counts: IndexMap<&str, usize> = IndexMap::new();
    for s in texts.iter().flatten() {
        if !s.is_empty() {
            *counts.entry(s.as_str()).or_insert(0) += 1;
        }
    }
    let counts: Vec<(String, usize)> = counts.into_iter().map(|(s, k)| (s.to_string(), k)).collect();
    text_checks_from(name, &counts, |keep| first_rows(|i| texts[i].as_deref().is_some_and(&keep), texts.len()))
}

/// The length of a code written in digits padded with zeros, as most of a
/// column's values are: nearly all digits, most of one length of at least
/// three, and some of those starting with a zero (so the zeros are written).
pub fn padded_length<'a>(counts: impl Iterator<Item = (&'a str, usize)>) -> Option<usize> {
    let (mut total, mut digits) = (0usize, 0usize);
    let mut by_len: HashMap<usize, (usize, usize)> = HashMap::new();
    for (s, k) in counts {
        total += k;
        if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
            digits += k;
            let e = by_len.entry(s.len()).or_insert((0, 0));
            e.0 += k;
            if s.starts_with('0') {
                e.1 += k;
            }
        }
    }
    let (&len, &(k, zeros)) = by_len.iter().max_by_key(|(_, (k, _))| *k)?;
    (len >= 3 && digits as f64 >= total as f64 * 0.95 && k as f64 >= digits as f64 * 0.8 && zeros as f64 >= k as f64 * 0.02).then_some(len)
}

/// Codes written in padded digits with some shorter than the rest: leading zeros lost
/// (as when a column passes through a spreadsheet or is read as numbers).
pub fn zeros_lost(name: &str, counts: &[(String, usize)], rows_of: impl Fn(&dyn Fn(&str) -> bool) -> Vec<usize>) -> Option<Issue> {
    let len = padded_length(counts.iter().map(|(s, k)| (s.as_str(), *k)))?;
    let short = |s: &str| !s.is_empty() && s.len() < len && s.bytes().all(|b| b.is_ascii_digit());
    let shorts: Vec<&(String, usize)> = counts.iter().filter(|(s, _)| short(s)).collect();
    if shorts.is_empty() {
        return None;
    }
    let present: HashSet<&str> = counts.iter().map(|(s, _)| s.as_str()).collect();
    let padded = |s: &str| format!("{}{s}", "0".repeat(len - s.len()));
    // The same code also written in full: one thing under two names.
    let both = shorts.iter().filter(|(s, _)| present.contains(padded(s).as_str())).count();
    let examples: Vec<Value> = shorts.iter().take(3).map(|(s, _)| json!([s, padded(s)])).collect();
    // Counted in codes, as the whole file's dictionary counts them too.
    Some(
        Issue::new("zeros-lost", 3, Some(name), shorts.len(), rows_of(&|x| short(x)), json!({ "length": len, "examples": examples, "both": both }))
            .when(format!("length({c}) < {len} AND regexp_full_match({c}, '[0-9]+')", c = q(name))),
    )
}

/// An identifier column's check: codes padded with zeros, some written without.
pub fn id_checks(name: &str, texts: &[Option<String>]) -> Option<Issue> {
    let mut counts: IndexMap<&str, usize> = IndexMap::new();
    for s in texts.iter().flatten() {
        if !s.is_empty() {
            *counts.entry(s.as_str()).or_insert(0) += 1;
        }
    }
    let counts: Vec<(String, usize)> = counts.into_iter().map(|(s, k)| (s.to_string(), k)).collect();
    zeros_lost(name, &counts, |keep| first_rows(|i| texts[i].as_deref().is_some_and(&keep), texts.len()))
}

/// The text checks, from how often each value occurs (in the order first seen).
pub fn text_checks_from(name: &str, counts: &[(String, usize)], rows_of: impl Fn(&dyn Fn(&str) -> bool) -> Vec<usize>) -> Vec<Issue> {
    let mut issues = Vec::new();
    if counts.is_empty() {
        return issues;
    }
    let total: usize = counts.iter().map(|c| c.1).sum();

    // Codes written in padded digits are text on purpose: only zeros lost are worth telling.
    if padded_length(counts.iter().map(|(s, k)| (s.as_str(), *k))).is_some() {
        issues.extend(zeros_lost(name, counts, rows_of));
        return issues;
    }

    // Numbers kept as text: nearly every value reads as a number.
    let numeric: usize = counts.iter().filter(|(s, _)| number_text(s)).map(|c| c.1).sum();
    if numeric as f64 >= total as f64 * 0.95 && counts.len() > 12 {
        let bad: Vec<&(String, usize)> = counts.iter().filter(|(s, _)| !number_text(s)).collect();
        let set: HashSet<&str> = bad.iter().map(|b| b.0.as_str()).collect();
        let others: Vec<&str> = bad.iter().take(5).map(|b| b.0.as_str()).collect();
        issues.push(Issue::new(
            "numbers-as-text",
            if bad.is_empty() { 1 } else { 2 },
            Some(name),
            bad.iter().map(|b| b.1).sum(),
            rows_of(&|x| set.contains(x)),
            json!({ "others": others }),
        ));
        return issues;
    }
    if counts.len() > 2000 {
        return issues;
    }

    // The same value written several ways.
    let mut by_form: IndexMap<String, Vec<(String, usize)>> = IndexMap::new();
    for (s, k) in counts {
        let f = normal(s);
        if f.is_empty() {
            continue;
        }
        by_form.entry(f).or_default().push((s.clone(), *k));
    }
    // Each form's spellings, most common first (sorted in place, as the forms below see them).
    for l in by_form.values_mut() {
        if l.len() > 1 {
            l.sort_by(|a, b| b.1.cmp(&a.1));
        }
    }
    let mut groups: Vec<Vec<(String, usize)>> = by_form.values().filter(|l| l.len() > 1).cloned().collect();
    if !groups.is_empty() {
        let odd: IndexSet<String> = groups.iter().flat_map(|l| l[1..].iter().map(|x| x.0.clone())).collect();
        let tail = |l: &Vec<(String, usize)>| l[1..].iter().map(|x| x.1).sum::<usize>();
        let count = groups.iter().map(tail).sum();
        groups.sort_by_key(|l| std::cmp::Reverse(tail(l)));
        groups.truncate(5);
        let condition = format!("{} IN ({})", q(name), odd.iter().take(50).map(|s| lit(s)).collect::<Vec<_>>().join(", "));
        // Every variant with the form most written, for a fix: not only the groups shown.
        let map: Vec<(String, String)> = by_form.values().filter(|l| l.len() > 1).flat_map(|l| l[1..].iter().map(|x| (x.0.clone(), l[0].0.clone()))).take(500).collect();
        issues.push(Issue::new("text-variants", 3, Some(name), count, rows_of(&|x| odd.contains(x)), json!({ "groups": groups, "map": map })).when(condition));
    }

    // Rare spellings near a common value: in columns of categories.
    if counts.len() <= 300 {
        let forms: Vec<(String, usize, String)> = by_form.iter().map(|(f, l)| (f.clone(), l.iter().map(|x| x.1).sum(), l[0].0.clone())).collect();
        let rare_at = 3f64.max(total as f64 * 0.0005);
        let mut found: Vec<(String, usize, String, usize)> = Vec::new();
        for (f, k, raw) in forms.iter().filter(|(f, k, _)| *k as f64 <= rare_at && utf16_len(f) >= 4) {
            let most = if utf16_len(f) >= 8 { 2 } else { 1 };
            let mut near: Vec<&(String, usize, String)> = forms.iter().filter(|(g, m, _)| *m >= k * 20 && g != f && !notches(f, g) && distance(f, g, 2) <= most).collect();
            near.sort_by(|a, b| b.1.cmp(&a.1));
            if let Some(n) = near.first() {
                found.push((raw.clone(), *k, n.2.clone(), n.1));
            }
        }
        if !found.is_empty() {
            let set: HashSet<String> = found.iter().map(|f| f.0.clone()).collect();
            let condition = format!("{} IN ({})", q(name), found.iter().map(|f| lit(&f.0)).collect::<Vec<_>>().join(", "));
            let pairs: Vec<Value> = found.iter().take(5).map(|f| json!([f.0, f.1, f.2, f.3])).collect();
            let map: Vec<(&String, &String)> = found.iter().take(500).map(|f| (&f.0, &f.2)).collect();
            issues.push(Issue::new("misspelt", 3, Some(name), found.iter().map(|f| f.1).sum(), rows_of(&|x| set.contains(x)), json!({ "pairs": pairs, "map": map })).when(condition));
        }
    }
    issues
}

#[cfg(test)]
mod tests {
    use super::normal;

    /// A hyphen inside a word is one way of writing it; one at an end makes another value, as a rating's notch.
    #[test]
    fn a_hyphen_at_an_end_is_part_of_the_value() {
        assert_eq!(normal("Non-Profit"), normal("nonprofit"));
        assert_eq!(normal("U.S."), normal("US"));
        assert_ne!(normal("BBB-"), normal("BBB"));
        assert_ne!(normal("AA-"), normal("AA"));
        assert_ne!(normal("-1"), normal("1"));
    }
}
