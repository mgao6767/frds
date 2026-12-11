//! Remembered matches: links a user confirmed on one task, kept as a helper
//! pack for later tasks whose B is keyed alike (PERMNOs, GVKEYs).
//!
//! A memory gives extra names for B's records, never sure pairs: whether the
//! names count is for the task's own names flow to decide.

use crate::auto::{self, Table};
use crate::Values;

/// A memory of `links` (rows of A, rows of B): A's names, B's key under the
/// name of its meaning, and A's years if A has them. `Err` says why nothing
/// portable can be kept (B has no key of known meaning).
pub fn remember(a: &Table, b: &Table, links: &[(usize, usize)], label: &str) -> Result<(Table, &'static str), String> {
    let names = auto::name_column(a).ok_or("A has no column of names")?;
    let bm = auto::column_meanings(b);
    // The steadiest identifier B has; one that changes hands (a ticker) is
    // never used.
    let mut keys: Vec<&crate::knowledge::columns::Meaning> = crate::knowledge::base().meanings.iter().filter(|m| m.memory_rank.is_some()).collect();
    keys.sort_by_key(|m| m.memory_rank);
    let (key_col, key) = keys
        .iter()
        .find_map(|k| bm.iter().position(|m| m.as_deref() == Some(k.id)).map(|c| (c, k.id)))
        .ok_or("B has no identifier of known meaning (PERMNO, GVKEY, CIK, ...): nothing portable can be remembered")?;
    let years = auto::years_column(a);
    let (av, bv) = (&a.columns[names].1, &b.columns[key_col].1);
    let (mut n, mut k, mut y) = (Vec::new(), Vec::new(), Vec::new());
    let mut seen = std::collections::HashSet::new();
    for &(i, j) in links {
        let (Some(name), Some(id)) = (av.text(i), bv.text(j)) else { continue };
        let id = id.strip_suffix(".0").unwrap_or(&id).to_string();
        let yr = years.and_then(|c| a.columns[c].1.text(i));
        if seen.insert((name.clone(), id.clone(), yr.clone())) {
            n.push(Some(name));
            k.push(Some(id));
            y.push(yr);
        }
    }
    let mut columns = vec![("name".to_string(), Values::Text(n)), (key.to_string(), Values::Text(k))];
    if years.is_some() {
        columns.push(("years".to_string(), Values::Text(y)));
    }
    Ok((Table { label: label.to_string(), columns }, key))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(cols: &[(&str, Vec<String>)]) -> Table {
        Table { label: "t".into(), columns: cols.iter().map(|(h, v)| (h.to_string(), Values::Text(v.iter().map(|x| Some(x.clone())).collect()))).collect() }
    }

    #[test]
    fn a_memory_keeps_names_by_b_key_and_needs_one() {
        let names: Vec<String> = (0..60).map(|i| format!("Widget Maker Number {i} Inc")).collect();
        let a = table(&[("company", names.clone()), ("year", (0..60).map(|i| format!("{}", 1990 + i % 30)).collect())]);
        let b = table(&[("permno", (0..60).map(|i| format!("{}.0", 10000 + i)).collect()), ("comnam", names.clone())]);
        let (m, key) = remember(&a, &b, &[(3, 5), (3, 5), (7, 7)], "memory_x").unwrap();
        assert_eq!(key, "permno");
        assert_eq!(m.rows(), 2);
        assert_eq!(m.columns[0].1.text(0).as_deref(), Some("Widget Maker Number 3 Inc"));
        assert_eq!(m.columns[1].1.text(0).as_deref(), Some("10005"));
        assert_eq!(m.columns.len(), 3);
        let unkeyed = table(&[("code", (0..60).map(|i| format!("X{i}")).collect()), ("comnam", names)]);
        assert!(remember(&a, &unkeyed, &[(1, 1)], "memory_y").is_err());
    }
}
