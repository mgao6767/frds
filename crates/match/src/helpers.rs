//! Helper tables: links someone else made, and routes through other tables.
//!
//! A link table, or the answer a route arrives at, is evidence, not truth:
//! "named by the helper" is one more comparison, its weight learned like any
//! other, so a helper that agrees with the names and columns earns a heavy
//! weight and a link whose names and columns conflict can still be outvoted.
//! Its pairs are also candidates, so a firm whose names share no word is
//! still found.

use crate::knowledge::tuning::TUNING as T;
use crate::{run, Recipe, Side};
use std::collections::HashMap;

/// A pair a helper gives: record `a` of A is record `b` of B. `sure` marks the
/// pairs the helper is most confident of; they may weigh more.
#[derive(Debug, Clone, PartialEq)]
pub struct Given {
    pub a: usize,
    pub b: usize,
    pub sure: bool,
}

/// A helper's pairs, under a label for the report.
#[derive(Debug, Clone, Default)]
pub struct Links {
    pub label: String,
    pub pairs: Vec<Given>,
}

/// The levels of the comparison a helper makes.
pub const LEVELS: [&str; 3] = ["names this firm, surely", "names this firm", "names another firm"];

/// For each record of A, the records of B it is given and whether surely.
pub(crate) type ByA = HashMap<usize, Vec<(usize, bool)>>;

impl Links {
    pub(crate) fn by_a(&self) -> ByA {
        let mut m: HashMap<usize, Vec<(usize, bool)>> = HashMap::new();
        for g in &self.pairs {
            let v = m.entry(g.a).or_default();
            match v.iter_mut().find(|(b, _)| *b == g.b) {
                Some(e) => e.1 |= g.sure,
                None => v.push((g.b, g.sure)),
            }
        }
        m
    }
}

/// The level of a pair: given surely, given, another firm given; `None` when
/// the helper says nothing about the record of A.
pub(crate) fn level(by_a: &ByA, a: usize, b: usize) -> Option<u8> {
    let v = by_a.get(&a)?;
    Some(match v.iter().find(|(x, _)| *x == b) {
        Some((_, true)) => 0,
        Some((_, false)) => 1,
        None => 2,
    })
}

/// First and last year, where known; open ends are infinite.
pub type Span = Option<(f64, f64)>;

/// A way from A to B through another table: A's records are matched to the
/// helper's rows (by Match itself, with `recipe`), each row's key climbs its
/// parents as they stood in each year A's record was about, and the highest
/// key with a way to B gives the record of B. A registry of banks, its dated
/// holding companies and a link from holders to listed firms is one such route.
#[derive(Debug, Clone)]
pub struct Route {
    pub label: String,
    pub entities: Side,
    /// Each entity row's key.
    pub keys: Vec<Option<String>>,
    pub recipe: Recipe,
    /// Child, parent, the share the parent holds (the largest is followed),
    /// and when.
    pub parents: Vec<(String, String, f64, Span)>,
    /// The records of B each key leads to, and when.
    pub to_b: HashMap<String, Vec<(usize, Span)>>,
    /// The years each record of A was about.
    pub years: Vec<Span>,
}

/// What a route found, for the report.
#[derive(Debug, Clone, Default)]
pub struct Reached {
    /// Records of A matched to a row of the helper.
    pub matched: usize,
    /// Records of A the route took to a record of B.
    pub reached: usize,
    /// Of those, the ones that reached surely.
    pub sure: usize,
}

pub(crate) fn held(span: &Span, year: Option<f64>) -> bool {
    match (span, year) {
        (Some((lo, hi)), Some(t)) => *lo <= t && t <= *hi,
        _ => true,
    }
}

/// The years of a span, one by one; one unknown year when there is none.
pub(crate) fn each_year(span: &Span) -> Vec<Option<f64>> {
    match span {
        Some((lo, hi)) if lo.is_finite() && hi.is_finite() => {
            let (lo, hi) = (*lo as i64, (*hi as i64).min(*lo as i64 + 80));
            (lo..=hi).map(|y| Some(y as f64)).collect()
        }
        _ => vec![None],
    }
}

/// From what each year led to, the pairs to give: a record of B held for at
/// least half the years is sure, if `trusted`.
pub(crate) fn pairs_of(a: usize, count: HashMap<usize, usize>, years: usize, trusted: bool) -> Vec<Given> {
    let mut found: Vec<(usize, usize)> = count.into_iter().collect();
    found.sort_unstable();
    found.into_iter().map(|(b, n)| Given { a, b, sure: trusted && 2 * n >= years }).collect()
}

/// Follows a route; its answers are a helper's pairs for `run_with`. A's
/// records are looked for by their own names, not their groups'.
pub fn route(a: &Side, r: &Route) -> Result<(Links, Reached), String> {
    // Every row nearly as likely as the best is tried (banks of one name in
    // several places); only the best can give a sure pair.
    let recipe = Recipe { cardinality: crate::Cardinality::ManyToMany, ..r.recipe.clone() };
    let mut out = run(&a.own_names(), &r.entities, &recipe)?;
    let mut best: HashMap<usize, f64> = HashMap::new();
    for l in &out.links {
        let e = best.entry(l.a).or_insert(f64::NEG_INFINITY);
        *e = e.max(l.bits);
    }
    out.links.retain(|l| l.bits >= best[&l.a] - T.route_near_bits);
    let mut parents: HashMap<&str, Vec<(&str, f64, Span)>> = HashMap::new();
    for (c, p, q, s) in &r.parents {
        parents.entry(c.as_str()).or_default().push((p.as_str(), *q, *s));
    }
    let mut reached = Reached::default();
    let mut pairs = Vec::new();
    let mut seen_a: std::collections::HashSet<usize> = Default::default();
    let mut reached_a: std::collections::HashSet<usize> = Default::default();
    let mut sure_a: std::collections::HashSet<usize> = Default::default();
    for l in &out.links {
        let Some(start) = r.keys.get(l.b).and_then(|k| k.as_deref()) else { continue };
        let top = l.bits >= best[&l.a];
        reached.matched += seen_a.insert(l.a) as usize;
        let years = each_year(r.years.get(l.a).unwrap_or(&None));
        let mut count: HashMap<usize, usize> = HashMap::new();
        for &t in &years {
            // Up the parents as they stood that year, the largest holder first.
            let mut path = vec![start];
            loop {
                let up = parents.get(path.last().unwrap()).into_iter().flatten().filter(|(_, _, s)| held(s, t)).max_by(|x, y| x.1.total_cmp(&y.1));
                match up {
                    Some(&(p, _, _)) if !path.contains(&p) && path.len() < 30 => path.push(p),
                    _ => break,
                }
            }
            // The highest key with a way to B that year.
            for node in path.iter().rev() {
                let hits: Vec<usize> = r.to_b.get(*node).into_iter().flatten().filter(|(_, s)| held(s, t)).map(|e| e.0).collect();
                if !hits.is_empty() {
                    for b in hits {
                        *count.entry(b).or_default() += 1;
                    }
                    break;
                }
            }
        }
        if count.is_empty() {
            continue;
        }
        reached.reached += reached_a.insert(l.a) as usize;
        // Sure: the first step is the best and likely right, and the record
        // of B held for at least half the years.
        let got = pairs_of(l.a, count, years.len(), top && l.probability >= T.route_sure);
        if got.iter().any(|g| g.sure) {
            reached.sure += sure_a.insert(l.a) as usize;
        }
        for g in got {
            match pairs.iter_mut().find(|p: &&mut Given| p.a == g.a && p.b == g.b) {
                Some(p) => p.sure |= g.sure,
                None => pairs.push(g),
            }
        }
    }
    Ok((Links { label: r.label.clone(), pairs }, reached))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Compare, Field, Values};

    fn side(names: &[&str], years: &[&str]) -> Side {
        Side {
            names: names.iter().map(|s| s.to_string()).collect(),
            aliases: Vec::new(),
            columns: vec![("years".into(), Values::Text(years.iter().map(|s| Some(s.to_string())).collect()))],
        }
    }

    #[test]
    fn a_route_climbs_the_parents_of_its_year() {
        // A bank held by one company until 1998 and by another after.
        let mut an: Vec<String> = (0..300).map(|i| format!("Qz{i}x Holdings")).collect();
        let mut ay: Vec<String> = vec!["1990/1995".into(); 300];
        an.push("Hibernal Savings Bank".into());
        ay.push("1993/1996".into());
        an.push("Hibernal Savings Bank".into());
        ay.push("2003/2005".into());
        let mut hn = an[..300].to_vec();
        hn.push("Hibernal Savings Bank".to_string());
        let hy = vec!["1980/2020".to_string(); hn.len()];
        let a = side(&an.iter().map(String::as_str).collect::<Vec<_>>(), &ay.iter().map(String::as_str).collect::<Vec<_>>());
        let h = side(&hn.iter().map(String::as_str).collect::<Vec<_>>(), &hy.iter().map(String::as_str).collect::<Vec<_>>());
        let sp = |s: &str| crate::fields::span(s);
        let r = Route {
            label: "registry".into(),
            keys: (0..hn.len()).map(|i| Some(format!("k{i}"))).collect(),
            entities: h,
            recipe: Recipe { fields: vec![Field { a: "years".into(), b: "years".into(), compare: Compare::Period { gap: 3.0 }, prior: None }], ..Recipe::default() },
            parents: vec![("k300".into(), "old".into(), 100.0, sp("1985/1998")), ("k300".into(), "new".into(), 100.0, sp("1999/2020"))],
            to_b: HashMap::from([("old".to_string(), vec![(7, None)]), ("new".to_string(), vec![(9, sp("2000/2020"))])]),
            years: ay.iter().map(|s| sp(s)).collect(),
        };
        let (links, reached) = route(&a, &r).unwrap();
        let of = |x: usize| links.pairs.iter().filter(|g| g.a == x).map(|g| g.b).collect::<Vec<_>>();
        assert_eq!(of(300), vec![7], "the old holder in the 1990s");
        assert_eq!(of(301), vec![9], "the new holder after");
        assert_eq!(reached.reached, 2);
    }
}
