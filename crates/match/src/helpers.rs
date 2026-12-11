//! Helper tables: links someone else made, and routes through other tables.
//!
//! A link table, or the answer a route arrives at, is evidence, not truth:
//! "named by the helper" is one more comparison, its weight learned like any
//! other, so a helper that agrees with the names and columns earns a heavy
//! weight and a link whose names and columns conflict can still be outvoted.
//! Its pairs are also candidates, so a firm whose names share no word is
//! still found.

use crate::{fields, run, Recipe, Side};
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

/// A dated edge between rows: a child and its parent (with the share held),
/// or a row of a helper and the record of B it is.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    /// The share of the child the parent holds, when known; the largest
    /// holder is followed.
    pub share: f64,
    /// When the edge held, as years ("1995/2003"); always when `None`.
    pub period: Option<String>,
}

/// A way from A to B through another table: A's records are matched to the
/// helper's (by Match itself, with `recipe`), each helper row climbs its
/// parents as they stood in each year A's record was about (`when`, a column
/// of A read as years), and the highest row with a link to B gives the record
/// of B. A registry of banks with its dated holding companies and a link from
/// holding companies to listed firms is one such route.
#[derive(Debug, Clone)]
pub struct Route {
    pub label: String,
    pub entities: Side,
    pub recipe: Recipe,
    pub parents: Vec<Edge>,
    pub to_b: Vec<Edge>,
    pub when: String,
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

type Dated = (usize, f64, Option<(f64, f64)>);

fn dated(edges: &[Edge]) -> HashMap<usize, Vec<Dated>> {
    let mut m: HashMap<usize, Vec<Dated>> = HashMap::new();
    for e in edges {
        m.entry(e.from).or_default().push((e.to, e.share, e.period.as_deref().and_then(fields::span)));
    }
    m
}

fn held(span: &Option<(f64, f64)>, year: Option<f64>) -> bool {
    match (span, year) {
        (Some((lo, hi)), Some(t)) => *lo <= t && t <= *hi,
        _ => true,
    }
}

/// Follows a route; its answers are a helper's pairs for `run_with`. A's
/// records are looked for by their own names, not their groups'.
pub fn route(a: &Side, r: &Route) -> Result<(Links, Reached), String> {
    let out = run(&a.own_names(), &r.entities, &r.recipe)?;
    let when = a.columns.iter().find(|(n, _)| *n == r.when).map(|(_, v)| v).ok_or_else(|| format!("A has no column {}.", r.when))?;
    let parents = dated(&r.parents);
    let to_b = dated(&r.to_b);
    let mut reached = Reached::default();
    let mut pairs = Vec::new();
    for l in &out.links {
        reached.matched += 1;
        let years: Vec<Option<f64>> = match when.text(l.a).as_deref().and_then(fields::span) {
            Some((lo, hi)) => {
                let (lo, hi) = (lo as i64, (hi as i64).min(lo as i64 + 80));
                (lo..=hi).map(|y| Some(y as f64)).collect()
            }
            None => vec![None],
        };
        let mut count: HashMap<usize, usize> = HashMap::new();
        for &t in &years {
            // Up the parents as they stood that year, the largest holder first.
            let mut path = vec![l.b];
            loop {
                let up = parents.get(path.last().unwrap()).into_iter().flatten().filter(|(_, _, s)| held(s, t)).max_by(|x, y| x.1.total_cmp(&y.1));
                match up {
                    Some(&(p, _, _)) if !path.contains(&p) => path.push(p),
                    _ => break,
                }
            }
            // The highest row with a link to B that year.
            for node in path.iter().rev() {
                let hits: Vec<usize> = to_b.get(node).into_iter().flatten().filter(|(_, _, s)| held(s, t)).map(|e| e.0).collect();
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
        reached.reached += 1;
        let mut any_sure = false;
        let mut found: Vec<(usize, usize)> = count.into_iter().collect();
        found.sort_unstable();
        for (b, n) in found {
            // Sure: the first step is likely right and the record of B held
            // for at least half the years.
            let sure = l.probability >= 0.8 && 2 * n >= years.len();
            any_sure |= sure;
            pairs.push(Given { a: l.a, b, sure });
        }
        reached.sure += any_sure as usize;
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
        hn.extend(["Hibernal Savings Bank".to_string(), "Old Holding Corp".into(), "New Holding Corp".into()]);
        let hy = vec!["1980/2020".to_string(); hn.len()];
        let a = side(&an.iter().map(String::as_str).collect::<Vec<_>>(), &ay.iter().map(String::as_str).collect::<Vec<_>>());
        let h = side(&hn.iter().map(String::as_str).collect::<Vec<_>>(), &hy.iter().map(String::as_str).collect::<Vec<_>>());
        let r = Route {
            label: "registry".into(),
            entities: h,
            recipe: Recipe { fields: vec![Field { a: "years".into(), b: "years".into(), compare: Compare::Period { gap: 3.0 } }], ..Recipe::default() },
            parents: vec![
                Edge { from: 300, to: 301, share: 100.0, period: Some("1985/1998".into()) },
                Edge { from: 300, to: 302, share: 100.0, period: Some("1999/2020".into()) },
            ],
            to_b: vec![Edge { from: 301, to: 7, share: 0.0, period: None }, Edge { from: 302, to: 9, share: 0.0, period: Some("2000/2020".into()) }],
            when: "years".into(),
        };
        let (links, reached) = route(&a, &r).unwrap();
        let of = |x: usize| links.pairs.iter().filter(|g| g.a == x).map(|g| g.b).collect::<Vec<_>>();
        assert_eq!(of(300), vec![7], "the old holder in the 1990s");
        assert_eq!(of(301), vec![9], "the new holder after");
        assert_eq!(reached.reached, 2);
    }
}
