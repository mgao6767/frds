//! A name with several contracts at once (by tier and tenor, as CDS are): each
//! value is compared with its own contract, so a tier ten times dearer than
//! another is not a change of units, and a stretch in other units still is.

use frds_pro_engine::analyse::Options;
use frds_pro_engine::plan::{Column, Data, Values};
use frds_pro_engine::{examine_all, plan_of, Level, Settings};

/// mulberry32, so the data are the same on every run.
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

fn contracts(planted: bool) -> Data {
    let mut r = Rng(11);
    let (mut name, mut tier, mut tenor, mut day, mut spread) = (vec![], vec![], vec![], vec![], vec![]);
    for n in 0..150 {
        let level = 0.01 * (1.0 + r.next() * 4.0);
        for d in 0..60 {
            for (t, tier_level) in [("SNR", 1.0), ("SUB", 12.0)] {
                for (k, tn) in ["1Y", "3Y", "5Y", "10Y"].iter().enumerate() {
                    name.push(Some(format!("N{n:03}")));
                    tier.push(Some(t.to_string()));
                    tenor.push(Some(tn.to_string()));
                    day.push(18000.0 + d as f64);
                    let mut v = level * tier_level * (1.0 + 0.3 * k as f64) * (1.0 + 0.1 * (r.next() - 0.5));
                    if planted && n == 7 && t == "SNR" && *tn == "5Y" && (20..28).contains(&d) {
                        v *= 100.0;
                    }
                    spread.push(v);
                }
            }
        }
    }
    let rows = spread.len();
    let text = |name: &str, v: Vec<Option<String>>| Column { name: name.into(), dtype: "VARCHAR".into(), values: Values::Texts(v) };
    Data {
        rows,
        columns: vec![
            text("ticker", name),
            text("tier", tier),
            text("tenor", tenor),
            Column { name: "date".into(), dtype: "DATE".into(), values: Values::Numbers(day) },
            Column { name: "spread".into(), dtype: "DOUBLE".into(), values: Values::Numbers(spread) },
        ],
    }
}

fn shifts(d: &Data) -> (Vec<String>, Vec<usize>) {
    let plan = plan_of(d);
    let s = plan.shape.clone();
    let settings = Settings {
        options: Options { within: s.within.clone(), time: s.time.clone(), level: Some(Level::Balanced), pairs: true, ..Default::default() },
        exclude: vec![],
        sampled: false,
        whole_rows: true,
    };
    let e = examine_all(d, &plan, &settings);
    let counts = e.issues.iter().filter(|i| i.kind == "values" && i.reason() == Some("shift")).map(|i| i.count).collect();
    (s.within, counts)
}

#[test]
fn each_contract_is_compared_with_itself() {
    let (within, counts) = shifts(&contracts(false));
    assert_eq!(within.first().map(String::as_str), Some("ticker"));
    assert!(within.contains(&"tier".to_string()) && within.contains(&"tenor".to_string()), "{within:?}");
    assert!(counts.is_empty(), "a dearer tier read as a change of units: {counts:?}");
}

#[test]
fn days_missing_for_a_ticker_are_found_under_its_contracts() {
    let mut d = contracts(false);
    // Ticker N003 has no rows for days 10 to 14 (each ticker: 60 days of 8 contracts).
    let keep: Vec<usize> = (0..d.rows).filter(|&i| !(i / (60 * 8) == 3 && (10..15).contains(&((i / 8) % 60)))).collect();
    for c in d.columns.iter_mut() {
        c.values = match &c.values {
            Values::Numbers(v) => Values::Numbers(keep.iter().map(|&i| v[i]).collect()),
            Values::Texts(t) => Values::Texts(keep.iter().map(|&i| t[i].clone()).collect()),
            Values::Codes(x) => Values::Codes(keep.iter().map(|&i| x[i]).collect()),
        };
    }
    d.rows = keep.len();
    let plan = plan_of(&d);
    let s = plan.shape.clone();
    assert!(s.within.len() > 1, "{:?}", s.within);
    let settings = Settings {
        options: Options { within: s.within.clone(), time: s.time.clone(), level: Some(Level::Balanced), pairs: true, ..Default::default() },
        exclude: vec![],
        sampled: false,
        whole_rows: true,
    };
    let e = examine_all(&d, &plan, &settings);
    let gaps: Vec<_> = e.issues.iter().filter(|i| i.kind == "gaps").collect();
    assert_eq!(gaps.len(), 1, "{:?}", e.issues.iter().map(|i| i.kind).collect::<Vec<_>>());
    assert_eq!(gaps[0].column.as_deref(), Some("ticker"));
    assert_eq!(gaps[0].count, 5);
}

#[test]
fn a_stretch_in_other_units_is_still_found() {
    let (_, counts) = shifts(&contracts(true));
    assert_eq!(counts.iter().sum::<usize>(), 8, "{counts:?}");
}
