//! Checks a careful reader would make that no single column shows: an order
//! between columns broken in a few rows, a value carried forward for periods
//! where it usually moves, and codes padded with zeros that lost them. And on
//! clean files of each kind, none of these is claimed.

mod common;

use common::{examined, issues, num, text, Rng};
use frds_pro_engine::analyse::Options;
use frds_pro_engine::checks::Issue;
use frds_pro_engine::plan::{Data, Values};
use frds_pro_engine::{plan_of, Level, Settings};

/// The check at once beside the check of every row, a thousand rows at a time.
fn streamed(d: &Data, s: &Settings) -> (frds_pro_engine::Examined, frds_pro_engine::Examined) {
    let (whole, parts, _) = common::streamed(d, s, 1000, 2, 100_000);
    (whole, parts)
}

/// Daily prices of 60 firms over 250 days: open, high, low, close, volume, and
/// a firm code padded with zeros. Each fault is planted only when asked.
#[derive(Default, Clone, Copy)]
struct Faults {
    swapped: bool,
    stale: bool,
    unpadded: bool,
}

fn prices(f: Faults) -> Data {
    let mut r = Rng(5);
    let (mut firm, mut day, mut open, mut high, mut low, mut close, mut vol) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for n in 0..60 {
        let mut p = 10.0 + r.next() * 90.0;
        for d in 0..250 {
            let o = p * (1.0 + 0.01 * (r.next() - 0.5));
            let c = o * (1.0 + 0.02 * (r.next() - 0.5));
            let mut h = o.max(c) * (1.0 + 0.01 * r.next());
            let mut l = o.min(c) * (1.0 - 0.01 * r.next());
            if f.swapped && n == 11 && (d == 40 || d == 41 || d == 200) {
                std::mem::swap(&mut h, &mut l);
            }
            let code = format!("{:06}", 100 + n * 37);
            let code = if f.unpadded && n == 3 && d >= 100 { code.trim_start_matches('0').to_string() } else { code };
            firm.push(Some(code));
            day.push(19000.0 + d as f64);
            open.push(o);
            high.push(h);
            low.push(l);
            close.push(c);
            vol.push((1000.0 + r.next() * 5000.0).round());
            p = c;
        }
    }
    if f.stale {
        // Firm 20's close held still for nine days.
        let at = 20 * 250 + 120;
        for i in at + 1..at + 9 {
            close[i] = close[at];
        }
    }
    Data {
        rows: close.len(),
        columns: vec![
            text("firm", firm),
            num("date", "DATE", day),
            num("open", "DOUBLE", open),
            num("high", "DOUBLE", high),
            num("low", "DOUBLE", low),
            num("close", "DOUBLE", close),
            num("volume", "DOUBLE", vol),
        ],
    }
}

fn of<'a>(i: &'a [Issue], kind: &str) -> Vec<&'a Issue> {
    i.iter().filter(|i| i.kind == kind).collect()
}

#[test]
fn an_order_broken_in_a_few_rows_is_one_issue() {
    let found = issues(&prices(Faults { swapped: true, ..Default::default() }));
    let o = of(&found, "order");
    assert_eq!(o.len(), 1, "{:?}", o.iter().map(|i| (&i.p, i.count)).collect::<Vec<_>>());
    assert_eq!(o[0].count, 3);
    let orders = o[0].p["orders"].as_array().unwrap();
    // Told as the orders not given by others: low ≤ open, close; open, close ≤ high.
    let has = |a: &str, b: &str| orders.iter().any(|r| r[0] == a && r[1] == b);
    assert!(has("low", "open") && has("close", "high") && !has("low", "high") && orders.len() == 4, "{orders:?}");
    assert_eq!(o[0].weight, 3);
}

#[test]
fn a_value_held_still_where_it_usually_moves() {
    let found = issues(&prices(Faults { stale: true, ..Default::default() }));
    let c = of(&found, "carried-forward");
    assert_eq!(c.len(), 1, "{:?}", c.iter().map(|i| (&i.column, &i.p)).collect::<Vec<_>>());
    assert_eq!(c[0].column.as_deref(), Some("close"));
    assert_eq!(c[0].count, 8);
    assert_eq!(c[0].p["longest"], 9);
}

#[test]
fn codes_that_lost_their_zeros() {
    let found = issues(&prices(Faults { unpadded: true, ..Default::default() }));
    let z = of(&found, "zeros-lost");
    assert_eq!(z.len(), 1, "{:?}", found.iter().map(|i| i.kind).collect::<Vec<_>>());
    // Counted in codes: firm 3's, written short.
    assert_eq!(z[0].count, 1);
    assert_eq!(z[0].p["length"], 6);
    assert_eq!(z[0].p["both"], 1);
    assert!(of(&found, "numbers-as-text").is_empty());
}

#[test]
fn clean_prices_claim_none_of_these() {
    let e = examined(&prices(Faults::default()));
    let held: Vec<(&str, &str)> = e.orders.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    for r in [("low", "open"), ("open", "high"), ("low", "close"), ("close", "high")] {
        assert!(held.contains(&r), "{r:?} not in {held:?}");
    }
    // Given by two others, so not told.
    assert!(!held.contains(&("low", "high")), "{held:?}");
    let found = e.issues;
    for k in ["order", "carried-forward", "zeros-lost", "numbers-as-text"] {
        assert!(of(&found, k).is_empty(), "{k}: {:?}", of(&found, k).iter().map(|i| (&i.column, &i.p)).collect::<Vec<_>>());
    }
    let likely: Vec<_> = found.iter().filter(|i| i.weight == 3).map(|i| (i.kind, i.column.clone(), i.count)).collect();
    assert!(likely.is_empty(), "{likely:?}");
}

/// Firms' accounts: assets above debt in most rows but not all, sales unrelated; no order to claim.
#[test]
fn a_loose_tendency_is_not_a_rule() {
    let mut r = Rng(9);
    let n = 4000;
    let assets: Vec<f64> = (0..n).map(|_| 100.0 + r.next() * 1000.0).collect();
    let debt: Vec<f64> = assets.iter().map(|a| a * (0.2 + 0.79 * r.next()) * if r.next() < 0.01 { 1.3 } else { 1.0 }).collect();
    let sales: Vec<f64> = (0..n).map(|_| 50.0 + r.next() * 2000.0).collect();
    let id: Vec<f64> = (0..n).map(|i| 1000.0 + i as f64).collect();
    let d = Data { rows: n, columns: vec![num("gvkey", "BIGINT", id), num("assets", "DOUBLE", assets), num("debt", "DOUBLE", debt), num("sales", "DOUBLE", sales)] };
    let found = issues(&d);
    assert!(of(&found, "order").is_empty(), "{:?}", of(&found, "order").iter().map(|i| &i.p).collect::<Vec<_>>());
}

/// Survey answers and event logs, clean: nothing claimed as a likely error.
#[test]
fn clean_files_of_other_kinds_claim_no_likely_error() {
    let mut r = Rng(3);
    let n = 3000;
    let mut cols = vec![num("resp_id", "BIGINT", (0..n).map(|i| 50_000.0 + i as f64).collect())];
    for q in 1..=6 {
        cols.push(num(&format!("q{q}"), "BIGINT", (0..n).map(|_| (1.0 + (r.next() * 5.0).floor()).min(5.0)).collect()));
    }
    let regions = ["North", "South", "East", "West"];
    cols.push(text("region", (0..n).map(|_| Some(regions[(r.next() * 4.0) as usize % 4].to_string())).collect()));
    cols.push(num("age", "BIGINT", (0..n).map(|_| (18.0 + r.next() * 60.0).floor()).collect()));
    let survey = Data { rows: n, columns: cols };

    let mut t = 1.6e9;
    let (mut ts, mut who, mut amount) = (vec![], vec![], vec![]);
    for _ in 0..n {
        t += (r.next() * 600.0).floor() + 1.0;
        ts.push(t);
        who.push(Some(format!("U{:04}", (r.next() * 300.0) as u32)));
        amount.push((r.next() * 200.0 * 100.0).round() / 100.0 + 1.0);
    }
    let events = Data { rows: n, columns: vec![num("at", "TIMESTAMP", ts), text("user", who), num("amount", "DOUBLE", amount)] };

    for (what, d) in [("survey", survey), ("events", events)] {
        let found = issues(&d);
        let likely: Vec<_> = found.iter().filter(|i| i.weight == 3).map(|i| (i.kind, i.column.clone(), i.count)).collect();
        assert!(likely.is_empty(), "{what}: {likely:?}");
    }
}

/// After every row: orders the sample found, values held still, and codes that
/// lost their zeros, each counted over every row of the file.
#[test]
fn every_row_tells_them_too() {
    let d = prices(Faults { swapped: true, stale: true, unpadded: true });
    let plan = plan_of(&d);
    let s = Settings::guessed(&plan);
    let (whole, e) = streamed(&d, &s);
    let scope = |k: &str| e.issues.iter().find(|i| i.kind == k).map(|i| i.p.get("scope").and_then(|s| s.as_str()).unwrap_or("all").to_string());
    let o = e.issues.iter().find(|i| i.kind == "order").unwrap();
    // The same rows as the check of the whole file at once (the close held still breaks it too).
    let at_once: usize = whole.issues.iter().filter(|i| i.kind == "order").map(|i| i.count).sum();
    let streamed: usize = e.issues.iter().filter(|i| i.kind == "order").map(|i| i.count).sum();
    assert_eq!((scope("order").as_deref(), streamed), (Some("all"), at_once));
    assert!(o.count >= 3);
    // Each firm's rows together: counted over every row.
    assert_eq!(scope("carried-forward").as_deref(), Some("all"));
    let c = e.issues.iter().find(|i| i.kind == "carried-forward").unwrap();
    assert_eq!((c.count, c.p["longest"].as_u64(), c.p["series"].as_u64()), (8, Some(9), Some(1)));
    assert_eq!(scope("zeros-lost").as_deref(), Some("all"));
    let z = e.issues.iter().find(|i| i.kind == "zeros-lost").unwrap();
    assert_eq!(z.count, 1);
    assert_eq!(e.orders, whole.orders);
}

/// bid ≤ mid ≤ ask in every row compared, mid missing where bid is above ask:
/// bid ≤ ask is broken there, and told, not left out as given by the other two.
#[test]
fn a_broken_order_is_told_though_two_kept_ones_would_give_it() {
    let mut r = Rng(21);
    let n = 12_000;
    let (mut bid, mut mid, mut ask) = (vec![], vec![], vec![]);
    for i in 0..n {
        let x = 50.0 + r.next() * 50.0;
        let (b, a) = (x, x * (1.0 + 0.002 + 0.01 * r.next()));
        if i % 3000 == 7 {
            bid.push(a);
            ask.push(b);
            mid.push(f64::NAN);
        } else {
            bid.push(b);
            ask.push(a);
            mid.push((a + b) / 2.0);
        }
    }
    let d = Data { rows: n, columns: vec![num("id", "BIGINT", (0..n).map(|i| i as f64).collect()), num("bid", "DOUBLE", bid), num("mid", "DOUBLE", mid), num("ask", "DOUBLE", ask)] };
    let plan = plan_of(&d);
    let s = Settings { options: Options { level: Some(Level::Balanced), ..Default::default() }, exclude: vec![], sampled: false, whole_rows: true, off: vec![] };
    let (whole, e) = streamed(&d, &s);
    for (what, x) in [("at once", &whole), ("every row", &e)] {
        let o: Vec<_> = x.issues.iter().filter(|i| i.kind == "order").collect();
        assert_eq!(o.len(), 1, "{what}: {:?}", x.issues.iter().map(|i| (i.kind, &i.p)).collect::<Vec<_>>());
        assert_eq!(o[0].count, 4, "{what}");
        assert_eq!(o[0].p["orders"], serde_json::json!([["bid", "ask"]]), "{what}");
    }
    let _ = plan;
}

/// Two year-like columns, one at most the other but for a few rows in a
/// hundred: worth checking, not called a likely error.
#[test]
fn a_rule_with_a_few_exceptions_is_worth_checking_only() {
    let mut r = Rng(17);
    let n = 20_000;
    let fyear: Vec<f64> = (0..n).map(|_| 1990.0 + (r.next() * 30.0).floor()).collect();
    let year: Vec<f64> = fyear.iter().map(|&y| y + if r.next() < 0.003 { -1.0 } else if r.next() < 0.5 { 1.0 } else { 0.0 }).collect();
    let d = Data { rows: n, columns: vec![num("gvkey", "BIGINT", (0..n).map(|i| 1000.0 + i as f64).collect()), num("fyear", "DOUBLE", fyear), num("year", "DOUBLE", year)] };
    let found = issues(&d);
    assert!(found.iter().filter(|i| i.kind == "order").all(|i| i.weight < 3), "{:?}", found.iter().filter(|i| i.kind == "order").map(|i| (i.weight, i.count, &i.p)).collect::<Vec<_>>());
}

/// Values in other units are told with what they do to their column's mean.
#[test]
fn an_issue_says_how_far_its_values_move_the_mean() {
    let mut r = Rng(33);
    let (mut firm, mut month, mut size) = (vec![], vec![], vec![]);
    for k in 0..50 {
        for m in 0..100 {
            firm.push(k as f64);
            month.push(m as f64);
            let v = 10.0 + k as f64 * 0.2 + r.next();
            size.push(if k == 7 && (40..48).contains(&m) { v * 1000.0 } else { v });
        }
    }
    let d = Data { rows: size.len(), columns: vec![num("firm", "BIGINT", firm), num("month", "BIGINT", month), num("size", "DOUBLE", size)] };
    let found = issues(&d);
    let i = found.iter().find(|i| i.kind == "values" && i.reason() == Some("shift")).expect("a change of units");
    let mean = i.p["mean"].as_array().expect("the mean with and without");
    let (with, without) = (mean[0].as_f64().unwrap(), mean[1].as_f64().unwrap());
    assert!(with > without * 2.0 && (without - 15.4).abs() < 1.0, "{with} {without}");
    // Where they are: one firm, eight months.
    assert_eq!((i.p["series"].as_u64(), i.p["periods"].as_u64()), (Some(1), Some(8)));
    let sd = i.p["sd"].as_array().expect("the spread with and without");
    assert!(sd[0].as_f64().unwrap() > sd[1].as_f64().unwrap() * 10.0, "{sd:?}");
}

/// A wide file, one column per year of a growing quantity: a year that falls
/// is a trend, not a broken order. Clean, nothing likely wrong; with a code
/// for missing and a value in other units, those are found.
fn wide(faults: bool) -> Data {
    let mut r = Rng(41);
    let n = 3000;
    let mut cols = vec![num("gvkey", "BIGINT", (0..n).map(|i| 1000.0 + i as f64).collect())];
    let mut level: Vec<f64> = (0..n).map(|_| 50.0 + r.next() * 500.0).collect();
    for y in 2001..=2020 {
        for (i, l) in level.iter_mut().enumerate() {
            *l *= 1.0 + 0.05 + 0.02 * (r.next() - 0.5) * 2.0 + if i % 97 == (y as usize) % 97 { -0.1 } else { 0.0 };
        }
        let mut v = level.clone();
        if faults && y == 2010 {
            for i in [5, 900, 1800] {
                v[i] = -99.0;
            }
            v[2500] *= 1000.0;
        }
        cols.push(num(&format!("sales{y}"), "DOUBLE", v));
    }
    Data { rows: n, columns: cols }
}

#[test]
fn a_wide_file_by_year_is_not_told_of_broken_orders() {
    let clean = issues(&wide(false));
    assert!(clean.iter().all(|i| i.kind != "order" && i.weight < 3), "{:?}", clean.iter().map(|i| (i.kind, i.column.clone(), i.weight, i.count)).collect::<Vec<_>>());
    let faulty = issues(&wide(true));
    assert!(faulty.iter().any(|i| i.kind == "missing-code"), "{:?}", faulty.iter().map(|i| (i.kind, i.column.clone(), i.weight, i.count)).collect::<Vec<_>>());
    assert!(faulty.iter().all(|i| i.kind != "order"));
}

/// A month's rows stamped with the month before: that month has twice its rows, told as crowded.
fn monthly(mislabelled: bool) -> Data {
    let mut r = Rng(51);
    let (mut firm, mut month, mut size) = (vec![], vec![], vec![]);
    for k in 0..60 {
        for m in 0..50 {
            firm.push(k as f64);
            month.push(if mislabelled && m == 31 { 30.0 } else { m as f64 });
            size.push(10.0 + k as f64 + r.next());
        }
    }
    Data { rows: size.len(), columns: vec![num("permno", "BIGINT", firm), num("month", "BIGINT", month), num("size", "DOUBLE", size)] }
}

#[test]
fn a_period_with_twice_its_rows_is_told() {
    let found = issues(&monthly(true));
    let c: Vec<_> = found.iter().filter(|i| i.kind == "crowded-periods").collect();
    assert_eq!(c.len(), 1, "{:?}", found.iter().map(|i| (i.kind, i.column.clone(), i.count)).collect::<Vec<_>>());
    assert_eq!(c[0].count, 60);
    assert_eq!(c[0].p["periods"][0][0], 30.0);
    assert!(issues(&monthly(false)).iter().all(|i| i.kind != "crowded-periods"));
}

/// Yearly to 1999, quarterly from 2000: told with the date it changes.
#[test]
fn a_change_of_frequency_is_told_with_its_date() {
    use frds_pro_engine::checks::days_from_civil;
    let mut r = Rng(61);
    let mut dates: Vec<f64> = (1980..2000).map(|y| days_from_civil(y, 12, 31) as f64).collect();
    for y in 2000..2011 {
        for m in [3, 6, 9, 12] {
            dates.push(days_from_civil(y, m, if m == 6 || m == 9 { 30 } else { 31 }) as f64);
        }
    }
    let v: Vec<f64> = dates.iter().map(|_| 100.0 + r.next() * 10.0).collect();
    let d = Data { rows: v.len(), columns: vec![num("datadate", "DATE", dates.clone()), num("sales", "DOUBLE", v)] };
    let found = issues(&d);
    let f = found.iter().find(|i| i.kind == "frequency-change").expect("a change of frequency");
    assert_eq!((f.p["before"].as_str(), f.p["after"].as_str(), f.p["from"].as_f64()), (Some("year"), Some("quarter"), Some(days_from_civil(2000, 3, 31) as f64)));
    // All yearly: nothing to tell.
    let d = Data { rows: 20, columns: vec![num("datadate", "DATE", dates[..20].to_vec()), num("sales", "DOUBLE", vec![1.0; 20])] };
    assert!(issues(&d).iter().all(|i| i.kind != "frequency-change"));
}

/// One firm's rows in reverse: told for context, as lags need rows in time order.
#[test]
fn rows_out_of_time_order_are_told() {
    let mut d = monthly(false);
    if let Values::Numbers(m) = &mut d.columns[1].values {
        m[100..150].reverse();
    }
    let found = issues(&d);
    let o = found.iter().find(|i| i.kind == "out-of-order").expect("out of order");
    assert_eq!((o.count, o.weight), (49, 1));
    let s = Settings { options: Options { within: vec!["permno".into()], time: Some("month".into()), level: Some(Level::Balanced), ..Default::default() }, exclude: vec![], sampled: false, whole_rows: true, off: vec![] };
    let (_, e) = streamed(&d, &s);
    assert_eq!(e.issues.iter().find(|i| i.kind == "out-of-order").map(|i| i.count), Some(49));
    assert!(issues(&monthly(false)).iter().all(|i| i.kind != "out-of-order"));
}

/// Firms' segments by year: the segment's own number is nested under the firm, and each
/// segment is a series of its own.
#[test]
fn segments_nested_under_firms_are_series_of_their_own() {
    let mut r = Rng(7);
    let (mut gv, mut seg, mut yr, mut sales) = (vec![], vec![], vec![], vec![]);
    for f in 0..300 {
        for s in 0..1 + f % 4 {
            let base = 10.0 + r.next() * 1000.0;
            for y in 2000..2015 {
                gv.push(1000.0 + f as f64);
                seg.push(s as f64 + 1.0);
                yr.push(y as f64);
                sales.push(base * (1.0 + 0.05 * (y - 2000) as f64) * (1.0 + 0.1 * (r.next() - 0.5)));
            }
        }
    }
    let d = Data { rows: sales.len(), columns: vec![num("gvkey", "BIGINT", gv), num("sid", "BIGINT", seg), num("fyear", "BIGINT", yr), num("sales", "DOUBLE", sales)] };
    let plan = plan_of(&d);
    assert_eq!((plan.shape.kind, plan.shape.within.clone()), (frds_pro_engine::plan::Kind::Panel, vec!["gvkey".to_string(), "sid".to_string()]));
    assert!(issues(&d).iter().all(|i| i.weight < 3));
}

/// Trades by symbol, many in one second: the symbol stands for the entity, no key is
/// claimed, and trades alike at one moment are worth checking, not called errors, at
/// once or over every row of a file sorted by time.
#[test]
fn trades_alike_at_one_moment_are_not_called_errors() {
    let mut r = Rng(7);
    let (mut ts, mut tk, mut px, mut sz) = (vec![], vec![], vec![], vec![]);
    let mut t = 1.7e9;
    let mut p = [50.0; 20];
    for _ in 0..40_000 {
        t += (r.next() * 3.0).floor();
        let k = (r.next() * 20.0) as usize;
        p[k] *= 1.0 + 0.0005 * (r.next() - 0.5);
        ts.push(t);
        tk.push(Some(format!("T{k:02}")));
        px.push((p[k] * 100.0).round() / 100.0);
        sz.push((100.0 * (1.0 / (r.next() + 0.01)).floor()).min(100_000.0));
    }
    let d = Data { rows: ts.len(), columns: vec![num("time", "TIMESTAMP", ts), text("symbol", tk), num("price", "DOUBLE", px), num("size", "DOUBLE", sz)] };
    let plan = plan_of(&d);
    assert_eq!(plan.shape.entity.as_deref(), Some("symbol"));
    let s = Settings::guessed(&plan);
    let (whole, e) = streamed(&d, &s);
    for (what, x) in [("at once", &whole), ("every row", &e)] {
        let said: Vec<_> = x.issues.iter().map(|i| (i.kind, i.weight, i.count)).collect();
        assert!(x.issues.iter().all(|i| i.weight < 3 && i.kind != "repeated-keys"), "{what}: {said:?}");
        assert!(x.issues.iter().any(|i| i.kind == "repeated-rows"), "{what}: {said:?}");
    }
}

/// A region × year panel: the region, a category, is the entity of a panel, not of events.
/// A survey with respondents by number and an interview date: not grouped by occupation,
/// and not told its rows are out of date order.
#[test]
fn a_category_stands_for_the_entity_only_where_nothing_else_identifies() {
    let mut r = Rng(71);
    let regions = ["North", "South", "East", "West", "Central", "Coast", "Hills", "Plains"];
    let (mut rg, mut yr, mut gdp) = (vec![], vec![], vec![]);
    for (k, g) in regions.iter().enumerate() {
        for y in 1990..2020 {
            rg.push(Some(g.to_string()));
            yr.push(y as f64);
            gdp.push((100.0 + k as f64 * 20.0) * 1.03f64.powi(y - 1990) * (1.0 + 0.02 * (r.next() - 0.5)));
        }
    }
    let d = Data { rows: gdp.len(), columns: vec![text("region", rg), num("year", "BIGINT", yr), num("gdp", "DOUBLE", gdp)] };
    let plan = plan_of(&d);
    assert_eq!((plan.shape.kind, plan.shape.entity.as_deref()), (frds_pro_engine::plan::Kind::Panel, Some("region")));

    let occ = ["teacher", "nurse", "driver", "clerk", "engineer", "farmer", "cook"];
    let (mut id, mut dt, mut oc, mut inc) = (vec![], vec![], vec![], vec![]);
    for i in 0..3000 {
        id.push(50_000.0 + i as f64);
        dt.push(19_000.0 + (r.next() * 200.0).floor());
        oc.push(Some(occ[(r.next() * 7.0) as usize % 7].to_string()));
        inc.push(20_000.0 + r.next() * 80_000.0);
    }
    let d = Data { rows: inc.len(), columns: vec![num("resp_id", "BIGINT", id), num("interview_date", "DATE", dt), text("occupation", oc), num("income", "DOUBLE", inc)] };
    assert_eq!(plan_of(&d).shape.entity, None);
    assert!(issues(&d).iter().all(|i| i.kind != "out-of-order"));
}

/// Trades with an exchange beside the symbol: copies at a crowded moment are still worth checking only.
#[test]
fn trades_with_an_exchange_are_not_called_errors_either() {
    let mut r = Rng(7);
    let (mut ts, mut tk, mut ex, mut px) = (vec![], vec![], vec![], vec![]);
    let mut t = 1.7e9;
    for _ in 0..40_000 {
        t += (r.next() * 3.0).floor();
        let k = (r.next() * 20.0) as usize;
        ts.push(t);
        tk.push(Some(format!("T{k:02}")));
        ex.push(Some(["N", "Q", "A", "B", "C"][(r.next() * 5.0) as usize % 5].to_string()));
        px.push(50.0 + k as f64 + (r.next() * 3.0).floor() / 100.0);
    }
    let d = Data { rows: ts.len(), columns: vec![num("time", "TIMESTAMP", ts), text("symbol", tk), text("exchange", ex), num("price", "DOUBLE", px)] };
    let found = issues(&d);
    assert!(found.iter().all(|i| i.weight < 3), "{:?}", found.iter().map(|i| (i.kind, i.weight, i.count)).collect::<Vec<_>>());
}

/// The frequency check in one pass: a daily file of twenty thousand dates and a log of
/// three hundred thousand distinct seconds take moments.
#[test]
fn the_frequency_check_is_quick_on_long_files() {
    use frds_pro_engine::checks::frequency_change;
    let days: Vec<f64> = (0..20_000).map(|d| d as f64).collect();
    let secs: Vec<f64> = (0..300_000).map(|s| 1.7e9 + s as f64 * 2.0).collect();
    let t = std::time::Instant::now();
    assert!(frequency_change("date", "DATE", &days).is_none());
    assert!(frequency_change("time", "TIMESTAMP", &secs).is_none());
    assert!(t.elapsed().as_secs_f64() < 2.0, "{:?}", t.elapsed());
}

/// A firm's industry, fixed but for one row of one firm: told. A rating that moves for many
/// firms: a changing attribute, not told.
#[test]
fn an_attribute_fixed_for_each_firm_but_one_row_is_told() {
    let mut r = Rng(81);
    let (mut firm, mut month, mut sic, mut rating, mut size) = (vec![], vec![], vec![], vec![], vec![]);
    for k in 0..60 {
        for m in 0..40 {
            firm.push(10_000.0 + k as f64);
            month.push(m as f64);
            sic.push(if k == 5 && m == 17 { 9999.0 } else { 2000.0 + (k % 9) as f64 * 100.0 });
            rating.push(((k + m / 10) % 7) as f64 + 1.0);
            size.push(10.0 + k as f64 + r.next());
        }
    }
    let d = Data { rows: size.len(), columns: vec![num("permno", "BIGINT", firm), num("month", "BIGINT", month), num("siccd", "BIGINT", sic), num("rating", "BIGINT", rating), num("size", "DOUBLE", size)] };
    let found = issues(&d);
    let n: Vec<_> = found.iter().filter(|i| i.kind == "not-constant").collect();
    assert_eq!(n.len(), 1, "{:?}", found.iter().map(|i| (i.kind, i.column.clone(), i.count)).collect::<Vec<_>>());
    assert_eq!((n[0].column.as_deref(), n[0].count, n[0].p["entities"].as_u64()), (Some("siccd"), 1, Some(1)));
}

/// Assets equal to liabilities plus equity but in three rows: told; with every row adding up, nothing.
#[test]
fn a_total_that_is_not_the_sum_of_its_parts_is_told() {
    let mut r = Rng(91);
    let n = 3000;
    let liab: Vec<f64> = (0..n).map(|_| 100.0 + r.next() * 900.0).collect();
    let equity: Vec<f64> = (0..n).map(|_| 50.0 + r.next() * 500.0).collect();
    let sales: Vec<f64> = (0..n).map(|_| 80.0 + r.next() * 2000.0).collect();
    let mut assets: Vec<f64> = liab.iter().zip(&equity).map(|(a, b)| ((a + b) * 100.0).round() / 100.0).collect();
    let clean = Data { rows: n, columns: vec![num("gvkey", "BIGINT", (0..n).map(|i| 1000.0 + i as f64).collect()), num("at", "DOUBLE", assets.clone()), num("lt", "DOUBLE", liab.clone()), num("ceq", "DOUBLE", equity.clone()), num("sale", "DOUBLE", sales.clone())] };
    assert!(issues(&clean).iter().all(|i| i.kind != "total"));
    for i in [10, 1500, 2900] {
        assets[i] *= 1.3;
    }
    let d = Data { rows: n, columns: vec![num("gvkey", "BIGINT", (0..n).map(|i| 1000.0 + i as f64).collect()), num("at", "DOUBLE", assets), num("lt", "DOUBLE", liab), num("ceq", "DOUBLE", equity), num("sale", "DOUBLE", sales)] };
    let found = issues(&d);
    let t: Vec<_> = found.iter().filter(|i| i.kind == "total").collect();
    assert_eq!(t.len(), 1, "{:?}", found.iter().map(|i| (i.kind, i.column.clone(), i.count)).collect::<Vec<_>>());
    assert_eq!((t[0].column.as_deref(), t[0].count, t[0].p["parts"].clone()), (Some("at"), 3, serde_json::json!(["lt", "ceq"])));
}

/// Most firms by quarter, some by year: told with how many at each, at once and over every row.
#[test]
fn firms_at_different_frequencies_are_told() {
    use frds_pro_engine::checks::days_from_civil;
    let make = |yearly: usize| {
        let mut r = Rng(101);
        let (mut firm, mut date, mut v) = (vec![], vec![], vec![]);
        for k in 0..50usize {
            for y in 2000..2015 {
                let months: &[u32] = if k < yearly { &[12] } else { &[3, 6, 9, 12] };
                for &m in months {
                    firm.push(1000.0 + k as f64);
                    date.push(days_from_civil(y, m, if m == 6 || m == 9 { 30 } else { 31 }) as f64);
                    v.push(100.0 + k as f64 + r.next());
                }
            }
        }
        Data { rows: v.len(), columns: vec![num("gvkey", "BIGINT", firm), num("datadate", "DATE", date), num("sales", "DOUBLE", v)] }
    };
    let d = make(10);
    let plan = plan_of(&d);
    let s = Settings { options: Options { within: plan.shape.within.clone(), time: plan.shape.time.clone(), level: Some(Level::Balanced), ..Default::default() }, exclude: vec![], sampled: false, whole_rows: true, off: vec![] };
    let (whole, e) = streamed(&d, &s);
    for (what, x) in [("at once", &whole), ("every row", &e)] {
        let m = x.issues.iter().find(|i| i.kind == "mixed-frequencies").unwrap_or_else(|| panic!("{what}: {:?}", x.issues.iter().map(|i| i.kind).collect::<Vec<_>>()));
        assert_eq!((m.count, m.p["steps"].clone()), (10, serde_json::json!([["quarter", 40], ["year", 10]])), "{what}");
    }
    assert!(issues(&make(0)).iter().all(|i| i.kind != "mixed-frequencies"));
}

/// A panel where one rule's finding bears on another's: a size held at a cap (a bound, whose
/// values are not also told as far off), a country spelt two ways for one firm (a spelling, not
/// also an attribute that changes), and rows copied whole (copies, not also repeated keys).
fn couplings() -> Data {
    let mut r = Rng(111);
    let (mut firm, mut month, mut country, mut size) = (vec![], vec![], vec![], vec![]);
    let countries = ["Australia", "Canada", "Germany", "Japan", "Mexico"];
    for k in 0..60 {
        for m in 0..40 {
            firm.push(10_000.0 + k as f64);
            month.push(m as f64);
            let c = countries[k % 5];
            country.push(Some(if k == 4 && m < 3 { c.to_lowercase() } else { c.to_string() }));
            size.push((10.0 + k as f64 * 0.5 + r.next() * 40.0).min(47.25));
        }
    }
    for i in [100usize, 900, 1700] {
        firm.push(firm[i]);
        month.push(month[i]);
        country.push(country[i].clone());
        size.push(size[i]);
    }
    Data { rows: size.len(), columns: vec![num("permno", "BIGINT", firm), num("month", "BIGINT", month), text("country", country), num("size", "DOUBLE", size)] }
}

/// Rules do not depend on one another: with any one turned off, what is told is what was told
/// with all on, less that rule's own issues; at once, and over every row.
#[test]
fn turning_a_rule_off_removes_its_issues_and_no_others() {
    use frds_pro_engine::rules::RULES;
    let key = |i: &Issue| format!("{}|{}|{}|{}|w{}", i.kind, i.reason().unwrap_or(""), i.column.as_deref().unwrap_or(""), i.count, i.weight);
    let kind_key = |i: &Issue| if i.kind == "values" { format!("values:{}", i.reason().unwrap_or("")) } else { i.kind.to_string() };
    let files: Vec<(&str, Data)> = vec![
        ("prices", prices(Faults { swapped: true, stale: true, unpadded: true })),
        ("wide", wide(true)),
        ("months", monthly(true)),
        ("couplings", couplings()),
    ];
    let mut told_by: std::collections::HashSet<&str> = Default::default();
    for (name, d) in &files {
        let plan = plan_of(d);
        let all = Settings::guessed(&plan);
        let (whole, parts) = streamed(d, &all);
        for rule in RULES {
            let mut s = all.clone();
            s.off = vec![rule.id.to_string()];
            let (whole_off, parts_off) = streamed(d, &s);
            // A value is told once, under the reason that explains it best: with that reason's rule off it may
            // be told under another (out of line with a column it moves with, and far off too). So other rules'
            // issues are the same exactly, and values under other reasons are the same or more.
            let value_rule = rule.kinds.iter().any(|k| k.starts_with("values:"));
            for (path, on, off) in [("at once", &whole, &whole_off), ("every row", &parts, &parts_off)] {
                let others = |e: &frds_pro_engine::Examined| {
                    let mut v: Vec<String> = e.issues.iter().filter(|i| !rule.kinds.contains(&kind_key(i).as_str()) && !(value_rule && i.kind == "values")).map(key).collect();
                    v.sort();
                    v
                };
                assert_eq!(others(off), others(on), "{name}, {path}, without {}", rule.id);
                assert!(off.issues.iter().all(|i| !rule.kinds.contains(&kind_key(i).as_str())), "{name}, {path}: {} still told", rule.id);
                if value_rule {
                    let count = |e: &frds_pro_engine::Examined| e.issues.iter().filter(|i| i.kind == "values" && !rule.kinds.contains(&kind_key(i).as_str())).map(|i| i.count).sum::<usize>();
                    assert!(count(off) >= count(on), "{name}, {path}, without {}: values lost", rule.id);
                }
                assert!(off.ran.iter().any(|r| r.id == rule.id && r.state == "off"), "{name}: {} not reported off", rule.id);
                // Where findings gather is counted without the findings left out.
                assert_eq!(off.analysis.by_column.iter().map(|c| c.values).sum::<usize>(), off.analysis.values_total, "{name}, {path}, without {}", rule.id);
                // The orders kept are part of what the orders rule tells.
                assert!(rule.id != "orders" || off.orders.is_empty(), "{name}, {path}: orders told with the rule off");
            }
            if whole.issues.iter().any(|i| rule.kinds.contains(&kind_key(i).as_str())) {
                told_by.insert(rule.id);
            }
        }
    }
    // The files between them exercise most rules, so the test is of something.
    assert!(told_by.len() >= 9, "{told_by:?}");
}

/// After every row, each rule is said to have run, or not, by what the pass had: not by the
/// rows read first. Read in blocks, those rows give no pattern over time, but the pass sees
/// every row in order; and where each firm's rows are spread through the file, the pass
/// cannot follow a series, and says so.
#[test]
fn after_every_row_rules_are_judged_by_what_the_pass_had() {
    use frds_pro_engine::rules::Unmet;
    let state = |e: &frds_pro_engine::Examined, id: &str| e.ran.iter().find(|r| r.id == id).map(|r| (r.state, r.unmet)).unwrap();
    let d = prices(Faults { stale: true, ..Default::default() });
    let mut s = Settings::guessed(&plan_of(&d));
    s.sampled = true;
    let (read, every) = streamed(&d, &s);
    for id in ["carried-forward", "frequency", "time-order", "spikes"] {
        assert_eq!(state(&every, id), ("ran", None), "{id}");
    }
    assert_eq!(state(&read, "carried-forward"), ("skipped", Some(Unmet::RowsReadInBlocks)));
    assert_eq!(state(&every, "level-shifts"), ("skipped", Some(Unmet::RowsReadInBlocks)));
    assert!(every.issues.iter().any(|i| i.kind == "carried-forward"));

    // The same rows sorted by day: each firm's rows spread through the file.
    let mut order: Vec<usize> = (0..d.rows).collect();
    let day = d.columns[1].numbers().unwrap().to_vec();
    order.sort_by(|&a, &b| day[a].total_cmp(&day[b]).then(a.cmp(&b)));
    let by_day = Data {
        rows: d.rows,
        columns: d
            .columns
            .iter()
            .map(|c| match &c.values {
                Values::Numbers(v) => num(&c.name, &c.dtype, order.iter().map(|&i| v[i]).collect()),
                Values::Texts(t) => text(&c.name, order.iter().map(|&i| t[i].clone()).collect()),
                Values::Codes(_) => unreachable!(),
            })
            .collect(),
    };
    let (_, every) = streamed(&by_day, &s);
    for id in ["spikes", "carried-forward", "time-order"] {
        assert_eq!(state(&every, id), ("skipped", Some(Unmet::SeriesSpread)), "{id}");
    }
    assert_eq!(state(&every, "frequency"), ("ran", None));
}

/// A measure cut off at a ceiling far above the rest: forty rows hold it exactly.
fn capped() -> Data {
    let mut r = Rng(77);
    let (mut id, mut x, mut y) = (vec![], vec![], vec![]);
    for i in 0..4000 {
        id.push(i as f64);
        x.push(if i % 100 == 7 { 2500.0 } else { 50.0 + (r.next() - 0.5) * 20.0 + r.next() * r.next() * 5.0 });
        y.push(r.next() * 1000.0);
    }
    Data { rows: x.len(), columns: vec![num("id", "BIGINT", id), num("x", "DOUBLE", x), num("y", "DOUBLE", y)] }
}

/// Values held at a bound are told as that, and not as far off too: with the bounds rule off
/// they are still not called far off (so the rule's being off changes no other rule's issues),
/// and with both off nothing is told of them. At once and over every row alike.
#[test]
fn values_at_a_bound_are_not_far_off_whichever_of_the_two_rules_is_on() {
    let d = capped();
    let plan = plan_of(&d);
    let told = |off: &[&str]| {
        let mut s = Settings::guessed(&plan);
        s.off = off.iter().map(|x| x.to_string()).collect();
        let (whole, parts) = streamed(&d, &s);
        let of = |e: &frds_pro_engine::Examined| e.issues.iter().filter(|i| i.column.as_deref() == Some("x")).map(|i| format!("{} {} {}", i.kind, i.reason().unwrap_or(""), i.count)).collect::<Vec<_>>();
        assert_eq!(of(&whole), of(&parts), "at once and over every row, without {off:?}");
        of(&parts)
    };
    assert_eq!(told(&[]), ["at-bound  40"]);
    assert_eq!(told(&["far"]), ["at-bound  40"]);
    assert!(told(&["bounds"]).is_empty());
    assert!(told(&["bounds", "far"]).is_empty());
}

/// A rating's notches are values of their own, however rare one is beside the others: nothing offers to make
/// `CCC-` a `CCC`, nor `BBB-` a `BBB`.
#[test]
fn a_ratings_notches_are_not_one_value_misspelt() {
    let mut v: Vec<Option<String>> = Vec::new();
    for (rating, k) in [("AAA", 300), ("AA+", 300), ("AA", 400), ("AA-", 400), ("BBB+", 500), ("BBB", 900), ("BBB-", 700), ("CCC+", 2), ("CCC", 200), ("CCC-", 2)] {
        v.extend(std::iter::repeat_n(Some(rating.to_string()), k));
    }
    let n = v.len();
    let d = Data { rows: n, columns: vec![num("id", "BIGINT", (0..n).map(|i| i as f64).collect()), text("rating", v)] };
    let found: Vec<_> = issues(&d).into_iter().filter(|i| i.column.as_deref() == Some("rating") && matches!(i.kind, "text-variants" | "misspelt")).map(|i| i.kind).collect();
    assert!(found.is_empty(), "{found:?}");
}
