//! Checking a file a chunk at a time finds what checking it whole finds,
//! whatever the size of the chunks or the number of threads.

use std::io::Read;

use frds_pro_engine::analyse::Options;
use frds_pro_engine::examine::times_of;
use frds_pro_engine::plan::{Column, Data, Values};
use frds_pro_engine::stream::{calibrate_from, Stream};
use frds_pro_engine::{examine_all, plan_of, Examined, Level, Plan, Settings};

fn crsp() -> Data {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle/crsp-planted.json.gz");
    let mut s = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_string(&mut s).unwrap();
    let f: serde_json::Value = serde_json::from_str(&s).unwrap();
    let columns = f["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let values = match c.get("numbers").filter(|v| !v.is_null()) {
                Some(n) => Values::Numbers(n.as_array().unwrap().iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect()),
                None => Values::Texts(c["texts"].as_array().unwrap().iter().map(|x| x.as_str().map(str::to_string)).collect()),
            };
            Column { name: c["name"].as_str().unwrap().into(), dtype: c["dtype"].as_str().unwrap().into(), values }
        })
        .collect();
    Data { rows: f["rows"].as_u64().unwrap() as usize, columns }
}

fn settings(plan: &Plan) -> Settings {
    let s = &plan.shape;
    Settings {
        options: Options { within: s.within.clone(), time: s.time.clone(), level: Some(Level::Balanced), pairs: true, ..Default::default() },
        exclude: vec![],
        sampled: false,
        whole_rows: true,
    }
}

fn streamed(d: &Data, chunk: usize, threads: usize, most_rows: usize) -> (Examined, usize) {
    let plan = plan_of(d);
    let s = settings(&plan);
    let whole = examine_all(d, &plan, &s);
    let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap());
    {
        // As the app does: from the calibration the whole check settled.
        let mut st = Stream::new(plan.clone(), s.clone(), calibrate_from(d, &plan, &s, Some(whole.calib.clone())), most_rows, threads * 2, Some(pool));
        let mut a = 0;
        while a < d.rows {
            let b = (a + chunk).min(d.rows);
            let cols = d
                .columns
                .iter()
                .map(|c| Column {
                    name: c.name.clone(),
                    dtype: c.dtype.clone(),
                    values: match &c.values {
                        Values::Numbers(v) => Values::Numbers(v[a..b].to_vec()),
                        Values::Texts(t) => Values::Texts(t[a..b].to_vec()),
                        Values::Codes(c) => Values::Codes(c[a..b].to_vec()),
                    },
                })
                .collect();
            st.add(cols, vec![]);
            a = b;
        }
        st.flush();
        (st.result(&whole, Level::Balanced, &|r| r, &times_of(&plan)), st.split)
    }
}

fn said(e: &Examined) -> Vec<String> {
    e.issues
        .iter()
        .filter(|i| i.p.get("scope").is_none())
        .map(|i| format!("{}|{}|{}|{}", i.kind, i.column.as_deref().unwrap_or(""), i.reason().unwrap_or(""), i.count))
        .collect()
}

#[test]
fn a_file_sorted_by_entity_checked_in_chunks_gives_what_checking_it_whole_gives() {
    let d = crsp();
    let plan = plan_of(&d);
    let whole = examine_all(&d, &plan, &settings(&plan));
    let (parts, split) = streamed(&d, 1700, 4, 100_000);
    assert_eq!(split, 0);
    let from_sample = ["rows", "gaps", "thin-periods", "missing-stretch", "level-shift", "identical"];
    let mut expected: Vec<String> = said(&whole).into_iter().filter(|x| !from_sample.iter().any(|k| x.starts_with(&format!("{k}|"))) && !x.contains("|pair|")).collect();
    let mut got = said(&parts);
    expected.sort();
    got.sort();
    assert_eq!(got, expected);
}

#[test]
fn the_size_of_the_chunks_and_the_number_of_threads_change_nothing() {
    let d = crsp();
    let rows = |e: &Examined| e.analysis.values.iter().map(|f| format!("{}|{}|{:.9}", f.finding.row, f.finding.column, f.finding.score)).collect::<Vec<_>>();
    let (a, _) = streamed(&d, 1300, 1, 100_000);
    let (b, _) = streamed(&d, 5100, 8, 100_000);
    assert_eq!(said(&a), said(&b));
    assert_eq!(rows(&a), rows(&b));
}

#[test]
fn an_entity_longer_than_a_batch_is_judged_in_parts_and_counted() {
    let d = crsp();
    let (_, split) = streamed(&d, 40, 2, 50);
    assert!(split > 0);
}

/// Several contracts under each ticker, by tier and tenor, with one stretch in
/// other units: the grouping is the ticker with its terms, and a file checked
/// in chunks says what it says whole.
fn contracts() -> Data {
    let (mut name, mut tier, mut tenor, mut day, mut spread) = (vec![], vec![], vec![], vec![], vec![]);
    for n in 0..150 {
        for d in 0..60 {
            for (t, level) in [("SNR", 1.0), ("SUB", 12.0)] {
                for (k, tn) in ["1Y", "5Y", "10Y"].iter().enumerate() {
                    name.push(Some(format!("N{n:03}")));
                    tier.push(Some(t.to_string()));
                    tenor.push(Some(tn.to_string()));
                    day.push(18000.0 + d as f64);
                    let mut v = (1.0 + (n % 5) as f64) * level * (1.0 + 0.3 * k as f64) * (1.0 + (((n * 31 + d * 17 + k * 7) % 11) as f64 - 5.0) / 100.0);
                    if n == 9 && t == "SNR" && *tn == "5Y" && (30..38).contains(&d) {
                        v *= 100.0;
                    }
                    spread.push(v);
                }
            }
        }
    }
    let text = |name: &str, v: Vec<Option<String>>| Column { name: name.into(), dtype: "VARCHAR".into(), values: Values::Texts(v) };
    Data {
        rows: spread.len(),
        columns: vec![
            text("ticker", name),
            text("tier", tier),
            text("tenor", tenor),
            Column { name: "day".into(), dtype: "DATE".into(), values: Values::Numbers(day) },
            Column { name: "spread".into(), dtype: "DOUBLE".into(), values: Values::Numbers(spread) },
        ],
    }
}

#[test]
fn contracts_checked_in_chunks_give_what_checking_them_whole_gives() {
    let d = contracts();
    let plan = plan_of(&d);
    assert_eq!(plan.shape.within.len(), 3, "{:?}", plan.shape.within);
    let whole = examine_all(&d, &plan, &settings(&plan));
    let (parts, split) = streamed(&d, 700, 4, 100_000);
    assert_eq!(split, 0);
    let from_sample = ["rows", "gaps", "thin-periods", "missing-stretch", "level-shift", "identical"];
    let mut expected: Vec<String> = said(&whole).into_iter().filter(|x| !from_sample.iter().any(|k| x.starts_with(&format!("{k}|"))) && !x.contains("|pair|")).collect();
    let mut got = said(&parts);
    expected.sort();
    got.sort();
    assert_eq!(got, expected);
    assert!(got.iter().any(|x| x == "values|spread|shift|8"), "{got:?}");
}

#[test]
fn where_findings_gather_is_told_by_series_after_every_row_too() {
    let d = contracts();
    let plan = plan_of(&d);
    let whole = examine_all(&d, &plan, &settings(&plan));
    let (parts, _) = streamed(&d, 700, 4, 100_000);
    let top = |e: &Examined| e.analysis.by_group.first().map(|g| (g.label.clone(), g.rows));
    assert!(top(&parts).is_some(), "no series after every row");
    assert_eq!(top(&parts), top(&whole));
    let f = parts.analysis.values.iter().find(|f| f.group >= 0).unwrap();
    assert_eq!(parts.analysis.group_labels.get(&f.group).map(String::as_str), top(&whole).as_ref().map(|t| t.0.as_str()));
}

#[test]
fn what_the_file_is_is_counted_over_every_row() {
    let d = contracts();
    let plan = plan_of(&d);
    let s = settings(&plan);
    let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap());
    let mut st = Stream::new(plan.clone(), s.clone(), calibrate_from(&d, &plan, &s, None), 100_000, 6, Some(pool));
    let mut a = 0;
    while a < d.rows {
        let b = (a + 500).min(d.rows);
        let cols = d
            .columns
            .iter()
            .map(|c| Column {
                name: c.name.clone(),
                dtype: c.dtype.clone(),
                values: match &c.values {
                    Values::Numbers(v) => Values::Numbers(v[a..b].to_vec()),
                    Values::Texts(t) => Values::Texts(t[a..b].to_vec()),
                    Values::Codes(c) => Values::Codes(c[a..b].to_vec()),
                },
            })
            .collect();
        st.add(cols, vec![]);
        a = b;
    }
    st.flush();
    let shape = st.shape(&plan.shape);
    assert_eq!((shape.rows, shape.entities, shape.periods, shape.balanced), (d.rows, 150, 60, Some(1.0)));
}

/// With some columns not read, rows equal in the others are not called copies:
/// in a file sorted by entity, and in one whose rows are spread.
#[test]
fn rows_are_not_called_copies_when_some_columns_are_not_read() {
    for spread in [false, true] {
        let mut d = contracts();
        // Row 10 again, beside it (a file sorted by entity keeps an entity's rows together), and, for the spread file, the rows by day.
        let mut order: Vec<usize> = (0..d.rows).collect();
        order.insert(11, 10);
        if spread {
            let day = d.columns[3].numbers().unwrap().to_vec();
            order.sort_by(|&a, &b| day[a].total_cmp(&day[b]).then(a.cmp(&b)));
        }
        for c in d.columns.iter_mut() {
            c.values = match &c.values {
                Values::Numbers(v) => Values::Numbers(order.iter().map(|&i| v[i]).collect()),
                Values::Texts(t) => Values::Texts(order.iter().map(|&i| t[i].clone()).collect()),
                Values::Codes(x) => Values::Codes(order.iter().map(|&i| x[i]).collect()),
            };
        }
        d.rows = order.len();
        let plan = plan_of(&d);
        let copies = |whole_rows: bool| {
            let mut s = settings(&plan);
            s.whole_rows = whole_rows;
            let pool = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap());
            let mut st = Stream::new(plan.clone(), s.clone(), calibrate_from(&d, &plan, &s, None), 100_000, 4, Some(pool));
            let mut a = 0;
            while a < d.rows {
                let b = (a + 900).min(d.rows);
                let cols = d
                    .columns
                    .iter()
                    .map(|c| Column {
                        name: c.name.clone(),
                        dtype: c.dtype.clone(),
                        values: match &c.values {
                            Values::Numbers(v) => Values::Numbers(v[a..b].to_vec()),
                            Values::Texts(t) => Values::Texts(t[a..b].to_vec()),
                            Values::Codes(c) => Values::Codes(c[a..b].to_vec()),
                        },
                    })
                    .collect();
                st.add(cols, vec![]);
                a = b;
            }
            st.flush();
            let whole = examine_all(&d, &plan, &s);
            st.result(&whole, Level::Balanced, &|r| r, &times_of(&plan)).issues.iter().filter(|i| i.kind == "repeated-rows").count()
        };
        assert_eq!(copies(true), 1, "spread {spread}: the copy found when every column is read");
        assert_eq!(copies(false), 0, "spread {spread}: no copies claimed when some are not read");
    }
}
