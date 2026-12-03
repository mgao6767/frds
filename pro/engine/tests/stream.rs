//! Checking a file a chunk at a time finds what checking it whole finds,
//! whatever the size of the chunks or the number of threads.

use std::io::Read;

use frds_pro_engine::analyse::Options;
use frds_pro_engine::examine::times_of;
use frds_pro_engine::plan::{Column, Data, Values};
use frds_pro_engine::stream::{calibrate, Stream};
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
        options: Options { within: s.entity.iter().cloned().collect(), time: s.time.clone(), level: Some(Level::Balanced), pairs: true, ..Default::default() },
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
        let mut st = Stream::new(plan.clone(), s.clone(), calibrate(d, &plan, &s), most_rows, threads * 2, Some(pool));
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
