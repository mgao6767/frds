//! One code for missing used across a survey's questions is told once, with
//! the questions it is in.

use frds_pro_engine::analyse::Options;
use frds_pro_engine::plan::{Column, Data, Values};
use frds_pro_engine::{examine_all, plan_of, Level, Settings};

#[test]
fn one_code_in_several_columns_is_one_issue() {
    let rows = 3000;
    let mut columns = vec![Column { name: "resp_id".into(), dtype: "BIGINT".into(), values: Values::Numbers((0..rows).map(|i| 100_000.0 + i as f64).collect()) }];
    for q in 1..=4 {
        let v: Vec<f64> = (0..rows).map(|i| if (i * 7 + q * 13) % 97 == 0 { -99.0 } else { (1 + (i * 31 + q * 5) % 5) as f64 }).collect();
        columns.push(Column { name: format!("q{q}"), dtype: "BIGINT".into(), values: Values::Numbers(v) });
    }
    let d = Data { rows, columns };
    let plan = plan_of(&d);
    let settings = Settings { options: Options { level: Some(Level::Balanced), pairs: true, ..Default::default() }, exclude: vec![], sampled: false, whole_rows: true, off: vec![] };
    let e = examine_all(&d, &plan, &settings);
    let codes: Vec<_> = e.issues.iter().filter(|i| i.kind == "missing-code").collect();
    assert_eq!(codes.len(), 1, "{:?}", e.issues.iter().map(|i| (i.kind, i.column.clone(), i.count)).collect::<Vec<_>>());
    let cols = codes[0].p["columns"].as_array().map_or(0, |a| a.len());
    assert_eq!(cols, 4);
    assert_eq!(codes[0].count, (0..4usize).map(|q| (0..rows).filter(|i| (i * 7 + (q + 1) * 13) % 97 == 0).count()).sum::<usize>());
}
