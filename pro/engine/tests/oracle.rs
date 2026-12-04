//! The Rust engine says what was settled on the bench datasets (tests/oracle):
//! first what the TypeScript engine said (pro/bench/oracle.ts, before that
//! engine went), then each deliberate change, read and rewritten with
//! FRDS_ORACLE_WRITE=1 (columns standing out on the same rows told together).

use std::io::Read;

use frds_pro_engine::analyse::Options;
use frds_pro_engine::plan::{Column, Data, Values};
use frds_pro_engine::{examine_all, plan_of, Level, Settings};
use serde_json::Value;

fn load(path: &std::path::Path) -> Value {
    let mut s = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_string(&mut s).unwrap();
    serde_json::from_str(&s).unwrap()
}

fn data(f: &Value) -> Data {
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

fn said(issues: &Value) -> Vec<String> {
    issues
        .as_array()
        .unwrap()
        .iter()
        .map(|i| format!("{}|{}|{}|{}|w{}", i["kind"].as_str().unwrap(), i["column"].as_str().unwrap_or(""), i["reason"].as_str().unwrap_or(""), i["count"], i["weight"]))
        .collect()
}

#[test]
fn says_what_the_typescript_engine_said() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/oracle");
    let mut failed = Vec::new();
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    for path in names {
        let f = load(&path);
        let name = f["name"].as_str().unwrap().to_string();
        let d = data(&f);
        let plan = plan_of(&d);
        let expected = &f["expected"];
        let roles: serde_json::Map<String, Value> = plan.roles.iter().map(|r| (r.name.clone(), serde_json::to_value(r.role).unwrap())).collect();
        if Value::Object(roles) != expected["roles"] {
            failed.push(format!("{name}: roles differ"));
        }
        let shape = serde_json::to_value(&plan.shape).unwrap();
        for k in ["kind", "entity", "time", "frequency", "key"] {
            if shape[k] != expected["shape"][k] {
                failed.push(format!("{name}: shape.{k} {} vs {}", shape[k], expected["shape"][k]));
            }
        }
        let s = plan.shape.clone();
        let settings = Settings {
            options: Options { within: s.within.clone(), time: s.time.clone(), level: Some(Level::Balanced), pairs: true, ..Default::default() },
            exclude: vec![],
            sampled: false,
            whole_rows: true,
            off: vec![],
        };
        let t = std::time::Instant::now();
        let e = examine_all(&d, &plan, &settings);
        let ms = t.elapsed().as_millis();
        let ours: Vec<String> = e
            .issues
            .iter()
            .map(|i| format!("{}|{}|{}|{}|w{}", i.kind, i.column.as_deref().unwrap_or(""), i.reason().unwrap_or(""), i.count, i.weight))
            .collect();
        let theirs = said(&expected["issues"]);
        if ours != theirs && std::env::var("FRDS_ORACLE_WRITE").is_ok() {
            let mut f = f.clone();
            f["expected"]["issues"] = Value::Array(
                e.issues
                    .iter()
                    .map(|i| serde_json::json!({ "kind": i.kind, "column": i.column, "reason": i.reason(), "count": i.count, "weight": i.weight }))
                    .collect(),
            );
            let mut z = flate2::write::GzEncoder::new(std::fs::File::create(&path).unwrap(), flate2::Compression::best());
            std::io::Write::write_all(&mut z, serde_json::to_string(&f).unwrap().as_bytes()).unwrap();
            z.finish().unwrap();
            println!("{name}: rewritten");
        } else if ours != theirs {
            failed.push(format!("{name}: issues differ\n  rust: {ours:?}\n  was:  {theirs:?}"));
        }
        println!("{name}: {} rows, {} issues, {ms} ms", d.rows, ours.len());
    }
    assert!(failed.is_empty(), "\n{}", failed.join("\n"));
}
