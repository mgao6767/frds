//! Keeps confirmed links of one task as a memory pack for later tasks.
//!
//! cargo run --release --example remember -- dir links.csv packs_dir id
//!
//! `dir` holds the task's a.csv and b.csv; links.csv has a_row, b_row (the
//! links the user confirmed). Writes packs_dir/memory-<id>/ with
//! manifest.toml and memory_<id>.csv. Install it by pointing $MATCH_PACKS at
//! packs_dir: it attaches to tasks whose A or B has the same kind of key and
//! whose A has mostly the same columns as this task's.

use frds_match::{Table, Values};
use std::path::Path;

fn read(path: &Path) -> Table {
    let mut r = csv::Reader::from_path(path).expect("read the CSV");
    let headers: Vec<String> = r.headers().unwrap().iter().map(String::from).collect();
    let mut cols: Vec<Vec<Option<String>>> = vec![Vec::new(); headers.len()];
    for rec in r.records() {
        let rec = rec.unwrap();
        for (k, c) in cols.iter_mut().enumerate() {
            let v = rec.get(k).unwrap_or("").trim();
            c.push(if v.is_empty() { None } else { Some(v.to_string()) });
        }
    }
    Table { label: path.file_stem().unwrap().to_string_lossy().to_string(), columns: headers.into_iter().zip(cols).map(|(h, c)| (h, Values::Text(c))).collect() }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, links, packs, id) = (Path::new(&args[1]), &args[2], Path::new(&args[3]), &args[4]);
    let (a, b) = (read(&dir.join("a.csv")), read(&dir.join("b.csv")));
    let mut r = csv::Reader::from_path(links).unwrap();
    let pairs: Vec<(usize, usize)> = r.records().map(|x| x.unwrap()).map(|x| (x[0].trim().parse::<f64>().unwrap() as usize, x[1].trim().parse::<f64>().unwrap() as usize)).collect();
    let label = format!("memory_{id}");
    let (t, key) = match frds_match::knowledge::memory::remember(&a, &b, &pairs, &label) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let out = packs.join(format!("memory-{id}"));
    std::fs::create_dir_all(&out).unwrap();
    let mut w = csv::Writer::from_path(out.join(format!("{label}.csv"))).unwrap();
    w.write_record(t.columns.iter().map(|c| c.0.as_str())).unwrap();
    for i in 0..t.rows() {
        w.write_record(t.columns.iter().map(|c| c.1.text(i).unwrap_or_default())).unwrap();
    }
    w.flush().unwrap();
    std::fs::write(
        out.join("manifest.toml"),
        format!(
            "id = \"memory-{id}\"\nversion = \"1\"\nschema = 1\nkind = \"memory\"\nlicence = \"yours: links you confirmed\"\ndescription = \"{} confirmed names, keyed by {key}\"\nattach = [\"{key}\"]\na_columns = [{}]\ntables = [\"{label}.csv\"]\n",
            t.rows(),
            a.columns.iter().map(|c| format!("{:?}", c.0)).collect::<Vec<_>>().join(", ")
        ),
    )
    .unwrap();
    eprintln!("wrote {}: {} names keyed by {key}", out.display(), t.rows());
}
