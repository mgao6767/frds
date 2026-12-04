//! What the tests share: data that is the same on every run, columns made in
//! a line, and a file checked at once beside the same file checked in chunks.
#![allow(dead_code)]

use std::sync::Arc;

use frds_pro_engine::checks::Issue;
use frds_pro_engine::examine::times_of;
use frds_pro_engine::plan::{Column, Data, Values};
use frds_pro_engine::stream::{calibrate_from, Stream};
use frds_pro_engine::{examine_all, plan_of, Examined, Level, Settings};

/// mulberry32, so the data are the same on every run.
pub struct Rng(pub u32);

impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6D2B79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

pub fn num(name: &str, dtype: &str, v: Vec<f64>) -> Column {
    Column { name: name.into(), dtype: dtype.into(), values: Values::Numbers(v) }
}

pub fn text(name: &str, v: Vec<Option<String>>) -> Column {
    Column { name: name.into(), dtype: "VARCHAR".into(), values: Values::Texts(v) }
}

/// The data checked at once, with the settings it suggests itself.
pub fn examined(d: &Data) -> Examined {
    let plan = plan_of(d);
    examine_all(d, &plan, &Settings::guessed(&plan))
}

pub fn issues(d: &Data) -> Vec<Issue> {
    examined(d).issues
}

/// The data checked at once, and checked as the app checks every row of a
/// large file: `chunk` rows at a time on `threads` threads, starting from the
/// calibration the check at once settled. Returns both, and how many entities
/// were longer than a batch of `most_rows`.
pub fn streamed(d: &Data, s: &Settings, chunk: usize, threads: usize, most_rows: usize) -> (Examined, Examined, usize) {
    let plan = plan_of(d);
    let whole = examine_all(d, &plan, s);
    let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap());
    let mut st = Stream::new(plan.clone(), s.clone(), calibrate_from(d, &plan, s, Some(whole.calib.clone())).with_orders(&whole), most_rows, threads * 2, Some(pool));
    let mut a = 0;
    while a < d.rows {
        let b = (a + chunk).min(d.rows);
        st.add(d.columns.iter().map(|c| c.slice(a, b)).collect(), vec![]);
        a = b;
    }
    st.flush();
    let parts = st.result(&whole, Level::Balanced, &|r| r, &times_of(&plan));
    (whole, parts, st.split)
}
