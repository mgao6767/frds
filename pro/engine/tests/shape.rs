//! What a file is taken to be, where it carries more than one of what could be
//! its time or its entity: as research databases' files do.

mod common;

use common::{num, Rng};
use frds_pro_engine::plan::{Data, Frequency, Kind};
use frds_pro_engine::plan_of;

const DAY: f64 = 1.0;

/// Month ends of 200 securities over 60 months, with the day each last traded (a few days
/// before the month's end, any day) and the month before (missing in each one's first month).
fn monthly() -> Data {
    let mut r = Rng(5);
    let (mut id, mut date, mut traded, mut before, mut ret) = (vec![], vec![], vec![], vec![], vec![]);
    for k in 0..200 {
        for m in 0..60 {
            let end = 18_000.0 + m as f64 * 30.4 * DAY;
            id.push(10_000.0 + k as f64);
            date.push(end.round());
            traded.push((end - (r.next() * 4.0).floor()).round());
            before.push(if m == 0 { f64::NAN } else { (end - 30.4).round() });
            ret.push(r.next() * 0.1 - 0.05);
        }
    }
    Data {
        rows: id.len(),
        columns: vec![num("permno", "BIGINT", id), num("date", "DATE", date), num("lasttrade", "DATE", traded), num("prevdate", "DATE", before), num("ret", "DOUBLE", ret)],
    }
}

/// The time is the date each row is of: not the day of a last trade, which has more distinct
/// values, nor the month before, which is missing in each security's first month.
#[test]
fn of_several_dates_the_time_is_the_one_each_row_is_of() {
    let s = plan_of(&monthly()).shape;
    assert_eq!(s.time.as_deref(), Some("date"));
    assert_eq!(s.entity.as_deref(), Some("permno"));
    assert_eq!(s.frequency, Some(Frequency::Month));
    assert_eq!(s.kind, Kind::Panel);
}

/// Daily returns of funds, each fund's days in order: they step by the day, though rows a
/// few apart would step by the week. A fund's number is its identifier, though not named "id".
#[test]
fn funds_by_their_number_step_by_the_day() {
    let (mut fund, mut day, mut ret) = (vec![], vec![], vec![]);
    let mut r = Rng(9);
    for k in 0..300 {
        for d in 0..400 {
            // Weekdays only.
            if d % 7 >= 5 {
                continue;
            }
            fund.push(5_000.0 + k as f64);
            day.push(15_000.0 + d as f64);
            ret.push(r.next() * 0.02 - 0.01);
        }
    }
    let d = Data { rows: fund.len(), columns: vec![num("crsp_fundno", "BIGINT", fund), num("caldt", "DATE", day), num("dret", "DOUBLE", ret)] };
    let s = plan_of(&d).shape;
    assert_eq!(s.entity.as_deref(), Some("crsp_fundno"));
    assert_eq!(s.time.as_deref(), Some("caldt"));
    assert_eq!(s.frequency, Some(Frequency::Day));
}

/// Firms by their database key, beside a filer's number that many lack: the key is the entity.
#[test]
fn the_entity_is_the_identifier_every_row_has() {
    let (mut gvkey, mut cik, mut year, mut at) = (vec![], vec![], vec![], vec![]);
    let mut r = Rng(3);
    for k in 0..400 {
        for y in 0..20 {
            gvkey.push(1_000.0 + k as f64);
            cik.push(if k % 3 == 0 { f64::NAN } else { 800_000.0 + k as f64 });
            year.push(2000.0 + y as f64);
            at.push(r.next() * 1000.0);
        }
    }
    let d = Data { rows: gvkey.len(), columns: vec![num("gvkey", "BIGINT", gvkey), num("cik", "BIGINT", cik), num("fyear", "BIGINT", year), num("at", "DOUBLE", at)] };
    assert_eq!(plan_of(&d).shape.entity.as_deref(), Some("gvkey"));
}
