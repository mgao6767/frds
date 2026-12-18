//! A made-up server, answering from memory: for tests, and for frds's walkthroughs, which never
//! reach a real one.

use crate::{Cancel, CatalogRow, Column, Error, Result, Source};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A server shaped like a research data service (WRDS, say): `markets` with `firms` and `prices`,
/// `private` with a table the user may not read, and some two hundred libraries made up in code,
/// most of which the user may not read, a few with dozens of tables, and company and security
/// keys (`gvkey`, `permno`) in many of them.
pub struct Fake {
    cancelled: Arc<AtomicBool>,
}

impl Fake {
    pub fn new() -> Fake {
        Fake { cancelled: Arc::new(AtomicBool::new(false)) }
    }
}

impl Default for Fake {
    fn default() -> Self {
        Fake::new()
    }
}

/// The made-up tables: (schema, table, kind, rows, description, readable, columns as (name, type, description)).
type FakeTable = (&'static str, &'static str, &'static str, f64, Option<&'static str>, bool, &'static [(&'static str, &'static str, Option<&'static str>)]);

const TABLES: &[FakeTable] = &[
    (
        "markets",
        "firms",
        "table",
        3.0,
        Some("Firms and their industries"),
        true,
        &[("firm_id", "integer", None), ("name", "text", Some("Firm name")), ("industry", "text", None), ("listed", "date", None)],
    ),
    (
        "markets",
        "prices",
        "table",
        6.0,
        Some("Daily prices"),
        true,
        &[("firm_id", "integer", None), ("date", "date", Some("Trading date")), ("prc", "numeric", Some("Closing price")), ("vol", "bigint", None)],
    ),
    ("private", "salaries", "table", 10.0, None, false, &[("person", "text", None), ("pay", "numeric", None)]),
];

/// Rows of the made-up tables, as CSV.
const FIRMS: &str = "1,Acme,Manufacturing,1990-01-02\n2,\"Bolt, Inc.\",Retail,\n3,\"\",Retail,2001-07-01\n";
const PRICES: &str = "1,2020-01-02,10.5,100\n1,2020-01-03,10.75,\n2,2020-01-02,3.25,40\n2,2020-01-03,3.5,50\n3,2020-01-02,,7\n3,2020-01-03,99.125,8\n";

impl Source for Fake {
    fn version(&mut self) -> Result<String> {
        Ok("Made-up server 1.0".into())
    }

    fn catalog(&mut self, each: &mut dyn FnMut(CatalogRow)) -> Result<()> {
        for t in tables() {
            for c in &t.columns {
                each(CatalogRow {
                    schema: t.schema.clone(),
                    table: t.name.clone(),
                    kind: t.kind.into(),
                    rows: t.rows,
                    table_comment: t.comment.clone(),
                    readable: t.readable,
                    column: c.clone(),
                });
            }
        }
        Ok(())
    }

    fn describe(&mut self, sql: &str) -> Result<Vec<Column>> {
        let (_, cols) = answer(sql)?;
        Ok(cols)
    }

    fn copy_csv(&mut self, sql: &str, out: &mut dyn Write, stopped: &dyn Fn() -> bool) -> Result<()> {
        self.cancelled.store(false, Ordering::SeqCst);
        let (rows, _) = answer(sql)?;
        // `slow` in a query: rows come one a second, to be stopped part way.
        let slow = sql.contains("slow");
        for line in rows.lines() {
            if stopped() || self.cancelled.load(Ordering::SeqCst) {
                return Err(Error::Stopped);
            }
            writeln!(out, "{line}")?;
            if slow {
                std::thread::sleep(std::time::Duration::from_millis(1000));
            }
        }
        Ok(())
    }

    fn canceller(&self) -> Cancel {
        let c = self.cancelled.clone();
        Arc::new(move || c.store(true, Ordering::SeqCst))
    }
}

/// The rows and columns of a query of the made-up server: it knows its two readable tables, read
/// whole (`select * from markets.prices`), a limit kept, and its made-up libraries' tables (no
/// rows, or refused); anything else is the server's error.
fn answer(sql: &str) -> Result<(String, Vec<Column>)> {
    let q = sql.to_lowercase();
    let (rows, table) = if q.contains("markets\".\"prices") || q.contains("markets.prices") {
        (PRICES, "prices")
    } else if q.contains("markets\".\"firms") || q.contains("markets.firms") {
        (FIRMS, "firms")
    } else if q.contains("salaries") {
        return Err(Error::Server("permission denied for table salaries".into()));
    } else if let Some(t) = named(&q) {
        // One of the made-up libraries: its columns and no rows when the user may read it.
        if !t.readable {
            return Err(Error::Server(format!("permission denied for schema {}", t.schema)));
        }
        return Ok((String::new(), t.columns));
    } else {
        return Err(Error::Server(format!("syntax error at or near \"{}\"", sql.split_whitespace().next().unwrap_or(""))));
    };
    let cols = TABLES
        .iter()
        .find(|t| t.1 == table)
        .map(|t| t.6.iter().map(|(n, d, c)| Column { name: (*n).into(), dtype: (*d).into(), comment: c.map(Into::into) }).collect())
        .unwrap_or_default();
    let limit = q.split("limit").nth(1).and_then(|s| s.split_whitespace().next()).and_then(|n| n.parse::<usize>().ok());
    let rows: String = rows.lines().take(limit.unwrap_or(usize::MAX)).map(|l| format!("{l}\n")).collect();
    Ok((rows, cols))
}

/// A made-up table, with its columns.
struct Made {
    schema: String,
    name: String,
    kind: &'static str,
    rows: Option<f64>,
    comment: Option<String>,
    readable: bool,
    columns: Vec<Column>,
}

fn column(name: &str, dtype: &str, comment: Option<&str>) -> Column {
    Column { name: name.into(), dtype: dtype.into(), comment: comment.map(Into::into) }
}

/// The libraries, as research data services name theirs; each with five variants, two hundred in all.
const LIBRARIES: &[&str] = &[
    "audit", "bank", "boardex", "calcbench", "ciq", "comp", "compseg", "crsp", "dealscan", "djones", "execcomp", "ff", "fisd", "frb", "ibes",
    "iss", "kld", "lspd", "mergent", "msci", "optionm", "pitchbook", "preqin", "ravenpack", "refinitiv", "revelio", "risk", "sdc", "secsamp",
    "snl", "tass", "taq", "tfn", "trace", "trucost", "wrdsapps", "wqa", "worldscope", "zacks", "contrib",
];
const VARIANTS: &[&str] = &["", "_all", "_samp", "_global", "_hist"];

/// The libraries the user may read (the rest are refused, as on WRDS without a subscription).
const READABLE: &[&str] = &["comp", "crsp", "ff", "ibes"];

/// The tables of the libraries the user may read, by name, with those of them refused.
const COMP: &[&str] = &[
    "aco_amda", "aco_indfnta", "aco_pnfnda", "adsprate", "co_adesind", "co_afnd1", "co_afnd2", "co_ainvval", "co_amkt", "co_filedate",
    "co_hgic", "co_ifndq", "co_industry", "co_ipcd", "company", "funda", "fundq", "idx_ann", "idx_daily", "idx_index", "idx_mth",
    "names", "names_ix", "r_country", "r_currency", "r_datacode", "r_exchgcd", "sec_dprc", "sec_history", "secd", "secm", "security",
    "seg_annfund", "seg_customer", "seg_geo", "seg_product", "spind_mth", "wrds_segmerged",
];
const COMP_REFUSED: &[&str] = &["g_funda", "g_fundq", "g_secd", "g_security", "g_names"];
const CRSP: &[&str] = &[
    "ccmxpf_linktable", "dse", "dseall", "dsedelist", "dsedist", "dsenames", "dsf", "dsi", "msf", "msi", "mse", "msenames", "msedelist",
    "stocknames", "ccm_lookup", "dsix", "msix", "portnomap", "fund_names", "fund_summary", "monthly_returns", "daily_returns",
];
const CRSP_REFUSED: &[&str] = &["dsf_v2", "msf_v2", "stkdlysecuritydata"];
const FF: &[&str] = &["factors_daily", "factors_monthly", "liq_ps", "portfolios25", "fivefactors_daily", "fivefactors_monthly"];
const IBES: &[&str] = &["act_epsus", "actpsum_epsus", "det_epsus", "id", "idsum", "recddet", "recdsum", "statsum_epsus", "surpsum"];

/// Every made-up table: the three the tests know, then the libraries, schema by schema.
fn tables() -> Vec<Made> {
    let mut out: Vec<Made> = TABLES
        .iter()
        .map(|(schema, name, kind, rows, comment, readable, cols)| Made {
            schema: (*schema).into(),
            name: (*name).into(),
            kind,
            rows: Some(*rows),
            comment: comment.map(Into::into),
            readable: *readable,
            columns: cols.iter().map(|(n, d, c)| column(n, d, *c)).collect(),
        })
        .collect();
    let mut libraries: Vec<String> = LIBRARIES.iter().flat_map(|l| VARIANTS.iter().map(move |v| format!("{l}{v}"))).collect();
    libraries.sort();
    for (i, lib) in libraries.iter().enumerate() {
        let named = |readable: &[&str], refused: &[&str]| -> Vec<(String, bool)> {
            let mut t: Vec<(String, bool)> = readable.iter().map(|n| (n.to_string(), true)).chain(refused.iter().map(|n| (n.to_string(), false))).collect();
            t.sort();
            t
        };
        let list: Vec<(String, bool)> = match lib.as_str() {
            "comp" => named(COMP, COMP_REFUSED),
            "crsp" => named(CRSP, CRSP_REFUSED),
            "ff" => named(FF, &[]),
            "ibes" => named(IBES, &[]),
            // Others refused: most a few tables, every seventeenth dozens.
            _ => {
                let n = if i % 17 == 3 { 36 + i % 12 } else { 1 + (i * 7) % 11 };
                (1..=n).map(|k| (format!("{lib}_{k:03}"), false)).collect()
            }
        };
        let readable_library = READABLE.contains(&lib.as_str());
        for (k, (name, readable)) in list.into_iter().enumerate() {
            let crsp_like = lib.starts_with("crsp") || lib.starts_with("ff") || (i + k) % 3 == 0;
            let mut columns = if crsp_like {
                vec![
                    column("permno", "int4", Some("Permanent security number")),
                    column("date", "date", Some("Calendar date")),
                    column("ret", "numeric", Some("Holding period return")),
                    column("shrout", "numeric", Some("Shares outstanding, in thousands")),
                ]
            } else {
                vec![
                    column("gvkey", "varchar(6)", Some("Global company key")),
                    column("datadate", "date", Some("Data date")),
                    column("fyear", "int2", Some("Fiscal year")),
                    column("at", "numeric", Some("Assets, total")),
                    column("sale", "numeric", Some("Sales, net")),
                ]
            };
            // Wider tables now and then.
            for extra in 0..(k % 4) * 3 {
                columns.push(column(&format!("item{:02}", extra + 1), "numeric", None));
            }
            let view = (i + k) % 7 == 0;
            out.push(Made {
                schema: lib.clone(),
                rows: if view { None } else { Some(((i + 1) * (k + 3) * 7919 % 9_000_000) as f64) },
                kind: if view { "view" } else { "table" },
                comment: if readable_library || k % 3 == 0 { Some(format!("{} {}", lib.to_uppercase(), name.replace('_', " "))) } else { None },
                readable: readable && readable_library,
                name,
                columns,
            });
        }
    }
    out
}

/// The made-up library table a query names (`comp.funda`, `"comp"."funda"`), if any.
fn named(q: &str) -> Option<Made> {
    let names: Vec<String> = q
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '"'))
        .map(|w| w.replace('"', ""))
        .filter(|w| w.contains('.'))
        .collect();
    tables().into_iter().find(|t| names.iter().any(|n| *n == format!("{}.{}", t.schema, t.name)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_made_up_server_is_shaped_like_a_research_data_service() {
        let all = tables();
        let mut schemas: Vec<&str> = all.iter().map(|t| t.schema.as_str()).collect();
        schemas.dedup();
        assert_eq!(schemas.len(), 202);
        let readable: std::collections::BTreeSet<&str> = all.iter().filter(|t| t.readable).map(|t| t.schema.as_str()).collect();
        assert_eq!(readable.into_iter().collect::<Vec<_>>(), ["comp", "crsp", "ff", "ibes", "markets"]);
        assert!(all.iter().filter(|t| t.columns.iter().any(|c| c.name == "gvkey")).count() > 100);
        assert!(all.iter().any(|t| t.schema == "comp" && !t.readable), "a library read only in part");
        let mut seen = std::collections::HashSet::new();
        assert!(all.iter().all(|t| seen.insert((t.schema.clone(), t.name.clone()))), "no table twice");
    }

    #[test]
    fn a_library_table_is_answered_or_refused() {
        let (rows, cols) = answer("select * from comp.funda limit 100").unwrap();
        assert_eq!((rows.as_str(), cols[0].name.as_str()), ("", "gvkey"));
        assert!(answer("select * from \"comp\".\"g_funda\"").unwrap_err().to_string().contains("permission denied"));
        assert!(answer("select * from markets.prices").is_ok());
    }
}
