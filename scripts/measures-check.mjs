// Check frds Pro's book of measures (pro/measures): every entry reads, names
// only fields its table has, and code can be written from it in every
// language; the formula language refuses what it should; and the code
// written keeps what the languages were made to agree on. With
// --show <id> [lang], print an entry's code.
//
//   node scripts/measures-check.mjs
//   node scripts/measures-check.mjs --show book_leverage stata

import { readdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fit, LANGS, read } from "../pro/plugins/measures/src/catalogue.ts";
import { stamp, target, write } from "../pro/plugins/measures/src/emit.ts";
import { parse } from "../pro/plugins/measures/src/formula.ts";

const root = resolve(import.meta.dirname, "..", "pro", "measures");

/** The book as it is on disk, with any made-up entries a check adds (by file name). */
export function book(more = {}) {
  const dir = join(root, "entries");
  const entries = Object.fromEntries(readdirSync(dir).filter((f) => f.endsWith(".toml")).map((f) => [f, readFileSync(join(dir, f), "utf8")]));
  return read(readFileSync(join(root, "tables.toml"), "utf8"), { ...entries, ...more });
}

if (import.meta.main) {
  const b = book();
  const show = process.argv.indexOf("--show");
  if (show > 0) {
    const e = b.entries.find((x) => x.id === process.argv[show + 1]);
    if (!e) throw new Error(`no entry ${process.argv[show + 1]}`);
    const t = b.tables.get(e.table);
    for (const l of process.argv[show + 2] ? [process.argv[show + 2]] : LANGS) for (const v of e.variants) console.log(`\n===== ${l} (${v.id})\n${write(e, v, t, l, target(t))}`);
  } else {
    const problems = [...b.problems];
    for (const e of b.entries)
      for (const v of e.variants)
        for (const l of LANGS) {
          try {
            if (!write(e, v, b.tables.get(e.table), l, target(b.tables.get(e.table))).includes(v.steps.at(-1)?.name ?? e.id)) problems.push(`${e.id}: the ${l} code does not make it`);
          } catch (err) {
            problems.push(`${e.id} (${v.id}, ${l}): ${err.message}`);
          }
        }
    // The formula language refuses what no language could write the same way.
    const refused = (text) => {
      try {
        parse(text);
        return false;
      } catch {
        return true;
      }
    };
    for (const bad of ["a +", "a b", "lag(a, 0)", "lag(a, b)", "sqrt(a)", "a > b > c", "a >", "if(a, b)", "(a", "coalesce(a)"]) if (!refused(bad)) problems.push(`the formula "${bad}" should be refused`);
    const twice = read(`[[table]]\nid = "t"\ndatabase = "d"\ntable = "x"\nname = "T"\nentity = "id"\ntime = "year"\nframe = "t"\n[table.fields]\na = "A"\n`, {
      "of_number.toml": `id = "of_number"\nname = "N"\narea = "A"\nsummary = "S"\ntable = "t"\nformula = "log(2) * a"\n`,
      "no_field.toml": `id = "no_field"\nname = "N"\narea = "A"\nsummary = "S"\ntable = "t"\nformula = "a / b"\n`,
    });
    if (!twice.problems.some((p) => p.includes("log() of a number"))) problems.push("a function of a number alone should be a problem");
    if (!twice.problems.some((p) => p.includes('"b" is not a field'))) problems.push("a field the table lacks should be a problem");

    // What the languages were made to agree on is in the code written.
    const entry = (id) => b.entries.find((e) => e.id === id);
    const code = (id, lang, variant = "standard", to) => {
      const e = entry(id);
      const t = b.tables.get(e.table);
      return write(e, e.variants.find((v) => v.id === variant), t, lang, to ?? target(t));
    };
    const expect = (what, text, ...has) => {
      for (const h of has) if (!text.includes(h)) problems.push(`${what}: expected ${JSON.stringify(h)}`);
    };
    if (entry("book_leverage") && entry("sales_growth") && entry("firm_size") && entry("market_equity")) {
      expect("book leverage in Stata", code("book_leverage", "stata"), "gen double debt = dltt + dlc", "gen double book_leverage = debt / (debt + ceq)", 'keep if indfmt == "INDL"');
      expect("division by zero is kept from SAS", code("book_leverage", "sas"), "if _d1 then book_leverage = debt / _d1; else book_leverage = .;");
      expect("division by zero is missing in R", code("book_leverage", "r"), "na_if(debt + ceq, 0)");
      expect("division by zero is missing in Python", code("book_leverage", "python"), ".where(lambda s: s != 0)");
      expect("division by zero is missing in SQL", code("book_leverage", "sql"), 'nullif("debt" + "ceq", 0)');
      expect("the year before is the fiscal year less one, in Stata", code("sales_growth", "stata"), "bysort gvkey fyear (datadate): keep if _n == _N", "xtset _firm fyear", "L.sale");
      expect("and in SAS", code("sales_growth", "sas"), "if last.fyear;", "if _e1 ne gvkey or _t1 ne fyear - 1 then _l1_sale = .;");
      expect("and in R", code("sales_growth", "r"), "slice_max(datadate, n = 1, with_ties = FALSE)", "prev <- function(x, t, n = 1) x[match(t - n, t)]");
      expect("and in Python", code("sales_growth", "python"), 'drop_duplicates(["gvkey", "fyear"], keep="last")', "values.reindex(pd.MultiIndex.from_arrays([firm, period - n]))");
      expect("and in SQL", code("sales_growth", "sql"), "qualify row_number() over", 'first_value("sale") over back1', 'order by "fyear" range between 1 preceding and 1 preceding');
      expect("the logarithm of zero or less is missing", code("firm_size", "python") + code("firm_size", "sas") + code("firm_size", "sql"), ".where(lambda s: s > 0)", "if _x1 > 0 then", 'case when "at" > 0');
      // A file's own names for its columns, and its path.
      const e = entry("market_equity");
      const t = b.tables.get(e.table);
      const data = { path: "D:\\wrds\\crsp\\msf.sas7bdat", name: "msf.sas7bdat", format: "sas7bdat", columns: ["PERMNO", "DATE", "PRC", "SHROUT"], identities: [{ database: "crsp", table: "msf" }] };
      const to = target(t, data, fit(e.variants[0], t, data));
      expect("a file's own column names", code("market_equity", "python", "standard", to), 'pd.read_sas("D:/wrds/crsp/msf.sas7bdat"', 'df["PRC"].abs() * df["SHROUT"] / 1000');
      expect("a SAS file is read through a read-only library", code("market_equity", "sas", "standard", to), 'libname src "D:/wrds/crsp" access=readonly;', "set src.msf;");
      // The daily file is CRSP's too, and is not the monthly one.
      const daily = { path: "D:/wrds/crsp/dsf.sas7bdat", name: "dsf.sas7bdat", format: "sas7bdat", columns: ["PERMNO", "DATE", "RET", "PRC", "SHROUT"], identities: [{ database: "crsp", table: "dsf" }] };
      if (fit(e.variants[0], t, daily).from) problems.push("CRSP's daily file should not serve a measure of the monthly file");
      if (!fit(e.variants[0], t, { ...daily, identities: [{ database: "crsp", table: "msf" }] }).from) problems.push("CRSP's monthly file should serve its measures");
      // A CSV has no types: its dates and codes are read as what they are.
      const csv = { path: "C:/p/raw/crsp_msf.csv", name: "crsp_msf.csv", format: "csv", columns: ["PERMNO", "DATE", "RET"], identities: [{ database: "crsp", table: "msf" }] };
      const m = entry("momentum");
      const toCsv = target(t, csv, fit(m.variants[0], t, csv));
      expect("a CSV's date is read as a date in Python", code("momentum", "python", "standard", toCsv), "import pandas as pd", 'pd.read_csv("C:/p/raw/crsp_msf.csv", parse_dates=["DATE"])');
      expect("and in R", code("momentum", "r", "standard", toCsv), "col_types = readr::cols(DATE = readr::col_date())");
      expect("and in Stata, which keeps the names' case", code("momentum", "stata", "standard", toCsv), "case(preserve)", 'gen _date = date(DATE, "YMD")', "gen double momentum = 1");
      const fundaCsv = { path: "C:/p/raw/funda.csv", name: "funda.csv", format: "csv", columns: ["gvkey", "fyear", "datadate", "sale"], identities: [{ database: "compustat", table: "funda" }] };
      const s = entry("sales_growth");
      const ft = b.tables.get(s.table);
      expect("a firm's code is read as text", code("sales_growth", "python", "standard", target(ft, fundaCsv, fit(s.variants[0], ft, fundaCsv))), 'dtype={"gvkey": str}, parse_dates=["datadate"]');
    }

    // A comparison with a missing side is missing in every language, which each has to be made to say.
    if (entry("repurchaser") && entry("dividend_payout")) {
      expect("a comparison in Stata, where a missing value is the largest number", code("repurchaser", "stata"), "cond(missing(prstkc, 0), ., prstkc > 0)");
      expect("in SAS, where it is the smallest", code("repurchaser", "sas"), "if missing(_a1) or missing(_b1) then _r1 = .; else _r1 = (_a1 > _b1);");
      expect("in R, Python and SQL", code("repurchaser", "r") + code("repurchaser", "python") + code("repurchaser", "sql"), "as.numeric(prstkc > 0)", "(d > 0).astype(float).where(d.notna())", 'cast("prstkc" > 0 as integer)');
      expect("a screen keeps a value where its condition holds", code("dividend_payout", "sql", "positive") + code("dividend_payout", "r", "positive"), "case when cast(\"ni\" > 0 as integer) <> 0 then", "if_else(as.numeric(ni > 0) != 0,");
    }

    // A sum within a group: before the panel is set in Stata, over a window in SQL; and a CSV's numbers said to be numbers.
    if (entry("whited_wu")) {
      const w = entry("whited_wu");
      const wt = b.tables.get(w.table);
      const stataCode = code("whited_wu", "stata");
      expect("a sum within a group in Stata", stataCode, "gen double _group = floor(sich / 10)", "bysort _group fyear: egen double ind_sale = total(_of)", "replace ind_sale = . if missing(_group) | _have == 0", "L.ind_sale");
      if (stataCode.indexOf("egen double ind_sale") > stataCode.indexOf("xtset")) problems.push("a sum within a group should come before the panel is set in Stata");
      const file = { path: "C:/p/raw/funda.csv", name: "funda.csv", format: "csv", columns: ["gvkey", "fyear", "datadate", "ib", "dp", "at", "dvpsx_c", "dltt", "sale", "sich"], identities: [{ database: "compustat", table: "funda" }] };
      expect("and in SQL, with a CSV's numbers said to be numbers", code("whited_wu", "sql", "standard", target(wt, file, fit(w.variants[0], wt, file))), `sum("sale") over (partition by floor("sich" / 10), "fyear")`, "read_csv('C:/p/raw/funda.csv', types={", "'sich': 'DOUBLE'");
    }

    // A table's dates and codes are told to a file with no types, where the measure uses them.
    const tenure = entry("ceo_tenure");
    if (tenure) {
      const at = b.tables.get(tenure.table);
      const file = { path: "C:/p/raw/anncomp.csv", name: "anncomp.csv", format: "csv", columns: ["GVKEY", "CO_PER_ROL", "YEAR", "TDC1", "CEOANN", "BECAMECEO"], identities: [{ database: "execucomp", table: "anncomp" }] };
      expect("a date a recipe reckons with is read as a date", code("ceo_tenure", "python", "standard", target(at, file, fit(tenure.variants[0], at, file))), 'parse_dates=["BECAMECEO"]', 'df["BECAMECEO"].dt.year');
      const slice = entry("pay_slice");
      if (slice) expect("a firm's code a recipe groups by is read as text", code("pay_slice", "python", "standard", target(at, file, fit(slice.variants[0], at, file))), '"GVKEY": str', 'groupby(["GVKEY", "YEAR"])["TDC1"]');
    }

    // What each entry was read against: the best verdict it has.
    const best = (x) => (x.against.some((a) => a.verdict === "same") ? "same" : x.against.some((a) => a.verdict === "formula") ? "formula" : x.against.length ? "differs" : "none");
    const count = (v) => b.entries.filter((x) => best(x) === v).length;

    // The entries whose run on real data still holds for the code as written now.
    const record = JSON.parse(readFileSync(join(root, "verified.json"), "utf8"));
    const held = b.entries.filter((x) => record[x.id]?.code === stamp(x, b.tables.get(x.table)));
    const stale = b.entries.filter((x) => !held.includes(x)).map((x) => x.id);

    for (const p of problems) console.error(p);
    console.log(`${held.length} of ${b.entries.length} measures' code was run on real data as it is now${stale.length ? ` (not: ${stale.join(", ")})` : ""}`);
    console.log(`read against published code: ${count("same")} the same, ${count("formula")} the same formula, ${count("differs")} that only differs, ${count("none")} with no code found`);
    console.log(`${b.entries.length} measures, ${b.tables.size} tables, ${problems.length} problems`);
    process.exit(problems.length ? 1 : 0);
  }
}
