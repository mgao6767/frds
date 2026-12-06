// Run the code as it is written for a file of the user's: loading the file
// by its path, in each kind of file a language reads, and check that every
// language and every kind of file gives the same values.
//
//   node pro/measures/verify/loads.mjs --work <scratch folder>
//
// verify.mjs loads the data itself, so it does not run the lines that load a
// file. This does, on made-up data (no licensed file is needed): a firm and
// year panel named as Compustat's annual file is, and a stock and month panel
// named as CRSP's monthly file is, in capitals, each written as CSV, Parquet,
// Stata and SAS files. The data has what the code must get right: a firm
// with a year missing, a firm with two records in one fiscal year, sales of
// zero, a firm's code with leading zeros, a month missing, a return missing.
// And an executive and year panel named as ExecuComp's annual compensation
// is: a firm and year with no pay at all, one with fewer than five
// executives, one with two chief executives and one with none, pay tied
// at the fifth place, a chief executive with no pay or no date. And the
// options executives hold, a row a grant, named as ExecuComp's outstanding
// awards are, with the inputs option delta needs: a grant that has expired,
// one at the money, rows with no options, an input missing, an executive
// none of whose grants has a value.
//
// One measure with a lag from each table is run (sales growth, momentum),
// a made-up one that looks two years back, one of sums within an industry, a made-up one of comparisons and
// choices where a side is missing (a year the firm has no record of), and
// two of executives: one that
// sums within a firm and year (pay slice) and one that reckons with a date
// (CEO tenure); in SAS, R, Python and SQL (DuckDB), for every kind of file
// each reads. Stata is not run.

import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fit } from "../../plugins/measures/src/catalogue.ts";
import { target, write } from "../../plugins/measures/src/emit.ts";
import { book } from "../../../scripts/measures-check.mjs";
import { sasBatch, tools as findTools } from "./tools.mjs";

const at = process.argv.indexOf("--work");
const work = at > 0 && resolve(process.argv[at + 1]).replace(/\\/g, "/");
if (!work) {
  console.error("usage: loads.mjs --work <scratch folder>");
  process.exit(2);
}
const here = import.meta.dirname;
const tools = findTools();
const dir = `${work}/loads`;
rmSync(dir, { recursive: true, force: true });
mkdirSync(`${dir}/out`, { recursive: true });
mkdirSync(`${dir}/sas`, { recursive: true });

// 1. The made-up files.
writeFileSync(
  `${dir}/make.py`,
  `
import numpy as np, pandas as pd
rng = np.random.default_rng(11)
rows = []
for i in range(40):
    gvkey = f"{1000 + 7 * i:06d}"
    for year in range(2012, 2021):
        if i % 9 == 3 and year == 2016:
            continue  # a year missing
        sale = 0.0 if (i % 11 == 5 and year == 2014) else round(float(rng.uniform(10, 500)), 3)
        rows.append((gvkey, year, pd.Timestamp(year, 12, 31), "INDL", "STD", "D", "C", sale))
        if i % 13 == 2 and year == 2015:  # a change of fiscal year end: two records in the fiscal year
            rows.append((gvkey, year, pd.Timestamp(year, 6, 30), "INDL", "STD", "D", "C", round(sale * 0.4, 3)))
        if i % 10 == 0:  # a record in another format, which the filter takes out
            rows.append((gvkey, year, pd.Timestamp(year, 12, 31), "FS", "STD", "D", "C", sale + 1))
funda = pd.DataFrame(rows, columns=["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol", "sale"]).sample(frac=1, random_state=3)
funda["fopt"] = np.nan  # a field with no value in any row, as funds from operations is in recent years
firm = funda["gvkey"].astype(int)
funda["sich"] = (2000 + (firm % 7) * 10 + firm % 3).where(firm % 10 != 8)  # an industry code, missing for some firms
months = pd.date_range("2018-01-31", "2020-12-31", freq="ME")
rows = []
for s in range(25):
    for k, d in enumerate(months):
        if s % 6 == 1 and k == 14:
            continue  # a month missing
        rows.append((10000 + s, d, np.nan if (s % 7 == 2 and k == 20) else round(float(rng.normal(0.01, 0.08)), 6)))
msf = pd.DataFrame(rows, columns=["PERMNO", "DATE", "RET"]).sample(frac=1, random_state=4)
rows, k = [], 0
for i in range(30):
    gvkey = f"{1000 + 7 * i:06d}"
    for year in range(2015, 2019):
        size = 3 if i % 8 == 1 else 7  # fewer than five executives
        for j in range(size):
            k += 1
            pay = round(float(rng.uniform(300, 9000)), 3)
            if i % 9 == 2 and year == 2016:
                pay = np.nan  # a firm and year with no pay at all
            if i % 7 == 3 and j in (4, 5):
                pay = 1234.5  # tied at the fifth place
            if i % 10 == 4 and j == 0 and year == 2017:
                pay = np.nan  # a chief executive with no pay
            ceo = "CEO" if j == 0 or (i % 6 == 5 and j == 1 and year == 2018) else ("CFO" if j == 2 else None)
            if i % 11 == 6 and year == 2015:
                ceo = None if ceo == "CEO" else ceo  # no chief executive
            became = None if (j > 1 or (i % 5 == 0 and year == 2016)) else pd.Timestamp(2009 + (i + j) % 9, 1 + (i % 12), 15)
            rows.append((gvkey, 50000 + i * 10 + j, year, pay, ceo, became))
anncomp = pd.DataFrame(rows, columns=["gvkey", "co_per_rol", "year", "tdc1", "ceoann", "becameceo"]).sample(frac=1, random_state=5)
anncomp["becameceo"] = pd.to_datetime(anncomp["becameceo"])
rows = []
for e in range(60):
    for year in (2018, 2019):
        end = pd.Timestamp(year, 12, 31)
        for g in range(1 + e % 4):
            price = round(float(rng.uniform(5, 120)), 2)
            strike = price if (e + g) % 9 == 0 else round(float(rng.uniform(3, 150)), 2)  # at the money
            expiry = end + pd.Timedelta(days=int(rng.integers(-300, 3400)) if (e + g) % 5 == 0 else int(rng.integers(30, 3400)))  # some expired
            vested = None if (e + g) % 6 == 1 else round(float(rng.uniform(0, 400)), 3)
            unvested = 0.0 if (e + g) % 4 == 2 else round(float(rng.uniform(0, 300)), 3)
            sigma = None if e % 13 == 7 else round(float(rng.uniform(0.15, 0.9)), 4)  # an executive with no volatility: no value at all
            rows.append((70000 + e, year, vested, unvested, strike, expiry, price, end, sigma, round(float(rng.uniform(0, 0.05)), 4), round(float(rng.uniform(0.005, 0.04)), 4)))
awards = pd.DataFrame(rows, columns=["co_per_rol", "year", "opts_unex_exer", "opts_unex_unexer", "expric", "exdate", "prccf", "fyenddt", "sigma", "divyield", "rf"]).sample(frac=1, random_state=6)
for name, df in (("funda", funda), ("msf", msf), ("anncomp", anncomp), ("awards", awards)):
    df.to_csv(f"${dir}/{name}.csv", index=False, date_format="%Y-%m-%d")
    df.to_parquet(f"${dir}/{name}.parquet", index=False)
    dates = [c for c in df.columns if str(df[c].dtype).startswith("datetime")]
    df.to_stata(f"${dir}/{name}.dta", write_index=False, version=114, convert_dates={c: "td" for c in dates})
`,
);
execFileSync("python", [`${dir}/make.py`], { stdio: "inherit" });
if (tools.sas) {
  // SAS files of the same data, made by SAS from the CSVs.
  const errors = sasBatch(dir, "make_sas", [
    {
      key: "make",
      program: [
        `libname made "${dir}/sas";`,
        ...["funda", "msf", "anncomp", "awards"].flatMap((n) => [`proc import datafile="${dir}/${n}.csv" out=_in dbms=csv replace; guessingrows=max; run;`, `data made.${n}; set _in; run;`]),
        // A firm's code is text with its leading zeros, as in the real file.
        ...["funda", "anncomp"].map((n) => `data made.${n}; set made.${n}(rename=(gvkey=_g)); length gvkey $6; gvkey = put(_g, z6.); drop _g; run;`),
        // A column with no value in any row is a number in the real file, where SAS reading the CSV made it text.
        `data made.funda; set made.funda(rename=(fopt=_f)); fopt = input(vvalue(_f), ?? best32.); drop _f; run;`,
      ].join("\n"),
    },
  ]);
  if (errors.size) throw new Error(`SAS could not make the SAS files: ${[...errors.values()][0]}`);
}

// 2. Each language, each kind of file it reads, each measure.
// Two years back, across a year the firm has no record of: the row before is not the year before.
const b = book({
  // Every comparison and choice, with a side missing where the firm has no record of the year before.
  "choices.toml": [
    `id = "choices"`, `name = "Comparisons and choices"`, `area = "Check"`, `table = "compustat.funda"`, `summary = "For the check of comparisons with a missing side."`,
    `formula = "coalesce(s1, 10) + coalesce(s2, 20) + s3 + coalesce(s4, 40) + s5 + s6 + coalesce(s7, 5) + coalesce(s8, 3) + coalesce(fopt, sale) / 1000"`,
    ...[["s1", "if(sale > lag(sale), 2, 3)"], ["s2", "min(sale, lag(sale))"], ["s3", "max(sale, 250)"], ["s4", "only(sale, sale < 300)"], ["s5", "coalesce(sale <= lag(sale, 2), 7)"], ["s6", "sale == 0"], ["s7", "sale != lag(sale)"], ["s8", "if(lag(sale) >= 200, sale / lag(sale), -1)"]].map(
      ([n, e]) => `[[step]]\nname = "${n}"\nlabel = "A step"\nexpr = "${e}"`,
    ),
  ].join("\n") + "\n",
  // Sums within an industry and year: of a value missing for some firms, of a ratio to an earlier sum, and one looked back at.
  "sums.toml": [
    `id = "sums"`, `name = "Sums within a group"`, `area = "Check"`, `table = "compustat.funda"`, `summary = "For the check of sums within a group."`,
    `formula = "coalesce(share, 9) + coalesce(lag(big), 0) / 100000"`,
    `[[step]]`, `name = "big"`, `label = "A sum"`, `expr = "only(sale, sale > 200)"`, `within = "floor(sich / 10)"`,
    `[[step]]`, `name = "share"`, `label = "A sum of ratios"`, `expr = "sale / big * (sale / big)"`, `within = "floor(sich / 10)"`,
  ].join("\n") + "\n",
  "sale_two_back.toml": `id = "sale_two_back"\nname = "Sales over two years back"\narea = "Check"\ntable = "compustat.funda"\nsummary = "For the check of lags of two periods."\nformula = "sale / lag(sale, 2) - lag(sale)"\n`,
});
const KINDS = { python: ["csv", "parquet", "dta", "sas7bdat"], r: ["csv", "parquet", "dta", "sas7bdat"], sas: ["csv", "dta", "sas7bdat"], sql: ["csv", "parquet"] };
const CASES = [
  { id: "sales_growth", file: "funda", columns: ["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol", "sale"], keys: ["gvkey", "fyear"], dates: [] },
  { id: "sale_two_back", file: "funda", columns: ["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol", "sale"], keys: ["gvkey", "fyear"], dates: [] },
  { id: "choices", file: "funda", columns: ["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol", "sale", "fopt"], keys: ["gvkey", "fyear"], dates: [] },
  { id: "sums", file: "funda", columns: ["gvkey", "fyear", "datadate", "indfmt", "datafmt", "popsrc", "consol", "sale", "sich"], keys: ["gvkey", "fyear"], dates: [] },
  { id: "momentum", file: "msf", columns: ["PERMNO", "DATE", "RET"], keys: ["PERMNO", "DATE"], dates: ["DATE"] },
  { id: "pay_slice", file: "anncomp", columns: ["gvkey", "co_per_rol", "year", "tdc1", "ceoann", "becameceo"], keys: ["co_per_rol", "year"], dates: [] },
  { id: "ceo_tenure", file: "anncomp", columns: ["gvkey", "co_per_rol", "year", "tdc1", "ceoann", "becameceo"], keys: ["co_per_rol", "year"], dates: [] },
  { id: "option_delta", file: "awards", columns: ["co_per_rol", "year", "opts_unex_exer", "opts_unex_unexer", "expric", "exdate", "prccf", "fyenddt", "sigma", "divyield", "rf"], keys: ["co_per_rol", "year"], dates: [] },
  { id: "option_vega", file: "awards", columns: ["co_per_rol", "year", "opts_unex_exer", "opts_unex_unexer", "expric", "exdate", "prccf", "fyenddt", "sigma", "divyield", "rf"], keys: ["co_per_rol", "year"], dates: [] },
];
const runs = [];
for (const c of CASES) {
  const entry = b.entries.find((e) => e.id === c.id);
  const table = b.tables.get(entry.table);
  for (const lang of Object.keys(KINDS)) {
    if (!tools[lang]) continue;
    for (const kind of KINDS[lang]) {
      if (kind === "sas7bdat" && !tools.sas) continue;
      const path = kind === "sas7bdat" ? `${dir}/sas/${c.file}.sas7bdat` : `${dir}/${c.file}.${kind}`;
      // The file as frds would tell of it: its path, its columns as it names them, the table it is.
      const data = { path, name: `${c.file}.${kind}`, format: kind, columns: c.columns, identities: [{ database: table.database, table: table.tableId }] };
      const code = write(entry, entry.variants[0], table, lang, target(table, data, fit(entry.variants[0], table, data)));
      runs.push({ ...c, lang, kind, key: `${c.id}.${lang}-${kind}`, label: `${lang}-${kind}`, code, frame: table.frame, out: `${dir}/out/${c.id}.${lang}-${kind}.csv` });
    }
  }
}
const failed = new Map();
const q = JSON.stringify;

const py = runs.filter((r) => r.lang === "python" || r.lang === "sql");
if (py.length) {
  const lines = [`import duckdb, json`, `errors = {}`, `con = duckdb.connect()`];
  for (const r of py) {
    lines.push(`try:`);
    if (r.lang === "python") lines.push(`    g = {}`, `    exec(${q(r.code)}, g)`, `    g["df"][${q([...r.keys, r.id])}].to_csv(${q(r.out)}, index=False)`);
    else lines.push(`    con.execute("copy (select " + ${q([...r.keys, r.id].map((k) => `"${k}"`).join(", "))} + " from (" + ${q(r.code)} + ")) to '${r.out}' (header)")`);
    lines.push(`except Exception as e:`, `    errors[${q(r.key)}] = repr(e)[:200]`);
  }
  lines.push(`json.dump(errors, open(${q(`${dir}/out/python.errors.json`)}, "w"))`);
  writeFileSync(`${dir}/run.py`, lines.join("\n"));
  spawnSync("python", [`${dir}/run.py`], { stdio: ["ignore", "ignore", "inherit"] });
  const errors = existsSync(`${dir}/out/python.errors.json`) ? JSON.parse(readFileSync(`${dir}/out/python.errors.json`, "utf8")) : Object.fromEntries(py.map((r) => [r.key, "Python stopped"]));
  for (const [k, v] of Object.entries(errors)) failed.set(k, v);
}

const rr = runs.filter((r) => r.lang === "r");
if (rr.length) {
  const lines = [`suppressPackageStartupMessages(library(dplyr))`];
  for (const r of rr)
    lines.push(`tryCatch(local({`, r.code, `readr::write_csv(df[, c(${[...r.keys, r.id].map(q).join(", ")})], ${q(r.out)}, na = "")`, `}), error = function(e) writeLines(conditionMessage(e), ${q(`${dir}/out/${r.key}.error`)}))`);
  writeFileSync(`${dir}/run.R`, lines.join("\n"));
  spawnSync("Rscript", [`${dir}/run.R`], { stdio: ["ignore", "ignore", "ignore"] });
  for (const r of rr) if (existsSync(`${dir}/out/${r.key}.error`)) failed.set(r.key, readFileSync(`${dir}/out/${r.key}.error`, "utf8").split("\n")[0].slice(0, 200));
}

const ss = runs.filter((r) => r.lang === "sas");
if (ss.length) {
  const errors = sasBatch(
    dir,
    "run_sas",
    ss.map((r) => ({
      key: r.key,
      program: [
        r.code,
        `data _out; retain ${r.keys.join(" ")}; set ${r.frame}(keep=${r.keys.join(" ")} ${r.id}); format _numeric_ best32.;${r.dates.map((d) => ` format ${d} yymmdd10.;`).join("")} run;`,
        `proc export data=_out outfile="${r.out}" dbms=csv replace; run;`,
      ].join("\n"),
    })),
  );
  for (const [k, v] of errors) failed.set(k, v);
}

// 3. Every result against the first, row by row.
let bad = 0;
const groups = CASES.map((c) => ({ key: c.id, made: c.id, files: Object.fromEntries(runs.filter((r) => r.id === c.id && !failed.has(r.key) && existsSync(r.out)).map((r) => [r.label, r.out])) }));
writeFileSync(`${dir}/runs.json`, JSON.stringify(groups));
const verdicts = JSON.parse(execFileSync("python", [join(here, "compare.py"), `${dir}/runs.json`], { encoding: "utf8" }));
for (const c of CASES) {
  const mine = runs.filter((r) => r.id === c.id);
  const errors = mine.filter((r) => failed.has(r.key)).map((r) => `${r.label} failed (${failed.get(r.key)})`);
  const missing = mine.filter((r) => !failed.has(r.key) && !existsSync(r.out)).map((r) => `${r.label} wrote nothing`);
  const problems = [...errors, ...missing, ...verdicts[c.id].problems];
  const ran = Object.keys(verdicts[c.id].languages);
  if (problems.length || ran.length < 2) {
    bad++;
    console.log(`DIFFER  ${c.id}: ${problems.join("; ") || "fewer than two ran"}`);
  } else console.log(`agree   ${c.id}: ${ran.join(", ")}`);
}
console.log(`${CASES.length - bad} of ${CASES.length} agree, loading the file in ${runs.length} ways; Stata is not run`);
process.exit(bad ? 1 : 0);
