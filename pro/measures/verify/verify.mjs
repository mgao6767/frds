// Run every measure's code on real data, in each language that is installed,
// and check that the languages agree, row by row.
//
//   node pro/measures/verify/verify.mjs --data <WRDS folder> --work <scratch folder> [--only id,id] [--write]
//
// <WRDS folder> holds the SAS files as WRDS lays them out (comp/sasdata/...,
// crsp/sasdata/...). It is opened read-only: a few years of the columns the
// measures use are copied to <scratch folder>, and everything else happens
// there. Nothing of the data is printed, only whether the languages agree.
//
// SAS, R (with dplyr and readr) and Python (with pandas and duckdb, which
// also runs the SQL) are used when found; Stata is not run. With --write,
// the entries whose code agreed are recorded in ../verified.json, each with
// the mark of each language's code that was run (see `mark` in catalogue.ts).
// The code run is each page's code blocks, on the table's columns named in
// lower case, as WRDS names Compustat's and the blocks name them all.

import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { mark } from "../../plugins/measures/src/catalogue.ts";
import { book } from "../../../scripts/measures-check.mjs";
import { buildAwards } from "./awards.mjs";
import { sasBatch, tools as findTools } from "./tools.mjs";

const arg = (name) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : null;
};
const data = arg("data");
const work = arg("work") && resolve(arg("work")).replace(/\\/g, "/");
if (!data || !work) {
  console.error("usage: verify.mjs --data <WRDS folder> --work <scratch folder> [--only id,id] [--write]");
  process.exit(2);
}
const only = arg("only")?.split(",");
const here = import.meta.dirname;

// Where each table is under the WRDS folder, and the years copied.
const FILES = {
  "compustat.funda": { lib: "comp/sasdata/d_na", member: "funda", where: "fyear >= 2005" },
  "crsp.msf": { lib: "crsp/sasdata/a_stock", member: "msf", where: "date >= '01jan2012'd" },
  "execucomp.anncomp": { lib: "comp/sasdata/execcomp", member: "anncomp", where: "year >= 1992" },
  // Not a WRDS file as it is: the outstanding awards with the inputs option delta and vega need merged in.
  "execucomp.awards": { build: buildAwards },
};

const tools = findTools();
if (!tools.sas) {
  console.error("SAS is needed to copy the data out of the WRDS files (set FRDS_SAS to sas.exe).");
  process.exit(2);
}

/** Run a SAS program; its log's errors, if any. */
const sas = (name, program) => [...sasBatch(work, name, [{ key: name, program }]).values()];

/** A table's columns that hold dates. */
const dates = (t) => [...(t.period === "month" ? [t.time] : []), ...(t.latest ? [t.latest.by] : []), ...t.dates];

const b = book();
if (b.problems.length) {
  for (const p of b.problems) console.error(p);
  process.exit(1);
}
mkdirSync(join(work, "out"), { recursive: true });
const entries = b.entries.filter((e) => !only || only.includes(e.id));

// 1. A few years of each table's columns, copied out once.
const tables = new Map();
for (const id of new Set(entries.map((e) => e.table))) {
  const t = b.tables.get(id);
  const f = FILES[id];
  if (!f) throw new Error(`verify.mjs does not know where ${id} is`);
  // Every field the table's measures may use, so a new entry needs no new copy.
  const cols = [...new Set([t.entity, t.time, ...(t.latest ? [t.latest.by] : []), ...(t.filter?.columns ?? []), ...Object.keys(t.fields)])];
  const csv = `${work}/${t.frame}.csv`;
  const list = `${work}/${t.frame}.columns`;
  if (f.build) {
    if (!existsSync(csv) || !existsSync(`${work}/${t.frame}.sas7bdat`)) {
      process.stdout.write(`building ${t.name} with its inputs... `);
      f.build(data, work);
      const errors = sas(`import_${t.frame}`, [`libname ext "${work}";`, `proc import datafile="${csv}" out=ext.${t.frame} dbms=csv replace; guessingrows=max; run;`].join("\n"));
      if (errors.length) throw new Error(`SAS could not read ${csv}: ${errors[0]}`);
      console.log("done");
    }
  } else if (!existsSync(csv) || !existsSync(list) || readFileSync(list, "utf8") !== cols.join(" ")) {
    process.stdout.write(`copying ${cols.length} columns of ${t.name}... `);
    const errors = sas(`extract_${t.frame}`, [
      `libname src "${data.replace(/\\/g, "/")}/${f.lib}" access=readonly;`,
      `libname ext "${work}";`,
      // SAS's special missing values (.B, .C in CRSP's returns) are plain missing values to the others.
      `data ext.${t.frame}; set src.${f.member}(keep=${cols.join(" ")}); where ${f.where}; array _n _numeric_; do over _n; if missing(_n) then _n = .; end; run;`,
      `data _out; set ext.${t.frame}; format _numeric_ best32.;${dates(t).map((d) => ` format ${d} yymmdd10.;`).join("")} run;`,
      `proc export data=_out outfile="${csv}" dbms=csv replace; run;`,
    ].join("\n"));
    if (errors.length) throw new Error(`SAS could not copy ${t.name}: ${errors[0]}`);
    writeFileSync(list, cols.join(" "));
    console.log("done");
  }
  const header = readFileSync(csv, "utf8").slice(0, 20000).split(/\r?\n/)[0].split(",");
  const names = Object.fromEntries(header.map((h) => [h.toLowerCase(), h]));
  const textCols = [...(t.entityText ? [t.entity] : []), ...(t.filter?.columns ?? []), ...t.texts].map((c) => names[c]);
  tables.set(id, { t, csv, names, textCols, dateCols: dates(t).map((c) => names[c]), keys: [t.entity, t.time, ...(t.latest ? [t.latest.by] : [])] });
}

// 2. Each entry's code in each language, on a fresh copy of the data, its result saved by firm and period.
const runs = [];
for (const e of entries) if (e.code) runs.push({ e, key: e.id, made: e.id, ...tables.get(e.table) });
/** A page's code in a language; empty where the page gives none, which then fails as a run that made nothing. */
const code = (run, lang) => run.e.code.blocks[lang] ?? "";
const outFile = (run, lang) => `${work}/out/${run.key}.${lang}.csv`;
for (const run of runs) for (const l of ["sas", "r", "python", "sql"]) rmSync(outFile(run, l), { force: true });
const failed = new Map();
const fail = (run, lang, why) => failed.set(`${run.key}.${lang}`, String(why).split("\n")[0].slice(0, 200));

if (tools.sas) {
  // Every run in one SAS session, each from an empty WORK library.
  const errors = sasBatch(
    work,
    "run_sas",
    runs.map((run) => ({
      key: run.key,
      program: [
        `libname ext "${work}" access=readonly;`,
        `data ${run.t.frame}; set ext.${run.t.frame}; run;`,
        code(run, "sas"),
        `data _out; retain ${run.keys.join(" ")}; set ${run.t.frame}(keep=${run.keys.join(" ")} ${run.made}); format _numeric_ best32.;${run.dateCols.filter((d) => run.keys.includes(d)).map((d) => ` format ${d} yymmdd10.;`).join("")} run;`,
        `proc export data=_out outfile="${outFile(run, "sas")}" dbms=csv replace; run;`,
      ].join("\n"),
    })),
  );
  for (const run of runs) if (errors.has(run.key)) fail(run, "sas", errors.get(run.key));
}

const q = JSON.stringify;
if (tools.r) {
  const lines = [`suppressPackageStartupMessages({library(dplyr); library(readr)})`, `bases <- list()`];
  for (const { t, csv, textCols, dateCols } of tables.values())
    lines.push(
      `bases[[${q(t.id)}]] <- read_csv(${q(csv)}, na = c("", ".", " "), show_col_types = FALSE, col_types = cols(.default = col_double()${textCols.map((c) => `, \`${c}\` = col_character()`).join("")}${dateCols.map((c) => `, \`${c}\` = col_date()`).join("")}))`,
    );
  for (const run of runs)
    lines.push(
      `tryCatch({`,
      `df <- bases[[${q(run.t.id)}]]`,
      `names(df) <- tolower(names(df))`,
      code(run, "r"),
      `write_csv(df[, c(${run.keys.map(q).join(", ")}, ${q(run.made)})], ${q(outFile(run, "r"))}, na = "")`,
      `}, error = function(e) writeLines(conditionMessage(e), ${q(`${work}/out/${run.key}.r.error`)}))`,
    );
  writeFileSync(join(work, "run.R"), lines.join("\n"));
  spawnSync("Rscript", [join(work, "run.R")], { stdio: ["ignore", "ignore", "inherit"] });
  for (const run of runs) if (existsSync(`${work}/out/${run.key}.r.error`)) fail(run, "r", readFileSync(`${work}/out/${run.key}.r.error`, "utf8"));
}

if (tools.python) {
  const lines = [`import duckdb, pandas as pd, numpy as np, traceback`, `bases = {}`, `con = duckdb.connect()`, `errors = {}`];
  // Every column is given its type: one that is all empty in the years copied would else be taken for text.
  for (const { t, csv, names, textCols, dateCols } of tables.values()) {
    lines.push(
      `bases[${q(t.id)}] = pd.read_csv(${q(csv)}, na_values=[".", " "], dtype={${textCols.map((c) => `${q(c)}: str`).join(", ")}}, parse_dates=[${dateCols.map(q).join(", ")}])`,
      `con.execute("""create view ${t.frame} as select * from read_csv(${q(csv).replace(/"/g, "'")}, nullstr=['', '.', ' '], types={${[...textCols.map((c) => `'${c}': 'VARCHAR'`), ...dateCols.map((c) => `'${c}': 'DATE'`), ...Object.values(names).filter((c) => !textCols.includes(c) && !dateCols.includes(c)).map((c) => `'${c}': 'DOUBLE'`)].join(", ")}})""")`,
    );
  }
  for (const run of runs) {
    const keys = `[${[...run.keys, run.made].map(q).join(", ")}]`;
    lines.push(
      `try:`,
      `    df = bases[${q(run.t.id)}].copy()`,
      `    df.columns = df.columns.str.lower()`,
      ...code(run, "python").split("\n").map((l) => `    ${l}`),
      `    df[${keys}].to_csv(${q(outFile(run, "python"))}, index=False)`,
      `except Exception as e:`,
      `    errors[${q(`${run.key}.python`)}] = repr(e)`,
      `try:`,
      `    con.execute("""copy (select ${[...run.keys, run.made].map((k) => `"${k}"`).join(", ")} from (`,
      code(run, "sql"),
      `)) to ${q(outFile(run, "sql")).replace(/"/g, "'")} (header)""")`,
      `except Exception as e:`,
      `    errors[${q(`${run.key}.sql`)}] = repr(e)`,
    );
  }
  lines.push(`import json; json.dump(errors, open(${q(`${work}/out/python.errors.json`)}, "w"))`);
  writeFileSync(join(work, "run.py"), lines.join("\n"));
  spawnSync("python", [join(work, "run.py")], { stdio: ["ignore", "ignore", "inherit"] });
  const errors = existsSync(`${work}/out/python.errors.json`) ? JSON.parse(readFileSync(`${work}/out/python.errors.json`, "utf8")) : {};
  for (const run of runs) for (const l of ["python", "sql"]) if (errors[`${run.key}.${l}`]) fail(run, l, errors[`${run.key}.${l}`]);
}

// 3. The languages' results, row against row. Only whether they agree leaves this step.
writeFileSync(join(work, "runs.json"), JSON.stringify(runs.map((r) => ({ key: r.key, made: r.made, files: Object.fromEntries(["sas", "r", "python", "sql"].filter((l) => existsSync(outFile(r, l))).map((l) => [l, outFile(r, l)])) }))));
const verdicts = JSON.parse(execFileSync("python", [join(here, "compare.py"), join(work, "runs.json")], { encoding: "utf8", maxBuffer: 1 << 26 }));

let bad = 0;
const good = new Map();
for (const run of runs) {
  const v = verdicts[run.key];
  const ran = Object.keys(v.languages);
  const errors = ["sas", "r", "python", "sql"].filter((l) => tools[l] && failed.has(`${run.key}.${l}`)).map((l) => `${l} failed (${failed.get(`${run.key}.${l}`)})`);
  const problems = [...errors, ...v.problems];
  if (problems.length || ran.length < 2) {
    bad++;
    console.log(`DIFFER  ${run.key}: ${problems.join("; ") || "fewer than two languages ran"}`);
  } else {
    console.log(`agree   ${run.key}: ${ran.join(", ")}`);
    good.set(run.e.id, ran);
  }
}
console.log(`${runs.length - bad} of ${runs.length} agree${tools.r && tools.python ? "" : ` (not installed: ${Object.keys(tools).filter((k) => !tools[k]).join(", ")})`}; Stata is not run`);

if (process.argv.includes("--write")) {
  const file = join(here, "..", "verified.json");
  const record = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : {};
  const date = new Date().toISOString().slice(0, 10);
  for (const e of entries) {
    const ran = good.get(e.id);
    if (ran) record[e.id] = { ran, on: b.tables.get(e.table).name, date, code: Object.fromEntries(ran.map((l) => [l, mark(e.code.blocks[l])])) };
    else delete record[e.id];
  }
  writeFileSync(file, JSON.stringify(Object.fromEntries(Object.keys(record).sort().map((k) => [k, record[k]])), null, 2) + "\n");
  console.log(`recorded ${Object.keys(record).length} entries in verified.json`);
}
process.exit(bad ? 1 : 0);
