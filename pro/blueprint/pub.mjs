// A plan as a paper's would be: the standard sample, winsorised variables, a
// table of summary statistics and a table of three specifications.
//
//   node pro/blueprint/pub.mjs <project folder>
//
// Checks it, and writes both compiled scripts and the plan into the project
// (a throwaway one): code/frds/pub.do, code/frds/pub.py, pub.toml.

import { mkdirSync, writeFileSync } from "node:fs";
import { Db } from "./db.mjs";
import { checkPlan, compilePlan, planText } from "../plugins/blueprint/engine/engine.mjs";

export const PUB = {
  study: { name: "Leverage and profitability", language: "stata", script: "code/frds/pub", version: 1 },
  steps: [
    { id: "funda", op: "load", file: "data/raw/funda.dta", roles: { entity: "gvkey", time: "fyear" }, why: "Compustat's annual fundamentals: the firm is gvkey, the period the fiscal year." },
    { id: "screened", op: "filter", from: "funda", where: "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C' and at > 0", by: ["gvkey", "fyear"], first: "-datadate", why: "Compustat's standard screens, and the later record of a firm that changed its fiscal year end." },
    { id: "company", op: "load", file: "data/raw/company.dta", roles: { entity: "gvkey" }, why: "The firm's industry, which the annual file does not carry." },
    { id: "firms", op: "join", left: "screened", right: "company", on: ["gvkey"], relation: "m:1", keep: "matched", why: "The industry screen needs each firm-year's industry; firms without one cannot be screened." },
    { id: "sample", op: "filter", from: "firms", where: "(sic < 4900 or sic > 4999) and (sic < 6000 or sic > 6999)", why: "Utilities and financial firms are left out, as is usual." },
    { id: "vars", op: "derive", from: "sample", define: { lev: "(dltt + dlc) / at", size: "log(at)", roa: "ib / lag(at)", growth: "sale / lag(sale) - 1", sic2: "floor(sic / 100)" }, why: "The variables as the literature defines them; ratios to last year's values, which this year's outcome did not change; the two-digit industry for industry-by-year effects." },
    { id: "trimmed", op: "derive", from: "vars", by: ["fyear"], define: { roa: "winsor(roa, 0.01, 0.99)", lev: "winsor(lev, 0.01, 0.99)", growth: "winsor(growth, 0.01, 0.99)" }, why: "Extreme values set to the 1st and 99th percentiles of each year." },
    { id: "stats", op: "table", from: "trimmed", why: "A reader needs each variable's scale to judge the estimates.", columns: ["roa", "lev", "size", "growth"], labels: { roa: "Return on assets", lev: "Book leverage", size: "Log total assets", growth: "Sales growth" }, table: "out/table1.tex", caption: "Summary statistics", label: "tab:summary", notes: "The sample is Compustat firm-years from 2006 to 2020, excluding financial firms and utilities. Variables are winsorized at the 1st and 99th percentiles of each year. Firms with assets of at least \\$1 million are kept." },
    {
      id: "main", op: "estimate", from: "trimmed", why: "The relation within year, within firm, and within industry-year: whether it survives what each holds fixed.",
      models: [
        { y: "roa", x: ["lev", "size", "growth"], fe: ["fyear"], cluster: ["gvkey"] },
        { y: "roa", x: ["lev", "size", "growth"], fe: ["gvkey", "fyear"], cluster: ["gvkey"] },
        { y: "roa", x: ["lev", "size", "growth"], fe: ["gvkey", "sic2#fyear"], cluster: ["gvkey"] },
      ],
      labels: { roa: "Return on assets", lev: "Book leverage", size: "Log total assets", growth: "Sales growth", gvkey: "Firm", fyear: "Year", sic2: "Industry" },
      table: "out/table2.tex",
      caption: "Leverage and profitability",
      label: "tab:main",
      notes: "Return on assets is income before extraordinary items over the previous year's total assets; book leverage is long-term debt plus debt in current liabilities over total assets.",
    },
  ],
};

if (import.meta.main) {
  const project = process.argv[2];
  const db = new Db(project);
  const { results } = await checkPlan(PUB, db);
  for (const r of results) {
    console.log(`${r.state.padEnd(7)} ${r.id} (${r.op})`);
    for (const p of r.problems) console.log(`        problem: ${p}`);
    for (const w of r.warnings) console.log(`        warning: ${w}`);
  }
  mkdirSync(`${project}/code/frds`, { recursive: true });
  for (const lang of ["stata", "python"]) {
    const c = await compilePlan(PUB, db, lang);
    if (c.problems) console.log(`not compiled (${lang}): ${c.problems.join("; ")}`);
    else writeFileSync(`${project}/${c.path}`, c.text);
  }
  writeFileSync(`${project}/pub.toml`, planText(PUB));
  db.close();
}
