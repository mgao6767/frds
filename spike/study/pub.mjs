// A plan as a paper's would be: the standard sample, winsorised variables, a
// table of summary statistics and a table of three specifications.
//
//   node spike/study/pub.mjs <project folder>
//
// Checks it, and writes both compiled scripts and the plan into the project
// (a throwaway one): code/frds/pub.do, code/frds/pub.py, pub.toml.

import { mkdirSync, writeFileSync } from "node:fs";
import { Db } from "./db.mjs";
import { checkPlan, compilePlan, planText } from "./engine.mjs";

export const PUB = {
  study: { name: "Leverage and profitability", language: "stata", script: "code/frds/pub" },
  steps: [
    { id: "funda", kind: "load", file: "data/raw/funda.dta", roles: { entity: "gvkey", time: "fyear" } },
    { id: "screened", kind: "restrict", from: "funda", keep: "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C' and at > 0", latest: { by: "datadate" }, note: "Compustat's standard screens, and the later record of a firm that changed its fiscal year end." },
    { id: "company", kind: "load", file: "data/raw/company.dta", roles: { entity: "gvkey" } },
    { id: "firms", kind: "merge", left: "screened", right: "company", on: ["gvkey"], expect: "m:1", keep: "matched" },
    { id: "sample", kind: "restrict", from: "firms", keep: "(sic < 4900 or sic > 4999) and (sic < 6000 or sic > 6999)", note: "Utilities and financial firms are left out, as is usual." },
    { id: "vars", kind: "construct", from: "sample", define: { lev: "(dltt + dlc) / at", size: "log(at)", roa: "ib / lag(at)", growth: "sale / lag(sale) - 1", sic2: "floor(sic / 100)" } },
    { id: "trimmed", kind: "winsorise", from: "vars", columns: ["roa", "lev", "growth"], at: [0.01, 0.99], by: "fyear", note: "Extreme values set to the 1st and 99th percentiles of each year." },
    { id: "stats", kind: "summarize", from: "trimmed", columns: ["roa", "lev", "size", "growth"], labels: { roa: "Return on assets", lev: "Book leverage", size: "Log total assets", growth: "Sales growth" }, table: "out/table1.tex", caption: "Summary statistics", label: "tab:summary", notes: "The sample is Compustat firm-years from 2006 to 2020, excluding financial firms and utilities. Variables are winsorized at the 1st and 99th percentiles of each year. Firms with assets of at least \\$1 million are kept." },
    {
      id: "main", kind: "regress", from: "trimmed",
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
  const db = new Db();
  const { results } = await checkPlan(PUB, db, project);
  for (const r of results) {
    console.log(`${r.state.padEnd(7)} ${r.id} (${r.kind})`);
    for (const p of r.problems) console.log(`        problem: ${p}`);
    for (const w of r.warnings) console.log(`        warning: ${w}`);
  }
  mkdirSync(`${project}/code/frds`, { recursive: true });
  for (const lang of ["stata", "python"]) {
    const c = await compilePlan(PUB, db, project, lang);
    if (c.problems) console.log(`not compiled (${lang}): ${c.problems.join("; ")}`);
    else writeFileSync(`${project}/${c.path}`, c.text);
  }
  writeFileSync(`${project}/pub.toml`, planText(PUB));
  db.close();
}
