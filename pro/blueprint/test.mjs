// Blueprint's own checks under Node: a blueprint that should pass, and others with a mistake planted that must be caught.
//
//   node pro/blueprint/test.mjs <project folder>
//
// Prints each step's state and its problems, which name columns and counts
// of rows, never the data's values.

import { Db } from "./db.mjs";
import { checkPlan, compilePlan } from "../plugins/blueprint/engine/engine.mjs";

const project = process.argv[2];

export const GOOD = {
  study: { name: "Leverage and profitability", language: "python", script: "code/frds/study", version: 1 },
  steps: [
    { id: "funda", op: "load", file: "data/raw/funda.dta", roles: { entity: "gvkey", time: "fyear" }, why: "Compustat's annual fundamentals: the firm is gvkey, the period the fiscal year." },
    { id: "screened", op: "filter", from: "funda", where: "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C' and at > 0", by: ["gvkey", "fyear"], first: "-datadate", why: "Compustat's standard screens, firms with assets, and for a firm that changed its fiscal year end the later record, so a lag is defined." },
    { id: "vars", op: "derive", from: "screened", define: { lev: "(dltt + dlc) / at", size: "log(at)", roa: "ib / lag(at)" }, why: "Leverage, size and profitability as the literature defines them; profitability over last year's assets, which the year's income did not change." },
    { id: "company", op: "load", file: "data/raw/company.dta", roles: { entity: "gvkey" }, why: "The firm's industry, which the annual file does not carry." },
    { id: "panel", op: "join", left: "vars", right: "company", on: ["gvkey"], relation: "m:1", keep: "left", why: "Each firm-year with its firm's industry; a firm missing from the company file keeps its rows." },
    { id: "main", op: "estimate", from: "panel", y: "roa", x: ["lev", "size"], fe: ["gvkey", "fyear"], cluster: ["gvkey"], table: "out/table1.tex", why: "Within-firm variation, net of common shocks to each year; errors clustered by firm, whose years are correlated." },
  ],
};

const variant = (change) => {
  const p = structuredClone(GOOD);
  change(p);
  return p;
};

export const PLANTED = {
  "missing screens (so duplicate keys)": variant((p) => p.steps.splice(1, 1, { id: "screened", op: "filter", from: "funda", where: "at > 0", why: "Firms with assets." })),
  "a wrong join relation": variant((p) => (p.steps[4].relation = "1:1")),
  "a constant regressor": variant((p) => p.steps[5].x.push("sic")),
  "a missing column": variant((p) => (p.steps[5].x = ["lev", "roe"])),
  "a first row that cannot be chosen (a tie)": variant((p) => ((p.steps[1].where = "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C'"), (p.steps[1].first = "-fyear"))),
  "a version-0 step in a version-1 plan": variant((p) => (p.steps[1] = { id: "screened", kind: "restrict", from: "funda", keep: "at > 0" })),
  "a plan newer than this frds": variant((p) => (p.study.version = 99)),
};

/** Must pass: the same plan, keeping only the rows with a value of roa by `roa != missing`. */
export const WITH_MISSING = variant((p) => p.steps.splice(3, 0, { id: "has_roa", op: "filter", from: "vars", where: "roa != missing and lev != missing", why: "Firm-years with both measures." }) && p.steps.forEach((s) => s.left === "vars" && (s.left = "has_roa")));

if (import.meta.main) {
  const db = new Db(project);
  const show = (results) => {
    for (const r of results) {
      console.log(`  ${r.state.padEnd(7)} ${r.id} (${r.op})`);
      for (const p of r.problems) console.log(`          problem: ${p}`);
      for (const w of r.warnings) console.log(`          warning: ${w}`);
    }
  };
  console.log("The plan that should pass:");
  const good = await checkPlan(GOOD, db);
  show(good.results);
  console.log("\nThe plan with x != missing (should pass):");
  show((await checkPlan(WITH_MISSING, db)).results);
  for (const [name, plan] of Object.entries(PLANTED)) {
    console.log(`\nPlanted: ${name}`);
    show((await checkPlan(plan, db)).results);
  }
  const py = await compilePlan(GOOD, db, "python");
  const st = await compilePlan(GOOD, db, "stata");
  console.log(`\ncompiled: python ${py.text ? "yes" : py.problems}, stata ${st.text ? "yes" : st.problems}`);
  db.close();
}
