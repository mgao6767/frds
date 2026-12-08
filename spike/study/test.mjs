// The spike's own checks: a plan that should pass, and four with a mistake planted that must be caught.
//
//   node spike/study/test.mjs <project folder>
//
// Prints each step's state and its problems, which name columns and counts
// of rows, never the data's values.

import { Db } from "./db.mjs";
import { checkPlan, compilePlan } from "./engine.mjs";

const project = process.argv[2];

export const GOOD = {
  study: { name: "Leverage and profitability", language: "python", script: "code/frds/study" },
  steps: [
    { id: "funda", kind: "load", file: "data/raw/funda.dta", roles: { entity: "gvkey", time: "fyear" } },
    { id: "screened", kind: "restrict", from: "funda", keep: "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C' and at > 0", latest: { by: "datadate" } },
    { id: "vars", kind: "construct", from: "screened", define: { lev: "(dltt + dlc) / at", size: "log(at)", roa: "ib / lag(at)" } },
    { id: "company", kind: "load", file: "data/raw/company.dta", roles: { entity: "gvkey" } },
    { id: "panel", kind: "merge", left: "vars", right: "company", on: ["gvkey"], expect: "m:1", keep: "left" },
    { id: "main", kind: "regress", from: "panel", y: "roa", x: ["lev", "size"], fe: ["gvkey", "fyear"], cluster: ["gvkey"], table: "out/table1.tex" },
  ],
};

const variant = (change) => {
  const p = structuredClone(GOOD);
  change(p);
  return p;
};

export const PLANTED = {
  "missing screens (so duplicate keys)": variant((p) => p.steps.splice(1, 1, { id: "screened", kind: "restrict", from: "funda", keep: "at > 0" })),
  "a wrong merge relation": variant((p) => (p.steps[4].expect = "1:1")),
  "a constant regressor": variant((p) => p.steps[5].x.push("sic")),
  "a missing column": variant((p) => (p.steps[5].x = ["lev", "roe"])),
  "a latest record that cannot be chosen (a tie)": variant((p) => ((p.steps[1].keep = "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C'"), (p.steps[1].latest = { by: "fyear" }))),
};

/** Must pass: the same plan, keeping only the rows with a value of roa by `roa != missing`. */
export const WITH_MISSING = variant((p) => p.steps.splice(3, 0, { id: "has_roa", kind: "restrict", from: "vars", keep: "roa != missing and lev != missing" }) && p.steps.forEach((s) => s.left === "vars" && (s.left = "has_roa")));

if (import.meta.main) {
  const db = new Db();
  const show = (results) => {
    for (const r of results) {
      console.log(`  ${r.state.padEnd(7)} ${r.id} (${r.kind})`);
      for (const p of r.problems) console.log(`          problem: ${p}`);
      for (const w of r.warnings) console.log(`          warning: ${w}`);
    }
  };
  console.log("The plan that should pass:");
  const good = await checkPlan(GOOD, db, project);
  show(good.results);
  console.log("\nThe plan with x != missing (should pass):");
  show((await checkPlan(WITH_MISSING, db, project)).results);
  for (const [name, plan] of Object.entries(PLANTED)) {
    console.log(`\nPlanted: ${name}`);
    show((await checkPlan(plan, db, project)).results);
  }
  const py = await compilePlan(GOOD, db, project, "python");
  const st = await compilePlan(GOOD, db, project, "stata");
  console.log(`\ncompiled: python ${py.text ? "yes" : py.problems}, stata ${st.text ? "yes" : st.problems}`);
  db.close();
}
