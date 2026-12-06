// The data option delta and vega are run on: ExecuComp's outstanding awards
// with the four inputs the file has not, merged in as Coles, Daniel and Naveen
// build them (see awards_inputs.py). The WRDS files are opened read-only; a
// few columns of each are copied to the work folder, and the rest happens there.

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { sasBatch } from "./tools.mjs";

/** Write <work>/awards.csv (and what the check of values needs), unless it is there. */
export function buildAwards(data, work) {
  const csv = `${work}/awards.csv`;
  if (existsSync(csv)) return csv;
  const root = data.replace(/\\/g, "/");
  const out = (set, file, dates = []) => [`data _out; set ${set}; format _numeric_ best32.;${dates.map((d) => ` format ${d} yymmdd10.;`).join("")} run;`, `proc export data=_out outfile="${work}/${file}.csv" dbms=csv replace; run;`];
  const errors = sasBatch(work, "extract_awards", [
    {
      key: "extract",
      program: [
        `libname comp "${root}/comp/sasdata/d_na" access=readonly;`,
        `libname exc "${root}/comp/sasdata/execcomp" access=readonly;`,
        `libname ccm "${root}/crsp/sasdata/a_ccm" access=readonly;`,
        `libname crsp "${root}/crsp/sasdata/a_stock" access=readonly;`,
        `data _f; set comp.funda(keep=gvkey fyear datadate indfmt datafmt popsrc consol prcc_f dvpsx_f); where fyear >= 2003 and indfmt = "INDL" and datafmt = "STD" and popsrc = "D" and consol = "C"; drop indfmt datafmt popsrc consol; run;`,
        ...out("_f", "aw_funda", ["datadate"]),
        `data _l; set ccm.ccmxpf_lnkhist(keep=gvkey lpermno linkprim linktype linkdt linkenddt); where linkprim in ("P", "C") and linktype in ("LU", "LC"); if missing(linkenddt) then linkenddt = .; if missing(linkdt) then linkdt = .; drop linkprim linktype; run;`,
        ...out("_l", "aw_link", ["linkdt", "linkenddt"]),
        `data _m; set crsp.msf(keep=permno date ret); where date >= "01jan2000"d; if missing(ret) then ret = .; run;`,
        ...out("_m", "aw_msf", ["date"]),
        `data _a; set exc.outstandingawards(keep=co_per_rol year gvkey opts_unex_exer opts_unex_unexer expric exdate prccf); run;`,
        ...out("_a", "aw_awards", ["exdate"]),
        `data _c; set exc.anncomp(keep=co_per_rol year shrown_excl_opts); run;`,
        ...out("_c", "aw_shares"),
      ].join("\n"),
    },
  ]);
  if (errors.size) throw new Error(`SAS could not copy the awards' inputs: ${[...errors.values()][0]}`);
  execFileSync("python", [join(import.meta.dirname, "awards_inputs.py"), work], { stdio: ["ignore", "inherit", "inherit"] });
  return csv;
}
