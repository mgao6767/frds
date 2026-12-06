// What the two harnesses share: finding SAS, R and Python, and running many
// SAS programs in one SAS session (which takes most of a minute to start).

import { spawnSync } from "node:child_process";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const SAS = process.env.FRDS_SAS ?? "C:/Program Files/SASHome/SASFoundation/9.4/sas.exe";

const found = (cmd, args) => spawnSync(cmd, args, { stdio: "ignore" }).status === 0;

/** Which of the languages can be run here. SQL is run by DuckDB in Python. */
export function tools() {
  const python = found("python", ["-c", "import pandas, duckdb"]);
  return { sas: existsSync(SAS), r: found("Rscript", ["-e", "library(dplyr); library(readr)"]), python, sql: python };
}

/**
 * Run programs in one SAS session, each from an empty WORK library, and say
 * which had errors: the first error's line, by the program's key.
 */
export function sasBatch(work, name, programs) {
  const file = join(work, `${name}.sas`);
  const log = join(work, `${name}.log`);
  writeFileSync(
    file,
    programs
      .map((p) =>
        [
          // An error in one program must not stop the next from running or from writing.
          `options obs=max replace nosyntaxcheck;`,
          `proc datasets lib=work kill nolist; quit;`,
          `%put FRDS_RUN ${p.key};`,
          p.program,
        ].join("\n"),
      )
      .join("\n\n") + "\n%put FRDS_RUN .end;\n",
  );
  spawnSync(SAS, ["-sysin", file, "-log", log, "-print", join(work, `${name}.lst`), "-nosplash", "-batch", "-noterminal"], { stdio: "ignore" });
  const failed = new Map();
  if (!existsSync(log)) {
    for (const p of programs) failed.set(p.key, "SAS wrote no log");
    return failed;
  }
  let key = null;
  const seen = new Set();
  for (const line of readFileSync(log, "utf8").split(/\r?\n/)) {
    const m = /^FRDS_RUN (\S+)/.exec(line);
    if (m) {
      key = m[1];
      seen.add(key);
    } else if (key && /^ERROR/.test(line) && !failed.has(key)) failed.set(key, line.slice(0, 200));
  }
  // A session that died part way ran none of what follows.
  for (const p of programs) if (!seen.has(p.key)) failed.set(p.key, "SAS stopped before this program");
  return failed;
}
