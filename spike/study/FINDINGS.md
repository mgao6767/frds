# Study pipelines: what the spike found

The spike (this folder, throwaway) tried phase 1 of the design in `docs/superpowers/specs/2026-12-08-study-pipelines-design.md`: an MCP server in Node with the planning tools, four step types (`restrict`, `construct`, `merge`, `regress`, with `load`) checked in DuckDB and compiled to Stata and Python through the Measures engine as it is. It was tried on a slice of Compustat's annual file and its company names file (fiscal years 2005 to 2020), copied out of the WRDS files into a throwaway project. Nothing here records a value of the data.

## The five criteria

1. **An agent builds the plan through the tools.** Two runs of Claude Code (`claude -p`), each given only the MCP server and a one-paragraph research question, in a fresh copy of the project. Both built the whole plan with `add_step` and `change_step`. In both, the saved `study.toml` is byte for byte the plan text the tools answered, and the saved `study.py` is byte for byte what `compile_plan` answered: no plan or script was written by hand. Each run took a minute or two and cost about US$0.55 to 0.61.
2. **The four planted mistakes are caught** (`node spike/study/test.mjs <project>`), each at the step that makes it, with what to do:
   - Screens left out: `vars` fails, "a lag needs one row per gvkey × fyear, and N keys repeat in screened. Restrict first (for Compustat, the standard screens and the latest record per firm and year)", and the steps after it wait.
   - A wrong merge relation (`1:1` for firm-years onto firms): "The data are m:1: is expect = "m:1" what you mean?"
   - A constant regressor (`sic` with firm fixed effects): "sic does not vary within gvkey: the gvkey fixed effects absorb it".
   - A missing column: "no column roe in panel (construct it first, or check its name)".
3. **The compiled Python matches a hand-written pyfixest reference** (`spike/study/reference.py`, written without the engine): the rows used, every coefficient and every standard error are identical to the last digit, on the script as last compiled. Every assertion in it held, the number of rows used among them, which the check works out itself (missing values and singletons left out, as reghdfe and pyfixest do).
4. **The compiled Stata script runs in Stata 19** (StataNow, with reghdfe, ftools and estout as installed), from start to end: every one of its assertions holds and the table is written. reghdfe's estimates agree with pyfixest's on the same rows: coefficients to about 1e-14 relative (floating point), standard errors to about 1e-9 (the tolerance of reghdfe's iterative demeaning).
5. This file.

## Checks as assertions: a gap, closed

The goal asks that each check also be an assertion in the code. A review found three that were not, as first written:

- **The rows a merge matches.** The code asserted the rows after the merge, which for `keep = "left"` under `m:1` equal the left side's whatever matched. Now the rows found on both sides are counted in the check (as Stata's `_merge == 3` and pandas' `indicator` count them) and asserted.
- **A regressor the fixed effects absorb.** Nothing was asserted. reghdfe and pyfixest both leave such a regressor out and go on (pyfixest without a word: it is simply not among the coefficients). Now Stata asserts each regressor's standard error is positive and not missing, and Python that each regressor is among the coefficients.
- **The clusters.** Stata asserted them; Python did not. Now both do.

`spike/study/tamper.py` runs the compiled Python, compiled for the data as it was, on three copies each changed in one thing. All three stop at an assertion:

- a row of the annual file dropped: at the load's row count;
- a firm repeated in the company file: at the merge's row count (pandas' `validate` would have stopped it next);
- a firm's code in the company file changed so it matches nothing, with every file's row count unchanged: at the count of matched rows, the assertion added above, and no other.

Lesson for the real thing: an assertion has to be tested by running the code on data it should refuse, not only by its holding on the data it was written from.

## What the agents got wrong, or went around

- **A gap in the documentation sent an agent off the plan.** The second run needed the two-digit SIC code, believed formulas have no integer division, and wrote a free-form script to make it. `floor` was there; `step_types` did not list it (nor `only`). Worse, the plan then loaded that script's output as an input, so a step of the plan depended on code no plan step generated: a hole in the record. Two fixes: `step_types` documents every function the formula language has, with an example each; and a plan's input that a script outside the plan writes is flagged by the check, from lineage ("made by code/prep_sic2.py, which is not part of the plan").
- **An agent did not trust the rule for missing values.** It first wrote `if(at > 0, (dltt + dlc) / at, at / 0)` to force a missing value where `at` is not positive, then changed it to the plain formula. The rule (division by zero and log of zero or less are missing) was in the text; the check did not show it working. The check of a `construct` step should say where values are missing and why ("lev missing in N rows: at is 0 in M of them").
- **Both agents wanted to look at the data's values before planning.** The first tried a pandas `describe()` and `value_counts()` (not allowed in that run); the second printed a `describe()` in its free-form script. `describe_dataset` gave columns, types and missing counts only. It should give what Data check already works out: quantiles of numbers, the common values of codes, and what looks off (extreme values, codes for missing).
- **Neither agent hit a failing check.** The second avoided the constant-regressor trap itself, and told the researcher that firm fixed effects absorb the industry code. The checks were exercised by the planted mistakes, not by an agent recovering from one. A further run should give an agent data with a trap it cannot see from the column names (duplicate keys in a file of the project's own, say).
- **Both agents went free-form for what the steps cannot express**, and said so as the server's instructions ask:
  - winsorising (both runs, for extreme values of ROA and leverage);
  - several models in one table, on one sample (the second run's four columns);
  - interacted fixed effects (industry × year), which the second run built as a number (`sic2 * 10000 + fyear`) in a `construct` step and then used only in its free-form script.

  These are the next step types, by evidence: `winsorise`; `regress` with several models a table and one sample across them; fixed effects written as interactions (`sic2#fyear`).
- **Free-form code read the plan's output.** The first run saved the merged panel (`save`) and its robustness script read it. That is a good bridge and should be the documented one; lineage should mark the robustness script's outputs as off-plan, as the design says.
- **Small things.** The second run compiled without calling `check_plan` first (harmless: compiling checks). One agent was unsure whether the server kept the plan between calls; the instructions should say that the draft lives in frds and that `check_plan` and `compile_plan` read the saved file, and `compile_plan` should say when the saved file differs from the draft.

## What the plan format should change

- **Keep TOML.** Agents never wrote it: the tools did, so it had no errors of format. Its reader is the researcher, and it reads well.
- **One line per definition.** `define = { lev = ..., size = ..., roa = ... }` on one line grows hard to read. Write it as a `[step.define]` table, one formula a line, when there are more than two.
- **A `note` on any step**, for why it is there ("the standard screens"; "the later record of a firm that changed its fiscal year end"). The agents explained their choices in the chat, which the plan then lost; a reviewer of the plan needs them.
- **`regress` takes several models**, each a column of one table on the same sample, and fixed effects as interactions (`fe = ["gvkey", "sic2#fyear"]`).
- **A plan's inputs made outside the plan are named as such** (see above).

## Does one script per plan read well?

My reading, which needs yours: the point is whether a researcher can review it. I think yes, at this size. Each step is a section headed by its id, kind and mark, and each assertion sits under the step it checks. The Stata script reads like one a researcher would write (`keep if`, `bysort … keep if _n == _N`, `isid`, `xtset` and `L.at`, `merge m:1 … keep(master match)`, `reghdfe`, `esttab`). The Python script is longer: the Measures engine's helper for lags (`prev`) is written into every `construct` step that lags. It should be written once at the top. With a dozen steps and a few tables the single script should still read well; splitting it is not needed yet.

## Not tried

- R; monthly data (CRSP), where a lag is by month; large files: checking the whole plan took about a second here, and re-checks every step on each change, which will need each step's result kept by its mark for files the size of CRSP's daily file.
- An agent recovering from a failing check (above).
- Literature's suggestions in `suggest_steps` (no papers in the throwaway project).
