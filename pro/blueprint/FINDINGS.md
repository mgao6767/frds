# Blueprint: what the spike found

The spike (then `spike/`, throwaway; its engine is now in `pro/plugins/blueprint/engine`) tried phase 1 of the design in `docs/superpowers/specs/2026-12-08-study-pipelines-design.md`: an MCP server in Node with the planning tools, four step types (`restrict`, `construct`, `merge`, `regress`, with `load`) checked in DuckDB and compiled to Stata and Python through the Measures engine as it is. It was tried on a slice of Compustat's annual file and its company names file (fiscal years 2005 to 2020), copied out of the WRDS files into a throwaway project. Nothing here records a value of the data.

## The five criteria

1. **An agent builds the plan through the tools.** Two runs of a coding agent, run headless, each given only the MCP server and a one-paragraph research question, in a fresh copy of the project. Both built the whole plan with `add_step` and `change_step`. In both, the saved `blueprint.toml` is byte for byte the plan text the tools answered, and the saved `study.py` is byte for byte what `compile_blueprint` answered: no plan or script was written by hand. Each run took a minute or two and cost about US$0.55 to 0.61.
2. **The four planted mistakes are caught** (`node pro/blueprint/test.mjs <project>`), each at the step that makes it, with what to do:
   - Screens left out: `vars` fails, "a lag needs one row per gvkey × fyear, and N keys repeat in screened. Restrict first (for Compustat, the standard screens and the latest record per firm and year)", and the steps after it wait.
   - A wrong merge relation (`1:1` for firm-years onto firms): "The data are m:1: is expect = "m:1" what you mean?"
   - A constant regressor (`sic` with firm fixed effects): "sic does not vary within gvkey: the gvkey fixed effects absorb it".
   - A missing column: "no column roe in panel (construct it first, or check its name)".
3. **The compiled Python matches a hand-written pyfixest reference** (`pro/blueprint/reference.py`, written without the engine): the rows used, every coefficient and every standard error are identical to the last digit, on the script as last compiled. Every assertion in it held, the number of rows used among them, which the check works out itself (missing values and singletons left out, as reghdfe and pyfixest do).
4. **The compiled Stata script runs in Stata 19** (StataNow, with reghdfe, ftools and estout as installed), from start to end: every one of its assertions holds and the table is written. reghdfe's estimates agree with pyfixest's on the same rows: coefficients to about 1e-14 relative (floating point), standard errors to about 1e-9 (the tolerance of reghdfe's iterative demeaning).
5. This file.

## Checks as assertions: a gap, closed

The goal asks that each check also be an assertion in the code. A review found three that were not, as first written:

- **The rows a merge matches.** The code asserted the rows after the merge, which for `keep = "left"` under `m:1` equal the left side's whatever matched. Now the rows found on both sides are counted in the check (as Stata's `_merge == 3` and pandas' `indicator` count them) and asserted.
- **A regressor the fixed effects absorb.** Nothing was asserted. reghdfe and pyfixest both leave such a regressor out and go on (pyfixest without a word: it is simply not among the coefficients). Now Stata asserts each regressor's standard error is positive and not missing, and Python that each regressor is among the coefficients.
- **The clusters.** Stata asserted them; Python did not. Now both do.

`pro/blueprint/tamper.py` runs the compiled Python, compiled for the data as it was, on three copies each changed in one thing. All three stop at an assertion:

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
- **Small things.** The second run compiled without calling `check_blueprint` first (harmless: compiling checks). One agent was unsure whether the server kept the plan between calls; the instructions should say that the draft lives in frds and that `check_blueprint` and `compile_blueprint` read the saved file, and `compile_blueprint` should say when the saved file differs from the draft.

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

## A study for a paper (second round)

The question was whether the workflow can produce a study whose tables go into a paper as they are. The spike gained what the first runs went free-form for, and what this test found missing:

- `winsorise`, per column and optionally within each year. A quantile is Stata's default definition, worked out exactly in every language (Stata's `_pctile` returns it rounded to float precision, so the spike sorts and picks the order statistics itself);
- `regress` with several models a table on one sample, interacted fixed effects (`sic2#fyear`), variable labels, a caption, a LaTeX label and notes; the standard errors' clustering and the stars are said by themselves;
- `summarize`, a table of summary statistics;
- `x != missing` in conditions; a `note` on any step; every formula function documented;
- a check that fails when the latest record of a firm-year cannot be chosen (a tie);
- in `describe_dataset`, a date's range, so a date read wrongly shows.

**Agreement.** A plan with Compustat's screens, the company file, financials and utilities left out, five variables, winsorising within each year, a summary table and three columns of fixed effects (year; firm and year; firm and industry × year) runs in Stata 19 and in Python with every assertion holding. The winsorised data are identical in every row; the record kept for each repeated firm-year is the same; the models use the same rows, with coefficients equal to about 1e-14 and standard errors to about 1e-9; and both tables are the same in every cell as printed (24 and 33 cells). The plan the agent built itself (below) also runs in Stata with its 35 assertions holding and the same estimates.

**What the agents did with a publication brief** (two runs; the brief asked for tables to go into a paper as they are, following the field's conventions, and named nothing else):

- Both built the whole study through the tools, every step passing at once: the standard screens, the company file with financials and utilities left out (frds's suggestion), the regression of leverage on lagged profitability that the capital-structure literature runs, winsorising, a summary table and four or five columns of fixed effects, with notes on the steps and, in the second run, captions and notes on the tables.
- **They found what frds missed.** The first agent saw that the throwaway data's `datadate` was one date in every row: the spike's own data setup had read SAS's day counts as nanoseconds. frds's checks did not see it, because a `latest` with every row tied still picks a row. Now a tie fails the check, `describe_dataset` gives a date's range and says when it is the same in every row, and the setup reads the dates as SAS writes them.
- **The tables were the last thing done by hand.** The first run rewrote both tables in free-form code, estimating the regressions again, to add captions and notes. The second, with captions and notes in the plan, still retypeset the Python tables, reusing frds's fits this time, because pyfixest's `etable` output was "not paper-ready". frds now writes the Python regression table itself, in the layout Stata's `esttab` gives, so the two languages' tables are alike and ready as they are.
- Both still wrote a short script to look at the data first, and wanted to compile the LaTeX to look at it (not allowed in these runs).

**Still to do.** A table's notes could be written from the plan itself (the sample from the restrictions, the definitions from the formulas and labels, the winsorising from its step), where now the agent writes them; minus signs in Stata's tables are hyphens (`esttab` writes them so) where Python's are `$-$`; a third run would tell whether an agent now leaves the tables as they are.

## A real project's pipeline (third round)

The question was whether the workflow can reproduce, pretty closely, the empirical pipeline of a real project: about 400 lines, a Python bridge from five raw licensed extracts to two canonical files, then Stata scripts that build a measure for groups of entities, a panel and two regression tables (with a summary table and a figure). The project's own folder was only read; everything ran in a scratch copy, and nothing of it is in this repository. The figure was left out.

**The reference first.** The project's own pipeline, rerun here from its raw extracts with its root path changed, reproduces every saved output, ignoring line endings: so these outputs are what a plan can be held to.

**What the plan needed that the spike did not have** (now in `expr.mjs` and `steps2.mjs`, the engine handing steps to them):

- one expression language for rows kept, new columns and group statistics, with text (missing is `""`, as in Stata), dates (`year()`, `month()` as Stata's monthly number, `ym()`), `inrange()`, `contains()` (literal words, ignoring case: regex dialects differ between the languages), `lower()`, `trim()`, `missing()`, `if()`, `coalesce()`;
- `select` (columns, renames, exact duplicates), `aggregate` (one row per group: count, sum, mean, median, min, max, mode with Stata's minmode, count of distinct values, and `same()`, the value every row of a group shares, checked), `annotate` (a group's statistics on each row, as `egen` with `by`), `restrict` with one row per key (the largest of a column, a tie failing the check), Parquet read in Stata 19 (`import parquet`), and merges that match a missing key to a missing key, as Stata and pandas do (the check counts them).

**Result.** A hand-written plan of 38 steps, from the raw extracts to both tables, passes its checks (about a minute on this data), compiles to a Stata script and a Python script, and both run from start to end with every assertion holding (69 in Stata). Against the project's own outputs:

- the bridge's canonical file: the same rows, and every column checked identical in every row;
- the group measure: the same groups, the same mode and count for each, the mean equal to 7.5e-8 (the project keeps it in single precision);
- the panel: the same counts in its sample flow, the same rows, its variables equal to 1e-6 (single precision again), every month the same;
- the first table: the plan's Stata gives the project's printed estimates exactly, to the six decimals printed, in all four columns; the second table to within 5e-6, as single precision allows.

The plan's Python agrees with its Stata to about 1e-7 everywhere but one column's standard errors: its two-way clustered variance is not positive semi-definite, and reghdfe adjusts it where pyfixest does not (setting negative eigenvalues to zero closes most of the gap, not all, so reghdfe's adjustment is something more). The compiled Python now says so when it happens.

**What running it in Stata found** that the checks in DuckDB could not: a mode that keeps its source's name cannot be made by `egen` while the source is there; Stata's names are 32 characters at most; and a step that only reads its input (a regression, a summary) leaves that input in memory, which the compiler had not tracked. Each is fixed; the lesson is that a plan's checks must be run in every target language, not only in the checking engine.

**What the original relies on** that a plan makes explicit: its variables are single precision (Stata's `gen` without `double`), so a plan in double agrees to about 1e-7, not the last digit; and it keeps "the first row" of each group, which is well defined only because the columns used later are the same on every row, which `same()` now checks.

## A script that reads with little effort (the protocol)

A compiled script is read by someone checking a study, so each step now opens with the same block, in Stata and Python alike: its number, operation and name, then `What` (a sentence frds writes from the step: formulas exactly as written, conditions in words), `Why` (the plan's own reason), `In` and `Out` (with the rows the check found), `Params` (only the settings the rest does not show) and `Checks` (what its assertions hold the run to). A list of every step heads the script. The code under it is what a person would write: a guard against Stata's missing values only where a comparison needs one, `bysort g: keep if _n == 1` for one row a group where the check found the rows agree, and no needless `recast`.

The protocol is given to agents with the tools: one operation a step; an id that names the data it makes; and a `why` on every step, which `add_step` refuses to do without. A plan written by hand may leave it out, and the script then says it is missing.

A paraphrase of a formula is a risk: the first version of `What` dropped brackets (it read a * (1 - b) as a * 1 - b). Formulas are now shown as written; only conditions are put in words, with brackets where the order of operations needs them.

The block is now a docstring for people and programs alike: tagged lines (`@step n @op kind @id id @mark hex`, then `@purpose`, optional `@reference`, `@operation`, `@input` and `@output` as `id rows=n`, `@unit`, `@asserts`), continued lines indented under their value, so one pattern parses every step back into a record. It does not repeat the parameters: the plan file is the specification, and the code is under the docstring. `@unit` (what one row is) is printed only where the check found one row per those columns, and a contents list of every step with its rows and unit opens the script: read down, it is the sample's flow. A step may cite the paper or convention it follows (`reference`, optional; agents are told to leave it out rather than guess).

Tags with `@` on every line read as markup, not as a document. The docstring now uses plain labels from a fixed vocabulary in fixed columns (`Purpose:`, `Reference:`, `Operation:`, `Input:`, `Output:`, `Unit:`, `Asserts:`, values from column 14, continued lines indented to it) under a title line `Step 6  merge  panel  [e3698ecd]`: as easy for a person as a form, and still one pattern for a program. Row counts carry thousands separators and line up; a unit reads `gvkey × fyear`.

Reuse without indirection (defs.mjs). A plan may name constants (values: a year, a month, a threshold, a text), expressions (formulas) and templates (a few of frds's own step types with typed parameters: column, number, text). They are expanded before the plan is checked, so every step is checked and asserted as if written out, and the compiled script has no macro, program or function: each value and formula is written where it is used. The script opens with the contents and then the definitions, each with its value and why; a step's docstring adds `Uses:` (the definitions it relies on, by name, with their values) and `From:` (the template and its arguments), and its Operation shows the formula as the plan writes it, with the names. Guards: every definition says why; an unused one is an error and an expression or template used once a warning; a constant cannot read a column; nothing may be defined by way of itself; a template cannot contain another template, a regression or a load. Rewriting the real pipeline's plan with twelve constants, three expressions and one template applied three times left every row and estimate as before. Custom code (an escape hatch for what no step type covers) is not built yet; it would be marked unchecked wherever it appears.

A review after every check (review.mjs), the same for every step type. A plausible statistic hid a question: the median of a spread per facility, where the spread is a facility-level figure repeated on each of the facility's pricing rows, so the median changed nothing, and the step's Purpose restated the operation instead of saying so. The fix is not to that step but to what frds asks of every step:
- Every operation changes something. frds warns where a condition removes no row, a duplicate drop drops none, a one-per-key choice chooses nothing, a statistic is taken of values that never differ within a group (use same(x), which the script now asserts), a constructed column has one value or none, or a definition shares a name with a column. A step kept only against a later extract is declared `guard = true`: the docstring notes it changes nothing here, and frds warns if it ever does.
- What a statistic discards is reported (Found), so the choice reads as a choice and needs its reason.
- Purpose is why, Operation is what. The protocol says so and asks the agent to look at the data first; a Purpose that only describes the step is flagged. The flag is a heuristic (it opens as a description, or its words are the operation's): it caught four of the real plan's descriptive purposes and missed more, so the protocol carries most of the weight.
- The definitions block says where each definition is used.
On the real pipeline the review raised the no-op median, a duplicate drop and a one-per-key choice that changed nothing, and a constant named as a column; once the plan answered them (same(), two guards, a rename, every Purpose rewritten as a reason), the results were as before.

## Version 1 of the blueprint language: the operations redesigned, and versions

The operations had grown one at a time: rows were removed in three places, columns added by three operations and a separate lag engine, and two names (select, restrict) came from traditions that use them for different things. Compared with relational algebra, SQL, dplyr and tidyr, PRQL and Stata, the set is now eight operations that change data, each with one kind of effect (load, select, filter, derive, aggregate, join, append, reshape), and two that write tables (estimate, table). Grouping and order are arguments; computation is functions: group functions (count, sum, mean, median, min, max, sd, winsor) over derive's `by`, and panel functions (lag, lead) over the data's entity and time. A group or panel function may sit inside a larger expression (`at - mean(at)`): the compiler computes it into a temporary column first, as a person would with egen. One expression language replaces three (the condition parser and the Measures formula engine are gone from plans). See docs/superpowers/specs/2026-12-09-study-operations-design.md.

Versions: a plan says the version of the blueprint language it is written in; frds reads every version it has written, upgrading old plans as it reads them, by upgrades kept forever. Within a version only additive changes; anything that changes meaning takes a new version and an upgrade. A plan newer than frds is refused.

Tested:
- Upgrading keeps meaning. Three plans saved before the redesign (the Compustat regression, the publication plan, and the 41-step replication with its constants and template) were read as files, upgraded, compiled and run in Stata and Python: every table and saved dataset is byte for byte the one the old engine's scripts wrote (the old engine run from a worktree of the previous commit, with the same harness), but one line of one Python table, where a coefficient that rounds to zero is now written -0.000, as Stata writes it (below).
- What version 1 adds works the same in both languages: group functions inside expressions, winsorising within years, lag across gaps in a firm's years, lead, append with a source column, reshape to wide and back, a join keeping only unmatched rows, and descriptive tables of chosen statistics. Each dataset the Stata and Python scripts saved is the same set of rows (numbers to 1e-9).
- Found on the way: derive built each stage as a view on the one before, so DuckDB worked the whole chain out again for every query (over ten minutes for a step of fourteen columns); stages are now tables (seven seconds). The Python table writer dropped the sign of a negative coefficient that rounds to zero, where esttab writes -0.000; it now writes it as esttab does. A test harness that removed `estimates clear` let a descriptive table pick up the previous regression; the harness, not frds, was wrong.
- The planted mistakes are still caught, and two more: a version-0 step in a version-1 plan, and a plan newer than frds. The plan view shows version-1 plans and still shows version-0 files, saying frds upgrades them.

## Speed

Measured, not guessed, on the 41-step replication (945,000 rows):

| | old engine | version 1 |
|---|---|---|
| a first check of the whole plan | 65 to 95 s | 4.4 s |
| the plan checked again, unchanged | the same again | 0.02 s |
| one late step changed (step 31 of 42) | the same again | 0.8 s |
| compiling, each language | a whole check again | 0.04 s |
| the compiled Python script, run | | about 5 s |
| the compiled Stata script, run | | 16 s (Stata's own sorts, mode and joins on 945,000 rows; 4 s of it the two guard steps) |

What made the difference:
- Each step's data is stored once (a DuckDB table, in memory and spilling to disk past DuckDB's memory limit): the steps after it read a table, not a chain of views worked out again from the files by every query. A database file on disk instead was three times slower for a first check.
- A step is known by a key (its specification, its inputs' keys, and for a file its size and when it changed). A step whose key was seen is not checked again; only a changed step and the steps after it are. Adding a step to a long plan, or compiling it, costs the new work only. The cache keeps the plan as it is and as it was, so going back costs nothing; anything older is let go.
- derive's stages were views on views (over ten minutes for one step of fourteen columns); they are tables.
- pandas' mode was a Python function called group by group (2 of the script's 7 seconds); it is one vectorised count.

Four plans, each compiled and run in both languages, in 52 seconds, with every comparison above.

## A second real project: data-intensive, not WRDS

A project built from public filings and text documents rather than WRDS: 1.5 million filed records, 1.2 million matched mentions and 15.5 million measurement rows, in compressed CSV. Its analysis dataset and headline table were rebuilt by a 44-step plan, written as a TOML file, from the project's intermediate files (read in place, nothing written there). Two of its steps were left out of the plan and said so: a fuzzy spatial de-duplication of repeated filings (its output, a map of dropped to kept records, is read as an input), and the resolution of ambiguous matches that name several records at once ("a;b").

Results: the same 938,968 records as the project's own dataset; every derived variable identical in every record (its category, size, period, measure, result, and the result's percentile rank within its group), and the outcome identical in all but 154 records, each of them one the left-out ambiguous-match step credits; the published table's coefficients and standard errors equal to three decimals in every cell but one (0.001, a coefficient where those records matter). Checking and compiling took 39 seconds, the compiled Python 40.

What the plan needed that version 1 did not have, added without changing what any existing plan means:
- Ordered functions in derive, over the rows of each group in an `order` that must tell rows apart and have no missing value: previous(x), cumsum(x), cummax(x). Merging overlapping periods into continuous ones is three of them.
- rank(x), the average rank within the group, as Stata's egen rank and pandas.
- days(d), ymd(y, m, d), number(x), inlist(x, ...), upper(x).
- A join of every pair of rows with the same keys (m:m, as Stata's joinby) and a condition on the pairs (`where`), for a date inside a period.
- A model's own rows (`where`, as Stata's if), so columns of one table can use different samples.

What the project's data showed about frds:
- DuckDB's CSV reader guessed from a sample that a file had no quoting, and failed far into it; files are now read as pandas and Stata read them (double quotes, types from every row). Stata cannot read compressed files, and is told so; Python reads text columns as text.
- min() and max() of a date failed (a test for NaN that exists only for numbers).
- A missing-key warning fired where the other side had no missing keys to match.
- A blank text fixed effect was a group to pyfixest and missing to Stata, so the languages used different rows; a blank text in a model is now missing in every language.
- The review found two of the original's operations change nothing: a group's maximum where every group was one row, and a minimum and maximum of a window every row of the group already shares.

Not built: splitting one row into several by a delimited text (as tidyr's separate_rows, or Stata's split and reshape), which the left-out ambiguous-match step needs; and the counts publication tables put under a regression (fixed-effect groups, clusters, the outcome's mean).

