# Blueprint

Status: design, for review. December 2026. First called study pipelines, then study plans; the feature is Blueprint, and a study's blueprint is the file `blueprint.toml`. In frds Pro as a preview.

## What it is

> frds turns an empirical study into a blueprint. Each step (load, select, filter, derive, aggregate, join, append, reshape, estimate, table) is a specification that frds checks against the data and compiles into standard code in the researcher's language. Agents and people build a study by declaring steps. frds makes each step do what it says, the same way every time, and keeps the record of how every number was made.

This paragraph is how the feature is described, in the app (the plugin's description in Settings ▸ Plugins), on the website (frds Pro's page and the guide), in `pro/README.md` and here, in the same words; a change to it is made in all of them. The rest of this document says what stands behind each of its claims, and where their limits are.

## Why

Language-model agents can now do much of an empirical study, but each writes its scripts its own way: a merge in one style here, a regression with hand-rolled clustering there, tables collected three ways. The researcher then has to read all of it to trust any of it, which is most of the work the agent was meant to save. Yet most of a study's steps have a standard way of being done (in Stata, `reghdfe` for regressions with fixed effects and `esttab` for tables), and most mistakes are of a few kinds: keys that are not unique, merges that multiply rows, lags taken by row rather than by period, missing values compared as numbers.

frds already holds what is needed to do better. It knows the project (which script makes which file, each dataset's columns and statistics, what Data check found, what the papers in the literature folders use), and Measures already turns one definition into the same code in five languages, checked on real data. Study pipelines put these together: a step is declared once, checked against the data, and compiled into code that is the same every time.

## Goals

- A study can be read as a list of declared steps. Reviewing the plan is enough to know what was meant; frds can show that the code in the project is exactly what the plan compiles to.
- Every step's assumptions are checked against the data before any code is written, the steps after the first included: frds works the data steps out itself to check what follows them.
- What was checked is also asserted in the generated code, so a run on different data stops instead of going on.
- The generated code is ordinary code in the project's language and the field's standard style. It runs without frds, so it can go in a replication package as is.
- Agents reach all of it through MCP; people through the app and the same plan file.

## Non-goals

- Running the researcher's code. frds writes and runs nothing in the project (its promise, enforced by `own.rs`). The agent or the researcher writes the generated code to the path frds names and runs it.
- Covering every analysis. Steps cover the backbone of a study; anything else is free-form code, which frds keeps visible but does not check.
- An estimation library. Estimates come from the established packages (`reghdfe`, `fixest`, `pyfixest`) when the code runs; frds estimates nothing itself.

## Anti-goals (failures even if it works)

- A black box: a number whose making cannot be read in the plan and the generated code.
- Lock-in: a pipeline that needs frds to run or to be understood.
- frds writing into the project, or running a researcher's code.
- Silent fixes: a step that changes the data to make a check pass (dropping duplicates, say) without that being a declared step.
- Claiming more than is known: frds saying a number was made by the plan when it can only say the code on disk matches the plan.

## Concepts

### The plan file

A plan is a plain-text file in the project, `blueprint.toml` at its root by default (a project may have several, `studies/*.toml`). The agent or the researcher writes it; frds reads it, checks it and compiles it. It is versioned in Git with everything else and belongs in a replication package.

The example below is for Compustat's annual file (`funda`) and a file of the project's own with a credit rating for each firm and year (`ratings.csv`: `gvkey`, `fyear`, `rating`). Every column it names is in those files, and it passes its own checks except where noted.

```toml
[study]
name = "Leverage and profitability"
language = "stata"                  # stata | r | python
script = "code/frds/study.do"       # where the generated script is to be written

[[step]]
id = "funda"
kind = "load"
file = "data/raw/funda.dta"
roles = { entity = "gvkey", time = "fyear" }

[[step]]
id = "screened"
kind = "restrict"
from = "funda"
keep = "indfmt == 'INDL' and datafmt == 'STD' and popsrc == 'D' and consol == 'C' and at > 0"

[[step]]
id = "vars"
kind = "construct"
from = "screened"
define = { lev = "(dltt + dlc) / at", size = "log(at)", roa = "ib / lag(at)" }

[[step]]
id = "ratings"
kind = "load"
file = "data/raw/ratings.csv"
roles = { entity = "gvkey", time = "fyear" }

[[step]]
id = "panel"
kind = "merge"
left = "vars"
right = "ratings"
on = ["gvkey", "fyear"]
expect = "1:1"                      # checked: the keys are unique on both sides
keep = "left"                       # firms without a rating stay, with rating missing
save = "data/clean/panel.dta"       # optional: an intermediate kept as a file

[[step]]
id = "main"
kind = "regress"
from = "panel"
y = "roa"
x = ["lev", "size"]
fe = ["gvkey", "fyear"]
cluster = ["gvkey"]
table = "out/table2.tex"
```

The screens in `screened` are what make Compustat's annual file unique by firm and year. Without them the check on `lag(at)` in `vars` fails: a lag needs entity × time to be unique, and frds says so with the duplicate rows, before any code exists.

### How a plan is written

A study has two phases of different natures.

**Planning is judgement**, and the agent does it with the researcher, consulting frds as the expert on the project. The agent does not write the plan from memory; it builds it through frds:

1. It asks what is there (`describe_project`, `describe_dataset`): the datasets, what each is (frds recognises Compustat's annual file, CRSP's monthly file and the others Measures knows), their keys and whether they are unique, their columns, statistics and roles, and what Data check found.
2. It asks what is usually done (`suggest_steps`): for a recognised dataset, the standard steps frds knows (Compustat's screens, a lag by fiscal year, the file that links Compustat to CRSP), from the same tables Measures is built on; and, from Literature, how papers in the project's literature folders specify the same relation (their fixed effects, clustering, controls), each with its quote and page. Suggestions are offered, never added by themselves.
3. It adds, changes and removes steps (`add_step`, `change_step`, `remove_step`). frds checks each step as it is added, against its schema and against the data, and answers with the check result and the whole plan as text. A mistake shows at the step that made it, and the plan's text is always well formed, because frds writes it.
4. It saves the plan in the project (frds writes nothing there), and the researcher reviews it, on the plan's page in frds or as a diff in Git. **Approving the plan is the researcher's checkpoint**: the one place their judgement is asked for, and short to read.

The plan file may also be edited by hand; `check_blueprint` checks it the same way, whoever wrote it.

**Execution is mechanical.** Once the plan is approved, nothing is left to decide: compile it, write the script where the plan says, run it, and confirm with `verify_plan` and lineage that what is on disk is what the plan compiles to. Any agent with a short fixed instruction can do it, and the instruction is part of what `frds-mcp` gives the agent.

### Steps

A step is the one abstraction. Every kind of step has the same parts:

- **Inputs**: earlier steps or files, with a role mapping (`entity`, `time`, and the step's own roles: outcome, regressors, fixed effects, clusters). Roles, not column names, are what a step type knows, so a step works on any dataset frds can read, from WRDS or a coauthor's CSV alike. frds proposes roles from what Data check infers (identifiers, times, measurements); the plan states them.
- **Parameters**: what the step does, validated against the step type's schema.
- **Checks**: the step type's assumptions, tested on the data.
- **Assertions**: the checks again, written into the generated code.
- **Outputs**: what it hands to the next step, and, where declared, files: `save` for a dataset, `table` for a table.
- **Generators**: one per language, from the step to code.

A new kind of step fills in these parts and nothing else. Measures entries are already this shape, in small: a definition, the fields it needs, and code in five languages.

### Checking before running

frds checks every step before any code is written, including steps whose inputs are other steps' outputs. It does so by working out the data steps (`load`, `restrict`, `construct`, `merge`) itself, in its own DuckDB, in its own temporary folder, from the project's files, which it only reads. The formula language already prints SQL (Measures' fifth language), so a data step has an SQL form as well as its form in the plan's language. A regression's checks (no regressor constant within the fixed effects, enough clusters, the sample after missing values) run on the worked-out data too; the regression itself is not estimated.

Each step's check result is concrete: rows in and out, keys found unique or not (with example rows), how many rows a merge matched and how many it would lose, clusters counted. A failed check stops the step with that result, which the agent can act on. frds never repairs the data to pass a check: dropping duplicates or winsorising is a step of its own, declared in the plan.

Large files are worked out as Data check works them out: a quick check on rows read, or a check of every row when asked for, with the time it would take said first. A file only in the cloud is not read unless the person agrees, in the app, as now.

### Assertions in the code

What was checked is asserted in the generated code: in Stata, `isid gvkey fyear` before a lag, `merge 1:1 … , assert(master match)` with the expected counts reported, `assert` on the rows kept by a restriction where the plan says how many to expect. A run on data that differs from the data frds checked (a file replaced, a coauthor's version) stops at the first assertion that fails, instead of producing numbers from data no check saw.

### The generated script

frds returns code; it does not write it. A plan compiles to one script, at the path in `[study].script`, with a section for each step in plan order. Data passes from step to step in memory (Stata frames, R and Python data frames); a step with `save` also writes its dataset, and a regression writes its table. One script per plan keeps intermediates out of the project unless the plan asks for them: a study on CRSP does not leave a copy of CRSP for every step.

Each section starts with a comment naming the plan, the step and a hash of the step's specification. The script runs without frds, top to bottom.

### What frds can attest, and what it cannot

- **The script is the plan, compiled.** `verify_plan` compiles the plan again and compares the result with the script on disk, section by section. A section edited by hand, or compiled from an older plan, is named. This is the only claim frds makes about the code.
- **The outputs are older or newer than their inputs.** Lineage's existing out-of-date logic, run on the files the plan reads and writes: a table older than a data file it depends on is marked as possibly out of date.
- **Off-plan work is visible.** Lineage reads the generated script like any other, and the files it reads and writes are exactly those in the plan (a test holds frds's own readers of scripts to that). Files written by other scripts are marked "off-plan".
- **Not attested: what ran.** frds does not run the code and does not see it run. It cannot say a table was made by this script on these inputs, only that the script that would make it matches the plan and that the assertions in it would stop a run on different data. The app and the tools say so in those words.

## First step types

Four, enough for a first study:

- **restrict**: keep the rows where a condition holds, written in the formula language (comparisons, `and`, `or`, `not`, missing handled as in Measures: a comparison with a missing value is missing, and a missing condition drops the row). Check and assertion: the rows in and kept.
- **construct**: new variables from formulas in Measures' formula language (arithmetic, `lag(x, n)` by period, comparisons, `if`, `min`, `max`, `coalesce`, sums within a group and period). Checks: every column exists; entity × time is unique where a lag is used. This is the general escape hatch for custom variables.
- **merge**: two inputs on keys, with the expected relation (`1:1`, `1:m`, `m:1`) and what to keep (`left`, `matched`, `all`). Checks: the keys exist with matching types; the side that should be unique is; rows matched and lost, reported. Assertions: the relation (`merge 1:1` in Stata), and the share matched within what the check saw.
- **regress**: linear regression with fixed effects and clustering (instruments later), with its table. Checks: variables exist and are numeric; no regressor is constant within the fixed effects; clusters counted (a warning below 50); the sample after missing values. Generates `reghdfe … , absorb() vce(cluster)` and `esttab` in Stata.

`load` is implicit in a file input. Next, chosen from what agents keep writing by hand: winsorise, summary table, event study and difference in differences, instruments.

## How agents reach it

**As built (December 2026).** Not a separate `frds-mcp` program but frds itself: while frds is open and agents are turned on (Settings ▸ Plugins ▸ Agents, off until then), it answers MCP's Streamable HTTP at `http://127.0.0.1:4747/mcp`, for programs on this computer only, about the project open in it. So a user adds one address to their agent, and needs no Node, Python or copy of this repository; the licence and the promise not to write are the app's own. The tools and the engine stay JavaScript and run in a Web Worker of the Blueprint plugin, started on the first request; frds's backend (`src-tauri/src/blueprint.rs`) holds the endpoint and the DuckDB the engine checks in, reading the project's files only and running only statements that read. Nothing more runs at start than a thread waiting for connections, and frds starts as fast with agents on as off. The same modules run under Node for tests (`pro/blueprint`). What follows is the first design, kept for its reasons.

A command-line program, `frds-mcp`, that a coding agent starts over stdio. Tools:

- **Project**: the project's folders, files, lineage, a dataset's columns, statistics and inferred roles, where a variable is defined, Data check issues, Literature findings.
- **Planning**: `describe_project`, `describe_dataset`, `suggest_steps`, `step_types` (each type's schema and documentation), and `add_step`, `change_step`, `remove_step` (each checked at once, answered with the whole plan as text).
- **Plans**: `check_blueprint` (every step's result, for a plan however written), `compile_blueprint` (the script, for the path in the plan), `verify_plan` (the script on disk against the plan).

The agent's loop is the two phases above: build the plan through the planning tools, save it, have it approved, then compile, write the script, run it and verify.

**The index without the app.** `frds-mcp` uses frds's index, in frds's data folder. When the app is open, it keeps the index current and `frds-mcp` reads it. When it is not, `frds-mcp` brings the folders it is asked about up to date itself, with the same indexing code (a scan only reads what changed), writing only to frds's own folders under the same gate (`own.rs`). One process writes at a time, by a lock in frds's data folder; the other waits or reads. Files an agent creates during a session are seen on the next scan, which `frds-mcp` runs before answering a question about lineage. A folder that is in no project is not indexed: the tools say so and name the folder to add in frds.

**Licence and promises.** `frds-mcp` reads the licence the app keeps; the plan tools are frds Pro's and refuse without one. Its code is under `scripts/writes-check.mjs` like the app's: it writes only through `own.rs`, and starts no program.

In the app, a plan opens as a page: the steps in order with their check results, each step's specification and code, `verify_plan`'s result, and the outputs in lineage.

## Architecture

The formula language and its printers are TypeScript in the Measures plugin today; `frds-mcp` and the checks belong in Rust, beside the rest of frds Pro. The engine moves to a Rust crate (`pro/study`) that both use: Measures calls it through a backend command, and `frds-mcp` links it. The port is about 750 lines, and Measures' golden checks (`scripts/measures-check.mjs`, all 110 entries in five languages) become the test that the Rust engine writes the same code, character for character, before the TypeScript one is removed. Checks reuse Data check's engine (`pro/engine`) for roles, keys and panel structure, and DuckDB for working the data steps out.

## Testing

- Each step type compiled in every language it supports and run on real data (Compustat, CRSP), with results compared across languages and with hand-written reference code (`reghdfe` estimates to the last digit), as Measures entries are.
- Checks tested on made-up data with each mistake planted: duplicate keys, a 1:1 merge that is m:1, a regressor constant within a fixed effect, too few clusters, a screen left out.
- Assertions tested by running the generated script on data changed after the check: it must stop.
- `verify_plan` tested on a script edited by hand and on one compiled from an older plan.
- Lineage tested to read from each generated script exactly the inputs and outputs the plan declares.

## Phases

1. **A spike, first, to test the riskiest assumption: that agents write plans well and researchers can review them.** Throwaway: the TypeScript engine already runs under Node in `measures-check.mjs`. A small MCP server in Node offers the planning tools (`describe_dataset`, `suggest_steps` with Compustat's screens, `add_step` with the simplest checks in DuckDB) and `compile_blueprint` for `restrict`, `construct`, `merge` and `regress` in Stata. A coding agent is given one real study to do through it, and the researcher reviews the plan it saves. What it gets wrong in the format, what a researcher needs to see to trust the plan, and whether a one-script plan reads well decide the format before anything is built to last.
2. **Project tools in `frds-mcp`**, read only, with the index handled as above. Useful at once and free of risk.
3. **The engine in Rust**, Measures moved onto it with identical output.
4. **Plans in earnest**: the four step types in Stata, checks, assertions, compile, verify, and the plan page in the app.
5. **The test with an agent on a real project**, with and without `frds-mcp`: how much of the study goes through the plan, whether planted mistakes are caught, whether results agree, and how long a researcher takes to understand what was done. Then R and Python, and the next step types by evidence.

## Open questions

- Which of this is frds Lite and which frds Pro. A proposal: the project tools in Lite; plans in Pro.
- The plan's format in detail (phase 1 decides): TOML as above, or another that agents write with fewer errors.
- Whether the house style may be configured (`esttab` options, table layout), or is fixed so every plan's output looks alike.
- How much a check of every row may cost before frds asks: Data check's threshold, or one of its own.
