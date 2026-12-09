# Blueprint: the operations, the expression language, and versions

Part of [Blueprint](2026-12-08-study-pipelines-design.md). Status: built (`pro/plugins/blueprint/engine`), version 1 of the blueprint language.

## Why

The first plans grew an operation whenever a need came up: rows were removed in three places (`restrict`'s condition, its one-per-key choice, `select`'s duplicate drop), columns were added by three operations (`construct`, `annotate`, `winsorise`) and a fourth engine (lags), and the names came from traditions that use them for different things (relational algebra's *restriction* is SQL's `WHERE`; SQL's `SELECT` is relational *projection*). A plan is meant to be read with little effort and to last: a small set of operations that a reader learns once, and that new needs extend without breaking old plans.

## Goals

- **A closed set of operations**, each with one kind of effect on the data, its own checks and its own assertions in the compiled script.
- **New computations are functions**, never new operations: the expression language grows; the operations do not.
- **Versioned**: a plan states the version of the blueprint language it is written in; every older plan keeps its meaning under every newer frds.
- Non-goal: a general programming language. What the operations and functions cannot say goes to a custom step (not built), marked unchecked.

## What established tools converged on

| Effect | relational algebra | SQL | dplyr / tidyr | PRQL | Stata | frds v1 |
|---|---|---|---|---|---|---|
| read | relation | FROM | read_* | from | use, import | `load` |
| columns: keep, drop, rename | projection, rename | SELECT list | select, rename | select | keep/drop vars, rename | `select` |
| rows: remove | restriction | WHERE, DISTINCT, QUALIFY | filter, distinct, slice_* | filter, take | keep if, duplicates drop | `filter` |
| columns: compute | extended projection | expressions, window functions | mutate (+ group_by) | derive (+ group, window) | generate, egen, bysort | `derive` |
| one row per group | grouping | GROUP BY | summarise | aggregate | collapse | `aggregate` |
| combine side by side | join | JOIN | *_join | join | merge | `join` |
| combine stacked | union | UNION ALL | bind_rows | append | append | `append` |
| reshape | — | PIVOT, UNPIVOT | pivot_longer, pivot_wider | — | reshape | `reshape` |

Grouping and row order are arguments, not operations (dplyr's `group_by`, PRQL's `group`, SQL's `OVER`). Lags, group statistics and winsorising are functions (SQL window functions, Polars expressions, Stata's `egen`).

## Approaches considered

1. **Eight data operations and one expression language** (chosen). Operations for effects on shape; computation in functions.
2. One query operation per step (a SQL block). Fewest concepts, but one step does several things, so its checks, row counts and docstring become vague.
3. Stata's commands. Familiar, but inherits Stata's own overlaps (`keep` for rows and columns, `generate` and `egen`), and reads awkwardly in Python.

## The operations (version 1)

Every step: `id`, `op`, its inputs (`from`, or `left` and `right`, or a list for `append`), `why` (required), optional `reference`, `guard`, `save`.

| op | effect | parameters | asserts |
|---|---|---|---|
| `load` | read a project file (.dta, .csv, .parquet) | `file`, `roles` (entity, time) | rows |
| `select` | keep, drop or rename columns; rows unchanged | `columns` or `drop`, `rename` | rows |
| `filter` | remove rows | `where` (expression); `distinct`; `by` with `first` (an order, `-x` for largest first: the first row of each group) | rows; no tie for `first` |
| `derive` | add or replace columns; rows unchanged | `define` (name = expression, in order); `by` (groups for group functions) | rows; winsorised counts |
| `aggregate` | one row per group | `by`, `compute` (name = statistic) | rows; `same()` holds |
| `join` | combine side by side | `left`, `right`, `on`, `relation` (1:1, m:1, 1:m), `keep` (left, matched, all, unmatched) | rows; rows matched; relation |
| `append` | stack datasets | `from` (a list), `tag` (a column naming each row's source) | rows |
| `reshape` | long to wide or wide to long | `to` (long, wide), `i` (keys), `j` (the column of suffixes), `stubs` | rows; columns |
| `estimate` | regression models, one table | `models` (or one model), `method` (ols), `fe`, `cluster`, table options | N, every regressor estimated, clusters |
| `table` | a table of descriptive statistics | `columns`, `stats` (count, mean, sd, p25, p50, p75), table options | rows with each column |

`use` expands a template (see the reuse design); it is not a data operation.

## The expression language

One parser and type checker (`expr.mjs`) for `where`, `define` and statistics; it writes DuckDB (for the check), Stata and pandas.

- Row-wise functions: `log`, `abs`, `floor`, `min`, `max`, `if`, `coalesce`, `year`, `month`, `ym`, `inrange`, `contains`, `lower`, `trim`, `missing`.
- Group functions (in `derive`, over the step's `by`, or over all rows without it): `count()`, `count(x)`, `sum`, `mean`, `median`, `min`, `max`, `sd`, and `winsor(x, low, high)` (Stata's default quantile, exactly).
- Panel functions (over the data's roles, entity and time): `lag(x, n)`, `lead(x, n)`: the value n periods away, by period not by row, missing where that period has no row.
- `aggregate` takes statistics of columns: `count()`, `count`, `sum`, `mean`, `median`, `min`, `max`, `mode`, `count_distinct`, `same`.

A group or panel function may sit inside a larger expression (`x - mean(x)`): the compiler computes it into a temporary column first, as a person would with `egen`.

## Versions

- A plan says which version of the blueprint language it is written in: `[study] version = 1`. A plan without it is version 0 (the operations before this design: `kind` instead of `op`).
- **frds reads every version it has ever written.** Reading a plan upgrades it, one version at a time, by upgrade functions that are kept forever and tested on saved plans. An upgrade preserves meaning: the upgraded plan compiles to scripts whose results are those of the original.
- **Within a version, changes are additive only**: new operations, new functions, new optional parameters whose absence means what it meant before. Renaming, removing or changing what something means takes a new version and an upgrade that rewrites old plans to keep their meaning.
- A plan written for a newer version than frds knows is refused, with a message, rather than read wrongly.
- Every function and operation records the version it arrived in (`since`).
- The tools write plans in the current version; the compiled script names the plan's version in its header. Upgrading changes the steps' marks, so a script compiled from the old plan shows as needing a recompile.

The upgrade from 0 to 1: `kind` → `op`; `restrict` → `filter` (`keep` → `where`; `one_per` → `by` and `first = "-largest"`; `latest` → `by` the entity and time, `first = "-by"`); `select` with `distinct` → `select` then `filter` with `distinct`; `construct` → `derive` (`only(x, c)` → `if(c, x, missing)`); `annotate` → `derive` with `by`; `winsorise` → `derive` replacing each column with `winsor(x, low, high)` over `by`; `merge` → `join` (`expect` → `relation`); `regress` → `estimate`; `summarize` → `table`; `note` → `why`.

## Tests

- **Upgrade**: three plans saved before this design (a Compustat regression, a publication plan, a 41-step replication) are read as files, upgraded, compiled and run in Stata and Python; every table and saved file must equal the one their version-0 scripts produced.
- **New operations and functions**: `append`, `reshape` both ways, `join` keeping unmatched rows, group functions inside expressions, `lag` with gaps, checked in DuckDB and run in both languages with equal results.
- The planted-mistake tests, the plan view's test.

## What is left to the builder

The parameter names above are the decision; the docstring wording of each operation, and how the check reports each fact, follow the existing conventions.
