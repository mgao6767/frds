# Query Stata and SAS, out-of-date outputs, replication manifest

Three features from a user's review of frds (2026-12-06). All three are in frds Lite, keep frds read-only on the user's files, and run nothing.

## 1. Query reads every dataset format frds opens

**Why.** The site promises "check merge keys before writing the merge". But Query reads only what DuckDB reads (CSV, Parquet, JSON), while a finance project's raw data is mostly Stata and SAS.

**What.**
- A query may name any file frds can open as a dataset: `.dta`, `.sas7bdat`, `.xpt`, `.sav`, `.xlsx`/`.xls`/`.ods`, `.feather`/`.arrow` and `.rds`/`.rdata`, as well as what DuckDB reads.
- The syntax is the same as for CSV: `SELECT … FROM 'raw/funda.dta' JOIN 'raw/msf.sas7bdat' USING (permno)`. Relative names resolve against the project folders.
- "Query" appears in the menus of these files, as it does for CSV.
- A cloud-only file asks first, as now.

**How.**
- Before running, the query's sources are found as now (`query_sources`).
- Each source that names such a file is loaded through the engine, exactly as the viewer opens it (`Engine::open`, then `whole`, which loads a large file into a temporary DuckDB file).
- The source is then replaced in the query by that table. The replacement edits DuckDB's own syntax tree (`json_serialize_sql`, then `json_deserialize_sql`), so it never edits text and quoting can't fool it.
- A glob over such files (`'raw/*.dta'`) is refused with a clear message, because globs mix formats and sizes.
- A file loaded for a query is closed when the query has run, so a query leaves nothing in memory; a file already open in a tab stays open.

**Not done.** Arguments such as `read_stata(...)`, and globs over such files.

## 2. Outputs that may be out of date

**Why.** "Is Table 3 from the current sample?" Today Lineage marks only files changed since the last Git commit. Many co-authored Dropbox projects have no Git.

**Rule.** For every file a script writes that exists (a dataset, a table, a figure):
- It may be out of date if it is older than the script that writes it, or older than any existing file that script reads.
- "Older" means modified more than 2 seconds earlier, so file-system rounding is not a difference.
- It is also out of date, as a knock-on, if anything it is made from is out of date. Its reason then names that upstream file.
- A file both read and written by one script is not compared with itself.
- A file written by several scripts is judged against each of them.

**Shown.**
- In Lineage, a "May be out of date" section beside broken links and orphans lists each such file with one reason. For example: "older than 03_reg.do, changed 2 days later", or "made from clean.dta, which may be out of date".
- Each such node in the graph gets a mark.
- The words say "may", because sync apps and Git checkouts rewrite file times.

**Where.** It is computed in `Index::graph` as `ProjectGraph.stale`. File times are read with `std::fs::metadata`, which never downloads a cloud-only file.

## 3. Replication manifest

**Why.** At conditional acceptance, a journal's data editor asks for a README listing the data, the code and what produces each table and figure. frds already knows most of it.

**What.**
- A page, opened from Index ▸ Replication Manifest and from a button in Lineage, showing Markdown with a Copy button.
- frds writes no file. The user pastes the Markdown into their README.
- Sections:
  1. **Data**: every dataset, with its path, format, rows (when the header records them), number of variables, the script that creates it (or "not made by any script in the project", meaning raw input), and its source database. The source is filled only with a frds Pro licence, using Literature's dataset identification; otherwise a blank to fill in.
  2. **Code**: every script, with what it reads and writes, ordered so a script comes after the scripts that make its inputs. This is a suggested run order.
  3. **Outputs**: every non-dataset file a script writes (tables, figures, logs), each with its chain of scripts back to raw data.
  4. **Check before submitting**: broken links, orphans, and outputs that may be out of date (from 2).
- Paths are relative to the project folder that holds them.

**Where.** A Rust function builds the Markdown from `Index::graph`, the stored dataset headers and the file list; the command is `replication_manifest`. It is a new tab kind, `manifest`, rendered with the app's Markdown viewer styles and a Copy button.

## Approaches considered

- **Query, by rewriting SQL text with regular expressions.** Rejected: quoting and comments make that fragile, and DuckDB's own parser is already used to find sources.
- **Query, by registering a DuckDB replacement scan or a `read_stata` function.** Rejected: the Rust binding doesn't expose replacement scans, and it would mean a second loading path beside `Engine::open`.
- **Out of date, by running scripts or hashing contents.** Rejected: frds runs nothing, and hashing large datasets is slow. File times are cheap and honest enough, given the word "may".
- **Manifest, saved as a README file in the project.** Rejected for now: frds never writes into the user's folders. Copying keeps that rule.

## Checks

- **Rust tests:**
  - a query joining a `.dta` and a CSV;
  - a query on a `.sas7bdat`;
  - a glob over `.dta` refused;
  - out-of-date rules: older than the script, older than an input, knock-on, same file read and written;
  - the manifest's sections and run order on a small project.
- **End-to-end:**
  - Query on the demo's `funda.dta`, opened from the file's menu;
  - the Lineage section listing an out-of-date output;
  - the manifest tab showing all four sections, with Copy working.
