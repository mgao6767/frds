# Query Stata and SAS, out-of-date outputs, replication manifest: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Query can read Stata, SAS and the other formats frds opens; Lineage lists outputs that may be out of date; a Replication Manifest page turns the project into Markdown for a README.

**Architecture:**
- **Query:** query sources in frds-only formats are loaded through `Engine::open`/`whole`, then swapped into the query by editing DuckDB's own syntax tree (`json_serialize_sql` → `json_deserialize_sql`).
- **Out of date:** computed in `Index::graph` from file times, as `ProjectGraph.stale`.
- **Manifest:** a Rust function renders Markdown from the graph and the index; it is shown in a new `manifest` tab kind.

**Tech Stack:** Rust (Tauri 2, DuckDB, rusqlite), React + TypeScript.

**Spec:** docs/superpowers/specs/2026-12-06-query-stale-manifest-design.md

## Global Constraints

- frds never writes into the user's folders and runs nothing; the manifest is copied, not saved.
- Every new user-facing string is in `src/i18n` or `src-tauri/src/i18n.rs` in both `en` and `zh-CN`; `node scripts/i18n-check.mjs` reports 0 untranslated.
- Commits use `git -c user.name="Adrian Gao"`, with no AI attribution. Never run `cargo fmt`.
- `cargo clippy --all-targets -- -D warnings` stays clean, and `npx tsc --noEmit -p .` stays clean.
- The e2e build is `npx tauri build --debug --no-bundle`; never a plain `cargo build` before e2e.

## Review Focus

- **Big file.** A query on a large `.dta` (over the large-file size) loads it once, into the temporary database file, and does not run out of memory. Test: one query against a file with a lowered threshold.
- **Cloud-only file.** A `.dta` named in a query is asked about before loading (the existing `allow` runs before `open`). Test: `allow` returning an error stops the query, and nothing is loaded.
- **Name used twice.** The same `.dta` named twice in one query (a self-join) is loaded once and both places are replaced. Test: a self-join.
- **Git checkout.** All files get the same time; nothing is marked as out of date, because only differences over 2 s count. Test: equal times give no entry.
- **Folders and orphans.** A project with several folders gives manifest paths relative to the folder that holds each file, with the folder named. Orphans appear in the check list. Test: a manifest over two folders.

---

### Task 1: Query reads frds-loaded formats

**Files:**
- Modify: `src-tauri/src/engine.rs` (`query_with`)
- Modify: `src-tauri/src/engine/query.rs` (new `replace_sources`)
- Modify: `src/shell/menus.ts` (QUERYABLE gains the loadable extensions)

**Interfaces:**
- Produces: `fn replace_sources(conn: &Connection, sql: &str, map: &HashMap<String, String>) -> Result<String>`. It swaps each source name (as `query_sources` returns it) for a relation name; a relation `a.b` becomes schema `a`, table `b`.

- [ ] Tests in `engine.rs`:
  - `queries_read_stata_and_sas`: a join of `raw/funda.dta` (`meta::tests::fixture("funda_v118.dta")`) with a CSV on `gvkey` returns rows; a `.sas7bdat` fixture is counted.
  - `a_query_names_a_stata_file_twice`: a self-join.
  - `a_glob_over_stata_files_is_refused`.
  - `a_refused_stata_file_is_not_loaded`: `allow` errors, so `opened` stays empty.
- [ ] Implement:
  - In `query_with`, after the `allow` loop, for each source whose single file has `rows::loadable(..)` set, run `self.open(&file)` then `self.whole(&file, |rel, _| Ok(rel.to_string()))`, and map name → relation.
  - A glob whose matches include a loadable file is an error: new i18n key `error.query.globLoadable`.
  - If the map is not empty, the SQL is `replace_sources(...)`.
- [ ] `QUERYABLE` in `menus.ts` gains `dta sav zsav sas7bdat xpt xport xlsx xlsm xls xlsb ods feather arrow ipc rds rdata rda`.
- [ ] `cargo test --lib engine` passes; then commit.

### Task 2: Outputs that may be out of date

**Files:**
- Modify: `src-tauri/src/store/graph.rs`
- Modify: `src/api.ts`, `src/components/LineageView.tsx`, `src/i18n/{en,zh-CN}/*.tsx` (lineage strings), `src/shell/shell.css` or the lineage CSS

**Interfaces:**
- Produces:
  - `pub struct Stale { pub path: String, pub because: String, pub newer_by: i64, pub upstream: bool }`, serialised camelCase. `because` is the newer script or input; with `upstream` set, it is the stale file this one is made from.
  - The field `ProjectGraph.stale: Vec<Stale>`.

- [ ] Tests in `graph.rs`:
  - `an_output_older_than_its_script_may_be_out_of_date`;
  - `an_output_older_than_an_input`;
  - `out_of_date_carries_downstream` (upstream = true);
  - `equal_times_are_not_out_of_date`;
  - `a_file_read_and_written_by_one_script_is_not_compared_with_itself`.
  Times are set with `File::set_modified`.
- [ ] Implement after edges are built:
  - mtimes of existing nodes by `fs::metadata`;
  - for each write edge (script → out), compare with the script and with the script's read edges;
  - then iterate to a fixed point for knock-on effects. Report each file once, with the first reason found.
- [ ] Lineage:
  - a `PanelSection id="lineage-stale"` titled `lineage.stale` ("May be out of date"), with a hint `lineage.staleHint` that file times can be rewritten by sync apps and Git;
  - rows "name — older than X, changed N later" or "made from X, which may be out of date", clicking opens the file;
  - a node mark (class `node-stale`, title from the same words).
- [ ] Tests pass; then commit.

### Task 3: Replication manifest

**Files:**
- Create: `src-tauri/src/manifest.rs`
- Modify: `src-tauri/src/commands/index.rs` (command `replication_manifest`), `src-tauri/src/lib.rs` (register it), `src-tauri/src/app_menu.rs` (Index ▸ Replication Manifest, id `open-manifest`), `src-tauri/src/i18n.rs` (menu string)
- Modify: `src/shell/navigation.ts` (TabKind `manifest`), `src/App.tsx` (render, menu action, tab title), `src/components/ManifestView.tsx` (new), `src/api.ts`, `src/components/LineageView.tsx` (button), the i18n files

**Interfaces:**
- Produces:
  - `pub fn render(index: &Index, scope: &Scope, source: &dyn Fn(&str, &[String]) -> Option<String>) -> Result<String>`. `source` gives the source database name; it is `None` without Pro.
  - The command `replication_manifest() -> String`.
  - Markdown headings, translated: `## Data`, `## Code (in a suggested order)`, `## Tables and figures`, `## Check before submitting`.

- [ ] Tests in `manifest.rs` on a small project (`raw/a.csv` → `code/clean.py` → `clean/b.csv` → `code/reg.py` → `out/t1.tex`):
  - all four headings;
  - `code/clean.py` listed before `code/reg.py`;
  - `out/t1.tex` with its chain `reg.py ← clean/b.csv ← clean.py ← raw/a.csv`;
  - `raw/a.csv` marked as raw input;
  - the source blank without Pro;
  - an orphan listed under the check.
- [ ] Implement:
  - ordering by a topological sort over script → file → script edges, with cycles broken by path;
  - rows and variable counts from `Index::dataset`;
  - the source from `literature::identify_source` only when `commands::data::licensed` is `Ok`, else `None`.
- [ ] UI:
  - `ManifestView` shows the Markdown, rendered with `marked` and DOMPurify as the Markdown viewer does, with a Copy button and a Refresh button;
  - the menu item and the Lineage button open it.
- [ ] Tests pass and tsc is clean; then commit.

### Task 4: Docs, end-to-end, CHANGELOG

- [ ] `e2e/features_test.py`:
  - Query from the `funda.dta` menu returns rows;
  - Lineage shows "May be out of date" for an output made older on purpose in the shared folder;
  - the manifest tab shows its four headings and Copy puts text on the clipboard.
- [ ] Update `docs/features.md` (Query formats, Lineage, Manifest), `CHANGELOG.md`, and the README's "Ask your files in SQL" line.
- [ ] Rebuild with `npx tauri build --debug --no-bundle`; the shell, features and compare suites pass; i18n check; clippy; commit and push only when the user asks.
