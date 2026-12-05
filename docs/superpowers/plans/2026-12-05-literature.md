# Literature (stage 1) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For the PDFs in a project's literature folders, work out by rules which databases each paper uses (with evidence), its sample period, frequency, size, filters and the database fields its variables use; show them on a Literature page, on a paper's tab, and from a dataset's side.

**Architecture:** A Pro engine crate `pro/literature` turns a PDF into text with layout, finds its structure (headings, data section, references, appendix), and its findings from a catalogue and pattern files; it also tells which database a dataset is. `src-tauri/src/literature.rs` reads papers in the background, keeps results in the index, and serves Pro commands. Folder roles live in the library. The plugin `pro/plugins/literature` draws the page, the paper line and the dataset tab.

**Tech Stack:** Rust (`lopdf` or `pdfium-render` by bake-off, `regex`, `rayon`, `serde`, `toml`), Tauri 2, TypeScript plugin, React host.

**Spec:** `docs/superpowers/specs/2026-12-05-literature-design.md`

## Global Constraints

- Local and read only: no network; PDFs never written; cloud-only PDFs not read without the usual ask.
- PDFs ≤ 200 MB; first 80 pages.
- Pro: commands call `licensed()`; plugin id `frds.pro.literature`.
- Speed: 200 PDFs < 60 s on first read (release, 8 cores); page first draw from kept results < 200 ms.
- Accuracy on the labelled set: databases used precision ≥ 0.95, recall ≥ 0.85; period exact ≥ 0.80.
  - *Accepted by the user (2026-12-05), after stage 2 and the move to pdf-inspector alone:* the period is no longer found; on 20 held-out papers the databases used are found with precision 0.92 and recall 0.88 (NuExtract 2.0 4B checking the rules), and that is the result taken.
- The user's PDFs and the labels are never committed; only scores are reported.
- English and Simplified Chinese; light and dark themes.
- No `cargo fmt`. Commits as Adrian Gao, no attribution. Never push. Use the Edit/Write tools (not shell heredocs) for any code holding backslashes.

## Review Focus

- Two-column papers (JFE, JAR, RFS layouts): reading order must not interleave columns, or sentences split and evidence breaks.
- A literature review naming many databases ("prior work uses CRSP, TAQ and OptionMetrics"): mentioned, not used.
- Papers where the data section is titled oddly ("II. Empirical Setting", "Sample Construction and Descriptive Statistics") or absent (short notes): fallback body at lower confidence, not nothing.
- Scanned PDFs and PDFs with broken text encodings: said so, never a crash or garbage findings.
- A literature folder of 1,000 PDFs: the window stays responsive; progress shows; results arrive as they are read.

---

### Task 1: Text with layout, and the bake-off

**Files:** Create `pro/literature/{Cargo.toml,src/lib.rs,src/text.rs}`; `.gitignore` (`pro/literature/target/`); ignored bench test.

**Produces:**
- `pub struct Line { page: u32, text: String, size: f32, bold: bool, x: f32, y: f32 }`; `pub struct Pages { lines: Vec<Line>, scanned: bool }`.
- `pub fn read_pdf(bytes: &[u8], most_pages: u32) -> Result<Pages, String>`: text runs with font size and position, columns detected per page (x clusters) and read column by column, running heads/footers (same text on many pages near the top/bottom edge) and page numbers dropped.
- `pub fn normalise(s: &str) -> String`: ligatures (ﬁ ﬂ ﬀ ﬃ ﬄ), soft and end-of-line hyphenation joined, spaced-out letters repaired ("W e m a n u a l l y" → "We manually"), dashes and quotes unified.

- [x] Bake-off (ignored test `bakeoff`, `FRDS_LIT_AUDIT` folder): `lopdf` (with its own content-stream walk for sizes and positions, as `papers.rs` begins to) against `pdfium-render`; per library: share of papers with text, a heading-recall proxy (lines larger than body), time per paper. Choose; write the reason in `text.rs`'s doc comment.
- [x] Unit tests with PDFs built by `lopdf` in the test: two columns read in order; a running head dropped; sizes kept; ligature, hyphen and spacing repairs; a page with no text marked scanned.
- [x] Implement; `cargo test`; clippy; commit.

### Task 2: Structure

**Files:** `pro/literature/src/structure.rs`.

**Produces:** `pub struct Section { title: String, level: u8, start: usize, end: usize }` (line indices); `pub struct Paper { sections: Vec<Section>, data: Option<Range>, appendix: Option<Range>, references: Option<usize>, body_start: usize, sentences: Vec<Sentence> }`, `Sentence { page: u32, text: String, line: usize }`; `pub fn structure(p: &Pages) -> Paper`.

Headings: lines larger than the body's modal size or bold, short (≤ 12 words), not ending in a full stop, or numbered (`3.`, `3.1`, `III.`, `C.`). Data section by title patterns (list in the spec) after the introduction, to the next heading of the same or higher level; references by title (`References`, `Bibliography`, `Works cited`), cut; appendix after it or titled `Appendix`. Sentences split with abbreviations (e.g., i.e., et al., U.S., No., Inc.) kept.

- [x] Tests on synthetic `Pages`: numbered and unnumbered headings; data section found and cut; oddly named data section; none found (fallback body); references cut; appendix kept; sentence splitting with abbreviations.
- [x] Implement; test; commit.

### Task 3: Findings, catalogue and patterns, against the labelled set

**Files:** `pro/literature/{catalogue.toml,filters.toml,src/catalogue.rs,src/findings.rs}`, ignored test `audit` (reads `FRDS_LIT_AUDIT` folder and `FRDS_LIT_LABELS` TSV).

**Produces:**
- `catalogue.toml`: `[[database]] id, name, family (market|accounting|analysts|ownership|deals|bonds|options|governance|macro|survey|other), patterns = [..], case_sensitive, tables = [{ id, name, paths = [..], stems = [..], columns = [..] }], mnemonics = [..]` — about 100 databases.
- `filters.toml`: `[[filter]] id, label, patterns = [..]` — about 30.
- `pub struct Evidence { page: u32, sentence: String }`; `pub enum Use { Used, Mentioned }`; `pub struct Findings { databases: Vec<(String /*id*/, Use, Vec<Evidence>)>, period: Option<(i32, i32, Evidence)>, frequency: Option<(String, Evidence)>, size: Vec<(String, Evidence)>, filters: Vec<(String, Evidence)>, variables: Vec<(String /*mnemonic*/, String /*database*/, Evidence)>, confidence: Confidence /* section found or fallback */ }`.
- `pub fn analyse(pdf: &[u8]) -> Result<Findings, String>` (read, structure, find); serde camelCase.

Used: in data section or appendix, or a sentence with an acquisition verb and no citation (`\(\w+(?: et al\.)?,? \d{4}\)` or `\w+ \(\d{4}\)` as subject). Mentioned: elsewhere outside references.

- [x] Unit tests: each database's patterns and case rule (`TRACE` not "trace", `ISS` not "issue"), used vs mentioned vs cited vs references, period forms ("from 1980 to 2018", "1980–2018", "between 1980 and 2018", "fiscal years 1990 through 2005"), frequency, size, each filter, mnemonics.
- [x] Label 40 empirical papers from the user's EDR folder by hand (read only; labels TSV in the scratch folder, not committed); run the audit; tune patterns and thresholds to the accuracy targets; report scores only. Commit.

### Task 4: Datasets to databases

**Files:** `pro/literature/src/datasets.rs`.

**Produces:** `pub struct Identity { database: String, table: Option<String>, evidence: Vec<String> }`; `pub fn identify(path: &str, columns: &[String]) -> Option<Identity>`: WRDS library paths, file stems, identifier columns; strongest wins.

- [x] Tests: `…/crsp/sasdata/a_stock/msf.sas7bdat`, `crsp_msf.parquet`, `funda.dta`, columns `permno,date,ret`, `gvkey,fyear,at`, `ticker,fpedats,meanest`, an unknown file (None).
- [x] Implement; test; commit.

### Task 5: Folder roles

**Files:** `src-tauri/src/library.rs` (table `folder_roles`, version bump, `folder_roles(project)`, `set_folder_role(project, path, role: Option<&str>)`), `src-tauri/src/commands/projects.rs` (commands `folder_roles`, `set_folder_role`), `src/api.ts`, `src/plugins/types.ts` (`contributes.folderRoles`, `PageContext.folderRoles: Record<string,string>`; `PluginManifest`), `src/plugins/host.ts`, `src/components/FileTree.tsx`, `src/shell/Sidebar.tsx`, `src/shell/menus.ts` (folder menu entry per declared role), `src/shell/FolderView.tsx`, `src/icons.tsx` (book mark), i18n.

- [x] Rust tests: migration from version 3; set, unset, list; adding/removing top-level folders keeps roles; a role on a subfolder.
- [x] Implement; `cargo test`; tsc; i18n-check; commit.

### Task 6: Reading in the background, kept results, commands

**Files:** `src-tauri/src/literature.rs`, `src-tauri/src/store/mod.rs` (table `literature(file_id PK, size, mtime, version, json)`; no index version bump: created if missing), `src-tauri/src/lib.rs`, `src-tauri/src/commands/data.rs`, `src-tauri/Cargo.toml`.

**Produces:**
- After each index pass (and on `set_folder_role`), when the licence is present: PDFs in literature folders whose kept result is missing or stale (size, mtime, engine version) are read with `rayon`, results stored as they finish, events `literature` `{ done, total, path }`; cloud-only PDFs skipped and listed.
- Commands: `pro_literature_papers() -> Vec<PaperRow>` (path, title, authors, year, journal, databases with use, period, frequency, size, scanned, cloud, error); `pro_literature_paper(path) -> PaperDetail` (findings with evidence, wrong marks applied); `pro_literature_for_dataset(path) -> DatasetLit` (identity, papers using it, filter counts, per column papers); `pro_literature_mark_wrong(path, finding_key, wrong: bool)` (kept in the library); `pro_literature_read_cloud(path)` (reads one cloud-only PDF after the usual ask).

- [x] Tests: stale detection; results kept and served; a changed PDF read again; marks kept across re-reads; speed bench (ignored) 200 PDFs.
- [x] Implement; test; clippy; commit.

### Task 7: Host contributions and the PDF viewer

**Files:** `src/plugins/types.ts`, `src/plugins/host.ts`, `src/components/PaperView.tsx` (slot for `registerPaperInfo`), `plugins/pdf/index.ts` (`focusLine` as page; `find` of one phrase with `phraseSearch`), `src/App.tsx`/`FileTab.tsx` (open a PDF at a page with a phrase: `openFile(path, { line: page, find: [phrase] })`), `ctx.openFile` for plugins already exists.

- [x] Implement; tsc; build plugins; commit.

### Task 8: The plugin

**Files:** `pro/plugins/literature/{manifest.json,src/index.ts,src/page.ts,src/panel.ts,src/line.ts,src/words.ts,src/styles.ts}`.

- Page (toolbar, `registerPage`, glyph a book): left list of paper cards (title; authors · year · journal; database chips coloured by family; period · frequency · size), search box, database filter chips, year range; right detail (Data used, Sample, Filters, Variables; each finding with its quoted sentence and *page n* link opening the PDF there; *Mark wrong*); a grid view switch (papers × databases, dot used, ring mentioned, column totals, sortable); progress bar while reading; empty states: no literature folder (with how to mark one), no PDFs, all scanned.
- Paper line (`registerPaperInfo`): *Data: chips · period · frequency* and *Details*.
- Dataset tab (`registerDatasetPanel`): identity; papers using the database (cards, linked); filter counts; per column papers.

- [x] Implement; build; tsc; i18n; commit.

### Task 9: End to end, docs

**Files:** `e2e/literature_test.py` (a tiny PDF writer in the test: pages of Helvetica text at given sizes; papers with a data section naming databases, a literature review citing others, references; one two-column paper; one image-only page), `pro/README.md`, `docs/features.md`, `docs/plugins.md` (`folderRoles`, `registerPaperInfo`), `CHANGELOG.md`, `README.md`, `website/docs/plugins.html`, `docs/development.md`.

- [x] Checks: mark a folder (and a subfolder) as literature; the page lists papers with the right chips; used vs mentioned; filters and grid; evidence opens the PDF at its page with the phrase found; the paper line; the dataset tab for a `crsp_msf.csv`; a PDF changed is read again; a scanned PDF said so; screenshots. Run every suite. Commit docs.

### As built

Where stage 1 differs from this plan:

- Results are kept in a database of their own (`literature.sqlite`, beside the index), by path, size, time and engine version, not in the index: rebuilding the index would otherwise read every paper again.
- Papers are read one after another, not with `rayon`: PDFium serves one call at a time.
- The year range goes by the year a paper gives or, failing that, its sample's last year.
- The bench (`literature::tests::bench_reading`, `FRDS_LIT_BENCH=<folder>`) read 200 PDFs in 15.9 s (median 0.08 s, slowest 0.24 s); the pass after found nothing to read.
- Later: tuned on 148 labelled articles in all (precision 0.94, recall 0.96, period 74 of 94); held out, 0.91, 0.88 and 11 of 17. The page shows the paper itself beside its findings, in frds's own PDF viewer (`PageContext.viewFile`), not a second viewer.
- The targets are met on the 40 articles tuned on (precision 0.96, recall 0.92, period 22 of 26 = 0.85). Two more sets were labelled to tune on (now 0.93, 0.93, 17 of 21; and 0.91, 0.94, 23 of 32). On 20 articles held out and never tuned on: precision 0.91, recall 0.88, period 10 of 17 (0.59): recall meets its target there, precision and the period do not. A second, independent labelling of the 20 agreed on every database and 16 of 17 periods, so the labels are not the limit; each new tuning set lifted itself but not the held-out figures. They are reported as they are; tuning on those 20 would leave nothing unseen to measure by. Many of the remaining misses are judgement calls the labellers themselves flagged (several sample periods in one paper; a database behind one descriptive figure), which is what stage 2's model is for.

### Stage 2

Planned separately once stage 1 is done (spec's Stage 2 section).
