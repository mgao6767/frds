# Literature: what data the papers in a project use (frds Pro)

## Why

A research project holds the literature next to the data: folders of PDFs
of the papers it builds on. Which databases those papers use, over what
period, with what filters, is what a researcher needs when designing a
sample ("everyone drops financials and starts in 1980"), when a referee asks
"why not use I/B/E/S like Smith (2019)?", and when opening a dataset ("which
of my papers use Compustat annual, and how?"). Today that means reading data
sections one by one. frds already reads PDFs (title, authors, DOI) and knows
what datasets are; it should connect the two.

## Decided with the user

- A project's folder can be marked a **literature folder**; the PDFs in
  literature folders are the papers analysed. Only local files are read;
  nothing is fetched or downloaded from publishers.
- **Stage 1: rules only**, no model. Fast, accurate and good looking.
- **Stage 2: an optional small language model**, downloaded on request, for
  what rules cannot do. Designed here, built after stage 1 is done.
- frds Pro.

## Goals (stage 1)

1. **Mark literature folders.** Any folder's menu in the side bar (a
   project folder or one inside it, such as `MyProject/literature/`) offers
   *Use as literature folder* (and *Stop using as literature folder*); such
   folders show a book mark in the side bar and folder lists. Subfolders of
   a literature folder count. Offered only when the Literature plugin is
   loaded.
2. **Read each paper's data.** For every PDF in literature folders, frds
   works out, with evidence (the sentence and its page) for each:
   - **Databases used**, from a catalogue of named databases (CRSP,
     Compustat, I/B/E/S, TAQ, OptionMetrics, Thomson Reuters 13F, SDC,
     ExecuComp, BoardEx, ISS, Mergent FISD, TRACE, DealScan, Capital IQ,
     Datastream, Worldscope, Bloomberg, Orbis, Audit Analytics, EDGAR,
     FRED, Fama-French data library, Census, CPS, PSID, …, about 100),
     each as **used** (strong evidence: in the data section, or a sentence
     that obtains, collects, merges or downloads from it) or **mentioned**
     (elsewhere, or in a citing sentence); references are never counted.
   - **Sample period** (first and last year), and **frequency** (daily,
     monthly, quarterly, annual; "firm-year").
   - **Sample size** as stated ("5,437 firm-year observations", "2,140
     firms").
   - **Common filters**, from a pattern library: financials excluded (SIC
     6000–6999), utilities excluded (4900–4999), share codes 10 and 11,
     exchange codes 1–3, price below \$1 or \$5, winsorised at 1%/99%,
     missing total assets or sales dropped, and the like (about 30).
   - **Variables defined from database fields**: Compustat and CRSP
     mnemonics in definitions (`IB/AT`, `PRCC_F*CSHO`, `RET`), from the
     catalogue's mnemonic lists.
3. **The Literature page** (toolbar): every paper in the literature folders
   with its title, authors, year and journal (from frds's paper metadata),
   the databases it uses as chips, its period and size; filter by database,
   year range and text; a **papers × databases** grid view; a paper's detail
   with every finding and its evidence, a click opening the PDF at that page
   with the sentence highlighted. Progress shows while papers are read.
4. **A paper's tab** shows a compact line under its title: *Data: CRSP ·
   Compustat · DealScan · 1990–2018 · monthly*, with *Details* opening the
   Literature page on that paper.
5. **A dataset's Literature tab** (beside its schema): which database and
   table the dataset is (from its WRDS library path or file name, and its
   identifier columns: `permno`, `gvkey`, `cusip`, I/B/E/S `ticker` and
   `fpedats`, …), the papers in the literature folders that use that
   database, the filters they apply, with counts ("12 of 14 drop
   financials"), and for each of the dataset's columns the papers whose
   variable definitions use it.
6. **Fast.** Papers are read in the background on all processors, each once:
   results are kept, and read again only when a file changes. 200 papers
   read in under a minute; opening the page after that is instant.
7. **Accurate.** On a labelled set of real papers (see Tests): databases
   marked used at precision ≥ 0.95 and recall ≥ 0.85; sample period exactly
   right in ≥ 0.80 of papers that state one.

## Non-goals (stage 1)

Fetching PDFs or metadata from the internet; scanned PDFs without a text
layer (OCR); papers in languages other than English; reading Word or LaTeX
drafts (literature folders are PDFs); summaries in prose; editing what was
found (it can be marked wrong, see Calls).

## Anti-goals

- A database claimed used because the literature review names it.
- A page that blocks or stutters while a hundred PDFs are read.
- Anything sent off the machine (stage 1 never uses the network).

## Stage 2 (designed now, built after stage 1)

**What a model adds**, only where rules stop:

- A **summary of how the sample is built**, as steps with their counts
  ("Start: CRSP-Compustat merged 1980–2018, 120,412 firm-years → drop
  financials and utilities → require positive assets → 84,031").
- **Data sources not in the catalogue**: hand-collected data, a vendor's
  proprietary set, a government survey, with what they are.
- **Ambiguous mentions** settled: used or only mentioned, when the rules'
  evidence is weak.
- **Questions about a paper's data**, asked on the paper's detail ("what
  is the dependent variable?"), answered from its data section with the
  sentences quoted.

The first of these, and the reason stage 2 comes now: stage 1's rules fall
short of the accuracy goals on papers they were not tuned on (precision
0.91, recall 0.88, period exactly right in 11 of 17), and a model closes
that gap. The sample-build summary, sources outside the catalogue and
questions come after.

**What the bake-off showed** (December 2026; five small instruction models,
4-bit GGUF, run by llama.cpp's server, given the excerpt the labellers read:
front matter, data section, every sentence naming a known database; 20
held-out papers and 29 more; scores as stage 1's audit):

- A model reading alone finds fewer databases than the rules (recall
  0.46–0.81) but is better at the period on unseen papers (up to 15 of 17).
- A model **checking the rules** does best for databases: shown each
  database the paper names with the rules' verdict, it says *used* or *only
  mentioned* with a quote, and overturns the rules only with a quote found
  in the paper. Llama 3.2 3B so: precision 0.95, recall 0.85 held out
  (0.98, 0.95 on the 29).
- **Llama 3.2 3B checking the databases and Gemma 3 4B giving the period
  meets every goal held out**: precision 0.95, recall 0.85, period 15 of 17
  (0.88); on the 29, 0.98, 0.95 and 12 of 15. Llama alone for both: period
  25 of 32 across the two sets (0.78).
- Speed: on a GPU (RTX 3080) about 2–3 s a paper a model; on a CPU alone
  (14 cores) about 40 s a paper a model. Each model is about 2 GB.
- **More text** (the paper from its start: title, abstract, the whole
  introduction, up to 5,000 words; then the data section up to 3,000; about
  8,500 tokens against 4,000) helps the period and not the databases, and
  not for every model (Gemma's period falls to 6 of 17). With it, **one
  model meets every goal: Llama 3.2 3B (1.9 GB), checking the databases on
  the short excerpt and giving the period from the long one**: held out,
  precision 0.95, recall 0.85, period 15 of 17; on the 29, 0.98, 0.95, 11 of
  15; both together 0.97, 0.90, 26 of 32 (0.81). Qwen3 4B (2.4 GB), the
  same way, is close (0.95, 0.89, 0.81 together). Models are kept to 5 GB at
  most (the user's limit).

**How:**

- **Where the model comes from — the user's choice, in Settings ▸ Plugins ▸
  Literature ▸ Reading model:**
  - *A model on this computer*: frds lists recommended models with their
    size, licence and a link (Llama 3.2 3B Instruct recommended, Qwen3 4B
    second; others listed with their measured scores; none over 5 GB),
    and the user downloads the one they choose themselves, or points frds
    at a GGUF file they already have. frds checks a listed model against its
    published SHA-256. The runtime, llama.cpp's server for the platform
    (Windows, macOS, Linux; x64 and arm64; CUDA, Vulkan or Metal where
    present), is fetched on request with its pinned SHA-256, like PDFium,
    started by frds when needed and stopped when idle.
  - *The user's own subscription*: an API key for a hosted model (an
    OpenAI-compatible endpoint, or Anthropic's), kept in the system's
    keychain. Off by default; the setting says plainly that each paper's
    excerpt is then sent to that provider, and nothing else is.
- **When it runs**: after the rules, in the background, a paper at a time,
  only on papers in literature folders; two calls a paper to the one model
  (check the databases on the short excerpt, give the period from the long
  one), each kept like stage 1's results and read
  again only when the PDF, the engine or the model changes.
- **Grounded and checkable**: the model sees only the excerpt and the
  rules' verdicts, answers JSON in a fixed shape (a grammar for local
  models, a schema for hosted ones), and every claim quotes the paper; a
  quote not found in it (six words in a row, at least) drops the claim.
  What a model changed is marked as such in the page, with its quote, and
  can be marked wrong like any finding.
- **Without a model** everything works as in stage 1.

## Constraints

- Pro: plugin `frds.pro.literature`, engine crate `pro/literature`
  (source-available), commands that call `licensed()`.
- Read only, local only. Files only in the cloud are not read without the
  usual ask: they are listed as *not read (only in the cloud)* with a
  button to read them.
- PDFs up to 200 MB (as papers already are); the first 80 pages read (the
  data section is never later); scanned PDFs said so.
- The catalogue and the filter patterns are data files in the crate
  (`catalogue.toml`, `filters.toml`), so they grow without code.

## Approaches

1. **Rules over the PDF's text with its layout (chosen).** Text with font
   sizes and positions gives headings (so the data section and references
   are found by structure, not guessed), reading order across two columns,
   and footnotes. Closed vocabularies (databases, filters, mnemonics) make
   rules precise. Fast, small, private.
2. **A language model on every paper.** Better at prose, but slow on a CPU,
   a large download, and less predictable; kept for stage 2, on top of 1.
3. **Rules over plain text without layout.** What the probe used (pypdf):
   it found a data section in 30 of 40 papers by headings in the text; real
   headings by font size should do better, and plain text mixes columns
   and footnotes. Not chosen.

## The design

**Text with layout.** Each page as lines with their font size, bold, and
position; columns detected and read in order; running heads and page
numbers dropped; ligatures (ﬁ ﬂ), hyphenation at line ends, and spaced-out
letters ("W e m a n u a l l y") repaired. The PDF text library is chosen in
task 1 by a bake-off on the labelled set: `pdf-extract`/`lopdf` (already a
dependency) against `pdfium-render` (BSD, a ~5 MB library per platform);
whichever reads the set best within the speed goal.

**Structure.** Headings: lines in a larger or bold font, or numbered
("3.", "III.", "3.1"), short, followed by body text. The data section: the
first heading after the introduction matching *Data*, *Sample*, *Data and
sample*, *Sample selection*, *Research design*, *Empirical setting*, …, to
the next heading of its level, with its subsections; when none is found,
the paper's body (minus abstract and introduction) at lower confidence. The
references section (*References*, *Bibliography*) and everything after it
are cut; an appendix is kept separately (variable definitions live there).

**Findings.** Each with `kind`, value, `confidence` (`used` / `mentioned`,
or a score), and evidence `{page, sentence}`:

- Databases: catalogue patterns (names and aliases, case rules per name:
  `TRACE` and `ISS` upper case only). Used when in the data section or
  appendix, or in a sentence with an acquisition verb (obtain, collect,
  merge, match, download, from, provided by, source) and no citation;
  mentioned otherwise; never in references.
- Period, frequency, size, filters: patterns in the data section first,
  then the body.
- Variables: catalogue mnemonics in the appendix's definitions and the data
  section.

**Datasets to databases.** The catalogue lists each database's tables with
how they are recognised: WRDS library paths and SAS file names
(`crsp/sasdata/a_stock/msf`, `comp/sasdata/naa/funda`), file name stems
(`crsp_msf`, `funda`), and identifier columns. A dataset is matched to the
database (and table, when known) with the strongest evidence.

**Keeping results.** Results are kept in the index (a table keyed by file,
with the file's size and time and the engine's version), so each paper is
read once until it changes or the engine improves. Reading runs in the
background on all processors after each index pass, for new or changed
PDFs in literature folders, and reports progress as events.

**Where things live.**

- `pro/literature/`: the engine (text with layout, structure, findings,
  catalogue, datasets to databases), with its tests.
- `src-tauri/src/literature.rs`: reading in the background, the kept
  results, the commands (`pro_literature_papers`, `pro_literature_paper`,
  `pro_literature_for_dataset`, `pro_literature_read_cloud`), events.
- Folder roles: a library table of their own, `folder_roles(project_id,
  path, role)` (library version bump), apart from the project's top-level
  folders so adding or removing those never loses a role; set by
  `set_folder_role(project, path, role)`; the host gives
  plugins `ctx.folderRoles` and lets a plugin declare the roles it offers
  (`contributes.folderRoles: [{ id: "literature", title, icon }]`), which the
  side bar's folder menu offers.
- `pro/plugins/literature/`: the Literature page, the dataset panel, and
  the paper line (a new host contribution: `registerPaperInfo({ mount })`,
  drawn under a paper's title).
- The PDF viewer gains going to a page and highlighting a phrase
  (`ctx.focusLine` as the page, `ctx.find` as one phrase).

**Looks.** The page follows Compare's: a list on the left (paper cards: title,
authors · year · journal, database chips coloured by family: market data,
accounting, analysts, ownership, deals, bonds, macro), the detail on the
right (sections: Data used, Sample, Filters, Variables, each finding with its
quoted sentence and a page link), and the grid view (papers as rows,
databases as columns, a filled dot for used, a ring for mentioned, column
totals on top). Light and dark themes, English and Simplified Chinese.

## Tests (what "done" means)

- Unit tests on synthetic text (made in tests): heading detection, a data
  section found and cut at the next heading, references cut, each database
  pattern (with its case rules), used versus mentioned versus cited, period,
  frequency, size, each filter pattern, mnemonics, datasets to databases by
  path, name and columns.
- **A labelled set**: the user's own PDFs are not committed. An ignored test
  (`FRDS_LIT_AUDIT=<folder>` with a `labels.tsv` given apart: file,
  databases used, first year, last year) reports precision and recall per
  database, period accuracy, and time per paper. The set is 40 empirical
  papers from the user's EDR folder (journal articles in finance and
  accounting), read only; the builder labels them by hand, keeps the labels
  outside the repository (the scratch folder), and reports only the scores;
  the user may check the labels.
- Speed: 200 PDFs in under a minute (release, 8 cores); the page's first
  draw from kept results under 200 ms.
- End to end (`e2e/literature_test.py`): PDFs made in the test (with a data
  section naming databases, a literature review citing others, references);
  marking a literature folder; the page's list, filters and grid; a
  finding's evidence opening the PDF at its page; a paper's line; a
  dataset's Literature tab; a PDF changed and read again.

## Calls made in writing this (check these)

- Any folder can be a literature folder, not only a project's top-level
  ones: literature usually sits in a subfolder.
- The labelled set is the builder's hand labels of 40 papers from the
  user's EDR folder (read only, not committed).
- A finding can be marked wrong on the page; the mark is kept in the
  library (it is the user's), not the rebuildable index, per file, and the
  finding hidden (no editing of values).
- The Literature page and a dataset's tab cover the open project's
  literature folders only.
- Papers outside literature folders are not read, even if open; a PDF's tab
  shows the line only for papers in literature folders.
- Stage 2's model is per user, not per project, and is used only for papers
  in literature folders.

## Left to the builder

- The PDF text library (by the bake-off), the exact catalogue entries and
  their families, the filter patterns' wording, the scoring thresholds
  (tuned on the labelled set), colours within the app's themes.
