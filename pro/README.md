# frds Pro

Plugins for [frds](https://frds.io) beyond frds Lite. They ship with frds and
load only with an frds Pro licence key, entered in Settings › Plugins › frds Pro.

The code in this folder is source-available, not open source: it is
published so it can be read and checked, under the frds Pro licence
(`LICENSE` here), not the MIT licence that covers the rest of frds.

| Folder | What it is |
|---|---|
| `engine/` | Data check's engine, in Rust: what a dataset is, the checks, and the check of every row of a large file |
| `plugins/anomalies/` | Data check's window: the tab beside the schema and the page of its own (TypeScript) |
| `compare/` | Compare's engine, in Rust: a script, LaTeX source or Word document read into blocks, and two versions compared; two datasets' columns paired and the SQL that compares their rows |
| `plugins/compare/` | Compare's page: the picker of a file's versions, the two views, and two datasets' columns and rows (TypeScript) |
| `literature/` | Literature's engine, in Rust: a PDF's text and structure, what it says about its data, and the catalogue of databases |
| `plugins/literature/` | Literature's page, the line under a paper's title and the tab beside a dataset (TypeScript) |
| `connect/` | Databases' connections, in Rust: a server's kind (PostgreSQL first), its list of tables kept on this computer, and a made-up server for tests |
| `plugins/databases/` | Databases' page: the servers, their schemas and tables, a table's columns, and a query's rows (TypeScript) |
| `plugins/blueprint/` | Blueprint: the view of a blueprint (TypeScript), and the engine and the tools agents use (`engine/`, JavaScript, run in a worker) |
| `blueprint/` | Blueprint under Node, for tests: the host, the stdio server, the planted mistakes and what the first rounds found |

The app's side, which reads the file and runs the engine on all processors,
is `src-tauri/src/pro.rs` for Data check, `src-tauri/src/compare.rs` for
Compare and `src-tauri/src/literature.rs` for Literature..

## Data check (`frds.pro.anomalies`)

Works out what a dataset is, then points to what to look at in it, each with
why, what to do next, example rows, a condition to copy or to filter the
grid by, and, where the remedy is plain, a fix to paste in Stata, R, Python
or SAS.

### What the dataset is

`engine/src/plan.rs` works out each column's role from its values and name:
measurements, coded answers (whole numbers on a scale, flags), identifiers,
times (dates, timestamps, years, or day and month counts as Stata and SAS
store them), categories and other text. Then the whole: a cross-section (one
row per firm), a series (one row per day), a panel (firms by months, and how
balanced) or events at irregular times, and the fewest columns that pick out
one row.

Research databases carry several dates and identifiers in one file, so the
choice between them matters.

- **Time.** The time is the date each row is of. It is seldom missing and,
  with the entity, picks out rows best. A real date beats a number standing
  for one, and then the first in the file wins. So CRSP's month end is chosen
  over the day of the last trade, IBES's statistical period over the
  announcement dates, and Compustat's `datadate` over `fdate`.
- **Entity.** The entity is an identifier every row has, such as a
  database's own key (`gvkey`, `permno`, a fund's number) rather than a
  filer's CIK that many firms lack.
- **Frequency.** The frequency comes from the steps between each entity's
  successive times.

It says what it found in a sentence (*A monthly panel: 2,000 permno over 60
months, 2000-01 – 2004-12. Every permno is in every month.*), and sets the
comparison (within each firm) and the time order from it. Any of these can be
changed on the page.

### Where it shows

- **The tab.** A tab beside the schema gives that sentence, how many things
  there are to look at by how likely each is a mistake, and the first few.
- **The page.** *Open full analysis* opens a page in a tab of its own, named
  for the dataset. It has every issue and every setting, where value findings
  gather (by column and by entity), and the full lists.

Both show one check of the dataset (`plugins/anomalies/src/session.ts`).
Settings chosen for a file, and issues marked fine, are remembered for that
file. *Check again* says what changed since the last check of the same kind.

### The checks, as rules

Each check is a rule, as a linter has them, in `engine/src/rules.rs`. A rule
has:

- a name;
- the kinds of issue it tells;
- what a file must have for it to apply, such as a time column, an entity,
  or rows in order;
- its check, a function over what all the rules share
  (`engine/src/context.rs`). Each shared piece is worked out once, the
  first time a rule asks for it.

A rule that cannot apply to a file is not run, and the page says why. Rules
do not depend on one another: turning one off removes its issues and no
others (tested).

| Group | Rule | Finds |
|---|---|---|
| A column's values | Codes standing for missing | -99, 999 and the like, well outside a column's other values; treated as missing by every other rule |
| | Values far from the rest | values far from their column or their own entity |
| | Values in other units | a change of units, claimed only when dividing by that power of ten puts the value back among its entity's and its neighbours' values; never for counts |
| | Values of the wrong sign | a sign a column almost never has |
| | Values held at a bound | a continuous column whose lowest or highest value recurs, as winsorized or capped columns do; a round bound (-1 for a total loss) is told for context |
| | Answers off their scale | a 6 among answers 1 to 5 |
| | Columns copied, constant or mostly missing | also a column missing in every row for a stretch of time |
| Text | Spellings and numbers kept as text | the same value written several ways, rare values that look like misspellings of common ones |
| | Codes that lost leading zeros | `1045` among `001045`s |
| Over time | Placeholder dates | 1900-01-01 and the like |
| | One-period spikes | a value out of line for one period only |
| | Changes of level | a level that changes for good from some date (*from 2011-07-19, volume is about 1/1,000 of what it was before*) |
| | Values carried forward | a value held for periods where it usually moves |
| | Periods missing, thin or crowded | gaps inside entities' spans, periods with far fewer or far more rows than usual |
| | Changes of frequency | a file that steps by year until a date, then by quarter; entities at different frequencies |
| | Rows out of time order | times running back within a series |
| Between columns | Values out of line with another column | a value that breaks with a column it moves with |
| | Orders between columns | low ≤ open / close ≤ high kept in nearly every row and broken in a few |
| | Totals and their parts | a column that is the sum of others but in a few rows |
| | Attributes fixed for each entity | an industry code that changes in one row of one firm |
| Rows | Rows that do not fit | values off in several unrelated columns at once, or set apart by an Isolation Forest (each column's share from exact TreeSHAP) |
| | Repeated keys | keys that should pick out one row and do not |
| | Copied rows | rows copied whole |

Rules can be turned on and off from the page's *Checks* list, for the file
or as the default for every file. By default the three that take longest are
off: rows that do not fit, values out of line with another column, and
one-period spikes. On a 2 GB file they take a quick check from about 2.3 s
to 1.1 s. The time a check is said to take, asked before a long one, follows
the rules that are on. After every row was checked, turning a rule off takes
its issues away at once, without reading the file again; so does turning one
back on that was on during the pass.

### Large files

A check that would read more than 8 million values asks first, with about
how long each kind of check takes, measured on a short read.

- **Quick check.** At most 20 million values are read: all of a panel of a
  few hundred thousand rows. A file too large for that which finds rows at
  once (one held in DuckDB, or an uncompressed SAS file) is read in 8 blocks
  spread across it, so a file sorted by firm is not judged on its first few
  firms. Other large files are read from their start.

- **Every row.** Up to 500,000 rows settle what each rule counts as unusual:
  each column's middle, spread and cut-offs, which values would be codes for
  missing, which columns are continuous, and whether each entity's rows lie
  together. frds then reads the file through once, about a million values at
  a time, and judges batches on all processors by that one standard, so
  counts neither grow with the number of batches nor change with their size
  (tested).

  A rule one pass can serve has a second form for it, in
  `engine/src/stream/counts.rs`: what it counts in a batch, how two batches'
  counts add up, and what it tells once every row is in. A rule turned off
  counts nothing. Where an entity's rows lie together, batches are cut where
  it changes, so values are compared with their own entity's, spikes are
  found in its series, and repeated keys and rows are found exactly. Where
  they don't, repeats are found across the whole file by a hash of each row.
  Rows that do not fit, values out of line with another column, totals,
  attributes fixed for each entity, changes of level and periods missing need
  rows held together. They come from the rows read first, and say so.

On WRDS files on a 20-thread Windows desktop, a check of every row (default
rules) took:

| File | Rows | Every row |
|---|---|---|
| CRSP monthly stock file | 5 million | 2 s |
| IBES summary statistics | 15 million | 7 s |
| Compustat annual (about 1,000 columns) | 0.9 million | 15 s |
| CRSP daily stock file | 108 million | 39 s |
| CRSP mutual fund daily returns | 188 million | 13 s |
| OptionMetrics option prices, one year | 140 million | 113 s |

### How it is built

| Part | Where |
|---|---|
| What a dataset is | `engine/src/plan.rs` |
| The rules, and what they share | `engine/src/rules.rs`, `engine/src/context.rs` |
| The checks themselves, by what they look at | `engine/src/checks/` (`values`, `text`, `time`, `between`) |
| Scoring each value against its column and series, and the forest | `engine/src/cells.rs`, `engine/src/analyse.rs`, `engine/src/forest.rs` |
| One check of rows held at once | `engine/src/examine.rs` |
| The check of every row | `engine/src/stream.rs`, with the rules' counts in `engine/src/stream/` |
| Reading the file, estimates, events to the window | `src-tauri/src/pro.rs` |
| The tab, the page and their words (English and 简体中文) | `plugins/anomalies/src/` |

The checks were written first in TypeScript. The Rust engine was made to say
the same, and `engine/tests/oracle` holds what the TypeScript engine said on
the bench datasets (a cross-section, a series, a panel, events and a CRSP
file, each clean and with planted errors), with each deliberate change since.

### Tests

`engine/tests/` covers the following.

- **The oracle.** The engine says what was settled on the bench datasets.
- **Chunks.** A file checked a chunk at a time finds what checking it whole
  finds, whatever the size of the chunks or the number of threads, and an
  entity longer than a batch is judged in parts and counted.
- **Rules.** Turning any rule off removes its issues and no others, in memory
  and over every row. After every row, rules are judged by what the pass had.
- **Checks no single column shows.** Orders broken in a few rows, values
  carried forward, codes that lost their zeros, contracts by tier and tenor,
  one code for missing across a survey's questions. On clean files of each
  kind, none of these is claimed.
- **What a file is.** Of several dates, the time is the one rows are of; the
  entity is the identifier every row has; daily data step by the day.

## Compare (`frds.pro.compare`)

Shows what changed between two versions of a file, for the copies people
keep when they do not use git: `paper_v3_final.docx`, `main_old.tex`, a
coauthor's `clean_data_MG.do`, a `backup/` folder. It is a viewer: neither
file is changed.

### What it compares

Two files of one kind: scripts and other text with each other (`.do`, `.py`,
`.R`, `.sas`, `.sql`, `.md`, notebooks as their code, …), LaTeX sources with
each other, Word documents with each other. Each file is read into blocks
(`compare/src/read.rs`), as a reader sees it:

- **Scripts and text:** lines. A change of line endings is not a change, nor
  is a byte order mark. Text saved as UTF-16, or, from older software, as
  Windows-1252 or GBK, is read as such (`compare/src/decode.rs`), and the page
  says so.
- **LaTeX:** paragraphs, joined, so a rewrapped paragraph is not a change;
  each heading, `\item` and `\begin`/`\end` its own block; the lines of
  tables, maths and figures one by one; comment lines their own blocks. Hiding
  comments leaves out whole comment lines and the ends of lines after an
  unescaped `%` (not in verbatim text).
- **Word:** paragraphs, headings (by style or outline level), list items,
  table cells, footnotes, endnotes and comments, with bold and italic, from
  wherever the package says its parts are. Word's own markup (text split
  into runs, revision ids, spelling marks, tab stops, a text box's fallback
  copy) does not show, so it is not a change; equations are read as text, a
  drop cap with the word it begins. A document with tracked changes is read
  as it now reads, insertions kept and deletions left out (formatting as it
  is now, too), and the page says so. Comments can be hidden.
- **Datasets:** any two that frds opens, of one format or two (`.dta`
  against its `.parquet` copy, SAS against Stata, CSV, SPSS, Excel, Feather,
  R), compared by their columns and rows; see *Two datasets* below. CSV and
  TSV can be compared as text instead.

### Two datasets

`compare/src/data.rs` pairs the columns and writes the SQL;
`src-tauri/src/compare_data.rs` runs it on DuckDB, each file opened as the
viewer opens it (one open in a tab is used as it is) and let go after.

- **Columns** are matched by name, exactly or else regardless of case:
  added, dropped, of another type (a number became text; any two numbers
  are one type, since SPSS keeps whole numbers as doubles), or with another
  label; with each side's missing values, mean, and least and greatest.
- **Rows** are paired by a key: the fewest shared columns that pick out one
  row on both sides, none missing, tried first among columns named as IDs
  and times (`permno`, `gvkey`, `date`, `fyear`), so a firm and a date come
  before text that happens to differ on every row. An ID kept as a number on
  one side and as text on the other still pairs. The key can be chosen; one
  that repeats is refused and said so. Without a key, whole rows of the
  shared columns are compared, each counted as often as it is there.
- **Values:** numbers exactly, or within a tolerance the user sets (by
  default one millionth: two numbers are the same when they differ by no
  more than that share of the larger, or by that much when both are below
  1). Exactly means as stored: a 32-bit float against a double is compared
  as a float. Dates and times as times, the rest as text, optionally
  without regard to case or to spaces at either end. Missing equals missing.
- **What is shown:** the rows on each side, how rows are paired, how many
  are the same; the columns, changed ones first, with how many of each
  one's values changed; and the changed rows (the key, then each changed
  column's old value struck out beside the new), the rows only on the left
  and those only on the right, 500 at a time. The rows that differ are kept
  in tables, the first 100,000 of each kind, for the last four comparisons.
- **Closing the tab** stops a comparison still running, the reading of a
  file it was loading included, and lets go of the files it opened (unless
  a tab has one open) and of the rows it kept; comparing again in the tab
  lets the previous comparison go. A text comparison's rows are let go the
  same way.

Datasets are compared as they are now, not at a commit.

### How it compares

`compare/src/diff.rs`: blocks are matched first (patience diff, so unique
paragraphs anchor the match). Within a stretch that differs, each deleted
block takes the most alike added block a few ahead (at least half its words
in common) as one block changed, and inside it the changed words, or the
changed characters of a line of code, are marked. A block deleted in one
place and added, the same or nearly (four-fifths alike), elsewhere is moved,
linked both ways. Spaces and case can be ignored. A change of bold or italic
alone is drawn, not counted. A comparison that runs past three seconds
stops pairing; the page says so. Files of up to 64 MB a side are compared.

The page is sent only the rows of changes and three either side, with the
blocks they show; the unchanged rows between are folds, whose rows the app
sends when one is opened, two thousand at a time (`diff::view`, kept for the
last eight comparisons in `src-tauri/src/compare.rs`). So a 12 MB log with
one line changed is compared and drawn in about a second.

### Where it shows

**Compare with…** in a file's menu (side bar, folder list, its tab) opens a
page in a tab of its own. It first lists the file's other versions: files of
its kind whose names are alike once the words of a copy are taken off
(`v2`, `final`, `old`, `copy`, dates, `(2)`, `paper 2`, a coauthor's
initials; `compare/src/versions.rs`), of the same type, from the project and
from backup folders beside it or above it, newest first, identical copies
marked. A number names a part unless it is a year or a date, so `table_1`
and `table_2`, `t-14-1-01` and `t-14-1-02`, `napp_00003` and `napp_00009`
are not versions. Names that differ only in other tags (`reg_US` and
`reg_UK`, two coauthors' copies `paper_MG` and `paper_AB`, `Week 1` and
`Week 10`) are listed apart, as similar names. Word's lock files (`~$paper.docx`)
are never offered. A box finds any file
of its kind by name, and Browse… picks one from anywhere. Then the two files
show side by side or in one column, the older on the left, with unchanged
stretches folded, the count of changes, F7 and Shift+F7 to step through
them, and the sides swappable. Code keeps its colours, changed lines too.
The tab keeps the pair and the view between sessions, named for both files.

**Compare** on the toolbar opens it on its own: two panels, each the side
bar's own tree of the project's folders, with its icons, a file picked on each
side (a click picks one, a double click compares), or Browse… anywhere. Files
of another kind than the other side's are greyed out. The
two stay where they were picked; *Choose other files…* goes back to the
panels as they were.

### With Git

For a file in a Git repository of the project, read with the app's
`src-tauri/src/git.rs` (read only: no Git program, nothing under `.git`
written, files only in the cloud never read):

- **History.** Compare with… lists *Uncommitted changes* (the file now
  against its last commit) and then each commit that changed the file,
  newest first, along first parents, following renames (its name then is
  shown), 50 at a time. A commit compares with the file now; *Open* shows a
  text or code file as it was, read only, in a tab named `clean.do @ a1b2c3d`.
- **Versions on each side.** Under each toolbar panel's tree, the picked
  file's version: now, or one of its commits; two versions of one file can be
  compared.
- **Changes since…** On the toolbar page, a tag (the last one by default) or
  a recent commit of a repository of the project, and the project's files
  that differ from it now: modified, added (new untracked files too, not
  ignored ones), deleted, renamed. A click compares the file then and now; an
  added or deleted file compares with nothing.

Each side's header says which commit it is from. The changed-line marks in
the viewer (frds Lite) open Compare against the last commit.

### Tests

`cd pro/compare && cargo test` covers reading each kind and the cases the
design set out: a rewrapped paragraph, a moved one, one rewritten, Word text
split differently, tracked changes, a table row inserted and a cell edited, a
footnote and a heading changed, a script's line endings, and two 50-page
papers compared in well under a second. `e2e/compare_test.py` drives both
pages in the app on made-up files, and the tabs through a restart.

`src-tauri/src/compare_audit.rs` checks it over folders of real files, read
only (`FRDS_COMPARE_AUDIT=<folder>[;<folder>…] cargo test --release --lib
compare_audit -- --ignored --nocapture`): every file read and compared with
itself; Word set against pandoc's reading where pandoc's test files have it;
versions in a folder, and the same path in sibling version folders (arXiv's
`v1`/`v5`), compared each way with every row, span and fold checked. On
pandoc's 134 test documents, 98 public replication packages (5,691 files)
and two versions each of four arXiv papers: every file read, no comparison
at fault, the slowest pair 0.03 s; the words of Word documents agree with
pandoc's except where pandoc keeps what frds leaves out (image descriptions,
code-block text) or splits words otherwise.

## Databases (`frds.pro.databases`)

Browses and queries a remote database the person has an account on, read
only: WRDS, a lab's server, any PostgreSQL or server that speaks its
protocol. frds is not built for any one of them; each kind of server is a
`Source` in `connect/`, and others can follow.

### What it does

- **Connections**: as many as the person likes, each added with an address
  (or a pasted `postgresql://` URL), port, database, user name and password,
  on the page itself when there is none yet, from the gear beside the
  connection, or in Settings ▸ Databases. The password is kept in the
  system's keychain and sent only to that server; the rest in frds's own
  folder, never in a project. Test signs in and says the server's version. A
  server that asks to approve the sign-in elsewhere (on a phone) is waited
  for, up to two minutes. Save leads to the connection, ready to connect.
- **Encryption**: on by default with the server's certificate checked against
  the system's (verify-full); for a server whose certificate is its own
  making, encrypted without that check (require); or, chosen for a server and
  warned about, not at all (disable). Never weakened without the person
  choosing it.
- **Tables**: Connect reads every schema, table and column, with their
  descriptions, the rows the server estimates and whether the person may read
  each, into a list kept on this computer, shown as a tree beside the query.
  Schemas with nothing the person may read are kept behind "Show N schemas you
  can't read". The filter searches every table and column by name or
  description, narrows the tree to what matches (matches in bold, with how
  many tables and columns match) and needs no connection. A double click
  previews a table, leaving the query being written alone.
- **Queries**: written in frds's own SQL editor, coloured as in Query and
  offering the tables' and columns' names as they are typed (Ctrl+Enter
  runs). A preview of a table, or one query in the server's SQL, is run in
  a read-only transaction (each session is read only too, and one statement
  only is taken). The rows come as CSV through `COPY … TO STDOUT` and are kept
  as Parquet with each column of its type (numbers, dates, times with their
  zone, the rest as text), shown in frds's data viewer, opened as a dataset
  in a tab of its own, or saved as a new Parquet or CSV file in a folder the person
  picks. While a query runs, how much has come is shown, and Stop stops it.
- **Never unasked**: frds connects only when asked (reading the tables, a
  preview or a query), not at start and not when a tab comes back. Closing
  the tab stops what it asked, closes its connection and lets its rows go; a
  result opened as a dataset is kept while frds runs, and every result goes
  when frds starts again.

### Tests

`cd pro/connect && cargo test` covers the list of tables kept, its search
and a reading that fails part way, against the made-up server.
`src-tauri/src/remote.rs` has unit tests of the types kept, a query kept and
saved, a query stopped and a tab closed. Both have tests of a real server,
run by hand with `FRDS_PG_TEST="host port database user password tls"` and
`-- --ignored`: types and the number of values in every column as the server
has them, a write and a second statement refused, a long query stopped from
another thread, a wrong password, and no connection left on the server once
a tab closes. `e2e/databases_test.py` drives the page in the app against the
made-up server (a development build's `fake.invalid`, with
`FRDS_FAKE_DATABASE` set), through a restart. frds.io's screenshots of
Databases are taken by `scripts/site-shots.py databases` from a PostgreSQL
server holding `scripts/site-database.sql`'s made-up tables.

## Building and testing

`npm run build:plugins` (run by `tauri dev` and `tauri build`) builds the
plugins in `pro/plugins/` with the shipped ones, into
`src-tauri/plugins/<id>/`. Any plugin whose id starts with `frds.pro.` is
off without a licence, wherever it comes from.

```
cd pro/engine
cargo test --release                  # the engine's tests (CI runs these)

cd src-tauri
FRDS_PRO_FILE=<file> cargo test --release --lib bench_whole_file -- --ignored --nocapture
```

The second times a check of every row of any file, step by step, with the
app's memory. Variables change what it does:

| Variable | Effect |
|---|---|
| `FRDS_PRO_QUICK` | the quick check only |
| `FRDS_PRO_OFF=rows,pairs` | turn rules off, by id |
| `FRDS_PRO_SHOW` | also print the plan and the strongest finding behind each likely error |
| `FRDS_PRO_MEMORY_MB` | the memory the check may use |

The end-to-end checks of the window cover Data check
(`e2e/features_test.py`), Compare (`e2e/compare_test.py`) and Literature
(`e2e/literature_test.py`) with a test key.

## Literature (`frds.pro.literature`)

Which databases the papers in a project use, read from their PDFs on this
computer. A folder of the project is marked **Use as literature folder** from
its menu in the side bar (its folders inside it count too, and are marked
faintly); its PDFs are read in the background, after each pass of the index,
and again when one changes. Only the PDFs already in the folder are read; a
PDF only in the cloud is read when asked, after the usual ask to download it.

**What is found.** For each paper: the databases it uses (CRSP, Compustat,
I/B/E/S, DealScan, TRACE and 93 more), leaving out those it only names,
such as in the literature it cites; its frequency (annual, quarterly,
monthly, daily) and size; the filters it applies (financial firms excluded,
common shares only, winsorised and 15 more); and the database fields it
names in defining variables. Each finding comes with the sentence it was
read from and its page, which opens the PDF there with the sentence found.
Findings are read by rules and, optionally, a model, so some will be wrong;
they are not edited by hand. A paper's record (authors, journal, DOI) is
the library's, below.

**Where it shows.** **Literature** on the toolbar opens a page of the
papers, each with the databases it uses (coloured by kind: market,
accounting, analysts, bonds, deals…), searched by title and database and
narrowed by database, beside one paper's findings and the paper itself in
frds's own PDF viewer (a finding's page link shows its sentence there); or a
grid of papers by the databases they use, sortable, with totals. Long lists
are drawn a part at a time as they are scrolled, and each paper's row is
kept in memory once read, so a folder of thousands of PDFs stays quick. A PDF's tab
shows the data it uses under its title. Beside a dataset's schema, a
**Literature** tab says which database it comes from (by its WRDS path, its
file name and its columns: `crsp_msf.csv` with `permno` and `ret` is CRSP's
monthly stock file), the papers that use that database, the filters they
apply and the dataset's columns they name.

### The library

**How a researcher uses it.** Papers come from what they already have: a
folder of PDFs (their own, Dropbox, or Zotero's `storage`) made a literature
folder in any project, and a `.bib` imported. The library is grouped, as
phds.io groups papers, by facets: the paper's type, its JEL field, its
method, the data it uses, the countries and years of its sample, its
journal and when it was published. A paper is read as a one-page **brief**
written by the literature model: the question and why it matters, the
theory, the data, the empirical strategy, the key results with their size,
the contribution, the limitations. A paper is also found by its words and,
turned on, by meaning, and cited or exported as BibTeX with its keys kept.
Its data is theirs: backed up, never lost to a PDF moving or a folder
dropped, and exportable without Pro. Nothing is uploaded unless a
subscription model is chosen for briefs; lookups are asked for. Not done:
syncing with Zotero's database, fetching PDFs, sharing a library between
people.

The page opens on **Library**: the papers of every project's literature
folders, as one library, kept across projects in the app's data
(`papers.sqlite`, `src-tauri/src/records.rs`). A paper is a record and its
PDFs are copies of it: a PDF joins a paper by its DOI, then by its file's
SHA-256, then by its title and year, so a paper in three projects is one
paper with three PDFs, and moving a PDF keeps its brief. A DOI read
from a PDF is not trusted until a lookup confirms it (a cited paper's DOI
can be on the first page), and one whose title differs never joins two
papers. **This project** narrows the library to the open project's
folders; **Without a PDF** lists papers imported from BibTeX or added by
hand.

Each paper also has a **card**, read by rules from its own sentences
(`literature/src/card.rs`): its abstract, research design and the data it
uses. It is not shown; it gives a paper without a brief its abstract, its
methods and its data for the facets and the search.

**Search** (`src-tauri/src/lit_index.rs`) is [Tantivy](https://github.com/quickwit-oss/tantivy)
(MIT), on this computer, over each paper's details, brief and its PDF's
text, with the words matched shown in a passage: `author:`, `title:`,
`journal:`, `year:2015`, `year:2010-2020`, `year:>2015`, `method:did`,
`country:china`, `unit:firm`, `type:theory`, `period:2000-2010` (samples
overlapping those years), `db:crsp`, a JEL code such as `G32`, "a phrase",
`OR` and `-word`. The index is derived from the records and the PDFs, in
the app's local data, and made again when its layout changes.

**Facets** (the side bar): Type, Field (JEL, by its first two characters),
Method, Data (the catalogue's databases), Country, Sample period (by
decade), Journal and Published (by decade), each value with the number of
papers it would show given the other facets picked. Within a facet any
value picked matches; across facets all must. A value in a brief (a method,
a country, a field) picks its facet.

**Briefs** (`pro/literature/src/brief.rs`, `src-tauri/src/brief.rs`) are
optional, turned on in the library's settings, with the model chosen for
literature. A subscription model (Claude or GPT, the user's own key) reads
the whole paper, which is sent to that service; so does a mixture of
experts on this computer; a smaller local model reads the abstract,
introduction, data and method sections and conclusion.
The model answers one structured question (a JSON schema): a one-line
takeaway, the paper's type, JEL codes, topics, question, motivation,
theory (framework, mechanism, hypotheses), data (sources, sample, unit,
size, years, countries), strategy (designs from a fixed list of 25,
identification, specification, key measures), results with their
magnitudes, mechanisms, robustness, contribution, limitations and
conclusions, and the paper's title, authors, year and journal as printed,
which replace those guessed from the PDF's first page when no lookup,
BibTeX entry or edit gave them. It is told to use only the paper, to leave a part empty
rather than guess, and to give numbers as printed. Designs outside the
list, countries not named as countries and years outside 1500 to 2100 are
dropped. A brief is kept with the records (backed up), asked again only
when the brief's version changes; a paper the model fails on is left for
later, and three failures in a row stop the run. Measured on 30 papers
from 16 journals (December 2026), Claude Opus 5.5 reading the whole paper
took a median 28 seconds and about $0.27 a paper; of 1,521 numbers in the
briefs, 7 were not found word for word in the paper, and none of 48
sample periods. On this computer, Qwen4 35B-A3B (a mixture of experts, 3-bit,
27.9 GB; `model::mixture`) runs part on the GPU and part in memory, placed
by llama.cpp, with a 65,536-token context (a paper's text capped at
190,000 characters to fit; twice the context left less GPU memory for the
experts and wrote at 28 tokens a second rather than 47) and flash attention.
On a 10 GB RTX 3080 with 32 GB of memory, llama.cpp's CUDA build (fetched
where NVIDIA's driver is installed, `runtime::nvidia`; batches of 2,048)
read a paper at 1,420 to 1,690 tokens a second and wrote at 47: 56 to 68
seconds a paper; its Vulkan build (any GPU; batches of 1,024, as larger ones take
GPU memory from the model and slow the writing) read at about 380 and wrote
at 23, about 3 minutes a paper. On 4 papers its results, magnitudes and the
paper's title, year and journal were as Opus 5.5 gave them. llama.cpp keeps
a schema only as the answer's shape, so a local model is also given the
schema itself in its instructions, with what each kind and design means:
without them it called 5 of 25 papers structural that are not. The
reference list is not sent. Tried and not taken: the model's own
multi-token prediction as a draft (`--spec-type draft-mtp`), which wrote at
16 tokens a second rather than 29; an 8-bit context cache (no faster once
the context was smaller); fewer threads (slower); two papers at once (15%
more in all, not worth a second context). It is asked without thinking (which
doubled the time), sampled as Qwen advises rather than greedily (greedy
decoding once repeated itself to the token limit), held to the schema's
list lengths, and stopped at 6,000 tokens. Qwen3 8B, reading the excerpt
on the GPU, took 25 to 52 seconds a paper and its briefs were thinner,
with methods the paper does not use. Sending Claude the PDF itself, its
pages as images too, gave the same briefs as its text for about 1.7 times
the tokens, so the text is sent.

**Search by meaning** (`src-tauri/src/meaning.rs`) is optional, turned on
in the library's settings: a search then also finds papers that say what was
typed in other words. Each paper's title and abstract (or the abstract its
card read from the PDF) is turned into a vector by
[nomic-embed-text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)
(Apache 2.0, 146 MB, downloaded when turned on and checked against its
published SHA-256), run on this computer by llama.cpp's server as
Literature's model is; nothing is sent anywhere. The vectors are derived, in
the app's local data (`literature-vectors.sqlite`), and made again when a
paper's text changes. A search of plain words takes the 20 papers nearest in
meaning (cosine at least 0.6) and mixes them with the word search's by rank
(reciprocal rank fusion; at the same rank a paper with the words typed
comes first); a paper found only by meaning is marked so. A
search with fields, quotes or operators matches words only. Off, the
search is as before. Measured on 600 public papers from phds.io's export,
each searched for against the abstracts alone (`meaning::tests::bench`), the
paper was in the first ten:

| Searched by | Words | Words and meaning |
|---|---|---|
| its title's longest word | 95 of 200 | 107 |
| its title's two longest words | 73 | 130 |
| its title's first five words | 37 | 161 |
| its whole title | 27 | 192 |

Word search needs every word, so longer searches favour meaning; with one
word it adds little. A search brings at most about eight papers by meaning
alone into its first ten. Vectors for 600 abstracts took 15 seconds.

Papers picked together can be looked up, exported or merged (two records
of one paper); a PDF that is another paper is split off. **BibTeX** is read
(each entry on its own, so one bad entry does not stop the rest; an entry
for a paper in the library fills in only what it lacks) and written, with
cite keys kept, as new files only. Lists, tags and notes made by earlier
versions are kept in the records and the backup.

**Citing**: a paper's details copy it as `\cite{key}` (the key kept from
then on, the one an export writes), as its BibTeX, or as a reference in
author-date form.

**Bringing a library in**: a folder of PDFs is made a literature folder in
any project (Zotero's `storage` folder works as it is), and a `.bib` from
Zotero, Mendeley or JabRef is imported; its entries join the PDFs they
describe by DOI or title, keeping their keys.

**Sources**: where the library's papers come from, listed in its side bar
and in its settings (Manage…): each project's literature folders, folders
outside every project added with Add folder… (one inside a project becomes
that project's literature folder), and the papers imported from BibTeX. A
click in the side bar shows only a source's papers, as a facet's value does.
A source switched off is left out for now: its papers are hidden, not briefed
and not looked up, but kept with their notes, tags and briefs, and back as
soon as it is on. Rescan looks through a source again; Stop using, asked
first, stops using a folder and leaves its papers without its PDFs.

**The user's data is kept safe.** `papers.sqlite` is backed up into
`library-backups` beside it each day, made again after changes at most every
ten minutes (seven days kept), and before its format changes. frds never
removes a paper by itself: a PDF moved or renamed stays the same paper (by
its hash), and one whose PDFs are gone stays with its brief
until removed. If `papers.sqlite` cannot be opened (damaged, or saved by a
newer frds), frds still starts; the library leaves the file as it is, says
why, takes no changes, and offers to restore the newest backup or begin
anew, the damaged file kept beside it. What Literature read and the vectors
are made again if they cannot be opened. Without a licence, Settings exports
the whole library as BibTeX and Markdown notes. Local models' servers end
with frds (on Windows, however it ends).

**At scale**: a test makes 1,000 PDFs and 4,000 BibTeX entries
(`e2e/library_scale_test.py`); in a debug build they are read in 16 s, the
library opens in a quarter of a second, a search takes about a fifth, and the
list redraws in under half.
A release build is checked with a real licence (`e2e/release_pro_check.py`,
the licence file copied for the run and deleted after).

**Lookups** (`src-tauri/src/lookup.rs`) are made only when asked, for the
papers picked, and say first what is sent and where: a paper's DOI, or its
title and first author's family name, never a PDF or its text, one request
a second. They ask [phds.io](https://phds.io)'s search, then
[Crossref](https://www.crossref.org) (with the user's email only if they
give one), then [OpenAlex](https://openalex.org) only with the user's own
key. A record that agrees (the same DOI, or title, year and author) fills
in what the paper lacks and confirms its DOI; a value the user typed is
never replaced. One that only may be the paper (another year) is offered,
to confirm or turn down. Abstracts fetched are kept on this computer only.
A service that asks to slow down (HTTP 429 or 503) is waited for as long as
it asks, at most half a minute, and asked once more; three papers failing in
a row stop the run and say why. OpenAlex has not been tried with a real key.

### How a paper is read

`literature/src/text.rs` reads a PDF's text with
[pdf-inspector](https://github.com/firecrawl/pdf-inspector) (pure Rust, MIT):
its positioned text runs, split into characters across each run's width,
are read into lines with their size, boldness and place; two columns are
read one after the other, running heads and page numbers left out, text set
at an angle (publishers' watermarks) left out, ligatures and spaced-out
letters mended. A paper is read in about 0.06 s. A PDF with almost no text
is a scan, and nothing is read from it; that includes old scans whose only
text is an invisible OCR layer, which pdf-inspector leaves out. At most 80
pages are read. `structure.rs` finds the headings, the data section (the
first heading after the introduction that names data, a sample or a
research design, also with its words run together, with its subsections),
the appendix and the references, and splits the text into sentences, each
with its page and part. `findings.rs` reads each sentence against the
catalogue: a database is used when it is named in the data section or the
appendix, or elsewhere where the authors say they get data from it; a
sentence that cites others is a mention; the references never count.

The catalogue is data, not code: `literature/catalogue.toml` lists each
database with how papers name it (regular expressions, and the patterns
that rule a name out), its tables with their WRDS paths, file names and
identifying columns, and its field names; `filters.toml` lists the sample
filters. `datasets.rs` matches a dataset to a table by path, file name and
columns. `literature::VERSION` is bumped when what is found changes, so
papers already read are read again.

In the app, results are kept by path, size, time modified and engine
version in a small database of their own (`literature.sqlite`, beside the
index), so rebuilding the index reads nothing again.

### A model checks the rules (optional)

**Model** in the page's bar opens its set-up. Without a model, Literature
reads by rules alone.

- *On this computer*: the page lists recommended models
  (`literature/models.toml`: NuExtract 2.0 4B, a model made for extraction,
  then Llama 3.2 3B Instruct and Qwen3 4B; 4-bit GGUF files, none over 5 GB)
  with their size, licence and measured scores. The user picks one and frds
  downloads it into the app's local data, checking it against its published
  SHA-256, with llama.cpp's server to run it (`src-tauri/runtime.toml`:
  release b13002, the Vulkan build on Windows and Linux, Metal on macOS, each
  checked against its published SHA-256). The server starts on the first
  question, on 127.0.0.1, and stops after five idle minutes. A paper takes
  well under a second on a GPU and under a minute on a processor alone.
- *The user's own subscription*: an OpenAI-compatible address or
  Anthropic's, a model and a key; the key is kept in the system's keychain,
  never in frds's files. Each paper's excerpt is then sent to that
  provider, and nothing else; the set-up says so.

After the rules' pass, the model checks each paper (`literature/src/model.rs`,
`src-tauri/src/literature.rs`): on an excerpt (front matter, data section,
every sentence naming a known database) it says of each database the paper
names whether the paper uses it or only mentions it. NuExtract is asked with
a JSON template, one choice per database; an instruction model or a hosted
one with instructions and a JSON schema, quoting the paper for each verdict.
The model only takes a database the rules found used down to *mentioned*,
grounded by a sentence of the paper it was shown; promoting a mention was
wrong three times in four. A database it takes out is no longer shown as
used, and the paper's page says the model took it out. Its checks are kept by paper and model, so another model checks
again; a model failing three papers in a row stops and says why, the rules'
findings standing.

### Accuracy

Measured against labels of journal articles in accounting and finance,
made by reading each paper (the labels are kept outside the repository).
The databases a paper uses, by rules alone, on the 148 articles they were
tuned on: precision 0.93, recall 0.94. On 20 more, kept apart and never
used for tuning: precision 0.89, recall 0.88; with NuExtract 2.0 4B checking
them, through the app's own path, 0.92 and 0.88 (on 30 more, 0.94 and
0.91), 0.6 s a paper on a GPU. Llama 3.2 3B: 0.92 and 0.84; Qwen3 4B: 0.95
and 0.82. A second, independent labelling of the 20 agreed on every
database. Of six models made for extraction tried (NuExtract3 and 2.0 in two
sizes, LFM2-Extract in two, Osmosis-Structure), NuExtract 2.0 4B did best;
the LFM2 and Osmosis models often answered outside the shape asked.

### Tests

```
cd pro/literature
cargo test
```

Ignored tests measure it on a folder of PDFs, read only, and print scores
and timings only: `dump` writes each paper's data section and every
sentence naming a known database, for labelling; `audit` sets the databases
found against labels (file and databases used, tab-separated); `excerpts`
writes what a model is shown of each paper:

```
FRDS_LIT_AUDIT=<folder> FRDS_LIT_DUMP=<out> cargo test --release audit::dump -- --ignored
FRDS_LIT_AUDIT=<folder> FRDS_LIT_LABELS=<labels.tsv> SHOW=1 cargo test --release audit::audit -- --ignored --nocapture
```

`FRDS_LIT_N` and `FRDS_LIT_SKIP` pick which papers, in name order. In the
app, `literature::tests::audit_with_model` (`FRDS_LIT_MODEL=<gguf>`,
`FRDS_LIT_RUNTIME=<llama-server>`) measures a model through the app's own
path, `literature::tests::bench_reading` (`FRDS_LIT_BENCH=<folder>`) times
reading up to 200 PDFs, and `commands::literature::real::set_up_and_ask`
(`FRDS_LIT_REAL_SETUP=<empty folder>`) fetches llama.cpp and the
recommended model over the network and asks it once.

## Blueprint (`frds.pro.blueprint`), held back for now

**Blueprint is not offered for now.** It was a preview from 3.0.1 to 3.1.0 and will come back. Its code stays here, unbuilt: `scripts/build-plugins.mjs` leaves the plugin out (`held`), frds loads no copy of it an earlier version left behind (`HELD` in `src-tauri/src/plugins.rs`), and the MCP endpoint serves frds's own tools only, without waiting for it (`OFFERED` in `src-tauri/src/blueprint.rs`). Its pages for the site are kept in [blueprint/site/](blueprint/site/). To bring it back, turn those three on again, put the pages back, and take the skips out of `e2e/blueprint_test.py` and `e2e/blueprint_agents_test.py`. What follows describes it as it was.

frds turns an empirical study into a blueprint. Each step (load, select, filter, derive, aggregate, join, append, reshape, estimate, table) is a specification that frds checks against the data and compiles into standard code in the researcher's language. Agents and people build a study by declaring steps. frds makes each step do what it says, the same way every time, and keeps the record of how every number was made.

### What the preview has

- **A blueprint opens as its steps:** `blueprint.toml`, or any TOML file that is one, each step said in words, its formulas and regressions typeset, where its data come from and go, and whether the compiled script beside it still matches it, step by step. Any other TOML file opens as text.
- **Agents build blueprints through frds**, over MCP, while frds is open: Settings ▸ Agents ▸ Let agents connect (off until turned on). frds then listens at `http://127.0.0.1:6767/mcp` (the port can be changed), for programs on this computer only, and answers for the project open in frds. frds writes nothing to the project: the agent saves the blueprint and the script it is given. The same address serves frds's own tools for agents (below), which Blueprint's are listed after.

### Connecting an agent

Turn on Let agents connect, open the project in frds, and add the address to the agent as an MCP server over HTTP. For Claude Code:

```
claude mcp add --transport http frds http://127.0.0.1:6767/mcp
```

Other clients take it in their MCP configuration:

```json
{ "mcpServers": { "frds": { "type": "http", "url": "http://127.0.0.1:6767/mcp" } } }
```

The server tells the agent how to work when it connects, and names the project's folder: learn the data (`describe_project`, `describe_dataset`, `suggest_steps`), start a blueprint (`start_blueprint`, or `load_blueprint` for a saved one), build it only with `add_step`, `change_step` and `remove_step` (each checked against the data at once), then `check_blueprint` and `compile_blueprint`; `operations` lists the operations and functions.

### How it is built

- **The endpoint** (`src-tauri/src/blueprint.rs`): a thread that waits for connections, started only when agents are turned on, so frds starts as fast either way (measured: the same time to a project's window, with frds Pro, on and off). It speaks MCP's Streamable HTTP, answering each request with JSON; the plugin says at once that it has a request, so an agent is told within seconds when Blueprint is not running; refuses requests from web pages (any `Origin`, or a `Host` other than `127.0.0.1` or `localhost` at its port); checks the licence itself; and hands each request to the plugin, one at a time.
- **The tools** (`engine/tools.mjs`, with the engine beside it) run in a Web Worker of the plugin (`src/worker.ts`), started on the first request, so the window's thread stays free. The same modules run under Node for tests (`pro/blueprint/server.mjs`, over stdio), with the host the only difference.
- **The host** (`pro_blueprint_db`): a DuckDB connection of its own, made on first use, spilling to a folder of frds's own; files of the open project's first folder only, named relative to it, never absolute or with `..`, never downloaded from the cloud; Stata and the other formats DuckDB cannot read are read by frds's own readers. It runs only statements that read: a single query (never one that names a file or a table function other than DuckDB's catalog), a table or view made from one, a drop, a delete from a table.

### frds's own tools for agents

An agent that changes a project's code should be able to see what that did. frds answers it as it answers the researcher, from the index it keeps, and writes nothing:

- Without a licence: `project_summary` (what the project holds, and how many outputs are out of date, links broken, datasets unused), `project_health` (each of those, with why), `file_lineage` (what writes a file and what that reads; what reads it and what that writes; for a script, what it reads and writes, by line), `change_impact` (every script downstream of a file, in an order that runs each after what it reads, and the files they write) and `dataset_schema` (a dataset's columns, types and labels from its header).
- With frds Pro: `compare_datasets` (two datasets compared row by row, as Compare does, with the first changed rows) and `check_dataset` (Data check of a sample spread across the file; each finding as its kind, a line saying what that kind means, its weight, column, rows and a SQL condition picking them out).

They are answered in Rust (`src-tauri/src/agents.rs`), on the connection's own thread, so they need no plugin and never wait behind a Blueprint call. `initialize` gives frds's instructions, then Blueprint's when it is on and licensed; `tools/list` gives frds's tools, then Blueprint's. Paths are relative to the project's folder, or absolute inside it; a plain relative name may name an output no script has made yet; anything else outside the project is refused, and a file only in the cloud is never downloaded. Compare keeps an agent's comparison in a cache of its own, numbered apart from the tabs', and lets it and the files go after, so an agent never pushes out what a tab shows. Tests: `agents::tests` (a made-up project; a comparison; a check finding a missing code) and `e2e/blueprint_agents_test.py`, which asks each tool over HTTP with and without a licence and with Blueprint off.

### The blueprint language

A blueprint is a TOML file: `[study]` (its name, its language, where the compiled script goes, and the version of the blueprint language it is written in), then one `[[step]]` a step. Each step has an `id` (the data it makes), an `op`, its inputs, its parameters, and `why`: why it is there, in the study's terms. frds writes what the step does itself.

Ten operations, each with one kind of effect, borrowed from SQL, dplyr and tidyr and Stata rather than invented: `load`, `select` (columns), `filter` (rows), `derive` (new columns), `aggregate` (one row per group), `join`, `append`, `reshape`, `estimate` (regressions, a table) and `table` (descriptive statistics). Computation is in one expression language: row-wise functions, group functions (`mean`, `median`, `sd`, `winsor`, `rank`, …), panel functions (`lag`, `lead`, by period, not by row) and ordered functions (`previous`, `cumsum`, `cummax`). A new need is a new function, not a new operation. Constants, named expressions and templates are expanded before the check, so every step is checked as written out, and the compiled script has no macro or function.

Versions: a blueprint names its version; frds reads every version it has written, upgrading as it reads, and refuses one newer than itself. Within a version, changes are additive only. The design: [docs/superpowers/specs/2026-12-09-study-operations-design.md](../docs/superpowers/specs/2026-12-09-study-operations-design.md).

### Checked, compiled, asserted

Every step is checked in DuckDB when it is added: keys that are not unique, merges that multiply rows, lags over gaps, regressors the fixed effects absorb, columns that are not there. A review warns where a step changes nothing (a condition that removes no row, a statistic of values that never differ) unless it is declared a guard. Each step's data is kept by a key of its specification and inputs, so a change costs only what it changes: a 41-step blueprint over 945,000 rows is checked in about 4 s the first time and in under a second after a change.

The compiled script is ordinary Stata (`reghdfe`, `esttab`) or Python (pandas, `pyfixest`) that runs without frds. Each step opens with a docstring (Purpose, Operation, Input, Output, Unit, Asserts), and what was checked is asserted, so a run on different data stops instead of going on.

### Tests

- `pro/blueprint/test.mjs` (under Node): planted mistakes (screens left out, a wrong merge relation, a constant regressor, a missing column, an old step in a new blueprint, a blueprint newer than frds), each caught at the step that makes it.
- The compiled Python agrees with a hand-written `pyfixest` reference to the last digit; the compiled Stata runs in Stata 19 with every assertion holding; `pro/blueprint/tamper.py` runs a compiled script on data changed in one thing, and it stops.
- Blueprints saved in version 0, upgraded and run, write byte for byte the tables and data the old scripts wrote.
- Two real projects' pipelines were rebuilt as blueprints: one's first table exactly to the six decimals printed and its second to within 5e-6, the other's headline table to three decimals, with one cell off by 0.001.
- frds's own host and the Node host give the same answers: three blueprints compiled through frds's endpoint and through the Node server give the same scripts, line for line, every row count the checks found included (frds's Stata reader against pandas', Rust's DuckDB against Python's). The same with frds minimised.
- `e2e/blueprint_test.py` drives the view in a built frds; `e2e/blueprint_agents_test.py` builds, checks and compiles a blueprint as an agent, over HTTP, and checks the refusals (no licence, a web page, another host, a file outside the project), that nothing in the project changed, that with Blueprint turned off an agent is told so within seconds, and that turned off, frds stops listening. A real MCP client was also connected over HTTP and used the tools.

What the first rounds found: [blueprint/FINDINGS.md](blueprint/FINDINGS.md).

### Limits

- The project's first folder only, and one agent's requests at a time. Drafts are kept while frds runs, not saved: the agent saves the blueprint as it goes.
- Stata and Python only; Stata cannot read compressed CSV files, and is told so.
- Not yet expressed: splitting one row into several by a delimited text, and the counts a publication table puts under a regression (fixed-effect groups, clusters, the outcome's mean).
- Steps that need judgment beyond the operations (a fuzzy match, say) stay free-form code, which a blueprint reads as an input.

## Licence keys

A key is `frds-pro-1.<payload>.<signature>`. The payload is JSON naming the
holder (`id`, `name`, `issued`, and `expires`, the last day it holds, or null
for no end), signed with Ed25519. frds checks the signature offline against
the public key in `src-tauri/src/licence.rs`; it sends nothing over the
network. Keys are issued with the private key, which is kept outside any
repository:

```
node scripts/pro-licence.mjs issue <private-key.pem> --name "A Holder" [--expires 2027-12-31]
```

`keygen` made the key pair once; making a new one would invalidate every key
issued. The plugins are readable JavaScript in every installer, so a key is
proof of a licence, not a lock: the licence terms protect Pro, not secrecy.
Development builds also accept a test key given as hex in
`FRDS_LICENCE_TEST_KEY`, which the end-to-end tests use; release builds
accept only the publisher's.
