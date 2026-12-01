<p align="center"><img src="src-tauri/icons/128x128.png" width="96" alt="frds"></p>

# frds

A file explorer for researchers and quants that can see inside data files and the code that uses them.

A research project is a folder of CSV, Parquet, Stata, SPSS and Excel files, plus the scripts, notebooks and logs that read and write them. frds shows what is inside the data without opening a stats package, and which scripts read and write which datasets.

frds runs on your computer and needs no account. This repository is **frds Lite**, free and open source under the MIT licence. A paid **frds Pro**, with more features delivered as plugins, is planned. The website is [frds.io](https://frds.io).

## What it does

**Browse like a file manager.** A project is a set of folders, which can be on different drives or in Dropbox and OneDrive, like a media library. The welcome screen lists recent projects; File ▸ Close Project returns to it. frds starts by picking up the project and tabs you had open, or on the welcome screen if you set it to start fresh in Settings. The side bar shows each folder as a tree with file icons. A single click previews a file in a tab that the next click replaces; a double click keeps it open. Back and forward (Alt+Left and Alt+Right, or the mouse's side buttons) move through everything you opened, including closed tabs. A folder opens as a sortable list with sizes, kinds and dates. The menu bar, keyboard shortcuts, light and dark themes (or follow the system) and a Settings page cover the rest. The window title shows the version.

**Work side by side.** Drag tabs to reorder them, or to a pane's right edge to split the window; drag files in from the side bar. Right-click anything for what you can do with it: open it beside the current file, show it in the lineage graph, query it, reveal it in File Explorer, or copy its path. "Open in default app" is offered only for data, documents and images, not for programs or scripts, since opening those could run code.

**Files in the cloud.** Files that OneDrive, Dropbox or iCloud keep online only are marked with a cloud. frds leaves them out of indexing, so indexing does not make your sync app download a whole project; opening one asks first, or not, as set in Settings.

**Look inside data.** Click a file. CSV, TSV, Parquet, JSON, Feather, Stata, SPSS (.sav and .zsav), SAS (.sas7bdat and .xpt) and Excel files open in the same grid, including files with millions of rows; the grid fetches only the rows on screen. Stata, SPSS and SAS dates and missing values are read as such, and variable labels show in the schema panel. Compressed .sas7bdat files are supported, but have only been tested against small hand-made samples. The schema panel lists each column's type, missing values, unique count, summary statistics and most common values. Filter rows with a SQL condition such as `ret > 0.05 AND ticker = 'IBM'`, and click a column header to sort. Messy CSV files still open: a column that turns to text halfway down is read as text, and Latin-1 files and files with ragged rows are read with relaxed settings and a note saying so.

**Search everything.** frds indexes every file in the project's folders in the background: file names, the variables and labels of every dataset (including Feather, Stata, SPSS, SAS and Excel files), and the text of scripts, notebooks, notes, text files and PDFs. Results are ranked with BM25 and show the matching lines. `permno ret` finds the datasets that have both variables first, then files that mention both words. Choices with counts under the box narrow the results by kind, where the words were found, file type and folder. Filters can also be typed: `kind:data`, `ext:do`, `in:raw`, `name:`, `var:`, `tag:crsp`, `reads:raw`, `writes:clean`, `uses:leverage`, `def:winsor` and `comment:todo`, group and sort the results, and save a search as a smart folder. Scripts are read by their syntax: a word inside a name such as `ret_lag` is found by `lag`, comments can be searched on their own or left out (Settings), and the scripts that define a function or Stata program, or create a column with `gen`, `df["x"] =`, `mutate` or `AS`, come first, with the line. A script lists what it defines and the columns it sets beside its code, and a variable's uses show which lines create or change it. Opening a result highlights what you searched for: the words in a script or paper, or the matching columns of a dataset. The index follows changes as they happen; Index ▸ Rescan Project (F5) and a periodic rescan catch anything missed, and indexing can be paused. Datasets are read for their headers only, and a rescan re-reads only files that changed.

**Link code and data.** frds reads Stata do-files, Python scripts, Jupyter notebooks, R, SQL, Julia and LaTeX files and finds the files they read and write (`use`, `merge`, `save`, `pd.read_csv`, `to_parquet`, `fread`, `saveRDS`, `COPY ... TO`, `CSV.write` and many more). Each dataset shows the scripts that create and use it, and each script lists its inputs and outputs and flags the ones that don't exist. Expand a column to see the script lines that mention it.

Paths are worked out from literal strings, Stata globals, locals and `cd`, and simple Python, R and Julia variables, `os.path.join`, `pathlib`, `file.path`, `joinpath` and `here()`. When a path can't be fully resolved, for example a `global root` pointing at a co-author's Dropbox, frds links on the trailing folder and file name and marks the link as uncertain. Tell frds what `root` stands for on your computer (Index ▸ Path Variables, or the Lineage panel) and those links resolve exactly; frds suggests the folder when the rest of a path matches one file. It works this out by reading the scripts, not by running them. Master do-files often pick the folder by computer (`if c(username) == "..." global root ...`); with "Use this computer's details to work out paths" turned on in Settings, frds answers `c(username)`, `c(hostname)`, environment variables, `Path.home()`, `os.getenv`, `Sys.getenv` and `~` from this computer and follows the branch for it, still by reading the scripts. Turned off, a folder chosen that way is left for you to set rather than guessed. Stata tempfiles are ignored.

**See the whole project.** The Lineage tab draws the project as a graph from raw data through scripts to tables and figures. Pick a file or a column to focus on, or click a node, to see what depends on it ("if this changes, 2 scripts and 3 outputs are affected") and what it depends on. The side panel lists broken links (scripts reading files that don't exist), orphans (datasets no script uses), datasets that look like the same data saved twice, and variables that appear under different names.

**Query without code.** The Query tab runs SQL over the project's files: `SELECT * FROM 'raw/crsp_*.parquet'`, or a join of two files to check merge keys before writing the merge. Queries read files and show the result.

**Read papers, code and notes.** PDFs open in a viewer with pages, zoom and find, under their title, authors, journal, year and DOI. Scripts are colour-coded (with highlight.js grammars for Stata, SAS, Python, R, SQL, Julia, MATLAB, LaTeX, shell and PowerShell), and Ctrl+click or F12 on a name goes to where it is defined or last set. Notebooks show their cells and saved outputs (tables and plots included), Markdown is formatted, Quarto and R Markdown documents are shown the same way with their code chunks as code (not run), HTML reports are rendered without their scripts, and images open too. LaTeX files are linked like scripts: a `.tex` file reads the tables, figures and bibliographies it includes and produces the PDF of the same name, so the lineage graph runs from raw data to the paper.

**Keep notes.** Tag any dataset or script and write notes on it. Tags and notes are stored with the index in the app's data folder, not in the project.

**Watch the project.** frds re-indexes files as they change. When a dataset that other files depend on changes, it says how many scripts and outputs are affected. The status bar shows Python, Stata, R and Julia jobs running in the folder, with their run time and memory, and free disk space. A system notification tells you when a job finishes, and a tray icon stays available while frds runs.

**Languages.** frds is in English and Simplified Chinese (简体中文), following the computer's language or the one chosen in Settings: the window, the menu bar, messages and the shipped viewers. Translating into another language is described in [docs/translating.md](docs/translating.md).

**Plugins.** Viewers and syntax highlighting are plugins, shipped with the app and updatable on their own: a newer plugin placed in the plugin folder replaces the shipped one without reinstalling frds. See [docs/plugins.md](docs/plugins.md).

## Not done yet

- Semantic search. Search matches words, not meaning
- Reading which files a script reads and writes with tree-sitter. It is done today by hand-written rules per language, which lineage depends on and which are well tested; moving them to syntax trees is under consideration, one language at a time
- Quick Look and Explorer preview panes, automatic updates and signed installers. The installers do register frds for opening data files, so they get "Open with frds" in Explorer

Queries and filters copy their results into memory, so very large results need enough RAM.

## Building

You need [Node.js](https://nodejs.org) 20+, [Rust](https://rustup.rs) (tested with 1.100) and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) for your platform.

```bash
npm install
npm run tauri dev      # run in development
npm run tauri build    # build an installer
```

The first build compiles DuckDB from source, which takes several minutes.

End-to-end checks drive a built app through WebView2's DevTools protocol (Windows; needs Python with pandas, duckdb and websocket-client):

```bash
npx tauri build --debug --no-bundle
python -X utf8 e2e/shell_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/features_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/menu_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/language_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/session_test.py src-tauri/target/debug/frds.exe <scratch-folder>
```

`shell_test.py` builds the demo project the others use, so it runs first.

`node scripts/i18n-check.mjs` lists any interface text that is not translated; see [docs/translating.md](docs/translating.md).

`npm run build:plugins && node scripts/highlight-check.mjs` checks the syntax highlighter on a sample of each language.

The website for [frds.io](https://frds.io) is in `website/`. `node scripts/build-site.mjs <folder>` builds it, with redirects from the old Python package pages to their new home. The folder can be a checkout of the `gh-pages` branch: its `.git` is kept.

Rust tests:

```bash
cd src-tauri
cargo test
cargo test --release -- --ignored --nocapture   # timing on multi-million-row files
```

## Built with

[Tauri](https://tauri.app), [DuckDB](https://duckdb.org), [SQLite FTS5](https://sqlite.org/fts5.html), [tree-sitter](https://tree-sitter.github.io), [Apache Arrow](https://arrow.apache.org), [calamine](https://github.com/tafia/calamine), [React](https://react.dev), [React Flow](https://reactflow.dev), [Glide Data Grid](https://grid.glideapps.com), [pdf.js](https://mozilla.github.io/pdf.js/), [highlight.js](https://highlightjs.org), [marked](https://marked.js.org), [DOMPurify](https://github.com/cure53/DOMPurify) and icons from [Material Icon Theme](https://github.com/material-extensions/vscode-material-icon-theme) (MIT).

## The frds Python package

frds used to be a Python library of measures and algorithms for financial research. It is no longer developed here. Its last version (2.4.1) is on the [`python-legacy`](https://github.com/mgao6767/frds/tree/python-legacy) branch, its documentation is on [Read the Docs](https://frds.readthedocs.io), and `pip install frds` still installs it from PyPI.

## Licence

frds Lite is released under the [MIT licence](LICENSE). It is provided as is, without warranty of any kind.
