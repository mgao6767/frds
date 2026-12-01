<p align="center"><img src="src-tauri/icons/128x128.png" width="96" alt="frds"></p>

# frds

A file explorer for researchers and quants that can see inside data files and the code that uses them.

A research project is a folder of CSV, Parquet, Stata, SPSS and Excel files, plus the scripts, notebooks and logs that read and write them. frds shows what is inside the data without opening a stats package, and which scripts read and write which datasets.

Everything runs on your machine. frds only changes a file when you edit it and choose Save.

## What it does

**Look inside data.** Open a project folder and click a file. CSV, TSV, Parquet, JSON, Feather, Stata, SPSS (.sav and .zsav), SAS (.sas7bdat and .xpt) and Excel files open in the same grid, including files with millions of rows; the grid fetches only the rows on screen. Stata, SPSS and SAS dates and missing values are read as such, and variable labels show in the schema panel. Compressed .sas7bdat files are supported, but have only been tested against small hand-made samples. The schema panel lists each column's type, missing values, unique count, summary statistics and most common values. Filter rows with a SQL condition such as `ret > 0.05 AND ticker = 'IBM'`, and click a column header to sort. Messy CSV files still open: a column that turns to text halfway down is read as text, and Latin-1 files and files with ragged rows are read with relaxed settings and a note saying so.

**Search by variable.** frds indexes the variables of every dataset in the folder, including Feather, Stata (.dta), SPSS (.sav, .zsav), SAS and Excel files. `permno ret` finds the datasets that have both. The same box also takes `tag:crsp`, `reads:raw`, `writes:clean`, `uses:leverage` (scripts that mention a variable) and `text:winsorize` (words in scripts and notes). Terms combine, and a search can be saved as a smart folder. Indexing reads file headers only, except for Excel workbooks, and later runs re-read only the files that changed.

**Link code and data.** frds reads Stata do-files, Python scripts, Jupyter notebooks, R, SQL, Julia and LaTeX files and finds the files they read and write (`use`, `merge`, `save`, `pd.read_csv`, `to_parquet`, `fread`, `saveRDS`, `COPY ... TO`, `CSV.write` and many more). Each dataset shows the scripts that create and use it, and each script lists its inputs and outputs and flags the ones that don't exist. Expand a column to see the script lines that mention it.

Paths are worked out from literal strings, Stata globals, locals and `cd`, and simple Python, R and Julia variables, `os.path.join`, `pathlib`, `file.path`, `joinpath` and `here()`. When a path can't be fully resolved, for example a `global root` pointing at a co-author's Dropbox, frds links on the trailing folder and file name and marks the link as uncertain. Stata tempfiles are ignored.

**See the whole project.** The Lineage tab draws the project as a graph from raw data through scripts to tables and figures. Click a file to see what depends on it ("if this changes, 2 scripts and 3 outputs are affected") and what it depends on. The side panel lists broken links (scripts reading files that don't exist), orphans (datasets no script uses), datasets that look like the same data saved twice, and variables that appear under different names.

**Query without code.** The Query tab runs SQL over the project's files: `SELECT * FROM 'raw/crsp_*.parquet'`, or a join of two files to check merge keys before writing the merge. Queries can only read.

**Papers.** PDFs show their title, authors, journal, year and DOI, read from the file's metadata or, failing that, its first page, and their text is searchable with `text:`. LaTeX files are linked like scripts: a `.tex` file reads the tables, figures and bibliographies it includes and produces the PDF of the same name, so the lineage graph runs from raw data to the paper.

**Keep notes.** Tag any dataset or script and write notes on it. Tags and notes are stored with the index in the app's data folder, not in the project.

**Watch the project.** frds re-indexes files as they change. When a dataset that other files depend on changes, it says how many scripts and outputs are affected. The toolbar shows Python, Stata, R and Julia jobs running in the folder, with their run time and memory, and free disk space. A system notification tells you when a job finishes, and a tray icon stays available while frds runs.

**Edit, carefully.** CSV, TSV, Parquet and JSON files can be edited: change cells, add and delete rows, rename columns. Edits go to a working copy with unlimited undo and redo, and the file stays as it was until you save. In CSV and TSV files, untouched values, quoting, line endings and any byte-order mark are written back as they were; for other formats the save prompt says what else changes. Files read with relaxed settings, Parquet files written by pandas, and Feather, Stata, SPSS, SAS and Excel files can only be exported to a new file.

## Not done yet

- Semantic search. Search matches words, not meaning. It is planned as an optional feature: you choose whether to download a small on-device model to turn it on
- Quick Look and Explorer preview panes, automatic updates and signed installers. The installers do register frds for opening data files, so they get "Open with frds" in Explorer

Queries, filters and edits copy their results into memory, so very large results need enough RAM.

## Building

You need [Node.js](https://nodejs.org) 20+, [Rust](https://rustup.rs) (tested with 1.100) and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) for your platform.

```bash
npm install
npm run tauri dev      # run in development
npm run tauri build    # build an installer
```

The first build compiles DuckDB from source, which takes several minutes.

Rust tests:

```bash
cd src-tauri
cargo test
cargo test --release -- --ignored --nocapture   # timing on multi-million-row files
```

## Built with

[Tauri](https://tauri.app), [DuckDB](https://duckdb.org), [React](https://react.dev), [React Flow](https://reactflow.dev) and [Glide Data Grid](https://grid.glideapps.com).

## The frds Python package

frds used to be a Python library of measures and algorithms for financial research. It is no longer developed here. The last version is on the [`python-legacy`](https://github.com/mgao6767/frds/tree/python-legacy) branch, and `pip install frds` still installs it from PyPI.

## License

MIT
