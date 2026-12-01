<p align="center"><img src="src-tauri/icons/128x128.png" width="96" alt="frds"></p>

# frds

A file explorer for researchers and quants that can see inside data files and the code that uses them.

A research project is a folder of CSV, Parquet, Stata, SAS and Excel files, plus the scripts, notebooks and logs that read and write them. frds lets you look inside the data without opening a stats package, and shows which scripts read and write which datasets.

Everything runs on your machine. frds reads your files and changes them only when you edit a file and choose Save.

## Status

Early development. What works now:

- Open a project folder and browse it in a file tree that marks datasets and code.
- Preview CSV, TSV, Parquet and JSON files with millions of rows. The grid fetches only the rows on screen. Parquet files are read in place, while CSV and JSON files are loaded into memory once when you open them. Messy CSV files still open: a column that switches to text halfway down becomes a text column, and Latin-1 files and files with ragged rows are read with relaxed settings and a note saying so.
- See each file's columns and types, with missing values, unique counts and summary statistics.
- Filter any open file with a SQL condition such as `ret > 0.05 AND ticker = 'IBM'`, and sort by clicking a column header.
- Edit CSV, TSV, Parquet and JSON files: change cells, add and delete rows, rename columns. Edits go to a working copy with unlimited undo and redo. The file stays as it was until you save, and you can export to a new CSV, Parquet, TSV or JSON file instead.
- Run SQL over the project's files in the Query tab, for example `SELECT * FROM 'raw/crsp_*.parquet'`, or join two files to check merge keys before writing the merge in code. Queries can only read data.
- Search every dataset in the folder by variable name or label, including Stata (.dta), SPSS (.sav, .zsav) and Excel files. `permno ret` finds the datasets that have both. Indexing reads only file headers, except for Excel workbooks, which are read whole, and it re-reads only files that changed.
- See which scripts create and use each dataset. frds reads Stata do-files, Python scripts, Jupyter notebooks and R scripts and finds the files they read and write (`use`, `merge`, `save`, `pd.read_csv`, `to_parquet`, `fread`, `saveRDS` and many more). A script's view lists its inputs and outputs, flags the ones that don't exist, and marks the lines that touch files.
- Find files with one search box. Plain words match variable names and labels; `tag:crsp` finds tagged files, `reads:raw` and `writes:clean` find scripts by what they read and write, and `text:leverage` searches the text of scripts and notes. Terms combine, and a search can be saved as a smart folder.
- Tag any dataset or script and keep notes on it. Tags and notes are stored with the index on your machine, not in the project folder.
- Follow the data through the project in the Lineage view, a graph from raw data through scripts to tables and figures. Click a file to see what depends on it ("if this changes, 2 scripts and 3 outputs are affected") and what it depends on. The view also lists broken links (scripts reading files that don't exist) and orphans (datasets no script uses).

frds works out paths from literal strings, Stata globals, locals and `cd`, simple Python and R variables, `os.path.join`, `pathlib`, `file.path` and `here()`. If it can't resolve a path fully, for example a `global root` pointing at a co-author's Dropbox, it links on the trailing folder and file name and marks the link as uncertain. Stata `tempfile`s are ignored.

Not done yet: SAS files, row previews for Stata, SPSS and Excel (their variables are shown), SQL and Julia scripts, and semantic search (search is by words, not meaning).

frds notices Python, Stata, R and Julia jobs working in the open folder. The toolbar shows them with their run time and memory, along with free disk space, and frds sends a system notification when a job finishes. A tray icon stays available while frds runs.

The index lives in the app's data folder, not in your project. frds watches the open folder and re-indexes files as they change. When a dataset that other files depend on changes, it tells you how many scripts and outputs are affected, and an open file reloads.

## Building

You need [Node.js](https://nodejs.org) 20+, [Rust](https://rustup.rs) 1.85+ and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) for your platform.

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

[Tauri](https://tauri.app), [DuckDB](https://duckdb.org), [React](https://react.dev) and [Glide Data Grid](https://grid.glideapps.com).

## The frds Python package

frds used to be a Python library of measures and algorithms for financial research. It is no longer developed here. The last version is on the [`python-legacy`](https://github.com/mgao6767/frds/tree/python-legacy) branch, and `pip install frds` still installs it from PyPI.

## License

MIT
