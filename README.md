<p align="center"><img src="src-tauri/icons/128x128.png" width="96" alt="frds"></p>

# frds

A data-aware file explorer for researchers and quants.

Research projects are folders full of datasets and the code that uses them: CSV, Parquet, Stata, SAS, Excel, scripts, notebooks and logs. frds lets you look inside them without opening a stats package, and (in progress) tracks which scripts read and write which datasets.

Everything runs locally. frds reads your files and never changes them.

## Status

Early development. What works today:

- Open a project folder and browse it in a file tree that marks datasets and code
- Preview CSV, TSV, Parquet and JSON files, including files with millions of rows. The grid fetches only the rows on screen. Parquet files are read in place; CSV and JSON files are loaded into memory once when opened
- Schema panel with column names and types, plus missing values, unique counts and summary statistics
- Variable index of every dataset in the folder, including Stata (.dta), SPSS (.sav, .zsav) and Excel files. Search by variable name or label, e.g. `permno ret` finds the datasets that have both. Only file headers are read, and only changed files are re-read
- Links between code and data. frds reads Stata do-files, Python scripts, Jupyter notebooks and R scripts to find the files they read and write (`use`, `merge`, `save`, `pd.read_csv`, `to_parquet`, `fread`, `saveRDS` and many more). Every dataset shows the scripts that create and use it; every script lists its inputs and outputs and flags the ones that do not exist
- Plain-text preview of scripts, logs and notes, with the lines that read or write files marked

Paths in scripts are resolved from literal strings, Stata globals, locals and `cd`, and simple Python and R variables, `os.path.join`, `pathlib`, `file.path` and `here()`. When a path cannot be fully worked out, frds links on the file name and marks the link as uncertain.

Not yet: SAS files, row previews of Stata, SPSS and Excel files (their variables are shown), and SQL and Julia scripts. Next on the roadmap: a lineage graph with impact analysis, orphans and broken links.

The index is stored in the app's data folder, never inside your project.

## Building

You need [Node.js](https://nodejs.org) 20+, [Rust](https://rustup.rs) 1.85+ and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) for your platform.

```bash
npm install
npm run tauri dev      # run in development
npm run tauri build    # build an installer
```

The first build compiles DuckDB from source and takes several minutes.

Rust tests:

```bash
cd src-tauri
cargo test
cargo test --release -- --ignored --nocapture   # timing on multi-million-row files
```

## Built with

[Tauri](https://tauri.app), [DuckDB](https://duckdb.org), [React](https://react.dev) and [Glide Data Grid](https://grid.glideapps.com).

## The frds Python package

frds used to be a Python library of measures and algorithms for financial research. It is no longer developed here. The last version is kept on the [`python-legacy`](https://github.com/mgao6767/frds/tree/python-legacy) branch, and `pip install frds` still installs it from PyPI.

## License

MIT
