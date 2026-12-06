<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/img/banner-dark.png">
    <img src="website/img/banner-light.png" alt="frds" width="520">
  </picture>
</p>

<h3 align="center">Financial Research Data Services</h3>

<p align="center"><b>Your research project, understood.</b></p>

<p align="center">
  <a href="https://frds.io">Website</a> ·
  <a href="https://github.com/mgao6767/frds/releases">Download</a> ·
  <a href="https://frds.io/docs/">Guide</a> ·
  <a href="docs/features.md">All features</a>
</p>

<p align="center">
  <img alt="MIT licence" src="https://img.shields.io/github/license/mgao6767/frds?color=0088ff">
  <img alt="Windows, macOS and Linux" src="https://img.shields.io/badge/platform-Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-1b1814">
  <img alt="Built with Tauri, Rust and DuckDB" src="https://img.shields.io/badge/built%20with-Tauri%20%C2%B7%20Rust%20%C2%B7%20DuckDB-6f675d">
</p>

Datasets, scripts, tables and drafts only make sense together. **frds** maps how they connect, so you can see where every number comes from, search everything at once and look inside any file instantly.

<p align="center"><img src="website/img/readme-search.png" alt="frds searching a demo project: datasets, scripts, a table, the paper and notes in one list" width="860"></p>
<p align="center"><sub>A made-up demo project; all data in the screenshots are synthetic.</sub></p>

## What it does

- **Follow a variable from raw file to result.** Lineage across Stata, Python, R, SQL, Julia, notebooks and LaTeX, down to a single column, with what a change would affect.
- **Catch problems before a referee does.** Data saved twice, the same variable under two names, datasets no script uses, scripts reading files that are not there, and tables older than the code that makes them. Then draft the replication package's README from the project itself.
- **Look inside any file, instantly.** Stata, SAS, SPSS, Parquet, Feather, Excel, CSV and JSON in one grid, millions of rows included, with labels, missing values and column statistics.
- **Search the whole project from one box.** File names, every variable of every dataset, code and comments, your notes, and the text of every PDF.
- **Read scripts like an IDE.** What each script reads, writes and defines, syntax colouring for ten languages, and Ctrl+click to go to a definition.
- **See when things happened.** A timeline of scripts, datasets and outputs by when they last changed, with Git commits, what changed together in each session, and outputs older than the code that makes them. Busy stretches in projects of thousands of files show as columns you can click to zoom into.
- **See the data beside the code.** Data in the margin: next to `use` or `save`, the dataset's rows and columns; next to `gen`, that column as the script saves it; next to `reg` or `merge`, the columns the line uses; each with its median, spread and missing values.
- **Ask your files in SQL.** DuckDB over every dataset in your folders, Stata and SAS included, to check merge keys before writing the merge.
- **Made for real projects.** Folders across drives and Dropbox, co-authors' path macros, cloud-only files, tags and notes, running jobs, and plugins. Multilingual by design: English and 简体中文 today, with more languages easy to add.

## Get it

Download it for Windows, macOS (Apple silicon or Intel) or Linux (AppImage, .deb or .rpm) from [Releases](https://github.com/mgao6767/frds/releases), or build it yourself:

```bash
npm install
npm run tauri build
```

[docs/development.md](docs/development.md) covers development, tests and the website.

## Lite and Pro

**frds Lite**, this repository, is free and open source, and has everything above. **frds Pro** adds plugins that ship with frds and start working with a licence key. The first is **Data check**, which works out what a dataset is (a panel of firms by month, a daily series, events) and points to what to look at: codes for missing, values in other units, spikes, gaps, broken orders between columns, repeated keys and more, in files of any size. **Compare** shows what changed between two versions of a script, a LaTeX source or a Word document, side by side, from a file's menu (it finds the file's backups, and its history in Git, for you) or from the toolbar, picking a file or a version on each side, or listing everything changed since a tag. **Literature** reads the PDFs in the folders you mark as literature, on your computer, and shows what data each paper uses (the databases, frequency, size and filters, each with the sentence and page it comes from), and, for a dataset, the papers that use the database it comes from. **Measures** is a reference book of the measures built from Compustat, CRSP and ExecuComp, each with its definition, sources and code in Stata, SAS, R, Python and SQL written for your own file's columns. Their source is in [`pro/`](pro/README.md), readable under its own licence.

## Learn more

- [The guide](https://frds.io/docs/) on frds.io
- [Every feature in detail](docs/features.md)
- [Writing plugins](docs/plugins.md) and [translating frds](docs/translating.md)
- [What changed](CHANGELOG.md)

## The frds Python package

FRDS began as a Python library of measures and algorithms for financial research. It lives on: `pip install frds` still installs it, its documentation is on [Read the Docs](https://frds.readthedocs.io), and its source is on the [`python-legacy`](https://github.com/mgao6767/frds/tree/python-legacy) branch.

## Licence

frds Lite is released under the [MIT licence](LICENSE), and provided as is, without warranty of any kind.
