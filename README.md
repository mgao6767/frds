<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/img/banner-dark.png">
    <img src="website/img/banner-light.png" alt="frds" width="520">
  </picture>
</p>

<h3 align="center">Financial Research Data Services</h3>

<p align="center"><b>From raw data to Table 3. See all of it.</b></p>

<p align="center">
  <a href="https://frds.io">Website</a> ·
  <a href="https://github.com/mgao6767/frds/releases">Download</a> ·
  <a href="https://frds.io/docs/">Guide</a> ·
  <a href="docs/features.md">All features</a>
</p>

<p align="center">
  <img alt="MIT licence" src="https://img.shields.io/github/license/mgao6767/frds?color=5b3df5">
  <img alt="Windows" src="https://img.shields.io/badge/platform-Windows-4f8ef7">
  <img alt="Built with Tauri, Rust and DuckDB" src="https://img.shields.io/badge/built%20with-Tauri%20%C2%B7%20Rust%20%C2%B7%20DuckDB-62cdf0">
</p>

A research project is hundreds of datasets, scripts, logs and drafts that only make sense together. **frds** opens every dataset, reads every script and paper, and maps how they connect, so you can find anything, follow any variable, and trust what feeds your results.

<p align="center"><img src="website/img/readme-lineage.png" alt="frds following the column ret across the raw files that have it and the scripts that use it" width="860"></p>

## What it does

- **Open any dataset, instantly.** Stata, SAS, SPSS, Parquet, Feather, Excel, CSV and JSON in one grid, millions of rows included, with labels, missing values and column statistics.
- **Search the whole project from one box.** File names, every variable of every dataset, code and comments, your notes, and the text of every PDF.
- **Follow a variable from raw file to result.** Lineage across Stata, Python, R, SQL, Julia, notebooks and LaTeX, down to a single column, with what a change would affect.
- **Read scripts like an IDE.** What each script reads, writes and defines, syntax colouring for ten languages, and Ctrl+click to go to a definition.
- **Ask your files in SQL.** DuckDB over the CSV, Parquet and JSON files in your folders.
- **Made for real projects.** Folders across drives and Dropbox, co-authors' path macros, cloud-only files, tags and notes, running jobs, English and 简体中文, and plugins.

## Get it

Download the Windows installer from [Releases](https://github.com/mgao6767/frds/releases), or build it yourself:

```bash
npm install
npm run tauri build
```

[docs/development.md](docs/development.md) covers development, tests and the website.

## Lite and Pro

**frds Lite**, this repository, is free and open source, and has everything above. **frds Pro**, adding more through plugins, is planned.

## Learn more

- [The guide](https://frds.io/docs/) on frds.io
- [Every feature in detail](docs/features.md)
- [Writing plugins](docs/plugins.md) and [translating frds](docs/translating.md)
- [What changed](CHANGELOG.md)

## The frds Python package

FRDS began as a Python library of measures and algorithms for financial research. It lives on: `pip install frds` still installs it, its documentation is on [Read the Docs](https://frds.readthedocs.io), and its source is on the [`python-legacy`](https://github.com/mgao6767/frds/tree/python-legacy) branch.

## Licence

frds Lite is released under the [MIT licence](LICENSE), and provided as is, without warranty of any kind.
