<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/img/banner-dark.png">
    <img src="website/img/banner-light.png" alt="frds" width="520">
  </picture>
</p>

<h3 align="center">Financial Research Data Services</h3>

<p align="center"><b>Your research project, understood.</b></p>

<p align="center">
  <a href="https://frds.io/download"><img alt="Downloads" src="https://img.shields.io/github/downloads/mgao6767/frds/total?color=0088ff"></a>
  <a href="https://github.com/mgao6767/frds/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/mgao6767/frds?color=0088ff"></a>
  <img alt="Windows, macOS and Linux" src="https://img.shields.io/badge/platform-Windows%20%C2%B7%20macOS%20%C2%B7%20Linux-1b1814">
</p>

<p align="center">
  <a href="https://frds.io"><b>frds.io</b></a> ·
  <a href="https://frds.io/download">Download</a> ·
  <a href="https://frds.io/docs/">Guide</a>
</p>

**frds** is a free desktop app for empirical research projects, on Windows, macOS and Linux. It opens Stata, SAS, SPSS, Parquet and large CSV files without the program that made them, queries them with SQL, and reads your Stata, R, Python, SAS and Julia scripts to map how every dataset, table and figure is made. You see where each number comes from, what is out of date or broken, and what changed, whether you changed it or an AI agent did. It runs on your computer; your data never leaves it.

<p align="center"><img src="website/img/readme-search.png" alt="frds searching a demo project: datasets, scripts, a table, the paper and notes in one list" width="860"></p>
<p align="center"><sub>A made-up demo project; all data in the screenshots are synthetic.</sub></p>

- **Lineage:** every table and figure traced back through the scripts and data behind it.
- **Project health:** data saved twice, broken links, and tables older than the code that makes them.
- **Replication:** the replication package's README drafted from the project itself.
- **Search:** every file name, variable, line of code, note and PDF from one box.
- **Viewer:** Stata, SAS, SPSS, Parquet, Excel and CSV files open instantly, however large.
- **For AI agents:** Claude Code, Codex or Cursor can ask frds, over MCP, how a file is made, what a change to a script would affect and what is now out of date, so an agent can check its own work on your project. When an agent connects, frds marks the project, and **Changes** lists what changed since: scripts (lines added and removed), datasets (columns added and dropped; with Settings ▸ Changes asking frds to read datasets, which it does once after the mark, quietly in the background, also about how many rows were added, dropped and changed and each column's missing values, min, max and mean), outputs now out of date; with frds Pro, a changed script opens in Compare against its copy from the mark, and a dataset too if copies of datasets are turned on.

**[Download frds and see what it does at frds.io →](https://frds.io)**

---

<sub>frds Lite, this repository, is free and open source under the [MIT licence](LICENSE); frds Pro's source is in [`pro/`](pro/README.md) under its own licence. Building from source: [docs/development.md](docs/development.md). Looking for the frds Python package? It's on the [`python-legacy`](https://github.com/mgao6767/frds/tree/python-legacy) branch and [Read the Docs](https://frds.readthedocs.io).</sub>
