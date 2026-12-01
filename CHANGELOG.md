# Changelog

frds follows [semantic versioning](https://semver.org). The version is set in `package.json`, which the app reads, and repeated in `src-tauri/Cargo.toml`; a test checks that the two agree.

## 0.2.0 (in progress)

- frds is read-only: editing datasets is removed for now.

## 0.1.0

- Preview CSV, TSV, Parquet, JSON, Feather, Stata, SPSS, SAS and Excel files in a grid with schema, statistics, filters and sorting.
- Index the variables of every dataset in a folder and search them.
- Link Stata, Python, notebook, R, SQL, Julia and LaTeX files to the files they read and write.
- Lineage graph with impact, broken links, orphans and duplicates.
- SQL queries over files, tags, notes, smart folders, folder watching and job tracking.
- Paper metadata from PDFs.
