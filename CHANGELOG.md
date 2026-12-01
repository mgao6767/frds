# Changelog

frds follows [semantic versioning](https://semver.org). The version is set in `package.json`, which the app reads, and repeated in `src-tauri/Cargo.toml`; a test checks that the two agree.

## 0.2.0 (in progress)

- frds is read-only: editing datasets is removed for now.
- Projects hold several folders, anywhere on disk, and frds remembers them.
- Tabs with preview tabs, back and forward history, reopening closed tabs, breadcrumbs and a folder details view.
- A menu bar, keyboard shortcuts, a status bar and a Settings page.
- Light and dark themes, or follow the system.
- File icons from Material Icon Theme.
- Search covers every file: names, variables, and the text of scripts, notes, text files and PDFs, ranked with BM25.
- Background indexing of all of a project's folders, with watching, a periodic rescan, Rescan and Pause.
- Files that are only in the cloud (OneDrive, Dropbox, iCloud) are marked and never read while indexing; opening one asks first.
- Plugins: viewers and highlighting ship as plugins that can be updated without reinstalling. Shipped: PDF viewer, syntax highlighting (now also LaTeX and shell), Markdown, Jupyter notebooks and images.
- The version is shown in the window title.

## 0.1.0

- Preview CSV, TSV, Parquet, JSON, Feather, Stata, SPSS, SAS and Excel files in a grid with schema, statistics, filters and sorting.
- Index the variables of every dataset in a folder and search them.
- Link Stata, Python, notebook, R, SQL, Julia and LaTeX files to the files they read and write.
- Lineage graph with impact, broken links, orphans and duplicates.
- SQL queries over files, tags, notes, smart folders, folder watching and job tracking.
- Paper metadata from PDFs.
