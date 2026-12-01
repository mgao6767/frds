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
- Right-click menus on files, folders, tabs and search results: open to the side, show in lineage, query a file, reveal in File Explorer, open in the default app (never for programs or scripts, which that would run), copy paths.
- Tabs can be dragged to reorder them, into another pane, or to a pane's right edge to split the window (up to three panes). Files can be dragged from the side bar too.
- Search results can be grouped by kind, folder, file type or project folder, and sorted by relevance, name, date or size.
- Opening a search result highlights the words searched for: in code and text (with a bar to step through them), in PDFs, Markdown, notebooks and HTML, and the matching columns of a dataset.
- HTML files are rendered, without scripts, forms or anything from the internet.
- Path variables: links built from macros or variables such as Stata's `$root` resolve once frds is told what they stand for, and frds suggests a value from the files that exist. Scripts are never run.
- Optionally, paths chosen by user name, host name or environment variables (Stata `c(username)` and `: env`, Python `getpass`, `os.getenv`, `Path.home()`, R `Sys.getenv`, `~`) are worked out from this computer, following only the branch of a script meant for it. Off by default; scripts are never run. Changing what is read from files (this, "search inside files" or the size limit) now re-reads every file.
- Lineage and Query have toolbar buttons and a start page; the address bar is a box of its own; the data grid is more compact; the side bar indents a folder's contents under it; menus follow the dark theme.

## 0.1.0

- Preview CSV, TSV, Parquet, JSON, Feather, Stata, SPSS, SAS and Excel files in a grid with schema, statistics, filters and sorting.
- Index the variables of every dataset in a folder and search them.
- Link Stata, Python, notebook, R, SQL, Julia and LaTeX files to the files they read and write.
- Lineage graph with impact, broken links, orphans and duplicates.
- SQL queries over files, tags, notes, smart folders, folder watching and job tracking.
- Paper metadata from PDFs.
