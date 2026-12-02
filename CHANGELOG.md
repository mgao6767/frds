# Changelog

frds follows [semantic versioning](https://semver.org). The version is set in `package.json`, which the app reads, and repeated in `src-tauri/Cargo.toml`; a test checks that the two agree.

## 3.0.0 (in progress)

- frds is now a desktop app. Versions up to 2.4.1 were the frds Python package, which continues on the `python-legacy` branch and on PyPI; the app's versions carry on from 3.0.0 so the two never share a number.

- Editing datasets is removed for now; frds is for browsing and understanding a project.
- This is frds Lite, free and open source under the MIT licence. A paid frds Pro, adding features through plugins, is planned.
- File ▸ Close Project returns to the welcome screen, which lists recent projects with when each was last opened. frds starts by picking up the project and tabs that were open (panes included), or on the welcome screen if Settings ▸ Startup and tabs says to start fresh.
- About frds opens a dialog saying what frds is for, its licence and the open-source software it is built with.
- English and Simplified Chinese (简体中文). The language follows the computer, or is chosen in Settings ▸ Appearance; it covers the window, the menu bar, notifications, error messages and the shipped viewers, and switches without a restart. Errors from Windows or DuckDB are shown as the system words them.
- Projects hold several folders, anywhere on disk, and frds remembers them.
- Tabs with preview tabs, back and forward history, reopening closed tabs, breadcrumbs and a folder details view.
- A menu bar, keyboard shortcuts, a status bar and a Settings page.
- Light and dark themes, or follow the system.
- File icons from Material Icon Theme.
- Search covers every file: names, variables, and the text of scripts, notes, text files and PDFs, ranked with BM25.
- Background indexing of all of a project's folders, with watching, a periodic rescan, Rescan and Pause. Rescan is the ↻ button beside the project's name in the side bar (and Index ▸ Rescan Project, F5); the status bar offers Pause only while indexing runs and Resume while it is paused, and lists running jobs only when there are some.
- Files that are only in the cloud (OneDrive, Dropbox, iCloud) are marked and left out of indexing; opening one asks first.
- Plugins: viewers and highlighting ship as plugins that can be updated without reinstalling. Shipped: PDF viewer, syntax highlighting (Stata, SAS, Python, R, SQL, Julia, MATLAB, LaTeX, shell and PowerShell), Markdown, Jupyter notebooks, Mermaid diagrams and images.
- Highlighting uses highlight.js's grammars in place of frds's own rules, so each language is coloured as an established, maintained grammar reads it.
- The right-hand panels of scripts and lineage are laid out like the side bar: section headings that fold away (remembered), and files shown with their icon, name, folder and line.
- Quarto (.qmd) and R Markdown (.Rmd) files are searched as text and shown like Markdown: the YAML header as a title line, code chunks as coloured code in their language, and callouts as boxes. The code is shown, not run; Quarto or R would be needed to run it. The index is rebuilt once to add them.
- Markdown fills the pane instead of stopping at a fixed width.
- Stata, SPSS, SAS, Feather and Excel files open several times faster: rows go to DuckDB a batch of columns at a time instead of one row at a time, the file is read on one thread while its table is written on another, and Feather's columns go in as they are. On 2 million rows by 12 columns, Stata takes 0.5 s instead of 2 s, SPSS 1 s instead of 4 s, SAS transport 1 s instead of 3 s and Feather 1 s instead of 3 s.
- R's data files open, without R: .rds (from saveRDS, compressed with gzip, bzip2, xz or zstd, or not at all, in either serialization version) and .RData or .rda workspaces (from save). Data frames, tibbles and data.tables become tables, and so do matrices and vectors; factors show their labels, Date and POSIXct stay dates and times, bit64's integer64 stays a whole number, logicals stay true and false, and haven or Hmisc labels show in the schema panel. A workspace with several objects shows its largest data frame and names the others. Their variables are indexed and searchable like other datasets. 2 million rows of a gzip .rds open in under a second.
- CSV, TSV and JSON files compressed with gzip or zstd (.csv.gz, .tsv.gz, .jsonl.gz, .csv.zst) open like the uncompressed ones.
- Files of 1 GB or more are no longer loaded: the rows on screen are read from the file as they are shown (Settings ▸ Datasets sets the size). A background scan notes where every 1024th row of a CSV starts, so any page is one short read; Stata, SAS transport and uncompressed SPSS rows are found by arithmetic, .sas7bdat pages and Feather batches from their headers, and compressed SPSS from places noted by a scan. A 16.6 GB, 200-million-row CSV opens in 0.13 s instead of 26 s and takes 70 MB of memory instead of 21 GB; a page anywhere in it takes about a millisecond, and its rows are counted in 5 s. Filters, sorts, statistics and value counts on these files read the whole file when asked, writing results to a temporary Parquet file; Stata, SPSS, SAS and Feather rows are loaded for them into a temporary database file that goes when the tab closes.
- SAS files are read a page at a time instead of whole, and indexing reads only the pages up to the first rows: a large .sas7bdat no longer takes its size in memory to be indexed. 64-bit big-endian .sas7bdat files, which put their row-size marker in the other half of a field, now open. SAS variable labels show in the schema panel.
- Column statistics start once the first rows are on screen, never by themselves for files too large to load, and stop when the tab closes. Value counts of a large file wait to be asked for.
- R and Excel files over the large-file size are indexed by name only.
- Maths in Markdown, Quarto, R Markdown and notebook cells is typeset with KaTeX: `$…$` and `\(…\)` inline, `$$…$$` and `\[…\]` as display. Dollar signs follow pandoc's rules, so "$5 to $10" stays text, and code is left alone. A formula KaTeX cannot read is shown as typed, in red. The fonts ship with the viewers; nothing is fetched.
- Mermaid diagrams: ```` ```mermaid ```` blocks in Markdown, Quarto, R Markdown and notebooks are drawn by a new plugin, which also opens `.mmd` files. It follows the light or dark theme, draws with Mermaid's strict security level (no scripts or links that run code), and loads Mermaid only when the first diagram is shown. A diagram Mermaid cannot read is shown as its code. Plugins can draw code blocks of a language of their own with `registerBlockRenderer`; see docs/plugins.md.
- A script with a very long line no longer pushes its right-hand panel out of the window: the line scrolls sideways inside the code, and a panel width remembered from a wider window is limited to the room there is. Settings ▸ Appearance ▸ Wrap long lines wraps them instead, in scripts, text files and code blocks. Very long words in Markdown, such as URLs, break instead of widening the page.
- Tabs and files can be dragged with the mouse on Windows: the window's own drag and drop was off while Tauri handled dropping files from Explorer, which frds does not use. Files dropped from Explorer are refused.
- The app icon is sharp in the taskbar: the window used the 16-pixel image from the icon file, enlarged.
- The version is shown in the window title.
- Right-click menus on files, folders, tabs and search results: open to the side, show in lineage, query a file, reveal in File Explorer, open in the default app (only for data, documents and images; other types could run code), copy paths.
- Tabs can be dragged to reorder them, into another pane, or to a pane's right edge to split the window (up to three panes). Files can be dragged from the side bar too.
- Search results can be grouped by kind, folder, file type or project folder, and sorted by relevance, name, date or size.
- Search finds words inside names in code: `lag` finds `ret_lag`, `mkt` finds `logMktCap`, with the line shown in the result. The index is rebuilt once to add this.
- Scripts are read by their syntax: Python, R, SQL, Julia and shell with tree-sitter, Stata and LaTeX with small lexers (there is no usable Stata grammar). Search can leave comments out (Settings ▸ Search comments) or search only them with `comment:`; `uses:` ignores comments. `def:` finds where functions, Stata programs and SQL tables are defined and where columns are set (`gen`, `egen`, `replace`, `rename`, `df["x"] =`, `.assign`, `mutate`, `:=`, `AS`); scripts that define a searched name rank first. A script shows what it defines and the columns it sets beside its code, and a variable's uses mark the lines that create or change it.
- Lineage draws what you focus on: pick a file or a column (or click a node) to see only what leads to it and what follows from it, one, two or all steps away. The Lineage button and Ctrl+Shift+L start from the file in the active tab; a file no script was found to read or write is drawn on its own, with a note saying so. The whole project draws every script and dataset: linked ones as a flow from left to right, and those no link was found for in a grid under them (up to 300), so a project without links shows its files instead of nothing. The Whole project button is always in the bar. The panels on the right of lineage, scripts and datasets can be widened by dragging their left edge (double-click to reset), and their contents wrap instead of scrolling sideways. Following a column shows the datasets that have it, the scripts that set, change, use or pass it on, and every line that names it; "Show in lineage" on a variable opens it.
- Go to definition: Ctrl+click a name in a script, or click it and press F12, to open where it is defined. A function, program or table the script defines comes first; then the last line above where the script gave the name a value (an assignment, parameter, loop variable, import alias, Stata `local`, `global` or `tempfile`, or a column set); otherwise every definition in the project, nearest first. Variables and macros stay out of search. Right-clicking a name also offers to show it in lineage or search for it. The index is rebuilt once to add this.
- Developer tools are turned off, so F12 reaches the page.
- Stata `do`, `run` and `include` count as reading the do-file they run, so lineage links scripts that run each other.
- Search is one box for everything. After the results come choices with counts to narrow them: by kind, where the words were found (file name, variables, definitions, code and text, comments, notes), file type and project folder. Each result says where it matched. The filter syntax still works and is under Search syntax; `found:` is new. A saved search keeps its choices.
- Typing quickly in the search box no longer loses letters or the space after a word when results arrive.
- Words highlighted in a file opened from search include their other forms, as search matches them: `returns` also marks `returned`.
- Opening a search result highlights the words searched for: in code and text (with a bar to step through them), in PDFs, Markdown, notebooks and HTML, and the matching columns of a dataset.
- HTML files are rendered, without scripts, forms or anything from the internet.
- Path variables: links built from macros or variables such as Stata's `$root` resolve once frds is told what they stand for, and frds suggests a value from the files that exist. Scripts are read, not run.
- Optionally, paths chosen by user name, host name or environment variables (Stata `c(username)` and `: env`, Python `getpass`, `os.getenv`, `Path.home()`, R `Sys.getenv`, `~`) are worked out from this computer, following only the branch of a script meant for it. Off by default; scripts are read, not run. Changing what is read from files (this, "search inside files" or the size limit) now re-reads every file.
- Queries are checked with DuckDB's own parser: only one query runs at a time, it may only read, every file it reads (quoted or not, by glob, in any project folder) goes through the cloud-file gate, and network shares and URLs are not read. A file name a table function computes, such as `read_csv('a' || '.csv')`, is refused, and PIVOT needs its values listed (`ON year IN (2020, 2021)`). A dataset filter can use the file's columns but not read other files. Agreeing to download a cloud Parquet file lasts until it is closed.
- Links to network shares in scripts are not looked up unless the project is on that share, so indexing a project does not reach out to another computer.
- The window refuses to load anything but the app's own pages, and links in image maps and SVG no longer navigate it.
- Deeply nested path expressions no longer crash indexing, and plugin ids that could name another folder are refused.
- Lineage and Query have toolbar buttons and a start page; the address bar is a box of its own; the data grid is more compact; the side bar indents a folder's contents under it; menus follow the dark theme.
- Builds for macOS (Apple silicon and Intel, macOS 11 or later). The menu bar has the usual app menu (About, Settings, Hide, Quit) and a Window menu, Edit has Cut, Paste, Undo and Redo for text fields, ⌘[ and ⌘] go back and forward, files opened from the Finder open in frds, and the language follows the Mac's preferred language.
- Installers are built on GitHub for Windows, macOS and Linux (AppImage, .deb and .rpm). They are not signed yet. On Linux, Reveal in File Explorer is Open Containing Folder.

## 0.1.0

- Preview CSV, TSV, Parquet, JSON, Feather, Stata, SPSS, SAS and Excel files in a grid with schema, statistics, filters and sorting.
- Index the variables of every dataset in a folder and search them.
- Link Stata, Python, notebook, R, SQL, Julia and LaTeX files to the files they read and write.
- Lineage graph with impact, broken links, orphans and duplicates.
- SQL queries over files, tags, notes, smart folders, folder watching and job tracking.
- Paper metadata from PDFs.
