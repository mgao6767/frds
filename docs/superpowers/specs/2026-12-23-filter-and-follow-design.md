# Filter by clicking, statistics of the rows shown, and Follow

The three ideas were agreed on 2026-12-23. What follows is how they are built; these are calls made in writing it,
open to change: Follow starts from one value the person picks (not from a list of what disappeared), and it is a page
with a tab of its own.

## Why

Someone checking a dataset (often one an agent or a co-author has just rebuilt) asks: which rows have this
value, what do the rows I am looking at look like, and where did this firm go? Today the first needs SQL typed
by hand, the second cannot be asked (the Schema panel always describes the whole file), and the third means
opening every dataset in turn.

## Not in it

No statistics in grid headers. No editing. No command language beside SQL. No versions of datasets kept.
Nothing written to the project. Nothing downloaded from the cloud without leave.

## Approaches

- **Filter:** a filter builder with chips, or the filter box written for you. Chosen: the box. One place says what
  is applied, it stays editable, and people learn the SQL.
- **Statistics:** new engine calls that take a condition, or the calls there are, asked of the filtered view, which
  the engine already holds as a dataset under its own key. Chosen: the view.
- **Follow:** a panel beside one dataset, or a page of its own. Chosen: a page, since the answer is about the
  project. It says how many rows each dataset has and opens the dataset filtered to them, rather than drawing a
  second grid.

## 1. Filter by clicking

One function in Rust, `src-tauri/src/conditions.rs`, used here and by Follow, and tested with cargo:

`filter_condition(existing: string, column: string, dtype: string, value: string | null, exclude: boolean) -> string`
(a command; `filterCondition` in `api.ts`) gives the filter box's new text.

- Names and text are quoted (`"` and `'` doubled; a plain name is left bare unless it is a reserved word). A missing
  value gives `IS NULL` / `IS NOT NULL`. Exclude keeps rows whose value is missing (`IS DISTINCT FROM`). Every value
  the grid shows (`CAST(x AS VARCHAR)`) must match its own row: floats (32-bit too, NaN and infinity), decimals, dates,
  timestamps, booleans, big integers, empty text.
- Joined to what was there with `AND`; what was there is put in parentheses when it has to be (an `OR`, or anything
  not certainly safe). A condition already there is not added twice.

Where:

- A cell's menu: *Only rows where `sic` is 2834*, *Leave out rows where `sic` is 2834*. Long values are shortened in
  the menu, never in the condition. A labelled value shows its label and filters by its code.
- Each of the Schema panel's most common values: a click filters to it. It is a real button, by keyboard too.
- Both write the condition in the filter box and apply it, keeping the sort. While a sort or filter runs they are
  refused as typing one is.
- Only a dataset's rows offer these. Query results and databases use the same Grid and have no filter box, so the
  Grid offers them only when given a handler.

## 2. Statistics of the rows shown

With a filter applied, the Schema panel's statistics, missing shares and most common values are those of the
filtered rows, asked of the view's own key. A sort alone changes nothing. A view
still being sorted in the background answers only once it is, so the panel says it is working and never blocks the
rows, and closing or changing the view ends the wait. The panel says which it describes
(*Of the 1,204 rows shown*) with a way to see the whole file's again and back. Percentages are of the rows
described. Script uses still belong to the file. A result that comes after the filter changed is dropped.

## 3. Follow

A cell's menu offers *Follow `permno` 10107 through the project* (not for a missing value, nor for a file open with
no project). It opens the Follow page, one tab, kind `follow`.

### Back end: `src-tauri/src/follow.rs`

`follow_plan(column: String) -> FollowPlan` reads only the index:

```ts
interface FollowPlan { datasets: FollowDataset[] }        // in lineage order: inputs before what is made from them
interface FollowDataset {
  path: string; folder: string;                            // folder: shown path relative to the project folder
  role: "raw" | "derived";                                 // raw: no script writes it
  rows: number | null; size: number; cloud: boolean; large: boolean;
  column: string | null;                                   // the column of that name, ignoring case
  columns: string[];                                       // every column, to choose another
  from: string[];                                          // datasets it is made from, through one script
  madeBy: { script: string; line: number }[];
}
```

`follow_look(id: number, path: String, column: String, value: String, numeric: boolean) -> FollowFound` reads one dataset; it never
loads a whole large file into memory or a temporary database, and it lets go of a file it opened, but never of one a
tab has open:

```ts
interface FollowFound { rows: number; time: string | null; first: string | null; last: string | null; condition: string }
```

- `condition` is the SQL that picks the same rows in that dataset's filter box.
- Values compare as numbers when the column is a number, or when one side is a number and the other text that reads
  as one (`001004` and `1004`); text against text compares exactly. The page passes `value` as the grid had it, and
  the source column's type as `numeric: boolean`.
- `time` is the dataset's date column (a DATE or TIMESTAMP, else a year-like column by name), with the first and last
  among the matching rows.
- `follow_stop(id)` stops every look of that id. A cloud-only file is refused unless already agreed to.

Both commands go through the same cloud gate as other reads, and only for datasets in the project's folders.

### Page: `src/components/FollowView.tsx`

- Head: the column and value, both editable, and how many datasets have the column.
- One row per dataset in lineage order: its name and folder, rows found, the first and last date, and a click that
  opens it filtered by `condition` (the route plugins use to ask for a filter).
- Datasets under the large-file size are looked in at once, two at a time. Large ones wait for *Look*, or *Look in
  all*, which says how much will be read. Cloud-only ones are listed and not read.
- **Where it goes missing.** A dataset with no matching rows, made from one that has them, is marked: *Not here,
  though `clean/returns.dta` has it. Made by `merge.do`, line 40*, the script opening at the line. Said only when
  both were read. It is stated as a fact about the rows, not as a mistake: a sample filter may intend it.
- Datasets without the column come last, folded, each with a choice of another of its columns (`lpermno`).
- Closing the page, asking for another value or Stop ends what runs; another tab in front does not. A restored tab
  runs nothing until asked.

## 4. Work that takes long

Any of the three may read gigabytes, in seconds on one computer and minutes on another. So that nobody is caught out:

- **Before:** what is read is said where it is chosen: a large file's menu items end in *reads 3.7 GB*, its filter box
  says that filtering reads the whole file, and *Look in all* stands beside how much is left.
- **During:** what is being done, how much it reads and, after 3 seconds, how long it has taken; after 10, that other
  tabs can be used meanwhile, where the work goes on. Follow says how many datasets are done, with a bar by size, and
  shows each as it is found. No time left is promised: it cannot be known.
- **Stop** is always there, and leaves nothing half done. A clicked filter's condition leaves the box, as the rows stay
  as they were; words typed are kept, with Clear. Follow keeps what it found and offers the rest. Stop is not where
  *Look in all* is, which a late click would start.
- **After:** what was found for the last ten values is kept while the page is open, so Back reads nothing again.

## Edition

All three are in frds Lite (decided 2026-12-23).

## Checks

Rust tests for the conditions, run in DuckDB on every type, and for the plan's order, the comparison
rules, each format, stopping, the cloud and files a tab has open; an end-to-end walkthrough of all three on
made-up data in both languages.

## Marks the walkthrough reads

- Cell menu items: found by their text. Common values: `button[data-count-value]`.
- Schema panel: `[data-stats-of="file"|"view"]` on the panel, `button[data-stats-toggle]` to change it.
- Follow: `.follow-view`; `input[data-follow-column]`, `input[data-follow-value]`; a dataset
  `[data-follow-path]` with `data-state="waiting|looking|found|none|failed|cloud"` and `data-rows`;
  `[data-follow-missing]` on the note that it goes missing; `button[data-follow-look]`, `button[data-follow-look-all]`.
- Opening Follow: `window.dispatchEvent(new CustomEvent("frds:follow", { detail: { column, value, numeric, label? } }))`.
