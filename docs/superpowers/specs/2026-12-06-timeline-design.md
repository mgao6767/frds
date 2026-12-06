# Timeline

## Why

A research project's files carry their own history: when each script was last edited, when each dataset and table was last written. Researchers ask questions of it all the time: what did I (or a co-author) change since last week, was Table 3 made after I fixed the cleaning code, which run made these outputs, what was I doing in March. Lineage answers *what is made from what*; the timeline answers *when*, and the two together show order: an output older than an input edited after it.

## What it is (frds Lite)

A page, **Timeline**, beside Lineage and Query (toolbar, Index menu, start screen; no shortcut, as Ctrl+Shift+T reopens a closed tab).

- **Strip.** Time runs left to right in four lanes: **Scripts**, **Datasets**, **Outputs** (non-dataset files a script writes: tables, figures, logs), **Documents** (papers, notes, LaTeX and Word not written by a script). Each file is a dot at its last modification. A dataset no script writes is raw (a hollow dot). An output frds finds may be out of date has a warning ring. Dots too close to tell apart stack upward. A pile too tall to stack is a column; a lane where most places stack up (hundreds or thousands of files) is drawn as columns throughout, one for each 8 pixels of time, as tall as the log of its files, split into raw, made and may be out of date. A click on a column zooms into it, until its files are dots again.
- **Commits.** In a Git project, the recent commits of its repositories are ticks on the axis, with their message on hovering.
- **Selection.** Clicking a file (on the strip or in the list) lights up what it is made from and what is made from it, with lines between them, and shows a panel: when it changed, what script writes it and when that script last changed, what it reads, what reads it; Open, Show in lineage.
- **Sessions.** Below the strip, the files in view grouped into sessions: changes with no gap over 30 minutes. Newest first, each with its time and a summary ("2 scripts edited · 3 datasets · 4 outputs written"), then its files. A session's span is shaded on the strip on hovering.
- **Moving.** Presets Week, Month, Year, All; the wheel pans, Ctrl (Cmd) with the wheel zooms about the pointer; dragging pans. A filter box narrows by name; the legend's lanes turn on and off.

## Limits (said in the page)

A file has one modification time: the timeline shows when each file last changed, not every change; with Git, commits show earlier ones. Files in bulk folders are left out, and counted.

## How

- Backend command `timeline`: the project's indexed files (path, kind, size, modified time in ms), less bulk folders, at most 50,000 newest; and up to 300 recent commits per repository of the project (first parents from HEAD).
- The page joins it with `project_graph` (writes are edges from a script; reads, edges into one; `stale`) to put files in lanes and link them. Files of kind *other* show only when a script writes or reads them.
- SVG, drawn from the viewport (start, end); sessions worked out in the page.

## Approaches considered

1. **A page of its own (chosen):** room for lanes, links and sessions; follows Lineage and Query.
2. **A mode of Lineage** (nodes placed by time): one graph fewer, but Lineage's layout is by flow, and placing by time breaks it.
3. **A column in folder lists** (modified time is already there): no lanes, no links, no sessions.
