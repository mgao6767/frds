# The side bar by role

## Why

A project's folders can be laid out any way: `code/`, `do/`, `01_clean/`, a
co-author's `stuff/`. The side bar shows only that physical layout, so finding
"the scripts" or "the raw data" means knowing the layout first. frds already
knows what each file *is* from lineage. This adds a layer over the folders that
groups the project's files by role, works it out by itself, and lets the user
correct it.

## Goals

- A switch at the top of the side bar: **Folders | Roles**. Folders is today's tree.
- Roles lists six groups, each with its count: **Raw data, Derived data, Scripts,
  Outputs, Documents, Other**. A group expands to its files.
- Clicking a group's name opens it in a tab as a sortable list across all
  folders: name, folder, size, kind, modified, the way a folder opens today.
- frds assigns each file a role; the user can change it from the file's menu,
  **Role ▸ Raw data / Derived data / Scripts / Outputs / Documents / Other / Automatic**.

## Non-goals

- Collections the user builds by hand (tags and smart folders already cover that).
- Changing the Folders tree, the folder list, or Timeline's behaviour.
- Moving or renaming files on disk. The view is virtual; frds writes nothing to the project.

## Anti-goals

- Timeline and the Roles view disagreeing about a file.
- A Roles view that is slow or redraws on every index tick in a project of tens of thousands of files.
- Confusing the user's own corrections with frds's guesses: an overridden file is marked.

## Approaches considered

1. **Switch in the side bar, group opens a tab (chosen).** Browse by role while
   working, sort in the tab. The side bar gains one control.
2. **A Project tab only.** Simpler, but no browsing by role beside open files.
3. **Hand-made collections.** Full control, nothing automatic; overlaps tags.

## How a role is decided

One function in Rust, the rules moved out of `src/components/TimelineView.tsx`
(`itemsOf`). The `timeline` command returns each file's role with it, and
Timeline's front end stops classifying, so the two can't disagree and the front
end never needs the whole graph to know a role. Today's rules, in order:

1. A data file is **Raw data** if no script writes it, else **Derived data**.
2. Anything else a script writes is an **Output** (tables, figures, logs).
3. Code is a **Script**, except LaTeX and BibTeX (`.tex .bib .sty .cls`), which are **Documents**.
4. Papers, text files, and anything a script reads are **Documents**.
5. Everything else is **Other** (Timeline leaves these out today; it still does).

Folder roles (Literature's "literature" folders, `src/shell/roles.ts`) play no
part: they are a separate thing stored the same way. A PDF there is a paper, so
a Document anyway. *(My call.)*

A user's choice replaces the rule for that file. Timeline uses the corrected
role too: an override of a data file to Scripts moves it to the Scripts lane.
Timeline's raw/made split maps from Raw data and Derived data.

## Corrections

Kept in the library (app data folder), like tags and folder roles, in a new
table `file_roles (project_id, path, role)`, added as the next library version.
Path keyed as folder roles are. "Automatic" deletes the row. The Role ▸ submenu
goes in the shared file menu (`fileMenu`), so it appears wherever a file's menu
does: tree, folder list, search, Roles, and Timeline if it uses that menu.
Timeline shows no override mark; only the side bar and the group tab do. *(My call.)* A file that is
renamed or deleted keeps a dead row, which is harmless and ignored. Changing a
role emits an event the views listen to, as `folder-roles` does.

## The side bar

- The switch sits under the project header. Its choice is remembered per project.
- Each group row: role name and count. Expanded, its files sorted by name (see
  Performance for how they load), each
  with its folder in muted text, the file icon, Git marks as in the tree, and a
  small mark when the role is the user's choice.
- Single and double click, drag to a pane, and right-click behave as in the tree.
- Bulk folders are left out and counted at the bottom, as Timeline does. A file
  in a bulk folder that the user gave a role still shows in its group. *(My call.)*
- Roles shows **every** file, with no cap (Timeline's command keeps only the
  newest 50,000). Bulk files are counted on their own. *(My call.)*

## Performance

A project can hold tens of thousands of files; Roles must feel instant at 100,000.

- **Work out roles once, in Rust, and keep them.** The back end classifies every
  file in one pass over the project graph it already builds, and caches the
  result per project until the index changes. Corrections, a small map from the
  library, are applied on top when asked, without reclassifying.
- **The side bar asks for counts first.** Collapsed, Roles costs one call that
  returns six numbers and the bulk count. A group's files are fetched only when
  it is expanded, and only that group's.
- **Pages, not everything.** Group files come sorted from the back end in pages
  (offset, limit, sort key, direction, filter text). The side bar and the group
  tab both draw only the rows on screen (a windowed list with fixed row height,
  hand-written; no new dependency). Scrolling fetches the next page.
- **Refresh lazily.** Index changes mark the cache stale; it is rebuilt at most
  once every few seconds, and only while Roles or a group tab is visible.
  Open groups refetch their visible page, keeping the scroll position.
- **A test holds the line.** A Rust test classifies 100,000 synthetic files with
  links and checks counts plus a sorted page come back in under 200 ms in release
  builds (looser in debug), so a slow change fails CI.

## The group tab

A new tab kind showing one group as the folder list does: the same columns plus
Folder, the same sorting, filter box and menus. It reuses `FolderView`'s table
rather than copying it.

## Left to the builder

- How `FolderView`'s table is shared between a folder and a group.
- The exact debounce interval and page size.
- Icons for the six groups, and the exact look of the switch and the override mark.
- Strings in English and Simplified Chinese, as every UI string is.
- Docs: a sentence in `docs/features.md` under "Browse like a file manager".
