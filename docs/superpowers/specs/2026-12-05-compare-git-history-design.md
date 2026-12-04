# Git history in Compare, and what changed since the last commit

## Why

Compare finds a file's other versions by their names: backups, `_v2`, a
coauthor's copy. A project kept in Git has its versions in its history
instead, and code editors show them without being asked (VS Code's
Timeline and gutter, GitLens). frds should too, read only, and for every
kind Compare reads, so a Word document or a LaTeX paper can be compared with
how it was three commits ago, which Git itself cannot show word by word.

## Decided with the user

- Stages 1 and 2 below; blame (stage 3) is not in this work.
- frds does **not** keep its own history of folders without Git.
- Pro: comparing with history (stage 1, and "changes since"). Lite: the
  side bar's badges, the changed-line marks in the file viewer, and the
  lineage graph's marks (stage 2's cheap, always-on parts).
- Git is read with `gix` (pure Rust), never written: no `git` program is
  needed, no lock is taken, nothing under `.git` changes.

## Goals

### Stage 1 (Pro)

1. **History in "Compare with…".** For a file in a Git repository, the
   picker gains a *History* section above its other versions: first
   **Uncommitted changes** (the file now against the last commit, shown
   only when they differ), then each commit that changed the file, newest
   first: short hash, date, author, the message's first line. Renames are
   followed (a file's history goes on under its old name). Picking one
   compares that commit's version (left) with the file now (right).
2. **Versions on each side of the toolbar Compare.** Under each tree, a
   version choice for the picked file: *Now* (the file on disk) or one of
   its commits, as in 1. Two commits of one file, or a commit of one file
   and another file, can be compared.
3. **A version opened as it was.** From the history list, *Open* shows a
   text or code file as it was at that commit, read only, in a tab of its
   own (named `main.do @ a1b2c3d`). Other kinds open in Compare instead.
4. **Changes since a commit.** The toolbar Compare gets a second mode,
   *Changes since…*: pick a commit or tag of a repository in the project
   (recent commits and every tag listed, newest first), and see the files
   changed between it and now (the working copy): added, modified,
   deleted, renamed, each with its path; a click compares that file then
   and now. Only files Compare can read are clickable; others are listed
   greyed.

### Stage 2 (Lite)

5. **Side bar badges.** Files modified since the last commit show `M`,
   untracked files `U`, added (in the index, new) `A`, deleted files are
   not shown (they are not on disk); a folder holding any such file shows
   a dot. Ignored files show nothing. Same in the folder list view.
6. **Changed-line marks.** The text and code viewer marks, in a narrow
   strip beside the line numbers, lines added (green bar), changed (blue
   bar) and where lines were deleted (red wedge), against the last commit.
   Hovering says which; with Pro, a click opens Compare against the last
   commit at that place.
7. **Lineage marks.** In the lineage graph, a script or other file
   modified since the last commit carries a small `M` badge, so outputs
   downstream of changed code stand out.

## Non-goals

Branches other than the one checked out (history is HEAD's), merges and
conflicts, the staging area as a thing of its own (staged and unstaged
both count as "uncommitted"), stashes, remotes and fetching, submodules'
own histories, LFS objects (shown as the pointer text), blame, committing
or any writing, datasets' history.

## Anti-goals

- Anything under `.git` changing because frds looked (tested: every file
  under `.git` has the same bytes and times before and after).
- A big repository making the app slow: history and status are read off
  the main thread, bounded in time, and never block the window.
- A project without Git looking any different from today.

## Constraints

- `gix` 0.91, `default-features = false`, features `sha1`, `basic`
  (revision, index, blob diff), `status`, `max-performance`. Nothing that
  talks to a network.
- The repository is found by walking up from the file (so a repository
  above the project folder, or one in a subfolder, both work); repositories
  are opened once and kept, keyed by their work tree.
- Paths in a repository are relative to its work tree with `/`; frds paths
  on Windows use `\`, compared case-insensitively there.
- Line endings and encodings: a version's bytes go through Compare's own
  `decode` and readers, so CRLF against LF, a BOM, GBK are as for files.
- Size: a version larger than 64 MB is refused as files are.
- Pro commands call `licensed()`; Lite commands do not.

## Approaches

1. **`gix`, in the app (chosen).** Pure Rust, read only by construction,
   no program to install; status, history and blobs all available; adds
   build time and size.
2. **The `git` program.** Simplest to write (`git log --follow`,
   `git show`), but many researchers do not have it, its output varies by
   version and settings, and every call starts a process.
3. **`git2` (libgit2).** A C library to build on three platforms; no better
   than 1 for reading.

## The design

**`src-tauri/src/git.rs` (Lite).** Opens repositories (`gix::discover`
from a path, cached by work tree in app state, `ThreadSafeRepository`),
and answers:

- `status(folders) -> HashMap<path, Status>` with `Status = Modified |
  Added | Untracked` for files under the project's folders, from
  `gix`'s index-worktree and tree-index status, ignoring ignored files.
- `line_changes(path) -> Vec<LineChange>`, each `{ kind: Added | Changed |
  Deleted, from: line, to: line }` (1-based, `to` exclusive; a deletion
  has `from == to`, the line it falls before), from the HEAD blob against
  the file on disk, both decoded, lines compared with `similar`.
- `history(path, after: Option<cursor>, limit) -> { commits: Vec<Commit>,
  next: Option<cursor> }`, `Commit = { id, short, time, author, summary,
  path }` (`path` the file's path in that commit, for renames): a walk
  from HEAD in commit-date order, a commit listed when the file's blob id
  differs from its first parent's (or it has no parent); when the file is
  absent in the parent, a rename is looked for in that commit's tree diff
  with rewrite tracking, and the walk goes on under the old path. Bounded:
  `limit` commits listed, and at most 2 seconds per call; the cursor goes
  on from where it stopped.
- `blob(path, commit) -> Vec<u8>`: the file's bytes in that commit (by its
  path then).
- `refs(repo) -> { tags: Vec<RefInfo>, recent: Vec<Commit> }`: every tag
  (peeled to its commit) and the last 50 commits of HEAD.
- `changes_since(repo, commit) -> Vec<Change>`: files differing between
  that commit's tree and the working copy (`Added | Modified | Deleted |
  Renamed{from}`), via tree-to-index and index-to-worktree diffs combined.

Commands: Lite `git_status`, `git_line_changes`, `git_show_text(path,
commit)` (for the read-only tab, text files only, through `files::read_text`
limits). Pro `pro_compare_history`, `pro_compare_refs`,
`pro_compare_changes`; and `pro_compare` takes, for each side, an optional
commit (`aRev`, `bRev`): a side with a commit is read from `blob`, named
`main.do @ a1b2c3d`, its time the commit's.

**Refreshing.** `.git` is not watched (it is a skipped folder). Badges and
marks are read again after each index pass (`index-done`), when the window
gets focus, and when a file tab is shown; status is cached for a second so
these do not pile up.

**The plugin.** The file page's picker adds the History section (from
`pro_compare_history`, 50 at a time, *Show older*); its state gains
`withRev` for the chosen commit. The toolbar page's panels each gain a
version select under the tree; its state gains `revs: [a?, b?]` and a
`mode: "two" | "since"`. *Changes since…* shows a repository choice (when
the project has more than one), a commit/tag choice, and the list. Comparing
a version: the header shows `@ a1b2c3d`, the commit's summary and date.

**The read-only tab.** A tab kind `file` gains an optional `rev`; the file
tab shows a banner (*As at a1b2c3d, 3 Dec 2026: "message". Read only.*)
and reads its text from `git_show_text`. Its key includes the rev.

**Lite UI.** `FileTree` rows get the status letter at the right
(`tree-badge git-M` etc.) and folders a dot; `TextView` gets a gutter strip
from `git_line_changes`; the lineage view asks `git_status` once and badges
nodes. When the project has no repository, the commands answer empty and
nothing is drawn.

## Tests (what "done" means)

Rust tests make repositories with the `git` program (skipped, with a
message, where it is missing), in temporary folders:

1. History of a file changed in 3 of 5 commits lists those 3, newest first.
2. A file renamed in one commit and changed before and after: history goes
   past the rename, `path` the old name before it.
3. `blob` gives each version's bytes; a `.docx` version compares with the
   file now in Compare (words marked).
4. Uncommitted: a changed line, an added line, a deleted line give one
   Changed, one Added, one Deleted mark at the right lines; CRLF on disk
   against LF in the repository gives no marks.
5. Status: modified, untracked, added (staged new), ignored (none), and a
   folder above a modified file.
6. Changes since a tag: added, modified, deleted and renamed files listed.
7. Nothing under `.git` changes in bytes or modified times across all of
   the above.
8. A repository of 5,000 commits: the first page of a file's history in
   under a second (release).

End-to-end (`e2e/compare_test.py`, a repository made with `git`): the
picker's History; Uncommitted changes; a commit compared; *Open* as it was;
the toolbar's version select; *Changes since* a tag; badges in the side
bar; marks in the viewer; the lineage badge; after a commit (made by the
test with `git`) and focus, the badge and marks go.

## Calls made in writing this (check these)

- **Cloud-only files are never read for Git.** Status, changed-line marks
  and *Changes since* never hash or read a file `cloud::is_online_only`
  says is only in the cloud (OneDrive, Dropbox, iCloud placeholders), as
  nothing else in frds does without asking. Such a file shows no badge and
  no marks; in *Changes since* it counts as unchanged unless Git's own
  records (tree, index) say otherwise. Status therefore cannot hand the
  whole work tree to `gix`'s worktree walk as it comes: index entries are
  compared by their recorded size and time first, and only those that
  differ and are on the device are hashed.
- **A repository above the project counts only if it tracks the project.**
  One found by walking up from a project folder is used only when it has
  tracked files under that folder (so a stray `git init` in the home folder
  does not mark everything untracked). Every result (status, *Changes
  since*, refs' repositories) is limited to the project's folders.
- **Untracked files count in *Changes since*** as Added (not ignored ones),
  as the `U` badge counts them: "now" is the working copy as it is.
- **Repositories Git would call unsafe** (`safe.directory`: other drives,
  shares, folders copied from another machine) are opened all the same,
  reading only, with no hooks or configured programs run and system and
  global configuration left out (isolated options), so the features do not
  silently go missing.
- History follows first parents only; *Open* on a version of a kind that is
  not text compares it with now instead.
- The changed-line marks line up with the viewer: both read the file as
  the viewer does (its first 512 KB, as text), and marks past what the
  viewer shows are not drawn.

## Left to the builder

- The exact `gix` calls; how status is cached; the marks' look within the
  app's themes; how many recent commits *Changes since…* lists before
  *Show more*.
