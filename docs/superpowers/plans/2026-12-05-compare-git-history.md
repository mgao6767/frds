# Git history in Compare — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare a file with its versions in Git history (Pro), and show what changed since the last commit in the side bar, the viewer and the lineage graph (Lite), reading Git only.

**Architecture:** A Lite module `src-tauri/src/git.rs` reads repositories with `gix` (open, status, line changes, history, blobs, refs, changes since). Lite commands feed the side bar, viewer and lineage; Pro commands feed the Compare plugin, whose `pro_compare` gains a commit per side. The plugin adds History to its picker, a version choice to each toolbar panel, and a *Changes since…* mode.

**Tech Stack:** Rust (`gix` 0.91, `similar` 2), Tauri 2, React (Lite UI), TypeScript plugin.

**Spec:** `docs/superpowers/specs/2026-12-05-compare-git-history-design.md`

## Global Constraints

- `gix = { version = "0.91", default-features = false, features = ["sha1", "basic", "status", "max-performance"] }`; nothing networked.
- Read only: nothing under `.git` may change (bytes or modified times). Repositories opened with isolated options (no system/global config, no hooks, no configured programs), whatever their owner.
- Cloud-only files (`cloud::is_online_only`) are never read or hashed for Git.
- A repository found above a project folder is used only if it tracks files under that folder; every result is limited to the project's folders.
- History: first parents only, HEAD only; at most 2 s per call; pages of 50.
- Versions over 64 MB refused, as files are. Bytes of a version go through `frds_pro_compare::decode` and the usual readers.
- Pro commands call `licensed()`; Lite commands do not and answer empty without a repository.
- Tests make repositories with the `git` program and skip (printing why) when it is missing. Synthetic files only.
- No `cargo fmt`. Commits as Adrian Gao, no attribution lines. Never push.

## Review Focus

- A project in OneDrive with placeholder files tracked in Git: refreshing badges must not download anything (test with a file whose `is_online_only` is forced true through a test hook).
- A repository with 50,000 commits or a 2 GB pack: the window stays responsive; history pages arrive within 2 s; status within 1 s or skipped for that refresh.
- A file that is untracked, ignored, or outside any repository: no History section, no marks, no error.
- A file renamed in the working copy but not committed: History is empty (by its current path), no error.
- Windows paths: `C:\Proj\Code\a.do` and the repository's `code/a.do` on a case-insensitive file system.

---

### Task 1: Opening repositories, blobs and history (`src-tauri/src/git.rs`)

**Files:** Create `src-tauri/src/git.rs`; modify `src-tauri/Cargo.toml`, `src-tauri/src/lib.rs` (mod, `App.git: git::Repos`).

**Produces:**
- `pub struct Repos` (in app state): `fn for_path(&self, path: &Path, folders: &[String]) -> Option<Repo>`; cached `gix::ThreadSafeRepository` by work tree; applies the "tracks the project" rule.
- `pub struct Repo { work: PathBuf, repo: gix::Repository }`, `fn rel(&self, path: &Path) -> Option<String>` (work-tree relative, `/`).
- `pub struct Commit { id: String, short: String, time: i64 /* ms */, author: String, summary: String, path: String }` (serde camelCase).
- `pub fn history(repo: &Repo, rel: &str, after: Option<&str>, limit: usize) -> Result<History>`, `History { commits: Vec<Commit>, next: Option<String> }` (cursor = id of the next commit to look at and the path then, `"<id>:<path>"`).
- `pub fn blob(repo: &Repo, rel: &str, commit: &str) -> Result<Vec<u8>>` (64 MB limit).

- [ ] Tests (`git.rs` `#[cfg(test)]`, helper `fn git(dir, args)` running the `git` program, `fn snapshot(.git) -> BTreeMap<path,(bytes_hash, mtime)>`): `history_lists_changing_commits_newest_first` (5 commits, file changed in 3), `history_follows_a_rename` (rename in commit 3, changes in 2 and 4), `blob_gives_each_version`, `repo_above_project_only_if_tracking_it`, `nothing_under_git_changes` (snapshot before/after every call in this task), `history_is_paged_and_bounded` (ignored bench: 5,000 commits, first page < 1 s release).
- [ ] Implement; `cargo test --lib git`; clippy; commit.

### Task 2: Status and changed lines

**Files:** `src-tauri/src/git.rs`.

**Produces:**
- `pub enum Status { Modified, Added, Untracked }` (serde lowercase); `pub fn status(repos: &Repos, folders: &[String]) -> HashMap<String, Status>` keyed by full lower-cased path; cached one second.
- `pub struct LineChange { kind: LineKind, from: usize, to: usize }`, `LineKind { Added, Changed, Deleted }`; `pub fn line_changes(repo: &Repo, path: &Path) -> Vec<LineChange>`: HEAD blob against the file's first 512 KB as the viewer reads it, both decoded, CRLF ignored, lines diffed with `similar` (Myers), consecutive delete+insert as Changed.
- A test hook `#[cfg(test)] static FORCE_CLOUD` for treating chosen paths as online-only.

Status algorithm: HEAD tree vs index (staged new = Added, staged change = Modified); index vs work tree by recorded size and mtime first, hashing only entries that differ and are not online-only; untracked = files under the project folders not in the index and not ignored (`gix` excludes).

- [ ] Tests: `marks_for_changed_added_deleted_lines`, `crlf_on_disk_is_no_change`, `status_modified_untracked_added_ignored`, `cloud_only_files_are_not_read` (forced cloud, changed on disk: no badge, file's atime/contents not read — assert through a read counter in the hook), `nothing_under_git_changes`.
- [ ] Implement; test; commit.

### Task 3: Refs and changes since

**Files:** `src-tauri/src/git.rs`.

**Produces:**
- `pub struct RefInfo { name: String, commit: Commit }`; `pub fn refs(repo: &Repo) -> Result<Refs>`, `Refs { tags: Vec<RefInfo>, recent: Vec<Commit> }` (tags newest first, peeled; recent = last 50 first-parent commits).
- `pub enum ChangeKind { Added, Modified, Deleted, Renamed }`; `pub struct Change { path: String /* full */, kind: ChangeKind, from: Option<String> /* old full path */ }`; `pub fn changes_since(repo: &Repo, commit: &str, folders: &[String]) -> Result<Vec<Change>>`: commit tree vs work tree (tree→index diff with rename tracking, index→work tree as in status, untracked as Added), limited to the project's folders, cloud-only files unchanged.

- [ ] Tests: `changes_since_a_tag` (added, modified, deleted, renamed, untracked new), `nothing_under_git_changes`.
- [ ] Implement; test; commit.

### Task 4: Commands, and Compare reading versions

**Files:** `src-tauri/src/commands/git.rs` (new, Lite), `src-tauri/src/commands/data.rs` (Pro), `src-tauri/src/compare.rs`, `src-tauri/src/lib.rs`, `src-tauri/src/i18n.rs`.

**Produces:**
- Lite: `git_status() -> HashMap<String, Status>`; `git_line_changes(path) -> Vec<LineChange>`; `git_show_text(path, commit) -> TextPreview` (512 KB, decoded).
- Pro: `pro_compare_history(path, after: Option<String>) -> History` (also `uncommitted: bool` when the file differs from HEAD); `pro_compare_refs() -> Vec<{ work: String, name: String, refs: Refs }>` (each repository of the project); `pro_compare_changes(work: String, commit: String) -> Vec<Change>`.
- `pro_compare(a, b, aRev: Option<String>, bRev: Option<String>, …)`: a side with a rev reads `git::blob` (by the path at that commit, from history's `path`, passed as `aRevPath`/`bRevPath`), named `name @ short`, time = commit's; `older_first` applies to times. `Pair` gains `leftRev`/`rightRev: Option<Commit>`.
- `compare::read` split into `read_bytes(name: &str, bytes: &[u8], fam, o)` used by both.

- [ ] Tests: `a_docx_version_compares_with_now` (commit a `.docx`, change it, compare HEAD with now: words marked), `pro_compare_with_revs_names_sides`.
- [ ] Implement; `cargo test`; clippy `--profile test -D warnings`; commit.

### Task 5: Lite UI — badges, marks, lineage, refresh

**Files:** `src/api.ts` (calls and types), `src/shell/git.ts` (new: `useGitStatus()` hook: one shared status, refreshed on `index-done`, window focus, and on demand, 1 s minimum apart; `useLineChanges(path)`), `src/components/FileTree.tsx`, `src/shell/FolderView.tsx`, `src/components/TextView.tsx`, `src/components/LineageView.tsx`, `src/styles.css`, i18n en/zh.

**Produces:**
- `FileTree` row: `<span className="git-badge git-M">M</span>` at the right for files; folders with any changed file under them a `git-dot`; title text `t("git.modified")` etc.
- `FolderView` rows: same badge in the name cell.
- `TextView` prop `changes?: LineChange[]` drawn as a `.git-gutter` strip (`git-added`, `git-changed`, `git-deleted` before the line); hover title; `onChangeClick?(line)`; FileTab passes `useLineChanges(path)` and, when Compare (Pro) is loaded, opens `frds.pro.compare/compare` for the file with arg `{"with": path, "withRev": "HEAD"}` and focus line.
- `LineageView` node: `M` badge on nodes whose path is Modified.

- [ ] Implement; `npx tsc --noEmit`; `node scripts/i18n-check.mjs`; commit.

### Task 6: A version opened read only

**Files:** `src/shell/navigation.ts` (`Location.rev?`, key includes rev, saved with tabs), `src/shell/FileTab.tsx`, `src/components/TextView.tsx` (prop `rev?` reading `git_show_text`), `src/shell/TabBar.tsx` (title `name @ short`), `src/plugins/types.ts` + `host.ts` (`ctx.openFileAt(path, rev)` for plugins), i18n.

- [ ] Implement (banner: `t("git.asAt", short, date, summary)`, read only); tsc; commit.

### Task 7: The plugin

**Files:** `pro/plugins/compare/src/{page.ts,words.ts,styles.ts}`.

- File page state gains `withRev?: string`, `withRevPath?: string`; History section (`pro_compare_history`, *Uncommitted changes* first when `uncommitted`, rows `short · date · author · summary`, *Open* button → `ctx.openFileAt` for text/code, *Show older* with the cursor); picking compares `with = file, withRev`.
- Toolbar page: each panel gains a version `<select>` under the tree (*Now*, then the file's history, *Show older…*), state `revs: [a?, b?]`, `revPaths`; mode switch *Two files* / *Changes since…*; *Changes since…*: repository select (more than one), commit/tag select (`pro_compare_refs`), the list (`pro_compare_changes`) with kind letters, greyed when Compare cannot read the kind; a click compares `path @ commit` (or `from @ commit` for renames; empty side for added/deleted) with now; back keeps the choice.
- Header line for a side with a commit: `name @ short · date · summary`; tab title `name @ short ↔ name`.
- Words in English and Simplified Chinese.

- [ ] Implement; build plugins; tsc; commit.

### Task 8: End to end

**Files:** `e2e/compare_test.py` (a `git` repository in the made-up project; skip with a message without `git`).

- [ ] Checks as in the spec's end-to-end list, screenshots `compare-history.png`, `compare-since.png`, `git-badges.png`, `git-gutter.png`; a commit made by the test then window focus clears badge and marks; `.git` snapshot unchanged at the end. Run all suites. Commit.

### Task 9: Docs

- [ ] `pro/README.md` (Compare: History, versions per side, Changes since), `docs/features.md` (Lite: Git badges, marks, lineage), `README.md`, `CHANGELOG.md`, `website/docs/*.html` where Compare and the side bar are described, `docs/plugins.md` (`openFileAt`). Commit.
