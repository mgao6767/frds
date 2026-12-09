# The side bar by role: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Folders | Roles switch in the side bar that groups every project file into Raw data, Derived data, Scripts, Outputs, Documents and Other, with user corrections, a sortable group tab, and no slowdown at 100,000 files.

**Architecture:** Rust classifies every file once from the lineage graph and caches it per project; commands return counts and sorted, filtered pages, with corrections from the library applied on top. The front end asks for counts, then pages, and draws only visible rows. Timeline takes each file's role from the same Rust function.

**Tech Stack:** Rust (Tauri 2, rusqlite), React + TypeScript, Python e2e over WebView2 DevTools.

**Spec:** `docs/superpowers/specs/2026-12-10-side-bar-roles-design.md`

## Global constraints

- Role ids, everywhere (Rust serde, TS, library rows): `raw`, `derived`, `script`, `output`, `document`, `other`. Order shown: that order.
- English labels: Raw data, Derived data, Scripts, Outputs, Documents, Other. Every UI string in `src/i18n/en/*` and `src/i18n/zh-CN/*`.
- frds writes nothing to the project. Corrections live in the library.
- No new npm or cargo dependency.
- Never run `cargo fmt`. Commit as `git -c user.name="Adrian Gao" commit`, with no AI attribution lines.
- Timeline's lanes and look do not change, except that a user's correction moves a file's lane.

## Review focus

1. **A project of 100,000 files, a group of 60,000.** Expanding it or opening its tab stays smooth: only visible rows drawn, pages fetched. Covered by the Rust timing test (Task 3) and the windowed list (Task 6).
2. **Indexing runs while Roles is open.** Counts update within seconds and the open list keeps its scroll position, without refetching on every progress tick. Covered in Task 6 (debounce) and Task 8 (e2e).
3. **Path variables set after opening.** A link resolved by a new path variable changes a file from Raw to Derived. The cache is cleared where `index-done` is emitted from `commands/paths.rs`. Test in Task 3.
4. **A correction on a file in a bulk folder** shows in its group and counts. Test in Task 3.
5. **Windows paths differing in case or slash** (`C:\a\B.dta` vs `c:/a/b.dta`) match the same correction. Test in Task 2.

---

### Task 1: Classify files in Rust

**Files:**
- Create: `src-tauri/src/roles.rs` (add `mod roles;` in `lib.rs`)

**Interfaces:**
- Produces:
  - `#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)] #[serde(rename_all = "lowercase")] pub enum FileRole { Raw, Derived, Script, Output, Document, Other }`, with `FileRole::ALL: [FileRole; 6]` in display order and `FileRole::parse(&str) -> Option<FileRole>`.
  - `pub fn classify(files: &[(String /*path*/, String /*kind as kind_name gives it*/)], g: &ProjectGraph) -> Vec<FileRole>`, same order as `files`.

- [ ] **Step 1: Write the failing tests** in `roles.rs`'s `mod tests`. Build a `ProjectGraph` by hand (nodes `Dataset`/`Script`/`File`/`Missing`, ids from `store::path_key_of`):
  - `raw_and_derived`: `raw.dta` read by `clean.do`, `clean.dta` written by it → `[Raw, Derived]`.
  - `outputs`: `fig.png` and `t1.tex` written by a script → both `Output` (a written `.tex` is an output, not a document).
  - `scripts_and_documents`: `a.py` → `Script`; unwritten `paper.tex`, `refs.bib` → `Document`; kind `paper` and `text` → `Document`; an `other`-kind file a script reads → `Document`.
  - `other`: an unlinked `.zip` → `Other`.
  - `missing_nodes_ignored`: an edge whose end is `Missing` makes nothing Derived.
- [ ] **Step 2:** `cargo test --manifest-path src-tauri/Cargo.toml roles::` → fails to compile.
- [ ] **Step 3: Implement `classify`.** Port `itemsOf` from `src/components/TimelineView.tsx:88-102` exactly: writers = path keys of edge targets with `write`; readers = path keys of edge sources without `write`; skip edges touching `Missing`. Rules in order: data → Raw/Derived by writers; written → Output; code → Document if ext in `tex bib sty cls` else Script; paper or text or read → Document; else Other.
- [ ] **Step 4:** tests pass.
- [ ] **Step 5: Commit** "Files have a role worked out from lineage".

### Task 2: Corrections in the library

**Files:**
- Modify: `src-tauri/src/library.rs` (`VERSION` 4 → 5, `SCHEMA`, methods, tests)
- Modify: `src-tauri/src/commands/notes.rs` (command), `src-tauri/src/lib.rs` (register)

**Interfaces:**
- Produces: `Library::file_roles(&self, project: i64) -> Result<HashMap<String /*path key*/, String>>`; `Library::set_file_role(&self, project: i64, path: &str, role: Option<&str>) -> Result<()>`; command `set_file_role(path: String, role: Option<String>)` that validates with `FileRole::parse`, stores, emits `"file-roles"`.

- [ ] **Step 1: Tests:** `file_roles_round_trip` (set `C:\P\Raw\A.dta` to `raw`, read back under key `path_key_of("c:/p/raw/a.dta")`; `None` removes it); `upgrades_from_version_4` (a v4 database opens, gets the table, `user_version` = 5).
- [ ] **Step 2:** run, fail.
- [ ] **Step 3: Implement.** Table, commented "Added in version 5": `file_roles (project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE, path TEXT NOT NULL, role TEXT NOT NULL, PRIMARY KEY (project_id, path))`, `path` stored as `store::path_key_of(path)`. Unknown role → `Error::Other` with a translated message.
- [ ] **Step 4:** pass. **Step 5: Commit** "A file's role can be set by hand".

### Task 3: Counts, pages and the cache

**Files:**
- Modify: `src-tauri/src/store/mod.rs` (`Index::role_files`), `src-tauri/src/roles.rs` (cache, query), `src-tauri/src/lib.rs` (`App.roles`, clearing, registration), `src-tauri/src/commands/index.rs` (commands; `timeline` gains roles), `src-tauri/src/commands/paths.rs` (clear)

**Interfaces:**
- Consumes: `classify`, `FileRole`, `Library::file_roles`.
- Produces:
  - `Index::role_files(&self, scope: &Scope) -> Result<Vec<RoleSource>>`, `RoleSource { path, kind, size, mtime, bulk: bool }`, all non-folder files, no cap.
  - `pub struct RoleCache` with `clear(&self)` and `get(&self, index: &Index, scope: &Scope) -> Result<Arc<Classified>>` (builds on first use after a clear: `role_files` + `index.graph(scope)` + `classify`).
  - `pub fn counts(c: &Classified, fixes: &HashMap<String, String>) -> RoleCounts`; `RoleCounts { counts: HashMap<FileRole, u64>, bulk: u64 }` (bulk = bulk files with no correction).
  - `pub fn page(c: &Classified, fixes: &HashMap<String, String>, q: &PageQuery) -> RolePage`; `PageQuery { role: FileRole, sort: "name"|"folder"|"kind"|"size"|"modified", desc: bool, filter: String, offset: usize, limit: usize }`; `RolePage { total: u64, files: Vec<RoleFile> }`; `RoleFile { path, kind, size, mtime, set: bool }`, camelCase.
  - Commands `file_role_counts() -> RoleCounts`, `file_role_page(query: PageQuery) -> RolePage`, both via `blocking`.
  - `TimedFile` gains `role: FileRole` (correction applied); `timeline` fills it from the cache.

- [ ] **Step 1: Tests** in `roles.rs`, with a `Classified` built directly:
  - `counts_apply_corrections`: Raw `a.dta` corrected to `script` → raw −1, script +1.
  - `bulk_left_out_unless_corrected`: two bulk files, one corrected → that one counts, `bulk == 1`.
  - `page_sorts_filters_and_pages`: sort by size desc, filter `"clean"` (case-insensitive on name and folder), `offset 1, limit 2` → expected paths, `total` = matches before paging; `set` true only for corrected files.
  - `hundred_thousand_files_fast`: 100,000 files, 20,000 linked by synthetic edges; `classify` + `counts` + one `page` under 200 ms in release, 2 s with `debug_assertions`.
  - In `store` tests: `role_files_has_no_cap` (60,001 rows returned, bulk flagged).
- [ ] **Step 2:** fail.
- [ ] **Step 3: Implement.** Sorting compares lower-cased name, then path, for ties. `RoleCache` holds `Mutex<Option<Arc<Classified>>>`. Call `clear()` wherever `index-done` or `index-linked` is emitted (`lib.rs` reporter, `commands/paths.rs:36`) and when the project changes. Corrections are read from the library on each call (a small map), never cached in `Classified`.
- [ ] **Step 4:** `cargo test` passes; `cargo test --release roles::` passes the timing test; `cargo clippy --tests` clean.
- [ ] **Step 5: Commit** "Roles are counted and listed in pages, all files, kept until the index changes".

### Task 4: Front-end API, and Timeline uses the role

**Files:**
- Modify: `src/api.ts`, `src/components/TimelineView.tsx`
- Create: `src/shell/fileRoles.ts`

**Interfaces:**
- Produces in `api.ts`: `type FileRole = "raw"|"derived"|"script"|"output"|"document"|"other"`; `TimedFile.role: FileRole`; `RoleCounts`, `PageQuery`, `RolePage`, `RoleFile`; `fileRoleCounts()`, `fileRolePage(q)`, `setFileRole(path, role | null)`.
- Produces in `fileRoles.ts`: `ROLES: FileRole[]` (display order), `roleLabel(r): string`, `useRoleCounts(active: boolean): RoleCounts | null` (refetch on `indexVersion` change debounced 3 s, and at once on `"file-roles"` event; nothing while `active` is false).

- [ ] **Step 1:** `itemsOf` takes the lane from `f.role`: raw/derived → `data` (with `raw` = role is raw), script → `scripts`, output → `outputs`, document → `documents`, other → left out. Delete the old rules and `DOCUMENT_CODE` from the file.
- [ ] **Step 2:** `npx tsc --noEmit` passes. Open Timeline on the demo project (`python e2e/make_demo.py`): lanes look as before.
- [ ] **Step 3: Commit** "Timeline takes each file's role from the index".

### Task 5: Role ▸ in a file's menu

**Files:**
- Modify: `src/shell/ContextMenu.tsx` (submenus), `src/shell/menus.ts`, i18n `files` in en and zh-CN

**Interfaces:**
- Produces: `MenuItem` gains `{ label: string; items: MenuItem[] }`, opened on hover or Right arrow, closed on Left/Escape, kept on screen at window edges.

- [ ] **Step 1:** Add submenu support.
- [ ] **Step 2:** In `fileMenu` for files (not folders), after the lineage/query items: `{ label: t("files.menu.role"), items: [...ROLES.map(r => ({ label: roleLabel(r), onClick: () => void setFileRole(path, r) })), "separator", { label: t("files.menu.roleAutomatic"), onClick: () => void setFileRole(path, null) }] }`.
- [ ] **Step 3:** tsc passes; manual check in the tree. **Commit** "A file's menu sets its role".

### Task 6: The side bar's Roles view

**Files:**
- Create: `src/components/WindowedList.tsx`, `src/components/RoleGroups.tsx`
- Modify: `src/shell/Sidebar.tsx`, `src/shell/shell.css`, i18n

**Interfaces:**
- Produces: `WindowedList<T>({ rowHeight, total, fetch: (offset, limit) => Promise<T[]>, render: (item: T, i: number) => ReactNode, resetKey: string, maxHeight? })`: draws only visible rows plus a margin, fetches 200-row pages as they come into view, keeps loaded pages until `resetKey` changes, keeps scroll position when `total` changes.
- Consumes: `useRoleCounts`, `fileRolePage`, `fileMenu`, `GitBadge` from `FileTree`.

- [ ] **Step 1:** Switch under the project header, two buttons "Folders" / "Roles", choice in `localStorage` under `frds.sidebar.view.<projectId>`, read and written in try/catch, default Folders.
- [ ] **Step 2:** Roles mode replaces the folder trees (smart folders and tags stay below). Six group rows (label, count, caret). Clicking the caret expands; clicking the label opens the group tab (Task 7). Expanded group: `WindowedList` with `maxHeight` 60vh, rows with icon, name, muted folder, Git mark, `•` with title "Set by you" when `set`. Click previews, double-click opens, drag sets `PATH_DRAG`, right-click shows `fileMenu`. Bulk line at the bottom when `bulk > 0`.
- [ ] **Step 3:** tsc passes; manual check on the demo project. **Commit** "The side bar lists files by role".

### Task 7: The group tab

**Files:**
- Create: `src/shell/RoleView.tsx`
- Modify: `src/shell/navigation.ts` (`TabKind` gains `"roles"`, `path` = role id), `src/App.tsx` (`renderTab`), `src/shell/TabBar.tsx` (`tabTitle` → role label), `src/shell/FolderView.tsx` (export `KIND` and the column labels), i18n

- [ ] **Step 1:** `RoleView({ role, indexVersion })`: filter box, summary "n files · size" from the page's `total`, header row Name · Folder · Modified · Kind · Size, click to sort (sent to the back end), rows through `WindowedList` as a CSS grid matching `.folder-table` look. Rows behave as in `FolderView`.
- [ ] **Step 2:** tsc passes; reopening frds restores the tab. **Commit** "A role opens as a sortable list of its files".

### Task 8: Words, docs and the end-to-end check

**Files:**
- Modify: `src/i18n/zh-CN/*` (any keys still missing), `docs/features.md`, `e2e/shell_test.py`

- [ ] **Step 1:** `docs/features.md`, "Browse like a file manager": one or two sentences: the switch, the six roles worked out from lineage, the group tab, Role ▸ to correct, corrections kept in the app's data folder.
- [ ] **Step 2: e2e** in `shell_test.py`: switch to Roles; Scripts count equals the demo's script count; expand Raw data and see a known raw file; Role ▸ Outputs on it moves it (counts change by one, `•` shown); Role ▸ Automatic restores; click the Scripts label opens a tab whose rows sort by size when the Size header is clicked; switch back to Folders.
- [ ] **Step 3:** `npx tsc --noEmit`, `cargo test`, `cargo clippy --tests`, `python -X utf8 e2e/shell_test.py <debug frds.exe> <scratch>` all pass.
- [ ] **Step 4: Commit** "The side bar by role is described and tested end to end".
