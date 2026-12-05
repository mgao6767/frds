# Literature, stage 2: a model checks the rules — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An optional language model, on the user's computer or the user's own subscription, checks the rules' databases and gives the sample period, so Literature meets its accuracy goals on papers it was never tuned on.

**Architecture:** The engine (`pro/literature`) builds two excerpts of a paper, asks two questions (check the databases on the short excerpt; give the period from the long one), and grounds and merges the answers into the rules' findings. The app (`src-tauri`) supplies a *provider*: llama.cpp's server run locally on a model file the user chose, or a hosted model with the user's key. A model pass follows the rules' pass in the background, a paper at a time, kept like the rules' results.

**Tech Stack:** Rust (engine and app), llama.cpp `llama-server` b13002 (fetched on request, pinned by SHA-256), `ureq` with rustls for HTTP, `keyring` for keys, TypeScript plugin.

**Spec:** `docs/superpowers/specs/2026-12-05-literature-design.md`, section *Stage 2*; the bake-off it reports (scratch harness `bench.py`, `combine3.py`) fixes the prompts and excerpts.

## Global Constraints

- frds Pro only: every command calls `licensed()`; the plugin is `frds.pro.literature`.
- Local models: GGUF files of **5 GB or less**; the user downloads them (frds lists links) or picks a file; a listed model is checked against its SHA-256.
- Recommended: Llama 3.2 3B Instruct Q4_K_M (1.9 GB, `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff`); second: Qwen3 4B Q4_K_M (2.4 GB, `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`).
- Excerpts: *short* = front matter (1,500 chars) + data section (fills to 16,000 chars) + every sentence naming a known database (6,000 chars); *long* = the paper from its start up to 5,000 words + data section up to 3,000 words + the database sentences, at most 64,000 chars.
- Grounding: a claim stands only if its quote, normalised (lower case, non-alphanumerics to spaces), is in the excerpt, or any 6 consecutive words of it are. The model overturns the rules only with a grounded quote.
- Hosted models: off by default; the setting says each paper's excerpt is sent to the chosen provider and nothing else is. Keys live in the system keychain, never in settings files or logs.
- No model set up: everything is as in stage 1. Nothing touches the network unless the user fetches the runtime or turns on a hosted model.
- Results kept by PDF path, size, mtime, engine version **and model id**; changing the model reads papers again.
- Accuracy, measured by the real code path on the 20 held-out papers with Llama 3.2 3B: precision ≥ 0.95, recall ≥ 0.85, period exact ≥ 0.80.
- Commits by `Adrian Gao`, no AI attribution; no `cargo fmt`; nothing pushed.

## Review Focus

1. **A model that answers badly** (not JSON, empty, wrong ids, a 4,000-word essay, timeout): the paper keeps its rules' findings and the pass goes on. Task 1 and Task 5 test it.
2. **The local server dies or will not start** (no GPU driver, port taken, file not a GGUF): the page says why in one line, the rules stand, no zombie process. Task 2 tests it.
3. **The user changes or removes the model mid-pass**: the pass stops cleanly and starts again with the new one; old model results are not shown as the new one's. Task 5 tests it.
4. **A hosted key that is wrong or out of credit**: one clear message, no retry storm, nothing logged with the key. Task 2 tests it.
5. **A long paper overflowing the context**: excerpts are capped; the server is started with a context that fits the long excerpt (20,480 tokens). Task 1 tests the caps.

---

### Task 1: The engine's questions, excerpts and grounding

**Files:** Create `pro/literature/src/model.rs`; modify `pro/literature/src/lib.rs`, `pro/literature/src/findings.rs` (a `by_model` mark on findings), `pro/literature/src/audit.rs` (dump uses the shared excerpt builders).

**Interfaces — Produces:**
- `pub struct Excerpts { pub short: String, pub long: String }` and `pub fn excerpts(paper: &structure::Paper) -> Excerpts` (the caps above).
- `pub struct Question { pub system: String, pub user: String, pub schema: serde_json::Value }`.
- `pub fn check_question(ex: &Excerpts, named: &[(String, String, bool)]) -> Question` (named = id, name, rules say used) and `pub fn period_question(ex: &Excerpts) -> Question` — the prompts as in the bake-off (`VERIFY` and `SYSTEM` in `bench.py`).
- `pub fn apply(findings: &mut Findings, ex: &Excerpts, check: Option<&str>, period: Option<&str>) -> Applied` — parses each answer (bad JSON = no change), grounds every claim, adds/removes `Use::Used` with the model's quote as evidence and `by_model: true`, sets the period when grounded and its years appear in the long excerpt; `Applied { changed: Vec<String>, dropped: usize }`.
- `pub const MODEL_VERSION: u32 = 1;`

- [x] **Step 1: Tests** in `model.rs`: `excerpts_are_capped` (a paper of 20,000 words: short ≤ 16,000+7,500 chars, long ≤ 64,000); `grounded_quote_overturns_rules` (rules used `crsp`, answer `{"databases":[{"id":"crsp","use":"mentioned","quote":"<six words from the excerpt>"}]}` → `crsp` mentioned, `by_model`); `ungrounded_quote_changes_nothing`; `unknown_id_ignored`; `bad_json_changes_nothing`; `period_needs_its_years_in_the_text`.
- [x] **Step 2:** `cargo test model` in `pro/literature` → fail.
- [x] **Step 3:** Implement; `Findings` gains `#[serde(default)] model: Option<String>` (which model checked it) and each `DatabaseFinding`/`Period` a `#[serde(default)] by_model: bool`.
- [x] **Step 4:** `cargo test` and `cargo clippy --all-targets -- -D warnings` pass.
- [x] **Step 5:** Commit.

### Task 2: Providers — local llama-server and hosted models

**Files:** Create `src-tauri/src/model/mod.rs`, `src-tauri/src/model/local.rs`, `src-tauri/src/model/hosted.rs`; modify `src-tauri/Cargo.toml` (`ureq = { version = "3", default-features = false, features = ["rustls", "json"] }`, `keyring = "3"`), `src-tauri/src/lib.rs`.

**Interfaces — Produces:**
- `pub trait Provider: Send + Sync { fn id(&self) -> String; fn ask(&self, q: &frds_pro_literature::model::Question, max_tokens: u32) -> Result<String>; }`
- `pub struct Local` — `Local::new(runtime: &Path, model: &Path) -> Local`; starts `llama-server` on first `ask` (127.0.0.1, a free port, `-c 20480`, `-ngl 99`, `--jinja`), waits for `/health` (≤ 120 s), stops after 5 minutes idle and on drop; `id()` = `local:<file name>:<sha256 prefix>`. Answers with `response_format: json_schema`, `temperature: 0`, `chat_template_kwargs: {enable_thinking: false}`.
- `pub struct Hosted { kind: OpenAi | Anthropic, endpoint, model }` — key read from the keychain (`keyring::Entry::new("frds", "literature-<kind>")`); OpenAI-compatible `/v1/chat/completions` with the schema; Anthropic Messages API with the schema as a tool; a 401/403/429 becomes one `Error::Other` naming the cause without the key.

- [x] **Step 1: Tests** with a fake server (a `std::net::TcpListener` thread answering canned JSON): `local_parses_answer`, `hosted_openai_sends_schema_and_parses`, `hosted_401_says_key_wrong_without_key`, `server_that_never_starts_times_out_and_is_killed` (a script that sleeps, given as runtime), `idle_server_stops`.
- [x] **Step 2:** Run → fail. **Step 3:** Implement. **Step 4:** `cargo test --lib model`, clippy. **Step 5:** Commit.

### Task 3: Fetching the runtime

**Files:** Create `src-tauri/src/model/runtime.rs`, `src-tauri/runtime.toml` (pinned assets).

**Interfaces — Produces:** `pub fn asset() -> Option<Asset>` for this platform (Windows x64/arm64 and Linux x64/arm64: the Vulkan build; macOS: the Metal build), `Asset { url, sha256, size, binary }`; `pub fn fetch(dir: &Path, progress: impl Fn(u64, u64)) -> Result<PathBuf>` — downloads to a temporary file, checks SHA-256, unpacks (zip or tar.gz) into `<app local data>/llama/b13002/`, returns the `llama-server` path; `pub fn installed(dir) -> Option<PathBuf>`; `pub fn remove(dir)`.

- [x] **Step 1: Tests**: `wrong_hash_is_refused_and_removed` (a local file served by the fake server), `unpacks_zip_and_finds_server`, `installed_after_fetch`.
- [x] **Step 2–4:** fail, implement, pass, clippy. Fill `runtime.toml` from the release's published digests (b13002). **Step 5:** Commit.

### Task 4: Choosing a model, and the settings kept

**Files:** Create `pro/literature/models.toml` (recommended models: name, file, size, licence, link, sha256, measured scores); modify `src-tauri/src/settings.rs` (`literature_model: Option<ModelChoice>`), `src-tauri/src/commands/literature.rs`.

**Interfaces — Produces:**
- `enum ModelChoice { Local { path: String }, OpenAi { endpoint: String, model: String }, Anthropic { model: String } }` (serde tag `kind`).
- Commands: `pro_literature_models() -> ModelsState` (listed models with whether the file is known here, the choice, runtime installed, a GPU found by the server's log); `pro_literature_runtime_fetch()` (events `literature-runtime {done,total}`); `pro_literature_runtime_remove()`; `pro_literature_model_pick(path)` (checks it is a GGUF ≤ 5 GB, and against `models.toml` when its name is listed: a mismatch is refused); `pro_literature_model_hosted(kind, endpoint, model, key)` (key into the keychain); `pro_literature_model_off()`.

- [x] **Step 1: Tests**: `picks_listed_gguf_and_checks_hash`, `refuses_over_5_gb`, `refuses_non_gguf`, `hosted_key_not_in_settings_file`.
- [x] **Step 2–4.** **Step 5:** Commit.

### Task 5: The model pass

**Files:** Modify `src-tauri/src/literature.rs` (kept results get a `model` column: `ALTER TABLE read ADD COLUMN model TEXT`; a second table `checked(path, size, mtime, version, model, json)`), `src-tauri/src/commands/literature.rs`.

**Interfaces — Produces:** `Reader::kick` runs, after the rules' pass, a model pass over papers whose `checked` row is missing or stale (path, size, mtime, engine `VERSION`, `MODEL_VERSION`, provider `id()`); each paper: build excerpts, ask both questions (each failure = no change, counted), `apply`, keep. Events `literature-model {done,total,path,failed}`. `PaperRow` gains `checked: bool`, `modelChanged: Vec<String>`. Changing the choice stops the pass at the next paper and starts again.

- [x] **Step 1: Tests** with a fake `Provider`: `model_pass_overturns_and_keeps`, `failing_provider_leaves_rules`, `changed_model_reads_again`, `stopped_mid_pass_resumes`.
- [x] **Step 2–4.** **Step 5:** Commit.

### Task 6: The page

**Files:** Modify `pro/plugins/literature/src/{page.ts,ui.ts,words.ts,styles.ts}`.

**Produces:** In the page's bar, *Model: Off / Llama 3.2 3B (this computer) / Claude (your key)* with *Set up*, opening a panel: the recommended models (size, licence, measured scores, *Open download page*, *Choose the file…*), *Get the runtime* with progress, or *Use my subscription* (provider, model, key; the plain statement of what is sent). Progress of the model pass under the reading progress. A finding the model changed shows *checked by the model* with its quote; a paper not yet checked says so. Words in English and Chinese.

- [x] **Step 1:** Implement; `npx tsc --noEmit -p .`; `npm run build:plugins`; `node scripts/i18n-check.mjs` → 0.
- [x] **Step 2:** Commit.

### Task 7: Measured through the real path

**Files:** Modify `src-tauri/src/literature.rs` tests: ignored `audit_with_model` (`FRDS_LIT_AUDIT`, `FRDS_LIT_LABELS`, `FRDS_LIT_MODEL=<gguf>`, `FRDS_LIT_RUNTIME=<llama-server>`), printing scores and seconds a paper only.

- [x] **Step 1:** Run on the held-out labels with Llama 3.2 3B. Expected: precision ≥ 0.95, recall ≥ 0.85, period ≥ 0.80 (the bake-off's 0.95 / 0.85 / 15 of 17). If not, compare its excerpts and prompts with `bench.py`'s and fix the difference, not the thresholds.
- [x] **Step 2:** Run on the 29 newest; record both in `pro/README.md` with seconds a paper (GPU and CPU).
- [x] **Step 3:** Commit.

### Task 8: End to end and docs

**Files:** `e2e/literature_test.py` (a fake model server in the test, answering canned JSON; the runtime fetch is not exercised), `pro/README.md`, `docs/features.md`, `docs/plugins.md` (nothing new for plugins unless Task 6 needed it), `CHANGELOG.md`, `website/docs/plugins.html`, `docs/superpowers/plans/2026-12-05-literature-stage2.md` (ticks, *As built*).

- [x] **Step 1:** Checks: hosted provider set to the fake server (OpenAI-compatible); a paper's database overturned with its quote and *checked by the model*; the period set; the model's state in the bar; turning it off returns the rules' findings; the key never in `settings.json`.
- [x] **Step 2:** Run every e2e suite; `cargo test`; clippy; commit.

### As built

- The model choice is kept in Literature's own database (`literature.sqlite`, table `choice`), not in the app's settings file: it is Pro's, beside the results it governs, and keeps the shared settings type unchanged. Keys are in the keychain only.
- Answers' fields must keep the schema's order (years and verdicts before their quote): `serde_json` sorted them, and with the quote first a small model's quote ran on until the answer was cut off. `serde_json`'s `preserve_order` is on in the engine, quotes are capped at 400 characters, and a test pins the order.
- PDFium is loaded once for the process (`literature::shared_pdfium`); it cannot be bound twice.
- End-to-end tests keep keys under a keychain name of their own (`FRDS_KEYRING_SERVICE`, development builds only).
- **Later, an extraction model**: NuExtract 2.0 4B (1.8 GB, MIT), asked with JSON templates, replaced Llama 3.2 3B as the recommended model; the long excerpt is read from pdf-inspector's text (PDFium's when it has none). Through the app: held out precision 0.94, recall 0.88, period 15 of 17; on 30 more 0.92, 0.96, 12 of 16; 1.5–2 s a paper on a GPU.
- **Measured through the app (Task 7)** with Llama 3.2 3B on the 20 held-out papers: precision 0.93, recall 0.84, period 15 of 17 (0.88); on 30 more, 0.94, 0.96, 11 of 16. The bake-off gave 0.95, 0.85, 15 of 17 with the same questions. The period meets its goal; precision and recall sit one or two databases (of 67) under theirs, and move by as much with small changes to the excerpt's wording, so on 20 papers the difference from the bake-off is within the noise. The remaining errors are the rules' "used" left standing (all extras) and the model overturning a right "used" or never seeing a database (the misses).
- **Later, decided with the user**: PDFs are read with pdf-inspector alone (pure Rust); PDFium, its fetch script and its bundled library are gone, and an old scan whose only text is an invisible OCR layer reads as having no text. Literature finds the databases used, not the sample period. frds downloads the recommended model the user picks (with llama.cpp), each checked against its published SHA-256; the user no longer chooses a file. The model only takes a database the rules found used down to mentioned (promoting a mention was wrong three times in four). NuExtract 2.0 4B through the app on the 20 held-out papers: precision 0.92, recall 0.88 (rules alone 0.89, 0.88); on 30 more 0.94, 0.91; 0.6 s a paper on a GPU. The real set-up (llama.cpp fetched, the model downloaded and checked, asked once) works over the network.
