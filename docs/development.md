# Developing frds

You need [Node.js](https://nodejs.org) 24 or later (CI uses 26), [Rust](https://rustup.rs) 1.100 or later and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) for your platform.

```bash
npm install
npm run tauri dev      # run in development
npm run release:windows -- --check    # Windows signing prerequisites only
```

The first build compiles DuckDB from source, which takes several minutes.

Installers are built for a release only (see Builds on GitHub); a debug build without one is enough for the end-to-end checks.

End-to-end checks drive a built app through WebView2's DevTools protocol (Windows; needs Python with pandas, duckdb and websocket-client):

```bash
npx tauri build --debug --no-bundle
python -X utf8 e2e/shell_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/features_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/follow_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/menu_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/language_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/session_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/compare_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/git_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/literature_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/open_alone_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/blueprint_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/blueprint_agents_test.py src-tauri/target/debug/frds.exe <scratch-folder>
```

`shell_test.py` builds the demo project the others use, so it runs first. `untouched_test.py` checks that frds leaves a project as it is: it starts frds inside a project with a file of every kind, a Git repository, a read-only file and a large file, uses every feature that reads it, and compares every file and folder afterwards, byte for byte; it also checks that SQL in Query or a filter cannot write, and that a file open in frds can still be overwritten, replaced and deleted by another program. `follow_test.py` makes a small project of its own and compares what filtering by clicking, the statistics of the rows shown and Follow count with what pandas counts. `compare_test.py` makes its own made-up files and drives frds Pro's Compare with a test licence key. `literature_test.py` writes three small PDFs of its own and drives frds Pro's Literature with a test licence key. `open_alone_test.py` starts frds on a file no project holds and checks that it opens on its own, with no project made or indexed and the last project still the one to start with, and that its bar's two ways out work. `git_test.py` makes a repository with the `git` program (and is skipped without one) and checks the side bar's badges, the viewer's marks, the lineage graph's and Compare's history, versions and changes since a tag, and that nothing under `.git` changes. `blueprint_agents_test.py` turns on agents with a test licence key and talks to frds over HTTP as an agent would, on made-up data (Blueprint is held back for now, so it checks that Blueprint's tools are not offered, and skips building a blueprint, as `blueprint_test.py` skips its view); Blueprint's engine is also checked under Node, without frds, by `node pro/blueprint/test.mjs <project>` (see pro/README.md). The Rust tests of `src-tauri/src/git.rs` also need the `git` program to make their repositories, and skip themselves without it.

Compare is also checked over folders of real files, read only, by an ignored test that reports counts and timings (see [pro/README.md](../pro/README.md#tests-1)):

```bash
cd src-tauri
FRDS_COMPARE_AUDIT=<folder> cargo test --release --lib compare_audit -- --ignored --nocapture
```

`node scripts/i18n-check.mjs` lists any interface text that is not translated; see [translating.md](translating.md).

`npm run build:plugins && node scripts/highlight-check.mjs` checks the syntax highlighter on a sample of each language.

The website for [frds.io](https://frds.io) is in `website/`. `node scripts/build-site.mjs <folder>` builds it, with redirects from the old Python package pages to their new home; the folder can be a checkout of the `gh-pages` branch, whose `.git` is kept. Add `--serve` to preview it at http://localhost:4321/ (links are absolute from the site root, so open it through a server, not from disk). `python scripts/site-demo.py <folder>` makes the synthetic demo project the screenshots show. The lineage graph beside the home page's title is a small React Flow app in `website/_flow/`; the build bundles it with Vite into `js/hero-flow.js`, and the page loads it only on screens 760px wide or more. `RELEASED_VERSION` in the build script is the latest release published on GitHub (`null` before the first, when the download page says the first release is coming soon). Set it once a release is public and rebuild: the download page then links to that release's files, and the site has `latest.json` with its number, which is what frds asks, at most once a day, to tell of a newer version (`src-tauri/src/update.rs`; the notice opens the download page, and frds downloads nothing itself). It is not `package.json`'s version, which moves on to the next one before that is out. A debug build asks nowhere unless `FRDS_UPDATE_URL` names an address, so tests never reach the site; `e2e/update_test.py` stands a small server in for it.

Rust tests (the app bundles the built plugins and window, so build them first; `npm run tauri dev` or `build` does this for you):

```bash
npm run build:plugins
npm run build
cd src-tauri
cargo test
cargo test --release -- --ignored --nocapture   # timing on multi-million-row files
```

frds Pro's Data check engine has tests of its own, and a bench that checks any file, and Compare's and Literature's engines have tests of their own too; see [pro/README.md](../pro/README.md). Literature reads PDFs with pdf-inspector, a Rust crate, so its tests need nothing beyond Cargo:

```bash
cd pro/engine
cargo test --release
cd ../compare
cargo test
cd ../literature
cargo test
```

## frds never changes a person's files

frds reads a project and writes only in folders of its own: its data folders (settings, the record of projects with their notes and tags, the index, plugins, models) and the data engine's temporary folder. This is held three ways:

- **One gate.** Every write, removal, rename and copy in the Rust code goes through `src-tauri/src/own.rs`, whose functions refuse a path outside those folders (a relative path, one that climbs out with `..`, a project's file). The files frds has DuckDB and SQLite write are checked with it first.
- **A check in CI.** `node scripts/writes-check.mjs` fails when code outside `own.rs` calls the standard library's writing functions, opens a database file unchecked, has DuckDB write a file whose path was not checked, or starts a program not listed in the script. Match's packs and the Databases catalogue are written by crates of their own, which cannot name the gate: the check requires `own::check` on the folder where the app calls them.
- **An end-to-end test.** `e2e/untouched_test.py` (above).

## Nothing Windows Security would distrust

frds must never set off Windows Security (Defender) or another antivirus: a false alert costs users' trust even when frds did nothing wrong, as starting `explorer.exe` with a web address did in 3.0.0 to 3.0.4 (Trojan:Win32/Commando.C!ml).

- **No program started by hand.** A file, a folder or a web address is handed to the system through its own calls (`ShellExecute`, `SHOpenFolderAndSelectItems` in `files.rs`), never by starting `explorer.exe`, `cmd`, `powershell` or the like. The only programs frds starts are listed, each with its reason, in `scripts/defender-check.mjs`.
- **No download used unchecked.** What frds fetches to keep (llama.cpp, a model) is pinned and checked against its SHA-256 before use (`fetch::download`), and only when the person asks for it. frds never downloads or replaces itself.
- **Nothing hidden.** frds does not start with the computer, write the registry from the app, reach into other programs or watch the keyboard; it keeps running in the tray only when the person chose that; it listens only on 127.0.0.1 and only when agents are turned on.
- **A check in CI.** `node scripts/defender-check.mjs` fails on any of the above. Before a release, the installers are also scanned (VirusTotal) and tried on a clean Windows computer with cloud protection on, every action that opens something outside frds clicked.

SQL from the Query tab or a dataset's filter is wrapped so only a single query is accepted (`Engine::query`, `view_of`), never a statement that writes or changes a setting. The window itself may only open a file-picking dialog (`src-tauri/capabilities`). A feature that must write somewhere new adds to `own.rs` or claims a folder there; it does not call `std::fs`.

What this does not cover: a program opened at the person's request (Open in default app, for data, documents and images only), cloud files downloaded when the person allows it, and what a third-party plugin's own code does in the window (it has no command that writes to a project).

## Builds on GitHub

Two workflows in `.github/workflows/`:

- `ci.yml` runs on each push to `main` and each pull request that changes the app (changes to Markdown, `docs/`, `website/` and `e2e/` alone do not run it). One Linux job runs `i18n-check.mjs`, the plugin build, the Windows release tests, the write and Defender checks, `highlight-check.mjs` and the build of the window (which type checks). Then Windows, macOS and Linux run `cargo test`, the Data check engine's tests (`cargo test --release` in `pro/engine`), Compare's (`cargo test` in `pro/compare`), Literature's (`cargo test` in `pro/literature`) and `cargo clippy --all-targets --profile test -- -D warnings` on that build. Clippy there does not look into the crates the app depends on by path, so the Linux job also runs it in each of frds Pro's crates. Clippy uses the test profile so the bundled DuckDB, the slowest part, is compiled once. Only `main` saves the Rust cache; pull requests start from it. With a cold cache a run takes about 25 minutes on Windows; with a warm one, Cargo recompiles only frds itself.
- `release.yml` runs when a `v*` tag is pushed, or by hand from the Actions tab. It builds macOS disk images for Apple silicon and Intel, and a Linux AppImage, .deb and .rpm (on Ubuntu 22.04, so they run on older distributions too), and uploads them to a draft release named after the tag (by hand: `v` and the version in `package.json`). Add the signed Windows files locally before publishing it. The notes point to `CHANGELOG.md`. Publishing makes the tag, which starts `release.yml` again; it finds the release already published and builds nothing.

`downloads.yml` runs daily and adds the releases' download counts to `totals.csv` (installers by system) and `files.csv` (each file, on the days its count changed) on the `download-counts` branch, as GitHub keeps only running totals. On the website, a click on a download is an `app_download` event in Google Analytics (`app_system`, `app_version`, `app_file`), where the visitor is counted at all.

### Test Windows signing

With SimplySign connected, run `npm run release:windows -- --test`. This uses one real signature on a temporary, empty program. It verifies the publisher and timestamp, removes the test files and never accesses GitHub or builds frds.

### Release checklist

In release notes, changelogs and download instructions, say only that the app and installers are digitally signed. Omit the signer's name, location and certificate details. Check the draft and any linked release text before publishing.

1. Set the version in the npm and Cargo manifests and lockfiles. Push the release commit and wait for CI. Run Release from Actions on that commit to create a draft without a public tag. Wait for the macOS and Linux jobs to finish.
2. On the signing PC use the same clean commit and run `npm ci`. Install the Windows SDK signing tools, 64-bit 7-Zip, GitHub CLI and [Certum SimplySign Desktop](https://support.certum.eu/en/software/procertum-smartsign/) once. Sign in with `gh auth login` if needed. In the SimplySign tray menu choose Connect to SimplySign and enter the token from the phone there. Keep the phone activation QR and tokens out of the project and GitHub.
3. Run `npm run release:windows -- --check`. Confirm the certificate expiry and thumbprint. If several valid Certum code signing certificates are available, set `$env:FRDS_SIGNING_THUMBPRINT` in PowerShell to the intended certificate's thumbprint. This check reads the certificate store without signing anything. A cached certificate can remain visible after disconnecting.
4. Run `npm run release:windows`. The first x64 build can take a while. Stay connected through packaging. Tauri signs the app and packages it as NSIS and MSI with SHA-256 and Certum timestamps. The script verifies each installer and its embedded copy of frds.exe, uploads both installers to the matching draft and checks their GitHub digests. Repeat the local checks with `npm run release:windows -- --verify`. Tauri restores the original build executable after packaging, so only distribute the verified installers. It never publishes or replaces files. If an upload was interrupted, inspect the draft before retrying. A fresh timestamp changes the digest.
5. Disconnect SimplySign. Run Windows installer checks from Actions. It tests the upgrade from 3.2.1, the installed publisher and the previous default for Stata files on a disposable Windows runner. Update the pinned certificate thumbprint in that workflow when renewing the certificate. Check every draft filename against `website/download.html`. Publish manually only after all platforms pass. Set `RELEASED_VERSION` and publish the site.

The macOS app is signed with a Developer ID certificate and notarised by Apple when the repository has the six Apple secrets, which `release.yml` passes to Tauri:

| Secret | What it is |
|---|---|
| `APPLE_CERTIFICATE` | the Developer ID Application certificate with its private key, exported as `.p12` and base64-encoded |
| `APPLE_CERTIFICATE_PASSWORD` | the password set when exporting the `.p12` |
| `APPLE_SIGNING_IDENTITY` | the certificate's name, `Developer ID Application: <name> (<team ID>)` (`security find-identity -v -p codesigning` prints it) |
| `APPLE_ID` | the Apple account's email |
| `APPLE_PASSWORD` | an app-specific password for that account (account.apple.com ▸ Sign-In and Security) |
| `APPLE_TEAM_ID` | the team's ten-character ID (developer.apple.com ▸ Membership details) |

The certificate is made at developer.apple.com ▸ Certificates (Developer ID Application, G2 Sub-CA) from a request made in Keychain Access; it must be in the same keychain as the request's private key to export as `.p12`. The macOS jobs' logs say "Notarizing Finished with status Accepted"; `spctl -a -vvv -t install` on a downloaded disk image says `source=Notarized Developer ID`. The release workflow stops if the Apple signing credentials are missing.
