# Developing frds

You need [Node.js](https://nodejs.org) 20+, [Rust](https://rustup.rs) (tested with 1.100) and the [Tauri prerequisites](https://tauri.app/start/prerequisites/) for your platform.

```bash
npm install
npm run tauri dev      # run in development
npm run tauri build    # build an installer
```

The first build compiles DuckDB from source, which takes several minutes.

End-to-end checks drive a built app through WebView2's DevTools protocol (Windows; needs Python with pandas, duckdb and websocket-client):

```bash
npx tauri build --debug --no-bundle
python -X utf8 e2e/shell_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/features_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/menu_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/language_test.py src-tauri/target/debug/frds.exe <scratch-folder>
python -X utf8 e2e/session_test.py src-tauri/target/debug/frds.exe <scratch-folder>
```

`shell_test.py` builds the demo project the others use, so it runs first.

`node scripts/i18n-check.mjs` lists any interface text that is not translated; see [translating.md](translating.md).

`npm run build:plugins && node scripts/highlight-check.mjs` checks the syntax highlighter on a sample of each language.

The website for [frds.io](https://frds.io) is in `website/`. `node scripts/build-site.mjs <folder>` builds it, with redirects from the old Python package pages to their new home; the folder can be a checkout of the `gh-pages` branch, whose `.git` is kept. Add `--serve` to preview it at http://localhost:4321/ (links are absolute from the site root, so open it through a server, not from disk), and `--palette azure|ivy|saffron|oxblood|berry` to try another colour scheme (azure is the default). `python scripts/site-demo.py <folder>` makes the synthetic demo project the screenshots show. The lineage graph beside the home page's title is a small React Flow app in `website/_flow/`; the build bundles it with Vite into `js/hero-flow.js`, and the page loads it only on screens 760px wide or more.

Rust tests:

```bash
cd src-tauri
cargo test
cargo test --release -- --ignored --nocapture   # timing on multi-million-row files
```

## Builds on GitHub

Two workflows in `.github/workflows/`:

- `ci.yml` runs on each push to `main` and each pull request, on Windows and macOS: the type check, `i18n-check.mjs`, the plugin build and `highlight-check.mjs`, the build of the window, then `cargo test` and `cargo clippy --all-targets -- -D warnings`. The first run compiles DuckDB and takes a while; later runs use the cache.
- `release.yml` runs when a `v*` tag is pushed, or by hand from the Actions tab. It builds the Windows installers (NSIS and MSI) and macOS disk images for Apple silicon and Intel, and uploads them to a draft release named after the tag (by hand: `v` and the version in `package.json`). Publish the draft to release it; the notes point to `CHANGELOG.md`.

The installers are not signed, so the first time frds is opened:

- Windows SmartScreen says it protected the PC: click More info ▸ Run anyway.
- macOS Gatekeeper says it cannot check frds for malicious software: right-click frds in Applications ▸ Open, then Open. On macOS 15 and later, open it once, then go to System Settings ▸ Privacy & Security and click Open Anyway.

The macOS app carries an ad-hoc signature (`signingIdentity: "-"` in `tauri.conf.json`), which Apple silicon needs to run a downloaded app at all. It is not a Developer ID signature and does not stop the warning.
