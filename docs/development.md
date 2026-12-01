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

The website for [frds.io](https://frds.io) is in `website/`. `node scripts/build-site.mjs <folder>` builds it, with redirects from the old Python package pages to their new home. The folder can be a checkout of the `gh-pages` branch: its `.git` is kept.

Rust tests:

```bash
cd src-tauri
cargo test
cargo test --release -- --ignored --nocapture   # timing on multi-million-row files
```
