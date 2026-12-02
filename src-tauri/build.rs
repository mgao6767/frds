use std::path::Path;

fn main() {
    // The app bundles the built plugins and the built window, which are
    // generated, not checked in. `npm run tauri build` and `npm run tauri dev`
    // make them first; plain cargo does not, so say how instead of failing on
    // a glob or a missing folder.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let plugins_built = root
        .join("plugins")
        .read_dir()
        .is_ok_and(|mut d| d.next().is_some());
    let window_built = root.join("../dist/index.html").is_file();
    if !plugins_built || !window_built {
        panic!(
            "\n\nThe plugins or the window are not built yet. From the repository root, run:\n\n    npm install\n    npm run build:plugins\n    npm run build\n\nthen run cargo again (or use `npm run tauri build`, which does all of this).\n\n"
        );
    }
    tauri_build::build()
}
