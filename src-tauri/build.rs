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
    // The plugins are copied beside the built app whenever this runs. Cargo
    // otherwise reruns it only for files it saw last time, so a plugin added
    // since (a new folder) would be missing from target/<profile>/plugins.
    println!("cargo:rerun-if-changed=plugins");
    println!("cargo:rerun-if-changed=pdfium");
    tauri_build::build();
    // tauri_build copies them three folders up from OUT_DIR, which is
    // target/<profile> only in Cargo's older layout; in the newer one
    // (build/<package>/<hash>/out) it lands in target/<profile>/build, and
    // the app run from target/<profile> would find no plugins, or old ones.
    // The installers take the plugins from this folder and are not affected.
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    if let Some(profile) = out
        .ancestors()
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
        .and_then(Path::parent)
    {
        let to = profile.join("plugins");
        let _ = std::fs::remove_dir_all(&to);
        copy_dir(&root.join("plugins"), &to).expect("copying the plugins beside the app");
        // PDFium (frds Pro's Literature), fetched by scripts/fetch-pdfium.mjs, likewise.
        if root.join("pdfium").is_dir() {
            copy_dir(&root.join("pdfium"), &profile.join("pdfium")).expect("copying PDFium beside the app");
        }
    }
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}
