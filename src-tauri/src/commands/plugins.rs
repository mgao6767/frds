//! Plugins and the licence for frds Pro.

use crate::*;

/// Where plugins come from, and the plugins found there.
pub(crate) struct PluginState {
    builtin: PathBuf,
    user: PathBuf,
    disabled_file: PathBuf,
    /// The frds Pro licence key, as entered.
    licence_file: PathBuf,
    found: std::sync::RwLock<Vec<plugins::Plugin>>,
}

impl PluginState {
    /// Plugins shipped in `builtin`, and the user's, their choices and licence under the app's data folder.
    pub(crate) fn new(builtin: PathBuf, data: &Path) -> PluginState {
        PluginState { builtin, user: data.join("plugins"), disabled_file: data.join("plugins-disabled.json"), licence_file: data.join("licence.txt"), found: Default::default() }
    }

    fn disabled(&self) -> std::collections::HashSet<String> {
        std::fs::read_to_string(&self.disabled_file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    /// The licence the saved key grants, or why it grants none; None without a key.
    pub(crate) fn licence(&self) -> Option<std::result::Result<licence::Licence, licence::Invalid>> {
        let text = std::fs::read_to_string(&self.licence_file).ok()?;
        Some(licence::verify(&text, &licence::accepted_keys(), licence::today()))
    }

    pub(crate) fn refresh(&self, app_version: &str) -> Vec<plugins::Plugin> {
        let pro = matches!(self.licence(), Some(Ok(_)));
        let found = plugins::discover(&self.builtin, &self.user, &self.disabled(), app_version, pro);
        *self.found.write().unwrap_or_else(std::sync::PoisonError::into_inner) = found.clone();
        found
    }
}

#[tauri::command]
pub(crate) fn list_plugins(app: tauri::AppHandle, state: tauri::State<'_, PluginState>) -> Vec<plugins::Plugin> {
    state.refresh(&app.package_info().version.to_string())
}

#[tauri::command]
pub(crate) fn set_plugin_enabled(state: tauri::State<'_, PluginState>, id: String, enabled: bool) -> Result<()> {
    let mut disabled = state.disabled();
    if enabled {
        disabled.remove(&id);
    } else {
        disabled.insert(id);
    }
    if let Some(dir) = state.disabled_file.parent() {
        crate::own::create_dir_all(dir)?;
    }
    crate::own::write(&state.disabled_file, serde_json::to_string(&disabled).unwrap_or_default())?;
    Ok(())
}

#[tauri::command]
pub(crate) fn install_plugin(state: tauri::State<'_, PluginState>, from: PathBuf) -> Result<plugins::Manifest> {
    plugins::install(&from, &state.user)
}

#[tauri::command]
pub(crate) fn uninstall_plugin(state: tauri::State<'_, PluginState>, id: String) -> Result<()> {
    plugins::uninstall(&id, &state.user)
}

/// The frds Pro licence, as Settings shows it.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LicenceStatus {
    licence: Option<licence::Licence>,
    /// Why the saved key grants no licence.
    problem: Option<String>,
}

pub(crate) fn licence_problem(e: licence::Invalid) -> String {
    match e {
        licence::Invalid::Malformed => t!("error.licence.malformed"),
        licence::Invalid::Signature => t!("error.licence.signature"),
        licence::Invalid::Expired(date) => t!("error.licence.expired", date = date),
    }
}

#[tauri::command]
pub(crate) fn licence_status(state: tauri::State<'_, PluginState>) -> LicenceStatus {
    match state.licence() {
        None => LicenceStatus { licence: None, problem: None },
        Some(Ok(l)) => LicenceStatus { licence: Some(l), problem: None },
        Some(Err(e)) => LicenceStatus { licence: None, problem: Some(licence_problem(e)) },
    }
}

/// Check a licence key and, if it is good, keep it.
#[tauri::command]
pub(crate) fn set_licence(app: tauri::AppHandle, state: tauri::State<'_, PluginState>, key: String) -> Result<licence::Licence> {
    let l = licence::verify(&key, &licence::accepted_keys(), licence::today()).map_err(|e| Error::Other(licence_problem(e)))?;
    if let Some(dir) = state.licence_file.parent() {
        crate::own::create_dir_all(dir)?;
    }
    crate::own::write(&state.licence_file, key.trim())?;
    state.refresh(&app.package_info().version.to_string());
    Ok(l)
}

#[tauri::command]
pub(crate) fn remove_licence(app: tauri::AppHandle, state: tauri::State<'_, PluginState>) -> Result<()> {
    match crate::own::remove_file(&state.licence_file) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    state.refresh(&app.package_info().version.to_string());
    Ok(())
}

/// The folder user plugins go in, to show people where to put them.
#[tauri::command]
pub(crate) fn plugin_folder(state: tauri::State<'_, PluginState>) -> String {
    state.user.to_string_lossy().into_owned()
}

/// Serve plugin files at frds-plugin://localhost/<id>/<path>.
pub(crate) fn serve_plugin(app: &tauri::AppHandle, request: &tauri::http::Request<Vec<u8>>) -> tauri::http::Response<Vec<u8>> {
    let state = app.state::<PluginState>();
    let found = state.found.read().unwrap_or_else(std::sync::PoisonError::into_inner);
    let response = tauri::http::Response::builder().header("Access-Control-Allow-Origin", "*");
    match plugins::resolve(&found, request.uri().path()).and_then(|f| std::fs::read(&f).ok().map(|b| (f, b))) {
        Some((file, bytes)) => response.header("Content-Type", plugins::mime_of(&file)).body(bytes).unwrap_or_default(),
        None => response.status(404).body(Vec::new()).unwrap_or_default(),
    }
}
