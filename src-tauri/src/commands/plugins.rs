//! Plugins and the licence for frds Pro.

use crate::*;

/// Where plugins come from, and the plugins found there.
pub(crate) struct PluginState {
    builtin: PathBuf,
    user: PathBuf,
    disabled_file: PathBuf,
    /// The frds Pro licence key, as entered.
    licence_file: PathBuf,
    /// A subscription key's activation on this computer, as Polar last told of it.
    activation_file: PathBuf,
    /// Places on keys that could not be freed at Polar when their key was removed or replaced.
    pending_file: PathBuf,
    pending_lock: std::sync::Mutex<()>,
    found: std::sync::RwLock<Vec<plugins::Plugin>>,
}

impl PluginState {
    /// Plugins shipped in `builtin`, and the user's, their choices and licence under the app's data folder.
    pub(crate) fn new(builtin: PathBuf, data: &Path) -> PluginState {
        PluginState { builtin, user: data.join("plugins"), disabled_file: data.join("plugins-disabled.json"), licence_file: data.join("licence.txt"), activation_file: data.join("licence-activation.json"), pending_file: data.join("licence-deactivate.json"), pending_lock: Default::default(), found: Default::default() }
    }

    fn disabled(&self) -> std::collections::HashSet<String> {
        std::fs::read_to_string(&self.disabled_file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    /// The licence the saved key grants, or why it grants none; None without a key.
    pub(crate) fn licence(&self) -> Option<std::result::Result<licence::Licence, licence::Invalid>> {
        let text = std::fs::read_to_string(&self.licence_file).ok()?;
        if licence::is_signed(&text) {
            return Some(licence::verify(&text, &licence::accepted_keys(), licence::today()));
        }
        let Some(a) = self.activation() else { return Some(Err(licence::Invalid::Malformed)) };
        Some(match polar::standing(&a, polar::now()) {
            Ok(()) => Ok(subscription(&a)),
            Err(polar::Standing::Revoked) => Err(licence::Invalid::Revoked),
            Err(polar::Standing::Unchecked(days)) => Err(licence::Invalid::Unchecked(days)),
            Err(polar::Standing::ClockBehind) => Err(licence::Invalid::ClockBehind),
        })
    }

    fn activation(&self) -> Option<polar::Activation> {
        std::fs::read_to_string(&self.activation_file).ok().and_then(|t| serde_json::from_str(&t).ok())
    }

    fn keep(&self, key: &str, a: Option<&polar::Activation>) -> Result<()> {
        if let Some(dir) = self.licence_file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        match a {
            Some(a) => crate::own::write(&self.activation_file, serde_json::to_string(a).unwrap_or_default())?,
            None => forget(&self.activation_file)?,
        }
        crate::own::write(&self.licence_file, key.trim())?;
        Ok(())
    }

    /// Note the activation alone, as a check found it; unchanged, the file is left as it is.
    fn keep_activation(&self, a: &polar::Activation) -> Result<()> {
        if self.activation().as_ref() != Some(a) {
            crate::own::write(&self.activation_file, serde_json::to_string(a).unwrap_or_default())?;
        }
        Ok(())
    }

    fn pending(&self) -> Vec<polar::Pending> {
        std::fs::read_to_string(&self.pending_file).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
    }

    fn set_pending(&self, pending: &[polar::Pending]) -> Result<()> {
        if pending.is_empty() {
            return forget(&self.pending_file);
        }
        if let Some(dir) = self.pending_file.parent() {
            crate::own::create_dir_all(dir)?;
        }
        crate::own::write(&self.pending_file, serde_json::to_string(pending).unwrap_or_default())?;
        Ok(())
    }

    /// Keep a place that could not be freed, to be freed at the next check.
    fn add_pending(&self, p: polar::Pending) -> Result<()> {
        let _held = self.pending_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut all = self.pending();
        if !all.contains(&p) {
            all.push(p);
        }
        self.set_pending(&all)
    }

    /// Free at Polar the places kept for later; the ones freed are let go. Polar is asked
    /// without the lock held, so a place kept meanwhile stays.
    fn free_pending(&self, base: &str) -> Result<()> {
        let asked = self.pending();
        if asked.is_empty() {
            return Ok(());
        }
        let left = polar::free_pending(base, asked.clone());
        let _held = self.pending_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let all: Vec<_> = self.pending().into_iter().filter(|p| !asked.contains(p) || left.contains(p)).collect();
        self.set_pending(&all)
    }

    /// Free `key`'s place `activation_id` at Polar, or keep it to free later.
    fn free(&self, base: &str, key: &str, activation_id: &str) -> Result<()> {
        match polar::free(base, key, activation_id) {
            Some(p) => self.add_pending(p),
            None => Ok(()),
        }
    }

    pub(crate) fn refresh(&self, app_version: &str) -> Vec<plugins::Plugin> {
        let pro = matches!(self.licence(), Some(Ok(_)));
        let found = plugins::discover(&self.builtin, &self.user, &self.disabled(), app_version, pro);
        *self.found.write().unwrap_or_else(std::sync::PoisonError::into_inner) = found.clone();
        found
    }
}

fn subscription(a: &polar::Activation) -> licence::Licence {
    licence::Licence { id: a.key_id.clone(), name: a.name.clone(), issued: a.issued.clone(), expires: None, subscription: true }
}

fn forget(file: &Path) -> Result<()> {
    match crate::own::remove_file(file) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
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
pub(crate) async fn install_plugin(state: tauri::State<'_, PluginState>, from: PathBuf) -> Result<plugins::Manifest> {
    let user = state.user.clone();
    blocking(move || plugins::install(&from, &user)).await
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
        licence::Invalid::Revoked => t!("error.licence.revoked"),
        licence::Invalid::Unchecked(days) => t!("error.licence.unchecked", days = days),
        licence::Invalid::ClockBehind => t!("error.licence.clock"),
    }
}

fn polar_problem(p: polar::Problem) -> Error {
    Error::Other(match p {
        polar::Problem::Unknown => t!("error.licence.unknown"),
        polar::Problem::NotPermitted => t!("error.licence.notPermitted"),
        polar::Problem::Ended => t!("error.licence.ended"),
        polar::Problem::Offline => t!("error.licence.offline"),
        polar::Problem::Other(detail) => t!("error.licence.polar", detail = detail),
    })
}

#[tauri::command]
pub(crate) fn licence_status(state: tauri::State<'_, PluginState>) -> LicenceStatus {
    match state.licence() {
        None => LicenceStatus { licence: None, problem: None },
        Some(Ok(l)) => LicenceStatus { licence: Some(l), problem: None },
        Some(Err(e)) => LicenceStatus { licence: None, problem: Some(licence_problem(e)) },
    }
}

/// Check a licence key and, if it is good, keep it: a key frds signed is checked here; a
/// subscription's key is activated on this computer with Polar.
#[tauri::command]
pub(crate) async fn set_licence(app: tauri::AppHandle, key: String) -> Result<licence::Licence> {
    let key = key.trim().to_string();
    // A subscription's key this one takes the place of: its place at Polar is freed once the new one is kept.
    let replaced = {
        let state = app.state::<PluginState>();
        std::fs::read_to_string(&state.licence_file).ok().map(|k| k.trim().to_string()).filter(|k| *k != key && !licence::is_signed(k)).zip(state.activation())
    };
    // Not freed (offline, say): kept, and freed at a later check.
    let free_replaced = || async {
        if let Some((old, a)) = replaced.clone() {
            let app = app.clone();
            let _ = crate::blocking(move || app.state::<PluginState>().free(&polar::base(), &old, &a.activation_id)).await;
        }
    };
    if licence::is_signed(&key) {
        let l = licence::verify(&key, &licence::accepted_keys(), licence::today()).map_err(|e| Error::Other(licence_problem(e)))?;
        let state = app.state::<PluginState>();
        state.keep(&key, None)?;
        state.refresh(&app.package_info().version.to_string());
        free_replaced().await;
        return Ok(l);
    }
    if !polar::is_key(&key) {
        return Err(Error::Other(licence_problem(licence::Invalid::Malformed)));
    }
    // The same key entered again on this computer (after a renewal, say): its place here is
    // reused when it still holds, and freed before a new one is taken when Polar says it does
    // not. When Polar cannot say, nothing changes and the person is told.
    let state = app.state::<PluginState>();
    let earlier = std::fs::read_to_string(&state.licence_file).ok().filter(|k| k.trim() == key).and(state.activation());
    let k = key.clone();
    let (a, stale) = crate::blocking(move || polar::enter(&polar::base(), &k, earlier, &polar::label(), polar::now()).map_err(polar_problem)).await?;
    let state = app.state::<PluginState>();
    if let Some(p) = stale {
        state.add_pending(p)?;
    }
    state.keep(&key, Some(&a))?;
    state.refresh(&app.package_info().version.to_string());
    free_replaced().await;
    Ok(subscription(&a))
}

/// Ask Polar whether a subscription's key still holds, when a week has passed since it was
/// last asked. True when what frds Pro may do changed.
#[tauri::command]
pub(crate) async fn check_licence(app: tauri::AppHandle) -> Result<bool> {
    // Places on keys removed or replaced while offline: freed now, if Polar can be reached.
    let freeing = app.clone();
    let _ = crate::blocking(move || freeing.state::<PluginState>().free_pending(&polar::base())).await;
    let state = app.state::<PluginState>();
    let Ok(key) = std::fs::read_to_string(&state.licence_file) else { return Ok(false) };
    let Some(mut a) = state.activation().filter(|a| !licence::is_signed(&key) && polar::due(a, polar::now())) else { return Ok(false) };
    let before = matches!(state.licence(), Some(Ok(_)));
    let asked = key.clone();
    let a = crate::blocking(move || {
        // Offline or Polar unwell: kept as it was, to be asked again next time.
        let _ = polar::validate(&polar::base(), &key, &mut a, polar::now());
        Ok(a)
    })
    .await?;
    let state = app.state::<PluginState>();
    // The key removed or changed while Polar was asked: what was heard is about a key no longer here.
    let now_key = std::fs::read_to_string(&state.licence_file).unwrap_or_default();
    if now_key.trim() != asked.trim() || state.activation().map(|x| x.activation_id) != Some(a.activation_id.clone()) {
        return Ok(false);
    }
    state.keep_activation(&a)?;
    let after = matches!(state.licence(), Some(Ok(_)));
    if before != after {
        state.refresh(&app.package_info().version.to_string());
    }
    Ok(before != after)
}

/// Remove the key from this computer: a subscription's key also frees its place at Polar.
#[tauri::command]
pub(crate) async fn remove_licence(app: tauri::AppHandle) -> Result<()> {
    let state = app.state::<PluginState>();
    let key = std::fs::read_to_string(&state.licence_file).unwrap_or_default();
    // Not freed (offline, say): kept, and freed at a later check; the key goes from here all the same.
    if let Some(a) = state.activation().filter(|_| !licence::is_signed(&key)) {
        let freeing = app.clone();
        let _ = crate::blocking(move || freeing.state::<PluginState>().free(&polar::base(), &key, &a.activation_id)).await;
    }
    let state = app.state::<PluginState>();
    forget(&state.activation_file)?;
    forget(&state.licence_file)?;
    state.refresh(&app.package_info().version.to_string());
    Ok(())
}

/// Open the page where frds Pro is bought, or the one where a subscription is managed.
#[tauri::command]
pub(crate) fn open_pro_page(manage: bool) -> Result<()> {
    crate::files::open_web(if manage { polar::PORTAL } else { polar::CHECKOUT })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_not_freed_are_kept_and_let_go_once_freed() {
        let dir = tempfile::tempdir().unwrap();
        let state = PluginState::new(dir.path().join("builtin"), dir.path());
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let offline = format!("http://{closed}");
        // Removed offline: the place is kept, next to the activation.
        state.free(&offline, "FRDS-K1", "act-1").unwrap();
        state.free(&offline, "FRDS-K1", "act-1").unwrap();
        state.free(&offline, "FRDS-K2", "act-2").unwrap();
        let both = vec![polar::Pending { key: "FRDS-K1".into(), activation_id: "act-1".into() }, polar::Pending { key: "FRDS-K2".into(), activation_id: "act-2".into() }];
        assert_eq!(state.pending(), both, "once each");
        assert!(dir.path().join("licence-deactivate.json").exists());
        // Still offline at the next check: still kept.
        state.free_pending(&offline).unwrap();
        assert_eq!(state.pending(), both);
        // Polar reached: freed, and the record goes.
        let (base, seen) = polar::tests::fake(vec![("/deactivate", 204, "")]);
        state.free_pending(&base).unwrap();
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert_eq!(state.pending(), vec![]);
        assert!(!dir.path().join("licence-deactivate.json").exists());
    }

    #[test]
    fn a_check_that_changes_nothing_leaves_the_file_alone() {
        let dir = tempfile::tempdir().unwrap();
        let state = PluginState::new(dir.path().join("builtin"), dir.path());
        let a = polar::Activation { key_id: "k".into(), activation_id: "act-1".into(), checked: 100, ..Default::default() };
        state.keep("FRDS-K1", Some(&a)).unwrap();
        let file = dir.path().join("licence-activation.json");
        let at = std::fs::metadata(&file).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(50));
        state.keep_activation(&a).unwrap();
        assert_eq!(std::fs::metadata(&file).unwrap().modified().unwrap(), at);
        let b = polar::Activation { checked: 200, ..a };
        state.keep_activation(&b).unwrap();
        assert_eq!(state.activation(), Some(b));
    }
}
