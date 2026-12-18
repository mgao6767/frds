//! frds Pro's Databases: the commands its page calls. Each is refused without a licence key.

use super::data::licensed;
use crate::remote::{Listed, Ran, Remote};
use crate::*;
use frds_pro_connect::catalog::{Found, Schema, Summary, Table};
use frds_pro_connect::{Column, Server};

type RemoteState<'a> = tauri::State<'a, Arc<Remote>>;

async fn run<T: Send + 'static>(plugins: &PluginState, f: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    licensed(plugins)?;
    blocking(f).await
}

#[tauri::command]
pub(crate) async fn pro_db_servers(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>) -> Result<Vec<Listed>> {
    let r = remote.inner().clone();
    run(&plugins, move || Ok(r.list())).await
}

/// A server added or changed, with its password when one is given (kept in the keychain).
#[tauri::command]
pub(crate) async fn pro_db_save(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, server: Server, password: Option<String>) -> Result<Server> {
    let r = remote.inner().clone();
    run(&plugins, move || r.save(server, password.as_deref())).await
}

#[tauri::command]
pub(crate) async fn pro_db_remove(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, id: String) -> Result<()> {
    let r = remote.inner().clone();
    run(&plugins, move || r.remove(&id)).await
}

/// Whether a server, as the form has it, can be signed in to: its version.
#[tauri::command]
pub(crate) async fn pro_db_test(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, server: Server, password: Option<String>) -> Result<String> {
    let r = remote.inner().clone();
    run(&plugins, move || r.test(&server, password.as_deref())).await
}

/// The tab connected to the server (`token`: the tab asking); its tables read when they never were.
#[tauri::command]
pub(crate) async fn pro_db_connect(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, token: String, id: String) -> Result<Summary> {
    let r = remote.inner().clone();
    run(&plugins, move || r.connect(&token, &id)).await
}

/// The tab's connection closed, what it was doing stopped; its results kept, unlike `pro_db_close`.
#[tauri::command]
pub(crate) async fn pro_db_disconnect(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, token: String) -> Result<()> {
    let r = remote.inner().clone();
    run(&plugins, move || {
        r.disconnect(&token);
        Ok(())
    })
    .await
}

/// The server's tables read again (`token`: the tab asking).
#[tauri::command]
pub(crate) async fn pro_db_refresh(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, token: String, id: String) -> Result<Summary> {
    let r = remote.inner().clone();
    run(&plugins, move || r.refresh(&token, &id)).await
}

#[tauri::command]
pub(crate) async fn pro_db_schemas(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, id: String) -> Result<Vec<Schema>> {
    let r = remote.inner().clone();
    run(&plugins, move || r.schemas(&id)).await
}

#[tauri::command]
pub(crate) async fn pro_db_tables(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, id: String, schema: String) -> Result<Vec<Table>> {
    let r = remote.inner().clone();
    run(&plugins, move || r.tables(&id, &schema)).await
}

#[tauri::command]
pub(crate) async fn pro_db_columns(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, id: String, schema: String, table: String) -> Result<(Option<Table>, Vec<Column>)> {
    let r = remote.inner().clone();
    run(&plugins, move || r.columns(&id, &schema, &table)).await
}

/// Tables and columns found in the list kept here, apart; `limit` asks for more of each than at first.
#[tauri::command]
pub(crate) async fn pro_db_search(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, id: String, words: String, limit: Option<usize>) -> Result<Found> {
    let r = remote.inner().clone();
    run(&plugins, move || r.search(&id, &words, limit)).await
}

/// A query run on the server (`token`: the tab asking), its rows kept as a dataset.
#[tauri::command]
pub(crate) async fn pro_db_run(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, token: String, id: String, sql: String) -> Result<Ran> {
    let r = remote.inner().clone();
    run(&plugins, move || r.run(&token, &id, &sql)).await
}

#[tauri::command]
pub(crate) async fn pro_db_rows(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, result: u64, from: usize, to: usize) -> Result<Vec<Vec<Option<String>>>> {
    let r = remote.inner().clone();
    run(&plugins, move || r.rows(result, from, to)).await
}

/// A result saved as a new file (Parquet, or CSV when `csv`) in a folder the person picks; none if they
/// picked none.
#[tauri::command]
pub(crate) async fn pro_db_export(app: tauri::AppHandle, plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, result: u64, name: String, csv: bool) -> Result<Option<PathBuf>> {
    let r = remote.inner().clone();
    run(&plugins, move || {
        let Some(folder) = crate::own::pick_folder(&app, &t!("database.saveWhere")) else { return Ok(None) };
        r.export(result, &folder, &name, csv).map(Some)
    })
    .await
}

/// A result to open as a dataset: where it is, kept from now until frds closes.
#[tauri::command]
pub(crate) async fn pro_db_open(plugins: tauri::State<'_, PluginState>, remote: RemoteState<'_>, result: u64) -> Result<PathBuf> {
    let r = remote.inner().clone();
    run(&plugins, move || r.open_result(result)).await
}

/// How much of the query a tab is running has arrived, in bytes.
#[tauri::command]
pub(crate) fn pro_db_progress(remote: RemoteState<'_>, token: String) -> u64 {
    remote.progress(&token)
}

/// Stop what a tab asked of its server.
#[tauri::command]
pub(crate) async fn pro_db_stop(remote: RemoteState<'_>, token: String) -> Result<()> {
    let r = remote.inner().clone();
    blocking(move || {
        r.stop(&token);
        Ok(())
    })
    .await
}

/// A tab closed: its connection closed and its results let go.
#[tauri::command]
pub(crate) async fn pro_db_close(remote: RemoteState<'_>, token: String) -> Result<()> {
    let r = remote.inner().clone();
    blocking(move || {
        r.close(&token);
        Ok(())
    })
    .await
}

/// A result the page no longer shows, let go.
#[tauri::command]
pub(crate) async fn pro_db_forget(remote: RemoteState<'_>, result: u64) -> Result<()> {
    let r = remote.inner().clone();
    blocking(move || {
        r.forget(result);
        Ok(())
    })
    .await
}
