//! frds Pro's Measures: which of the open project's datasets come from a
//! database the measures are built from, and the columns each has. The
//! measures themselves, and the code for them, are the plugin's
//! (`pro/plugins/measures`, from the entries in `pro/measures`). Only the
//! index is read: no dataset is opened.

use std::path::PathBuf;

use frds_pro_literature::datasets::{identify, Identity};
use serde::Serialize;

use crate::commands::data::licensed;
use crate::commands::plugins::PluginState;
use crate::error::Result;
use crate::store::DatasetColumns;
use crate::{blocking, AppState};

/// A dataset as Measures sees it: where it is, what it has and where it comes from.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct MeasureData {
    pub path: String,
    pub name: String,
    pub format: String,
    pub columns: Vec<String>,
    /// The databases it comes from, strongest first; empty when none is known.
    pub identities: Vec<Identity>,
}

fn seen(d: DatasetColumns) -> MeasureData {
    let identities = identify(&d.path, &d.columns);
    MeasureData { path: d.path, name: d.name, format: d.format, columns: d.columns, identities }
}

/// The datasets that come from a known database, of all those given.
pub(crate) fn known(all: Vec<DatasetColumns>) -> Vec<MeasureData> {
    all.into_iter().map(seen).filter(|d| !d.identities.is_empty()).collect()
}

/// The open project's datasets that come from a known database, with their columns (frds Pro).
#[tauri::command]
pub(crate) async fn pro_measures_datasets(state: AppState<'_>, plugins: tauri::State<'_, PluginState>) -> Result<Vec<MeasureData>> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || Ok(known(s.index.dataset_columns(&s.indexer.scope())?))).await
}

/// One dataset, as indexed, and the databases it comes from (frds Pro).
#[tauri::command]
pub(crate) async fn pro_measures_dataset(state: AppState<'_>, plugins: tauri::State<'_, PluginState>, path: PathBuf) -> Result<MeasureData> {
    licensed(&plugins)?;
    let s = state.inner().clone();
    blocking(move || {
        let text = path.to_string_lossy().into_owned();
        let (format, columns) = s.index.dataset(&path)?.map(|(m, _)| (m.format, m.variables.into_iter().map(|v| v.name).collect())).unwrap_or_default();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(seen(DatasetColumns { path: text, name, format, columns }))
    })
    .await
}

/// Open a paper's page at doi.org in the system's browser (frds Pro). Only a DOI is taken.
#[tauri::command]
pub(crate) fn pro_measures_open_doi(plugins: tauri::State<'_, PluginState>, doi: String) -> Result<()> {
    licensed(&plugins)?;
    crate::files::open_doi(&doi)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(path: &str, columns: &[&str]) -> DatasetColumns {
        DatasetColumns { path: path.into(), name: path.rsplit('/').next().unwrap().into(), format: "dta".into(), columns: columns.iter().map(|c| c.to_string()).collect() }
    }

    #[test]
    fn only_datasets_from_a_known_database_are_listed() {
        let got = known(vec![
            data("p/raw/funda.dta", &["gvkey", "fyear", "at", "dltt", "dlc", "ceq"]),
            data("p/out/table1.csv", &["coef", "se"]),
            data("p/build/panel.parquet", &["GVKEY", "FYEAR", "AT"]),
        ]);
        let names: Vec<_> = got.iter().map(|d| (d.name.as_str(), d.identities[0].database.as_str())).collect();
        assert_eq!(names, [("funda.dta", "compustat"), ("panel.parquet", "compustat")]);
        // The columns keep the case the file has, for the code written for it.
        assert_eq!(got[1].columns, ["GVKEY", "FYEAR", "AT"]);
    }
}
