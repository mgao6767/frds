//! Feather (Arrow IPC) files, as written by pandas, R's arrow and polars.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use arrow_ipc::reader::FileReader;
use arrow_schema::{DataType, TimeUnit};

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::t;
use crate::rows::{ColType, Sink};

fn open(path: &Path) -> Result<FileReader<BufReader<File>>> {
    FileReader::try_new(BufReader::new(File::open(path)?), None)
        .map_err(|e| Error::Other(t!("error.unreadableFormat", format = "Feather", error = e)))
}

fn kind_of(t: &DataType) -> ColType {
    use DataType::*;
    match t {
        Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 => ColType::Int,
        UInt64 | Float16 | Float32 | Float64 | Decimal128(_, _) | Decimal256(_, _) => ColType::Float,
        Date32 | Date64 => ColType::Date,
        Timestamp(_, _) => ColType::Timestamp,
        Boolean => ColType::Bool,
        _ => ColType::Text,
    }
}

fn target(kind: ColType) -> DataType {
    match kind {
        ColType::Int => DataType::Int64,
        ColType::Float => DataType::Float64,
        ColType::Date => DataType::Date32,
        ColType::Timestamp => DataType::Timestamp(TimeUnit::Microsecond, None),
        ColType::Text => DataType::Utf8,
        ColType::Bool => DataType::Boolean,
    }
}

pub fn read(path: &Path) -> Result<DataMeta> {
    let schema = open(path)?.schema();
    let variables = schema
        .fields()
        .iter()
        .map(|f| Variable { name: f.name().clone(), label: None, dtype: f.data_type().to_string() })
        .collect();
    Ok(DataMeta { format: "Feather".into(), rows: None, label: None, variables })
}

/// Read every row into `sink`.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let reader = open(path)?;
    let schema = reader.schema();
    let kinds: Vec<ColType> = schema.fields().iter().map(|f| kind_of(f.data_type())).collect();
    let columns: Vec<(String, ColType)> = schema.fields().iter().map(|f| f.name().clone()).zip(kinds.iter().copied()).collect();
    sink.columns(&columns)?;
    for batch in reader {
        let batch = batch.map_err(|e| Error::Other(t!("error.unreadableFormat", format = "Feather", error = e)))?;
        // Bring every column to one of the few types rows are made of;
        // categoricals (dictionaries) become text.
        let cols: Vec<_> = batch
            .columns()
            .iter()
            .zip(&kinds)
            .map(|(c, k)| arrow_cast::cast(c, &target(*k)).map_err(|e| Error::Other(e.to_string())))
            .collect::<Result<_>>()?;
        // Already columns: they go to the table as they are.
        sink.batch(cols)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::rows::{Collect, Value};

    #[test]
    fn reads_pandas_feather_files() {
        for f in ["prices.feather", "prices_zstd.feather", "prices_plain.feather"] {
            let m = read(&fixture(f)).unwrap();
            let names: Vec<_> = m.variables.iter().map(|v| v.name.as_str()).collect();
            assert_eq!(names, ["permno", "date", "ret", "ticker"], "{f}");
            let mut c = Collect::default();
            rows(&fixture(f), &mut c).unwrap();
            let kinds: Vec<_> = c.columns.iter().map(|c| c.1).collect();
            assert_eq!(kinds, [ColType::Int, ColType::Timestamp, ColType::Float, ColType::Text], "{f}");
            assert_eq!(c.rows.len(), 3, "{f}");
            assert_eq!(
                c.rows[1],
                [Value::Int(10001), Value::Timestamp(1_580_428_800_000_000), Value::Null, Value::Text("GE".into())],
                "{f}"
            );
        }
    }
}
