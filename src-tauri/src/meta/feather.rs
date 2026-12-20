//! Feather (Arrow IPC) files, as written by pandas, R's arrow and polars.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Mutex;

use arrow_ipc::reader::FileReader;
use arrow_schema::{DataType, TimeUnit};

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::t;
use crate::rows::{value_at, ColType, Sink};
use crate::window::{bytes_at, Page, Paged, Window};

fn open(path: &Path) -> Result<FileReader<BufReader<File>>> {
    // Arrow sets aside memory for each batch at the size the footer gives: a damaged footer is refused first.
    batch_rows(path)?;
    let file = File::open(path)?;
    guarded(|| FileReader::try_new(BufReader::new(file), None).map_err(bad))
}

/// Arrow stops with a panic on some damaged metadata (a type it does not
/// know, a buffer outside the data) where it could have said so: here that
/// is an error like any other unreadable file.
fn guarded<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| Err(bad("the file is damaged")))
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

/// A column as the kind it is shown as. Nested columns (structs, lists, maps), which cannot be cast to text,
/// are written out as Arrow writes them, `{x: 1}` and `[1, 2]`.
fn as_kind(c: &arrow_array::ArrayRef, kind: ColType) -> std::result::Result<arrow_array::ArrayRef, arrow_schema::ArrowError> {
    if kind == ColType::Text && !arrow_cast::can_cast_types(c.data_type(), &DataType::Utf8) {
        let f = arrow_cast::display::ArrayFormatter::try_new(c.as_ref(), &arrow_cast::display::FormatOptions::default())?;
        let text: arrow_array::StringArray = (0..c.len()).map(|i| c.is_valid(i).then(|| f.value(i).to_string())).collect();
        return Ok(std::sync::Arc::new(text));
    }
    arrow_cast::cast(c, &target(kind))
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

fn bad(e: impl std::fmt::Display) -> Error {
    Error::Other(t!("error.unreadableFormat", format = "Feather", error = e))
}

/// The number of rows in each record batch, from the batches' metadata
/// without their data.
fn batch_rows(path: &Path) -> Result<Vec<u64>> {
    let f = File::open(path)?;
    let size = f.metadata()?.len();
    let tail = bytes_at(&f, size.checked_sub(10).ok_or_else(|| bad("too short"))?, 10)?;
    if &tail[4..] != b"ARROW1" {
        return Err(bad("missing footer"));
    }
    let len = i32::from_le_bytes(tail[..4].try_into().unwrap()) as u64;
    let footer = bytes_at(&f, size.checked_sub(10 + len).ok_or_else(|| bad("bad footer"))?, len as usize)?;
    let footer = arrow_ipc::root_as_footer(&footer).map_err(bad)?;
    // Every block, of batches and of dictionaries, lies within the file.
    let inside = |b: &arrow_ipc::Block| {
        let (o, m, n) = (b.offset(), i64::from(b.metaDataLength()), b.bodyLength());
        o >= 0 && m >= 0 && n >= 0 && o.checked_add(m).and_then(|x| x.checked_add(n)).is_some_and(|end| end as u64 <= size)
    };
    if !footer.recordBatches().iter().flatten().chain(footer.dictionaries().iter().flatten()).all(inside) {
        return Err(bad("bad footer"));
    }
    // A compressed buffer starts with its size uncompressed, and Arrow sets aside that much
    // memory before reading it: a size no computer could hold is a damaged file.
    let most = {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        (system.total_memory() / 2).max(1 << 30)
    };
    let mut out = Vec::new();
    let batches = footer.recordBatches().into_iter().flatten().map(|b| (b, true));
    let dictionaries = footer.dictionaries().into_iter().flatten().map(|b| (b, false));
    for (block, is_batch) in batches.chain(dictionaries) {
        let meta = bytes_at(&f, block.offset() as u64, block.metaDataLength() as usize)?;
        // A message starts with 0xFFFFFFFF and its length, or in older
        // files with the length alone.
        let skip = if meta.starts_with(&[0xFF; 4]) { 8 } else { 4 };
        let message = arrow_ipc::root_as_message(meta.get(skip..).ok_or_else(|| bad("bad batch"))?).map_err(bad)?;
        let batch = match (is_batch, message.header_as_record_batch(), message.header_as_dictionary_batch()) {
            (true, Some(b), _) => b,
            (false, _, Some(d)) => d.data().ok_or_else(|| bad("bad dictionary"))?,
            _ => return Err(bad("bad batch")),
        };
        if batch.compression().is_some() {
            let body = block.offset() as u64 + block.metaDataLength() as u64;
            for buf in batch.buffers().into_iter().flatten() {
                if buf.offset() < 0 || buf.length() < 0 || buf.offset().saturating_add(buf.length()) > block.bodyLength() {
                    return Err(bad("bad buffer"));
                }
                if buf.length() >= 8 {
                    let head = bytes_at(&f, body + buf.offset() as u64, 8)?;
                    let size = i64::from_le_bytes(head.try_into().map_err(|_| bad("bad buffer"))?);
                    // -1: stored uncompressed.
                    if size < -1 || size as u64 > most && size != -1 {
                        return Err(bad("bad buffer"));
                    }
                }
            }
        }
        if is_batch {
            out.push(batch.length().max(0) as u64);
        }
    }
    Ok(out)
}

/// The file in about `n` ranges of record batches, to read at once on
/// different threads; `None` for one part.
pub fn parts(path: &Path, n: usize) -> Result<Option<Vec<crate::profile::Part>>> {
    use crate::profile::{split, Part};
    let batches = batch_rows(path)?.len() as u64;
    if batches < 2 {
        return Ok(None);
    }
    let reader = open(path)?;
    let schema = reader.schema();
    let kinds: std::sync::Arc<Vec<ColType>> = std::sync::Arc::new(schema.fields().iter().map(|f| kind_of(f.data_type())).collect());
    let columns: std::sync::Arc<Vec<(String, ColType)>> =
        std::sync::Arc::new(schema.fields().iter().map(|f| f.name().clone()).zip(kinds.iter().copied()).collect());
    let p = path.to_path_buf();
    let parts = split(batches, n)
        .into_iter()
        .map(|(from, count)| {
            let (kinds, columns, p) = (kinds.clone(), columns.clone(), p.clone());
            Box::new(move |sink: &mut dyn Sink| {
                sink.columns(&columns)?;
                let mut reader = open(&p)?;
                for b in from..from + count {
                    let cols: Vec<_> = guarded(|| {
                        reader.set_index(b as usize).map_err(bad)?;
                        let batch = reader.next().ok_or_else(|| bad("missing batch"))?.map_err(bad)?;
                        batch.columns().iter().zip(kinds.iter()).map(|(c, k)| as_kind(c, *k).map_err(bad)).collect::<Result<_>>()
                    })?;
                    sink.batch(cols)?;
                }
                Ok(())
            }) as Part
        })
        .collect();
    Ok(Some(parts))
}

/// Record batches are read whole, the one a page falls in found from the
/// row counts in the batches' metadata.
pub struct FeatherWindow {
    reader: Mutex<FileReader<BufReader<File>>>,
    kinds: Vec<ColType>,
    /// The first row of each batch, and the total at the end.
    starts: Vec<u64>,
}

/// The columns and rows of a file, to read a page at a time.
pub fn window(path: &Path) -> Result<Paged> {
    let reader = open(path)?;
    let schema = reader.schema();
    let kinds: Vec<ColType> = schema.fields().iter().map(|f| kind_of(f.data_type())).collect();
    let columns = schema.fields().iter().map(|f| f.name().clone()).zip(kinds.iter().copied()).collect();
    let mut starts = vec![0];
    for n in batch_rows(path)? {
        starts.push(starts.last().unwrap() + n);
    }
    let rows = *starts.last().unwrap();
    Ok(Paged { columns, rows: Some(rows), window: Box::new(FeatherWindow { reader: Mutex::new(reader), kinds, starts }) })
}

impl Window for FeatherWindow {
    fn rows(&self, offset: u64, limit: u64) -> Result<Page> {
        guarded(|| self.page(offset, limit))
    }

    fn count(&self) -> Option<u64> {
        self.starts.last().copied()
    }
}

impl FeatherWindow {
    fn page(&self, offset: u64, limit: u64) -> Result<Page> {
        let total = *self.starts.last().unwrap();
        let end = (offset + limit).min(total);
        let mut out = Vec::new();
        let mut reader = self.reader.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut at = offset;
        while at < end {
            let b = self.starts.partition_point(|&s| s <= at) - 1;
            reader.set_index(b).map_err(bad)?;
            let batch = reader.next().ok_or_else(|| bad("missing batch"))?.map_err(bad)?;
            let from = (at - self.starts[b]) as usize;
            let n = ((end - at) as usize).min(batch.num_rows() - from);
            let cols: Vec<_> = batch
                .columns()
                .iter()
                .zip(&self.kinds)
                .map(|(c, k)| as_kind(&c.slice(from, n), *k).map_err(bad))
                .collect::<Result<_>>()?;
            for i in 0..n {
                out.push(cols.iter().map(|c| crate::window::text(&value_at(c, i))).collect());
            }
            at += n.max(1) as u64;
        }
        Ok(out)
    }
}

/// Read every row into `sink`.
pub fn rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    let mut reader = open(path)?;
    let schema = reader.schema();
    let kinds: Vec<ColType> = schema.fields().iter().map(|f| kind_of(f.data_type())).collect();
    let columns: Vec<(String, ColType)> = schema.fields().iter().map(|f| f.name().clone()).zip(kinds.iter().copied()).collect();
    sink.columns(&columns)?;
    while let Some(cols) = guarded(|| {
        let Some(batch) = reader.next() else { return Ok(None) };
        let batch = batch.map_err(bad)?;
        // Bring every column to one of the few types rows are made of;
        // categoricals (dictionaries) become text.
        batch.columns().iter().zip(&kinds).map(|(c, k)| as_kind(c, *k).map_err(|e| Error::Other(e.to_string()))).collect::<Result<Vec<_>>>().map(Some)
    })? {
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
    fn nested_columns_are_shown_as_text() {
        use arrow_array::{builder::{Int64Builder, ListBuilder}, RecordBatch, StructArray, Int64Array};
        use std::sync::Arc;
        let s = StructArray::from(vec![(Arc::new(arrow_schema::Field::new("x", DataType::Int64, true)), Arc::new(Int64Array::from(vec![1, 2])) as arrow_array::ArrayRef)]);
        let mut l = ListBuilder::new(Int64Builder::new());
        l.values().append_value(7);
        l.append(true);
        l.append(false);
        let batch = RecordBatch::try_from_iter([("s", Arc::new(s) as arrow_array::ArrayRef), ("l", Arc::new(l.finish()) as arrow_array::ArrayRef)]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested.feather");
        let mut w = arrow_ipc::writer::FileWriter::try_new(File::create(&path).unwrap(), &batch.schema()).unwrap();
        w.write(&batch).unwrap();
        w.finish().unwrap();
        let mut c = Collect::default();
        rows(&path, &mut c).unwrap();
        assert_eq!(c.rows[0], [Value::Text("{x: 1}".into()), Value::Text("[7]".into())]);
        assert_eq!(c.rows[1][1], Value::Null);
    }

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
