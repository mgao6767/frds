//! Feather (Arrow IPC) files, as written by pandas, R's arrow and polars:
//! the file format, and the stream format (`.arrows`, or R's
//! `write_ipc_stream` and pyarrow's `new_stream` under any of the names),
//! which has no footer and is a run of messages from the start.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_buffer::Buffer;
use arrow_ipc::reader::{FileDecoder, FileReader};
use arrow_ipc::{Block, MetadataVersion};
use arrow_schema::{DataType, SchemaRef, TimeUnit};

use super::{DataMeta, Variable};
use crate::error::{Error, Result};
use crate::t;
use crate::rows::{value_at, ColType, Sink};
use crate::window::{bytes_at, read_at, Page, Paged, Window};

/// A file of either format, its record batches read by number.
enum Source {
    File(FileReader<BufReader<File>>),
    Stream(Stream),
}

/// The file, with the number of rows in each of its record batches.
fn open(path: &Path) -> Result<(Source, Vec<u64>)> {
    let file = File::open(path)?;
    if is_stream(&file)? {
        let stream = Stream::open(file)?;
        let rows = stream.rows.clone();
        return Ok((Source::Stream(stream), rows));
    }
    // Arrow sets aside memory for each batch at the size the footer gives: a damaged footer is refused first.
    let rows = batch_rows(&file)?;
    let reader = guarded(|| FileReader::try_new(BufReader::new(file), None).map_err(bad))?;
    Ok((Source::File(reader), rows))
}

impl Source {
    fn schema(&self) -> SchemaRef {
        match self {
            Source::File(r) => r.schema(),
            Source::Stream(s) => s.schema.clone(),
        }
    }

    /// Record batch `b`, counted from 0.
    fn batch(&mut self, b: usize) -> Result<RecordBatch> {
        match self {
            Source::File(r) => {
                r.set_index(b).map_err(bad)?;
                r.next().ok_or_else(|| bad("missing batch"))?.map_err(bad)
            }
            Source::Stream(s) => s.batch(b),
        }
    }
}

/// A stream starts with the marker of a message; a file with `ARROW1`.
fn is_stream(f: &File) -> Result<bool> {
    let mut head = [0; 4];
    Ok(read_at(f, 0, &mut head)? == 4 && head == [0xFF; 4])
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
    let file = File::open(path)?;
    // A stream's columns are in its first message: nothing after it is read.
    let schema = if is_stream(&file)? { stream_schema(&file, file.metadata()?.len())?.0 } else { open(path)?.0.schema() };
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

/// The most memory one buffer may ask for: half the computer's, and at least 1 GB.
fn most_memory() -> u64 {
    let mut system = sysinfo::System::new();
    system.refresh_memory();
    (system.total_memory() / 2).max(1 << 30)
}

/// A compressed buffer starts with its size uncompressed, and Arrow sets aside that much
/// memory before reading it: a size no computer could hold is a damaged file. `body` is
/// where the batch's data starts in the file.
fn check_buffers(f: &File, batch: arrow_ipc::RecordBatch<'_>, body: u64, body_len: i64, most: u64) -> Result<()> {
    if batch.compression().is_none() {
        return Ok(());
    }
    for buf in batch.buffers().into_iter().flatten() {
        if buf.offset() < 0 || buf.length() < 0 || buf.offset().saturating_add(buf.length()) > body_len {
            return Err(bad("bad buffer"));
        }
        if buf.length() >= 8 {
            let head = bytes_at(f, body + buf.offset() as u64, 8)?;
            let size = i64::from_le_bytes(head.try_into().map_err(|_| bad("bad buffer"))?);
            // -1: stored uncompressed.
            if size < -1 || size as u64 > most && size != -1 {
                return Err(bad("bad buffer"));
            }
        }
    }
    Ok(())
}

/// The number of rows in each record batch, from the batches' metadata
/// without their data.
fn batch_rows(f: &File) -> Result<Vec<u64>> {
    let size = f.metadata()?.len();
    let tail = bytes_at(f, size.checked_sub(10).ok_or_else(|| bad("too short"))?, 10)?;
    if &tail[4..] != b"ARROW1" {
        return Err(bad("missing footer"));
    }
    let len = i32::from_le_bytes(tail[..4].try_into().unwrap()) as u64;
    let footer = bytes_at(f, size.checked_sub(10 + len).ok_or_else(|| bad("bad footer"))?, len as usize)?;
    let footer = arrow_ipc::root_as_footer(&footer).map_err(bad)?;
    // Every block, of batches and of dictionaries, lies within the file.
    let inside = |b: &arrow_ipc::Block| {
        let (o, m, n) = (b.offset(), i64::from(b.metaDataLength()), b.bodyLength());
        o >= 0 && m >= 0 && n >= 0 && o.checked_add(m).and_then(|x| x.checked_add(n)).is_some_and(|end| end as u64 <= size)
    };
    if !footer.recordBatches().iter().flatten().chain(footer.dictionaries().iter().flatten()).all(inside) {
        return Err(bad("bad footer"));
    }
    let most = most_memory();
    let mut out = Vec::new();
    let batches = footer.recordBatches().into_iter().flatten().map(|b| (b, true));
    let dictionaries = footer.dictionaries().into_iter().flatten().map(|b| (b, false));
    for (block, is_batch) in batches.chain(dictionaries) {
        let meta = bytes_at(f, block.offset() as u64, block.metaDataLength() as usize)?;
        // A message starts with 0xFFFFFFFF and its length, or in older
        // files with the length alone.
        let skip = if meta.starts_with(&[0xFF; 4]) { 8 } else { 4 };
        let message = arrow_ipc::root_as_message(meta.get(skip..).ok_or_else(|| bad("bad batch"))?).map_err(bad)?;
        let batch = match (is_batch, message.header_as_record_batch(), message.header_as_dictionary_batch()) {
            (true, Some(b), _) => b,
            (false, _, Some(d)) => d.data().ok_or_else(|| bad("bad dictionary"))?,
            _ => return Err(bad("bad batch")),
        };
        check_buffers(f, batch, block.offset() as u64 + block.metaDataLength() as u64, block.bodyLength(), most)?;
        if is_batch {
            out.push(batch.length().max(0) as u64);
        }
    }
    Ok(out)
}

/// The message of a stream that starts at `at`: the length of its metadata
/// with the eight bytes before it, the metadata, and where its data ends.
/// `None` at the end of the stream, which writers mark with a length of 0
/// or leave at the end of the file.
fn message_at(f: &File, at: u64, size: u64) -> Result<Option<(i32, Vec<u8>, u64)>> {
    if at == size {
        return Ok(None);
    }
    let head = bytes_at(f, at, 8).map_err(|_| bad("cut short"))?;
    if head[..4] != [0xFF; 4] {
        return Err(bad("bad message"));
    }
    let len = i32::from_le_bytes(head[4..].try_into().unwrap());
    if len == 0 {
        return Ok(None);
    }
    let with_head = len.checked_add(8).filter(|_| len > 0).ok_or_else(|| bad("bad message"))?;
    let meta = bytes_at(f, at + 8, len as usize).map_err(|_| bad("cut short"))?;
    let body = arrow_ipc::root_as_message(&meta).map_err(bad)?.bodyLength();
    let end = (at + with_head as u64).checked_add(u64::try_from(body).map_err(|_| bad("bad message"))?);
    let end = end.filter(|&e| e <= size).ok_or_else(|| bad("cut short"))?;
    Ok(Some((with_head, meta, end)))
}

/// The columns of a stream from its first message, the version of Arrow it
/// was written with, and where the next message starts.
fn stream_schema(f: &File, size: u64) -> Result<(SchemaRef, MetadataVersion, u64)> {
    let (_, meta, end) = message_at(f, 0, size)?.ok_or_else(|| bad("no columns"))?;
    let message = arrow_ipc::root_as_message(&meta).map_err(bad)?;
    let schema = message.header_as_schema().ok_or_else(|| bad("no columns"))?;
    let schema = guarded(|| arrow_ipc::convert::try_fb_to_schema(schema).map_err(bad))?;
    Ok((Arc::new(schema), message.version(), end))
}

/// A stream, its messages found once from their metadata so that a batch can
/// be read where it lies, as in the file format.
struct Stream {
    file: File,
    schema: SchemaRef,
    version: MetadataVersion,
    /// The messages after the columns: where each lies, and whether it is a
    /// record batch (or else a dictionary).
    messages: Vec<(Block, bool)>,
    /// The message each record batch is, and its rows.
    batches: Vec<usize>,
    rows: Vec<u64>,
    decoder: FileDecoder,
    /// The dictionaries of the messages before this one are in the decoder;
    /// `None` when it is to be filled afresh.
    read_to: Option<usize>,
}

impl Stream {
    fn open(file: File) -> Result<Stream> {
        let size = file.metadata()?.len();
        let (schema, version, mut at) = stream_schema(&file, size)?;
        let most = most_memory();
        let (mut messages, mut batches, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        while let Some((with_head, meta, end)) = message_at(&file, at, size)? {
            let message = arrow_ipc::root_as_message(&meta).map_err(bad)?;
            let is_batch = message.header_as_record_batch().is_some();
            let batch = match (message.header_as_record_batch(), message.header_as_dictionary_batch()) {
                (Some(b), _) => b,
                (_, Some(d)) => d.data().ok_or_else(|| bad("bad dictionary"))?,
                _ => return Err(bad("bad message")),
            };
            let body = at + with_head as u64;
            check_buffers(&file, batch, body, message.bodyLength(), most)?;
            if is_batch {
                batches.push(messages.len());
                rows.push(batch.length().max(0) as u64);
            }
            messages.push((Block::new(at as i64, with_head, message.bodyLength()), is_batch));
            at = end;
        }
        let decoder = FileDecoder::new(schema.clone(), version);
        Ok(Stream { file, schema, version, messages, batches, rows, decoder, read_to: None })
    }

    /// A message, its metadata and data, from the file.
    fn bytes(&self, block: &Block) -> Result<Buffer> {
        let len = block.metaDataLength() as usize + block.bodyLength() as usize;
        Ok(Buffer::from(bytes_at(&self.file, block.offset() as u64, len)?))
    }

    fn batch(&mut self, b: usize) -> Result<RecordBatch> {
        let m = *self.batches.get(b).ok_or_else(|| bad("missing batch"))?;
        // A stream may replace a dictionary, or add to one, between batches:
        // the decoder holds the dictionaries a reading from the start would
        // hold at this batch, filled afresh when going back past a change.
        let from = match self.read_to {
            Some(r) if !self.messages[m..r.max(m)].iter().any(|&(_, is_batch)| !is_batch) => r.min(m),
            _ => {
                self.decoder = FileDecoder::new(self.schema.clone(), self.version);
                0
            }
        };
        self.read_to = None;
        for i in from..m {
            let (block, is_batch) = self.messages[i];
            if !is_batch {
                let buf = self.bytes(&block)?;
                self.decoder.read_dictionary(&block, &buf).map_err(bad)?;
            }
        }
        self.read_to = Some(m);
        let block = self.messages[m].0;
        let buf = self.bytes(&block)?;
        self.decoder.read_record_batch(&block, &buf).map_err(bad)?.ok_or_else(|| bad("missing batch"))
    }
}

/// The file in about `n` ranges of record batches, to read at once on
/// different threads; `None` for one part.
pub fn parts(path: &Path, n: usize) -> Result<Option<Vec<crate::profile::Part>>> {
    use crate::profile::{split, Part};
    let (source, rows) = open(path)?;
    let batches = rows.len() as u64;
    if batches < 2 {
        return Ok(None);
    }
    let schema = source.schema();
    drop(source);
    let kinds: Arc<Vec<ColType>> = Arc::new(schema.fields().iter().map(|f| kind_of(f.data_type())).collect());
    let columns: Arc<Vec<(String, ColType)>> =
        Arc::new(schema.fields().iter().map(|f| f.name().clone()).zip(kinds.iter().copied()).collect());
    let p = path.to_path_buf();
    let parts = split(batches, n)
        .into_iter()
        .map(|(from, count)| {
            let (kinds, columns, p) = (kinds.clone(), columns.clone(), p.clone());
            Box::new(move |sink: &mut dyn Sink| {
                sink.columns(&columns)?;
                let (mut source, _) = open(&p)?;
                for b in from..from + count {
                    let cols: Vec<_> = guarded(|| {
                        let batch = source.batch(b as usize)?;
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
    reader: Mutex<Source>,
    kinds: Vec<ColType>,
    /// The first row of each batch, and the total at the end.
    starts: Vec<u64>,
}

/// The columns and rows of a file, to read a page at a time.
pub fn window(path: &Path) -> Result<Paged> {
    let (reader, rows) = open(path)?;
    let schema = reader.schema();
    let kinds: Vec<ColType> = schema.fields().iter().map(|f| kind_of(f.data_type())).collect();
    let columns = schema.fields().iter().map(|f| f.name().clone()).zip(kinds.iter().copied()).collect();
    let mut starts = vec![0];
    for n in rows {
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
            let batch = reader.batch(b)?;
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
    let (mut source, batches) = open(path)?;
    let schema = source.schema();
    let kinds: Vec<ColType> = schema.fields().iter().map(|f| kind_of(f.data_type())).collect();
    let columns: Vec<(String, ColType)> = schema.fields().iter().map(|f| f.name().clone()).zip(kinds.iter().copied()).collect();
    sink.columns(&columns)?;
    for b in 0..batches.len() {
        let cols = guarded(|| {
            let batch = source.batch(b)?;
            // Bring every column to one of the few types rows are made of;
            // categoricals (dictionaries) become text.
            batch.columns().iter().zip(&kinds).map(|(c, k)| as_kind(c, *k).map_err(|e| Error::Other(e.to_string()))).collect::<Result<Vec<_>>>()
        })?;
        // Already columns: they go to the table as they are.
        sink.batch(cols)?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::meta::tests::fixture;
    use crate::rows::{Collect, Value};
    use crate::window::Texts;
    use arrow_array::types::{Int32Type, Int8Type};
    use arrow_array::{ArrayRef, DictionaryArray, Int64Array, Int8Array, ListArray, StringArray, TimestampNanosecondArray};
    use arrow_ipc::writer::{FileWriter, StreamWriter};
    use arrow_schema::{Field, Schema};

    /// Three batches of made-up rows: whole numbers, text with gaps, times,
    /// a list in each cell, and a categorical, whose categories are the
    /// same in every batch or, with `replace`, those of the batch alone (which
    /// only a stream can hold).
    fn sample(replace: bool) -> (SchemaRef, Vec<RecordBatch>) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("permno", DataType::Int64, true),
            Field::new("ticker", DataType::Utf8, true),
            Field::new("date", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
            Field::new("lags", DataType::List(Arc::new(Field::new("item", DataType::Int32, true))), true),
            Field::new("exchange", DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8)), true),
        ]));
        let batch = |first: i64, tickers: Vec<Option<&str>>, exchanges: Vec<&str>| {
            let n = tickers.len();
            let permno: ArrayRef = Arc::new(Int64Array::from_iter_values(first..first + n as i64));
            let ticker: ArrayRef = Arc::new(StringArray::from(tickers));
            let date: ArrayRef =
                Arc::new(TimestampNanosecondArray::from_iter_values((0..n as i64).map(|i| 1_580_428_800_000_000_000 + i * 86_400_000_000_000)));
            let lags: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
                (0..n as i32).map(|i| if i % 3 == 2 { None } else { Some(vec![Some(i), None, Some(-i)]) }),
            ));
            let exchange: ArrayRef = if replace {
                Arc::new(exchanges.into_iter().collect::<DictionaryArray<Int8Type>>())
            } else {
                let all = ["NYSE", "AMEX", "NASDAQ", "ARCA"];
                let keys = Int8Array::from_iter_values(exchanges.iter().map(|e| all.iter().position(|a| a == e).unwrap() as i8));
                Arc::new(DictionaryArray::<Int8Type>::try_new(keys, Arc::new(StringArray::from(all.to_vec()))).unwrap())
            };
            RecordBatch::try_new(schema.clone(), vec![permno, ticker, date, lags, exchange]).unwrap()
        };
        let batches = vec![
            batch(10001, vec![Some("GE"), None, Some("IBM"), Some("")], vec!["NYSE", "NYSE", "AMEX", "NYSE"]),
            batch(20001, vec![None, Some("MSFT"), Some("AAPL")], vec!["NASDAQ", "NASDAQ", "NASDAQ"]),
            batch(30001, vec![Some("F"), Some("GM"), None, Some("T"), Some("KO")], vec!["NYSE", "AMEX", "ARCA", "NYSE", "ARCA"]),
        ];
        (schema, batches)
    }

    /// The sample written in the stream format, its categories replaced
    /// from batch to batch.
    pub(crate) fn sample_stream() -> Vec<u8> {
        stream_of(true, None)
    }

    fn stream_of(replace: bool, compression: Option<arrow_ipc::CompressionType>) -> Vec<u8> {
        let (schema, batches) = sample(replace);
        let options = arrow_ipc::writer::IpcWriteOptions::default().try_with_compression(compression).unwrap();
        let mut w = StreamWriter::try_new_with_options(Vec::new(), &schema, options).unwrap();
        for b in &batches {
            w.write(b).unwrap();
        }
        w.into_inner().unwrap()
    }

    fn sample_file() -> Vec<u8> {
        let (schema, batches) = sample(false);
        let mut w = FileWriter::try_new(Vec::new(), &schema).unwrap();
        for b in &batches {
            w.write(b).unwrap();
        }
        w.into_inner().unwrap()
    }

    fn collect(path: &Path) -> Collect {
        let mut c = Collect::default();
        rows(path, &mut c).unwrap();
        c
    }

    #[test]
    fn reads_stream_files_as_the_file_format_reads_the_same_rows() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("prices.feather");
        std::fs::write(&file, sample_file()).unwrap();
        let want = collect(&file);
        let want_meta = read(&file).unwrap();
        assert_eq!(want.rows.len(), 12);
        let duck = duckdb::Connection::open_in_memory().unwrap();
        let zstd = Some(arrow_ipc::CompressionType::ZSTD);
        let lz4 = Some(arrow_ipc::CompressionType::LZ4_FRAME);
        for (name, compression) in [("prices.arrows", None), ("prices.arrow", None), ("prices.ipc", None), ("zstd.arrows", zstd), ("lz4.arrows", lz4)] {
            let path = dir.path().join(name);
            std::fs::write(&path, stream_of(false, compression)).unwrap();
            // Through the readers chosen by the file's name, as the app opens it.
            let m = crate::meta::read(&path, &duck).unwrap();
            let got: Vec<_> = m.variables.iter().map(|v| (v.name.as_str(), v.dtype.as_str())).collect();
            let expected: Vec<_> = want_meta.variables.iter().map(|v| (v.name.as_str(), v.dtype.as_str())).collect();
            assert_eq!(got, expected, "{name}");
            let mut c = Collect::default();
            crate::rows::read_rows(&path, &mut c).unwrap();
            assert_eq!(c.columns, want.columns, "{name}");
            assert_eq!(c.rows, want.rows, "{name}");
            let w = window(&path).unwrap().window;
            let mut all = Texts::default();
            for r in &want.rows {
                all.row(r).unwrap();
            }
            assert_eq!(w.rows(3, 6).unwrap(), all.0[3..9], "{name}");
        }
        let kinds: Vec<_> = want.columns.iter().map(|c| c.1).collect();
        assert_eq!(kinds, [ColType::Int, ColType::Text, ColType::Timestamp, ColType::Text, ColType::Text]);
        let r = &want.rows;
        assert_eq!(r[0][0], Value::Int(10001));
        assert_eq!(r[1][1], Value::Null);
        assert_eq!(r[3][1], Value::Text("".into()));
        assert_eq!(r[1][2], Value::Timestamp(1_580_515_200_000_000));
        assert_eq!(r[2][3], Value::Null);
        assert!(matches!(&r[1][3], Value::Text(t) if t.contains('1') && t.contains("-1")), "{:?}", r[1][3]);
        // Categories replaced from batch to batch read as the same values.
        let replaced = dir.path().join("replaced.arrows");
        std::fs::write(&replaced, sample_stream()).unwrap();
        assert_eq!(collect(&replaced).rows, want.rows);
        let exchanges: Vec<_> = r.iter().map(|row| row[4].clone()).collect();
        let text = |s: &str| Value::Text(s.into());
        assert_eq!(exchanges[..4], [text("NYSE"), text("NYSE"), text("AMEX"), text("NYSE")]);
        assert_eq!(exchanges[4..7], [text("NASDAQ"), text("NASDAQ"), text("NASDAQ")]);
        assert_eq!(exchanges[7..], [text("NYSE"), text("AMEX"), text("ARCA"), text("NYSE"), text("ARCA")]);
    }

    #[test]
    fn pages_of_a_stream_match_a_full_read_in_any_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prices.arrows");
        std::fs::write(&path, sample_stream()).unwrap();
        let c = collect(&path);
        let mut all = Texts::default();
        for r in &c.rows {
            all.row(r).unwrap();
        }
        let Paged { columns, rows: n, window: w } = window(&path).unwrap();
        assert_eq!(columns, c.columns);
        assert_eq!(n, Some(12));
        assert_eq!(w.count(), Some(12));
        // Forward, then back across the batches whose categories differ, then forward again.
        for (at, limit) in [(0, 2), (2, 5), (9, 100), (5, 1), (0, 12), (11, 1), (3, 2), (6, 4), (0, 1), (12, 5)] {
            let end = (at + limit).min(12) as usize;
            assert_eq!(w.rows(at, limit).unwrap(), all.0[at as usize..end], "at {at}, {limit}");
        }
        // Read in parts on different threads, the rows are the same.
        let parts = parts(&path, 3).unwrap().unwrap();
        let mut got = Vec::new();
        for part in parts {
            let mut c = Collect::default();
            part(&mut c).unwrap();
            got.extend(c.rows);
        }
        assert_eq!(got, c.rows);
    }

    #[test]
    fn a_stream_with_columns_and_no_rows_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.arrows");
        let (schema, _) = sample(false);
        let w = StreamWriter::try_new(Vec::new(), &schema).unwrap();
        std::fs::write(&path, w.into_inner().unwrap()).unwrap();
        assert_eq!(read(&path).unwrap().variables.len(), 5);
        let c = collect(&path);
        assert_eq!(c.columns.len(), 5);
        assert!(c.rows.is_empty());
        let p = window(&path).unwrap();
        assert_eq!(p.rows, Some(0));
        assert!(p.window.rows(0, 50).unwrap().is_empty());
    }

    #[test]
    fn a_stream_cut_short_or_spoiled_gives_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cut.arrows");
        let whole = sample_stream();
        // Without the closing marker the stream is still whole.
        std::fs::write(&path, &whole[..whole.len() - 8]).unwrap();
        assert_eq!(collect(&path).rows.len(), 12);
        // Cut anywhere else: the columns may still be read, but not the rows.
        let mut boundaries = 0;
        for cut in 1..whole.len() - 8 {
            std::fs::write(&path, &whole[..cut]).unwrap();
            let mut c = Collect::default();
            let full = rows(&path, &mut c);
            let paged = window(&path);
            let at_boundary = full.is_ok();
            if at_boundary {
                // A cut between messages loses whole batches, as a stream still being written would.
                assert!(c.rows.len() < 12, "cut at {cut}");
                assert!(paged.is_ok(), "cut at {cut}");
                boundaries += 1;
            } else {
                assert!(paged.is_err(), "cut at {cut}");
            }
        }
        // After the columns, and after each of the three categories and the first two batches.
        assert_eq!(boundaries, 6);
        for garbage in [&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F][..], &[0xFF, 0xFF, 0xFF, 0xFF, 1, 0, 0, 0, 9][..], &[0xFF; 4][..]] {
            std::fs::write(&path, garbage).unwrap();
            assert!(read(&path).is_err());
            assert!(rows(&path, &mut Collect::default()).is_err());
            assert!(window(&path).is_err());
        }
    }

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

    /// Opening, paging and reading a stream against the same rows as a file:
    /// many small batches, where walking the stream's messages costs most.
    #[test]
    #[ignore]
    fn bench_streams_against_files() {
        let dir = tempfile::tempdir().unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("permno", DataType::Int64, false),
            Field::new("ticker", DataType::Utf8, true),
            Field::new("date", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
        ]));
        let batches: Vec<RecordBatch> = (0..3000i64)
            .map(|b| {
                let ids = Int64Array::from_iter_values(b * 100..b * 100 + 100);
                let tickers = StringArray::from_iter((0..100).map(|i| (i % 7 != 0).then(|| format!("T{b}_{i}"))));
                let dates = TimestampNanosecondArray::from_iter_values((0..100).map(|i| i * 1_000_000_000));
                RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(tickers), Arc::new(dates)]).unwrap()
            })
            .collect();
        let stream = dir.path().join("big.arrows");
        let file = dir.path().join("big.feather");
        let mut w = StreamWriter::try_new(std::fs::File::create(&stream).unwrap(), &schema).unwrap();
        batches.iter().for_each(|b| w.write(b).unwrap());
        w.finish().unwrap();
        let mut w = FileWriter::try_new(std::fs::File::create(&file).unwrap(), &schema).unwrap();
        batches.iter().for_each(|b| w.write(b).unwrap());
        w.finish().unwrap();
        for path in [&file, &stream] {
            let t = std::time::Instant::now();
            let w = window(path).unwrap().window;
            let open = t.elapsed();
            let t = std::time::Instant::now();
            let first = w.rows(0, 200).unwrap();
            let last = w.rows(299_900, 200).unwrap();
            let back = w.rows(150_000, 200).unwrap();
            let pages = t.elapsed();
            assert_eq!((first.len(), last.len(), back.len()), (200, 100, 200));
            let t = std::time::Instant::now();
            let n = collect(path).rows.len();
            assert_eq!(n, 300_000);
            println!("{:<12} open {:>5} ms  three pages {:>5} ms  full read {:>6} ms", path.file_name().unwrap().to_string_lossy(), open.as_millis(), pages.as_millis(), t.elapsed().as_millis());
        }
    }
}
