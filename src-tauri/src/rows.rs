//! Loading the rows of files DuckDB cannot read itself (Stata, SPSS, Excel)
//! into a DuckDB table, so they can be browsed, filtered and queried like any
//! other dataset.

use std::path::Path;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Arc;

use arrow_array::builder::{BooleanBuilder, Date32Builder, Float64Builder, Int64Builder, StringBuilder, TimestampMicrosecondBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float64Type, Int64Type, TimestampMicrosecondType};
use arrow_array::{Array, ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use duckdb::{Appender, Connection};

use crate::engine::{ident, Format};
use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColType {
    Int,
    Float,
    Text,
    /// Days since 1970-01-01.
    Date,
    /// Microseconds since 1970-01-01.
    Timestamp,
    Bool,
}

impl ColType {
    pub(crate) fn sql(self) -> &'static str {
        match self {
            ColType::Int => "BIGINT",
            ColType::Float => "DOUBLE",
            ColType::Text => "VARCHAR",
            ColType::Date => "DATE",
            ColType::Timestamp => "TIMESTAMP",
            ColType::Bool => "BOOLEAN",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Date(i32),
    Timestamp(i64),
    Bool(bool),
}

impl Value {
    /// The value in a text column, written as it is shown elsewhere: dates
    /// as dates rather than counts of days, numbers as DuckDB writes them.
    fn to_text(&self) -> String {
        match self {
            Value::Null => String::new(),
            Value::Int(v) => v.to_string(),
            // Excel keeps whole numbers as floats: in text they read as the sheet shows them, 1001 rather than 1001.0.
            Value::Float(v) if v.fract() == 0.0 && v.abs() < 1e15 => format!("{}", *v as i64),
            Value::Float(v) => crate::window::double(*v),
            Value::Text(s) => s.clone(),
            Value::Date(d) => crate::window::date(*d as i64),
            Value::Timestamp(t) => crate::window::timestamp(*t),
            Value::Bool(b) => if *b { "TRUE" } else { "FALSE" }.to_string(),
        }
    }
}

/// Receives a file's columns once and then its rows.
pub trait Sink {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()>;
    fn row(&mut self, values: &[Value]) -> Result<()>;

    /// Many rows at once, as columns already of the types given to
    /// `columns` (Int64, Float64, Utf8, Date32, Timestamp in microseconds,
    /// Boolean).
    /// Readers that hold columns send them this way; by default they are
    /// taken apart into rows.
    /// Something to tell the person about what is shown, such as which of
    /// several objects in the file it is.
    fn note(&mut self, _note: String) -> Result<()> {
        Ok(())
    }

    /// The columns' labels, for readers that have them only with the rows.
    fn labels(&mut self, _labels: Vec<Option<String>>) -> Result<()> {
        Ok(())
    }

    /// For a workbook, the sheet the rows are read from.
    fn sheet(&mut self, _sheet: String) -> Result<()> {
        Ok(())
    }

    fn batch(&mut self, columns: Vec<ArrayRef>) -> Result<()> {
        let n = columns.first().map_or(0, |c| c.len());
        let mut values = Vec::with_capacity(columns.len());
        for i in 0..n {
            values.clear();
            values.extend(columns.iter().map(|c| value_at(c, i)));
            self.row(&values)?;
        }
        Ok(())
    }
}

/// The value in row `i` of a column of one of the types rows are made of.
pub(crate) fn value_at(c: &ArrayRef, i: usize) -> Value {
    if c.is_null(i) {
        return Value::Null;
    }
    match c.data_type() {
        DataType::Int64 => Value::Int(c.as_primitive::<Int64Type>().value(i)),
        DataType::Float64 => Value::Float(c.as_primitive::<Float64Type>().value(i)),
        DataType::Date32 => Value::Date(c.as_primitive::<Date32Type>().value(i)),
        DataType::Timestamp(TimeUnit::Microsecond, _) => Value::Timestamp(c.as_primitive::<TimestampMicrosecondType>().value(i)),
        DataType::Utf8 => Value::Text(c.as_string::<i32>().value(i).to_string()),
        DataType::Boolean => Value::Bool(c.as_boolean().value(i)),
        _ => Value::Null,
    }
}

/// Rows gathered per column before they go to DuckDB together, which is
/// many times faster than appending them one at a time.
const BATCH_ROWS: usize = 122_880;

/// One column of a batch being gathered.
enum Builder {
    Int(Int64Builder),
    Float(Float64Builder),
    Text(StringBuilder),
    Date(Date32Builder),
    Timestamp(TimestampMicrosecondBuilder),
    Bool(BooleanBuilder),
}

impl Builder {
    fn new(ty: ColType) -> Builder {
        match ty {
            ColType::Int => Builder::Int(Int64Builder::with_capacity(BATCH_ROWS)),
            ColType::Float => Builder::Float(Float64Builder::with_capacity(BATCH_ROWS)),
            ColType::Text => Builder::Text(StringBuilder::with_capacity(BATCH_ROWS, BATCH_ROWS * 16)),
            ColType::Date => Builder::Date(Date32Builder::with_capacity(BATCH_ROWS)),
            ColType::Timestamp => Builder::Timestamp(TimestampMicrosecondBuilder::with_capacity(BATCH_ROWS)),
            ColType::Bool => Builder::Bool(BooleanBuilder::with_capacity(BATCH_ROWS)),
        }
    }

    fn data_type(ty: ColType) -> DataType {
        match ty {
            ColType::Int => DataType::Int64,
            ColType::Float => DataType::Float64,
            ColType::Text => DataType::Utf8,
            ColType::Date => DataType::Date32,
            ColType::Timestamp => DataType::Timestamp(TimeUnit::Microsecond, None),
            ColType::Bool => DataType::Boolean,
        }
    }

    /// Add a value, converted to the column's type as before: numbers between
    /// integer and float, dates to timestamps, anything else to text.
    fn push(&mut self, v: &Value) {
        match (self, v) {
            (Builder::Int(b), Value::Null) => b.append_null(),
            (Builder::Float(b), Value::Null) => b.append_null(),
            (Builder::Text(b), Value::Null) => b.append_null(),
            (Builder::Date(b), Value::Null) => b.append_null(),
            (Builder::Timestamp(b), Value::Null) => b.append_null(),
            (Builder::Bool(b), Value::Null) => b.append_null(),
            (Builder::Bool(b), Value::Bool(x)) => b.append_value(*x),
            (Builder::Int(b), Value::Int(x)) => b.append_value(*x),
            (Builder::Int(b), Value::Float(x)) => b.append_value(*x as i64),
            (Builder::Float(b), Value::Float(x)) => b.append_value(*x),
            (Builder::Float(b), Value::Int(x)) => b.append_value(*x as f64),
            (Builder::Date(b), Value::Date(d)) => b.append_value(*d),
            (Builder::Timestamp(b), Value::Timestamp(t)) => b.append_value(*t),
            (Builder::Timestamp(b), Value::Date(d)) => b.append_value(*d as i64 * 86_400_000_000),
            (Builder::Text(b), Value::Text(s)) => b.append_value(s),
            (Builder::Text(b), v) => b.append_value(v.to_text()),
            // A value that does not fit its column, which readers do not send.
            (Builder::Int(b), _) => b.append_null(),
            (Builder::Float(b), _) => b.append_null(),
            (Builder::Date(b), _) => b.append_null(),
            (Builder::Timestamp(b), _) => b.append_null(),
            (Builder::Bool(b), _) => b.append_null(),
        }
    }

    fn finish(&mut self) -> ArrayRef {
        match self {
            Builder::Int(b) => Arc::new(b.finish()),
            Builder::Float(b) => Arc::new(b.finish()),
            Builder::Text(b) => Arc::new(b.finish()),
            Builder::Date(b) => Arc::new(b.finish()),
            Builder::Timestamp(b) => Arc::new(b.finish()),
            Builder::Bool(b) => Arc::new(b.finish()),
        }
    }
}

/// What a reader thread sends to the thread that writes the table.
enum Message {
    Columns(Vec<(String, ColType)>),
    Batch(RecordBatch),
    Note(String),
    Labels(Vec<Option<String>>),
    Sheet(String),
}

/// Gathers rows into batches of columns and sends them on, so that reading
/// a file and writing its table happen at the same time.
struct BatchSink {
    to: SyncSender<Message>,
    schema: Option<Arc<Schema>>,
    builders: Vec<Builder>,
    pending: usize,
}

impl BatchSink {
    fn send_pending(&mut self) -> Result<()> {
        if self.pending == 0 {
            return Ok(());
        }
        let columns: Vec<ArrayRef> = self.builders.iter_mut().map(Builder::finish).collect();
        self.pending = 0;
        self.send(columns)
    }

    fn send(&mut self, columns: Vec<ArrayRef>) -> Result<()> {
        let schema = self.schema.clone().ok_or_else(|| Error::Other("columns not set".into()))?;
        let batch = RecordBatch::try_new(schema, columns).map_err(|e| Error::Other(e.to_string()))?;
        // The writer stopped (it failed); its error is the one to report.
        self.to.send(Message::Batch(batch)).map_err(|_| Error::Other("stopped".into()))
    }
}

impl Sink for BatchSink {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        let fields: Vec<Field> =
            columns.iter().enumerate().map(|(i, (_, ty))| Field::new(format!("c{i}"), Builder::data_type(*ty), true)).collect();
        self.schema = Some(Arc::new(Schema::new(fields)));
        self.builders = columns.iter().map(|c| Builder::new(c.1)).collect();
        self.to.send(Message::Columns(columns.to_vec())).map_err(|_| Error::Other("stopped".into()))
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        if self.schema.is_none() {
            return Err(Error::Other("columns not set".into()));
        }
        for (b, v) in self.builders.iter_mut().zip(values) {
            b.push(v);
        }
        // A short row leaves the rest of its columns empty.
        for b in self.builders.iter_mut().skip(values.len()) {
            b.push(&Value::Null);
        }
        self.pending += 1;
        if self.pending == BATCH_ROWS {
            self.send_pending()?;
        }
        Ok(())
    }

    fn note(&mut self, note: String) -> Result<()> {
        self.to.send(Message::Note(note)).map_err(|_| Error::Other("stopped".into()))
    }

    fn labels(&mut self, labels: Vec<Option<String>>) -> Result<()> {
        self.to.send(Message::Labels(labels)).map_err(|_| Error::Other("stopped".into()))
    }

    fn sheet(&mut self, sheet: String) -> Result<()> {
        self.to.send(Message::Sheet(sheet)).map_err(|_| Error::Other("stopped".into()))
    }

    fn batch(&mut self, columns: Vec<ArrayRef>) -> Result<()> {
        // Rows gathered before stay in order.
        self.send_pending()?;
        if columns.first().is_some_and(|c| !c.is_empty()) {
            self.send(columns)?;
        }
        Ok(())
    }
}

/// A file's column names as frds shows them: an empty name becomes
/// `columnN`, and one that matches an earlier name but for case (which SQL
/// cannot tell apart) gets `_N` added, N being the column's place. Used
/// wherever a reader's columns are named, so a column has the same name
/// whether the file is loaded or read where it is. Names already made so
/// are kept as they are.
pub fn unique_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    names
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let mut n = if name.trim().is_empty() { format!("column{}", i + 1) } else { name.to_string() };
            while !seen.insert(n.to_lowercase()) {
                n = format!("{n}_{}", i + 1);
            }
            n
        })
        .collect()
}

/// `columns` with their names as `unique_names` makes them.
pub fn named(columns: &[(String, ColType)]) -> Vec<(String, ColType)> {
    unique_names(columns.iter().map(|c| c.0.as_str())).into_iter().zip(columns.iter().map(|c| c.1)).collect()
}

/// Create `table` with these columns: names made unique and non-empty.
fn create_table(conn: &Connection, table: &str, columns: &[(String, ColType)]) -> Result<()> {
    let defs: Vec<String> = named(columns).iter().map(|(n, ty)| format!("{} {}", ident(n), ty.sql())).collect();
    conn.execute_batch(&format!("CREATE TABLE {table} ({})", defs.join(", ")))?;
    Ok(())
}

/// The format frds uses to show rows of a file DuckDB cannot read itself.
pub fn loadable(path: &Path) -> Option<Format> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "dta" => Some(Format::Stata),
        "sav" | "zsav" => Some(Format::Spss),
        "xlsx" | "xlsm" | "xls" | "xlsb" | "ods" => Some(Format::Excel),
        "feather" | "arrow" | "arrows" | "ipc" => Some(Format::Feather),
        "sas7bdat" | "xpt" | "xport" => Some(Format::Sas),
        "rds" | "rdata" | "rda" => Some(Format::R),
        _ => None,
    }
}

/// The Arrow type of a column type, as batches carry it.
pub fn data_type(ty: ColType) -> DataType {
    Builder::data_type(ty)
}

/// Read every row of `path` into `sink`.
pub fn read_rows(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    match loadable(path) {
        Some(Format::Stata) => crate::meta::stata::rows(path, sink),
        Some(Format::Spss) => crate::meta::spss::rows(path, sink),
        Some(Format::Excel) => crate::meta::excel::rows(path, sink),
        Some(Format::Feather) => crate::meta::feather::rows(path, sink),
        Some(Format::Sas) => crate::meta::sas::rows(path, sink),
        Some(Format::R) => crate::meta::rds::rows(path, sink),
        _ => Err(Error::Unsupported(path.display().to_string())),
    }
}

/// Read every row of `path` as it is saved, into `sink`: for a workbook, its first sheet
/// with rows, whatever sheet is shown of it (`read_rows` reads that one).
pub fn read_rows_as_saved(path: &Path, sink: &mut dyn Sink) -> Result<()> {
    match loadable(path) {
        Some(Format::Excel) => crate::meta::excel::first_rows(path, sink),
        _ => read_rows(path, sink),
    }
}

/// What a reader said besides the rows.
#[derive(Default)]
pub struct Loaded {
    pub note: Option<String>,
    /// Column labels, from readers that give them with the rows.
    pub labels: Option<Vec<Option<String>>>,
    /// For a workbook, the sheet read.
    pub sheet: Option<String>,
}

/// Load every row of `path` into a new table. The file is read on a thread
/// of its own while this one writes the table, a batch of rows at a time.
/// A workbook's rows are those of its first sheet with rows, as saved (`read_rows_as_saved`).
pub fn load(conn: &Connection, table: &str, path: &Path) -> Result<Loaded> {
    load_with(conn, table, path, None, &|| false, false)
}

/// `load`, ending as soon as `stopped` says so (asked after every batch), its reader too.
/// For opening a file to show: a workbook's rows are those of the sheet shown.
pub fn load_until(conn: &Connection, table: &str, path: &Path, stopped: &dyn Fn() -> bool) -> Result<Loaded> {
    load_with(conn, table, path, None, stopped, true)
}

/// `load` a block at a time: whenever `table` holds about `cells` values, and once at the end,
/// `each` is called to take its rows, leaving it empty (dropped and made again, which frees
/// them where deleting would not). A large file is gathered in memory and moved to disk this
/// way, and a sort's first rows are kept as the file is read.
pub fn load_in_blocks(conn: &Connection, table: &str, path: &Path, cells: u64, each: &mut dyn FnMut() -> Result<()>) -> Result<Loaded> {
    load_with(conn, table, path, Some((cells, each)), &|| false, true)
}

/// `shown`: a workbook's rows are those of the sheet shown, not of its first sheet with rows.
fn load_with(conn: &Connection, table: &str, path: &Path, mut blocks: Option<(u64, &mut dyn FnMut() -> Result<()>)>, stopped: &dyn Fn() -> bool, shown: bool) -> Result<Loaded> {
    if loadable(path).is_none() {
        return Err(Error::Unsupported(path.display().to_string()));
    }
    // A few batches may wait, so neither side stalls the other for long.
    let (to, from) = sync_channel::<Message>(4);
    // A background job's reader keeps its low priority.
    let background = crate::stats::in_background();
    std::thread::scope(|s| {
        let reader = s.spawn(move || {
            if background {
                crate::stats::background_priority();
            }
            let mut sink = BatchSink { to, schema: None, builders: Vec::new(), pending: 0 };
            let read = if shown { read_rows(path, &mut sink) } else { read_rows_as_saved(path, &mut sink) };
            read.and_then(|()| sink.send_pending())
        });
        let mut loaded = Loaded::default();
        let written = (|| -> Result<()> {
            let mut appender: Option<Appender> = None;
            let (mut width, mut held) = (1u64, 0u64);
            for message in &from {
                if stopped() {
                    return Err(Error::Other("Interrupted".into()));
                }
                match message {
                    Message::Columns(columns) => {
                        create_table(conn, table, &columns)?;
                        width = columns.len().max(1) as u64;
                        appender = Some(conn.appender(table)?);
                    }
                    Message::Batch(batch) => {
                        held += batch.num_rows() as u64;
                        appender.as_mut().ok_or_else(|| Error::Other("columns not set".into()))?.append_record_batch(batch)?;
                        if let Some((cells, each)) = blocks.as_mut() {
                            if held * width >= *cells {
                                if let Some(mut a) = appender.take() {
                                    a.flush()?;
                                }
                                each()?;
                                held = 0;
                                appender = Some(conn.appender(table)?);
                            }
                        }
                    }
                    Message::Note(n) => loaded.note = Some(n),
                    Message::Labels(l) => loaded.labels = Some(l),
                    Message::Sheet(n) => loaded.sheet = Some(n),
                }
            }
            if let Some(mut a) = appender {
                a.flush()?;
            }
            if let Some((_, each)) = blocks.as_mut() {
                each()?;
            }
            Ok(())
        })();
        // Stop the reader if writing failed: it sees the channel closed.
        drop(from);
        let read = reader.join().unwrap_or_else(|_| Err(Error::Other("the reader stopped".into())));
        // A write error explains a reader that stopped because of it.
        written.and(read).map(|()| loaded)
    })
}

/// Batches of some of a file's columns, handed on as they fill.
struct SomeColumns<'a> {
    /// Which of the reader's columns.
    at: Vec<usize>,
    schema: Arc<Schema>,
    builders: Vec<Builder>,
    pending: usize,
    out: &'a mut dyn FnMut(RecordBatch) -> Result<()>,
}

impl<'a> SomeColumns<'a> {
    fn new(columns: &[(String, ColType)], at: &[usize], out: &'a mut dyn FnMut(RecordBatch) -> Result<()>) -> SomeColumns<'a> {
        let fields: Vec<Field> = at.iter().enumerate().map(|(i, &c)| Field::new(format!("c{i}"), data_type(columns[c].1), true)).collect();
        SomeColumns { at: at.to_vec(), schema: Arc::new(Schema::new(fields)), builders: at.iter().map(|&c| Builder::new(columns[c].1)).collect(), pending: 0, out }
    }

    fn send(&mut self, columns: Vec<ArrayRef>) -> Result<()> {
        (self.out)(RecordBatch::try_new(self.schema.clone(), columns).map_err(|e| Error::Other(e.to_string()))?)
    }

    fn send_pending(&mut self) -> Result<()> {
        if self.pending == 0 {
            return Ok(());
        }
        self.pending = 0;
        let columns = self.builders.iter_mut().map(Builder::finish).collect();
        self.send(columns)
    }
}

impl Sink for SomeColumns<'_> {
    fn columns(&mut self, _: &[(String, ColType)]) -> Result<()> {
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        for (b, &i) in self.builders.iter_mut().zip(&self.at) {
            b.push(values.get(i).unwrap_or(&Value::Null));
        }
        self.pending += 1;
        if self.pending == BATCH_ROWS {
            self.send_pending()?;
        }
        Ok(())
    }

    fn batch(&mut self, columns: Vec<ArrayRef>) -> Result<()> {
        self.send_pending()?;
        let some: Vec<ArrayRef> = self.at.iter().map(|&i| columns[i].clone()).collect();
        if some.first().is_some_and(|c| !c.is_empty()) {
            self.send(some)?;
        }
        Ok(())
    }
}

/// Says which of a file's columns to read, by their places.
pub type Pick<'a> = dyn FnMut(&[(String, ColType)]) -> Result<Vec<usize>> + 'a;

/// Chooses columns when the reader names them, then gathers those alone.
struct Choosing<'a> {
    pick: &'a mut Pick<'a>,
    out: Option<&'a mut dyn FnMut(RecordBatch) -> Result<()>>,
    some: Option<SomeColumns<'a>>,
}

impl Choosing<'_> {
    fn some(&mut self) -> Result<&mut dyn Sink> {
        self.some.as_mut().map(|s| s as &mut dyn Sink).ok_or_else(|| Error::Other("columns not set".into()))
    }
}

impl Sink for Choosing<'_> {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        let at = (self.pick)(&named(columns))?;
        if let Some(out) = self.out.take() {
            self.some = Some(SomeColumns::new(columns, &at, out));
        }
        Ok(())
    }

    fn row(&mut self, values: &[Value]) -> Result<()> {
        self.some()?.row(values)
    }

    fn batch(&mut self, columns: Vec<ArrayRef>) -> Result<()> {
        self.some()?.batch(columns)
    }
}

/// Read a few columns of every row of `path`, in order: `pick` says which, given all of them under the names frds shows,
/// and `out` takes them a batch at a time; an error from either ends the reading. Nothing is loaded. A file made of
/// blocks has them decoded on every processor.
pub fn read_some(path: &Path, pick: &mut Pick, out: &mut dyn FnMut(RecordBatch) -> Result<()>) -> Result<()> {
    use rayon::prelude::*;
    let Some(mut b) = crate::profile::blocks_of(path)? else {
        let mut sink = Choosing { pick, out: Some(out), some: None };
        read_rows(path, &mut sink)?;
        return sink.some.as_mut().map_or(Ok(()), SomeColumns::send_pending);
    };
    let at = pick(&named(&b.columns))?;
    loop {
        let mut blocks = Vec::new();
        while blocks.len() < rayon::current_num_threads().max(1) {
            match (b.read)()? {
                Some(block) => blocks.push(block),
                None => break,
            }
        }
        if blocks.is_empty() {
            return Ok(());
        }
        let decoded: Vec<Result<Vec<RecordBatch>>> = blocks
            .par_iter()
            .map(|block| {
                let mut batches = Vec::new();
                let mut keep = |batch| {
                    batches.push(batch);
                    Ok(())
                };
                let mut sink = SomeColumns::new(&b.columns, &at, &mut keep);
                (b.decode)(block, &mut sink)?;
                sink.send_pending()?;
                Ok(batches)
            })
            .collect();
        for batches in decoded {
            batches?.into_iter().try_for_each(&mut *out)?;
        }
    }
}

/// A file's columns, its first rows by some order, and how many rows it has.
pub type TopRows = (Vec<(String, ColType)>, RecordBatch, u64);

/// The first `n` rows of `path` sorted by `column` (largest first when `descending`; missing
/// values last), kept as the file is read through once, and the number of rows read. Nothing
/// is loaded: each batch gives up its first `n`, and those kept are cut back to `n` now and
/// then. `stopped` is asked after every batch.
pub fn top_rows(path: &Path, column: &str, descending: bool, n: usize, stopped: &dyn Fn() -> bool) -> Result<TopRows> {
    if loadable(path).is_none() {
        return Err(Error::Unsupported(path.display().to_string()));
    }
    let options = arrow_schema::SortOptions { descending, nulls_first: false };
    let first = |batch: &RecordBatch, i: usize| -> Result<RecordBatch> {
        let order = arrow_ord::sort::sort_to_indices(batch.column(i), Some(options), Some(n)).map_err(|e| Error::Other(e.to_string()))?;
        arrow_select::take::take_record_batch(batch, &order).map_err(|e| Error::Other(e.to_string()))
    };
    let (to, from) = sync_channel::<Message>(4);
    let background = crate::stats::in_background();
    std::thread::scope(|s| {
        let reader = s.spawn(move || {
            if background {
                crate::stats::background_priority();
            }
            let mut sink = BatchSink { to, schema: None, builders: Vec::new(), pending: 0 };
            read_rows(path, &mut sink).and_then(|()| sink.send_pending())
        });
        let kept = (|| -> Result<_> {
            let (mut columns, mut at, mut schema) = (Vec::new(), 0, None);
            let (mut kept, mut held, mut total) = (Vec::<RecordBatch>::new(), 0usize, 0u64);
            let cut = |kept: &mut Vec<RecordBatch>, schema: &Arc<Schema>, at: usize| -> Result<usize> {
                let all = arrow_select::concat::concat_batches(schema, kept.iter()).map_err(|e| Error::Other(e.to_string()))?;
                let top = first(&all, at)?;
                let rows = top.num_rows();
                *kept = vec![top];
                Ok(rows)
            };
            for message in &from {
                match message {
                    Message::Columns(c) => {
                        // Named as the loaded table would name them, as `column` is.
                        let c = named(&c);
                        at = c.iter().position(|(name, _)| name == column).ok_or_else(|| Error::Other(format!("no column {column}")))?;
                        columns = c;
                    }
                    Message::Batch(batch) => {
                        if stopped() {
                            return Err(Error::Other("Interrupted".into()));
                        }
                        total += batch.num_rows() as u64;
                        schema.get_or_insert_with(|| batch.schema());
                        let top = first(&batch, at)?;
                        held += top.num_rows();
                        kept.push(top);
                        if held > 4 * n {
                            held = cut(&mut kept, schema.as_ref().unwrap_or(&batch.schema()), at)?;
                        }
                    }
                    Message::Note(_) | Message::Labels(_) | Message::Sheet(_) => {}
                }
            }
            let schema = schema.unwrap_or_else(|| Arc::new(Schema::new(columns.iter().map(|(name, ty)| Field::new(name, data_type(*ty), true)).collect::<Vec<_>>())));
            if kept.is_empty() {
                return Ok((columns, RecordBatch::new_empty(schema), total));
            }
            cut(&mut kept, &schema, at)?;
            Ok((columns, kept.pop().unwrap_or_else(|| RecordBatch::new_empty(schema)), total))
        })();
        drop(from);
        let read = reader.join().unwrap_or_else(|_| Err(Error::Other("the reader stopped".into())));
        // An error here (stopped, say) explains the reader stopping for it.
        let kept = kept?;
        read.map(|()| kept)
    })
}

/// A new table `table` of `columns`, holding `batch`.
pub fn table_of(conn: &Connection, table: &str, columns: &[(String, ColType)], batch: RecordBatch) -> Result<()> {
    create_table(conn, table, columns)?;
    let mut a = conn.appender(table)?;
    if batch.num_rows() > 0 {
        a.append_record_batch(batch)?;
    }
    a.flush()?;
    Ok(())
}

/// Collects rows in memory, for tests.
#[cfg(test)]
#[derive(Default)]
pub struct Collect {
    pub columns: Vec<(String, ColType)>,
    pub rows: Vec<Vec<Value>>,
    pub sheet: Option<String>,
}

#[cfg(test)]
impl Sink for Collect {
    fn columns(&mut self, columns: &[(String, ColType)]) -> Result<()> {
        self.columns = columns.to_vec();
        Ok(())
    }
    fn row(&mut self, values: &[Value]) -> Result<()> {
        self.rows.push(values.to_vec());
        Ok(())
    }
    fn sheet(&mut self, sheet: String) -> Result<()> {
        self.sheet = Some(sheet);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::tests::fixture;

    #[test]
    fn a_load_stopped_ends_and_keeps_nothing() {
        let conn = crate::engine::offline_connection().unwrap();
        let r = load_until(&conn, "t", &fixture("funda_v118.dta"), &|| true);
        assert!(r.is_err_and(|e| e.to_string().contains("Interrupted")));
        let tables: i64 = conn.query_row("SELECT count(*) FROM duckdb_tables() WHERE table_name = 't'", [], |r| r.get(0)).unwrap();
        assert_eq!(tables, 0, "stopped before its rows came, no table is made");
        assert!(load_until(&conn, "t", &fixture("funda_v118.dta"), &|| false).is_ok());
    }

    fn count(conn: &Connection, table: &str) -> i64 {
        conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0)).unwrap()
    }

    #[test]
    fn loads_every_format_in_batches() {
        let conn = crate::engine::offline_connection().unwrap();
        for (i, f) in ["funda_v118.dta", "funda.sav", "funda_compressed.zsav", "funda.xpt", "funda.sas7bdat", "prices.feather", "crsp.xlsx"]
            .iter()
            .enumerate()
        {
            let table = format!("t{i}");
            load(&conn, &table, &fixture(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
            assert!(count(&conn, &table) > 0, "{f}");
        }
    }

    /// A date, time or number in a column made text by other cells (as an
    /// Excel column with one text cell is) is written as it is shown
    /// elsewhere, not as a count of days or microseconds.
    #[test]
    fn text_columns_show_dates_as_dates() {
        let mut b = Builder::new(ColType::Text);
        for v in [
            Value::Date(18_262),
            Value::Timestamp((18_262 * 86_400 + 45_000) * 1_000_000),
            Value::Float(0.5),
            Value::Float(1001.0),
            Value::Float(1e16),
            Value::Int(7),
            Value::Text("n/a".into()),
        ] {
            b.push(&v);
        }
        let a = b.finish();
        let got: Vec<&str> = (0..a.len()).map(|i| a.as_string::<i32>().value(i)).collect();
        assert_eq!(got, ["2020-01-01", "2020-01-01 12:30:00", "0.5", "1001", "1e+16", "7", "n/a"]);
    }

    /// Names that differ only in case, or are empty, are made unique the same
    /// way every time, and names already made so are kept.
    #[test]
    fn names_are_made_unique_once() {
        let names = unique_names(["id", "ID", "", "x", "Id"]);
        assert_eq!(names, ["id", "ID_2", "column3", "x", "Id_5"]);
        assert_eq!(unique_names(names.iter().map(String::as_str)), names);
    }

    /// A file that breaks part way through reports the reader's error
    /// instead of hanging or leaving a half-written table unexplained.
    #[test]
    fn a_broken_file_fails_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = std::fs::read(fixture("funda_v118.dta")).unwrap();
        let cut = dir.path().join("cut.dta");
        std::fs::write(&cut, &bytes[..bytes.len() * 2 / 3]).unwrap();
        let conn = crate::engine::offline_connection().unwrap();
        assert!(load(&conn, "cut", &cut).is_err());
        let junk = dir.path().join("junk.sav");
        std::fs::write(&junk, b"not an spss file at all").unwrap();
        assert!(load(&conn, "junk", &junk).is_err());
    }
}
