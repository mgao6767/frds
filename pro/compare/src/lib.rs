//! frds Pro's Compare: what changed between two versions of a script, a
//! LaTeX source or a Word document, or between two datasets (`data`). Each file is read into blocks (`read`),
//! the blocks compared (`diff`), and a file's likely other versions found by
//! their names (`versions`).

pub mod data;
pub mod decode;
pub mod diff;
pub mod read;
pub mod versions;

pub use decode::decode;
pub use diff::{compare, view, view_range, Change, Compared, Counts, Item, Options, Row, Span, SpanKind, View};
pub use read::{family, DATA, read_code, read_docx, read_tex, read_tex_without_comments, Block, Doc, Family, Kind, Mark};
