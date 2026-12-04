//! frds Pro's Compare: what changed between two versions of a script, a
//! LaTeX source or a Word document. Each file is read into blocks (`read`),
//! the blocks compared (`diff`), and a file's likely other versions found by
//! their names (`versions`).

pub mod diff;
pub mod read;
pub mod versions;

pub use diff::{compare, Change, Compared, Counts, Options, Row, Span, SpanKind};
pub use read::{family, read_code, read_docx, read_tex, Block, Doc, Family, Kind, Mark};
