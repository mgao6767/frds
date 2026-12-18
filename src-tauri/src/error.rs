use serde::{Serialize, Serializer};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{}", io_message(.0))]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    DuckDb(#[from] duckdb::Error),
    #[error("{}", crate::t!("error.unsupported", path = .0))]
    Unsupported(String),
    #[error("{}", crate::t!("error.notOpen", path = .0))]
    NotOpen(String),
    /// A query or filter with more than one statement.
    #[error("{}", crate::t!("error.query.oneAtATime"))]
    ManyStatements,
    /// The file is a cloud placeholder and reading it would download it.
    #[error("cloud-only: {0}")]
    CloudOnly(String),
    #[error("{0}")]
    Other(String),
    /// A model failing on one paper, not on every paper: an answer not in the question's shape,
    /// cut short or declined, or a request the provider turned down for what it held.
    #[error("{0}")]
    Paper(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A read macOS held back because the file is only in the cloud says so, rather than "resource deadlock avoided".
fn io_message(e: &std::io::Error) -> String {
    if crate::cloud::is_held_back(e) {
        crate::t!("error.cloudHeldBack")
    } else if e.kind() == std::io::ErrorKind::NotFound {
        // A file moved or deleted since, or a database query's rows, kept only while frds runs.
        crate::t!("error.notThere")
    } else {
        e.to_string()
    }
}

// Commands return errors to the UI as plain messages.
impl Serialize for Error {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}
