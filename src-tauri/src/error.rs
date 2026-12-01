use serde::{Serialize, Serializer};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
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
}

pub type Result<T> = std::result::Result<T, Error>;

// Commands return errors to the UI as plain messages.
impl Serialize for Error {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}
