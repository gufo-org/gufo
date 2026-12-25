//! How compiling a grammar or stepping through it fails.

use std::collections::TryReserveError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The schema or an argument is invalid or unsupported: the reason,
    /// without the "JSON Schema: " prefix.
    Rejected(String),
    /// The schema is valid but no value satisfies it.
    Empty(String),
    /// An argument that is not a schema is invalid: the whole message.
    Argument(&'static str),
    /// A combined number has no JSON spelling: the parser's whole message.
    Unreadable(String),
    /// A resource limit or an invalid token while a request runs: the whole
    /// message.
    Runtime(&'static str),
    /// A token id outside the vocabulary.
    Range,
    /// An allocation sized by the input failed.
    NoMemory,
    /// A caller callback failed; it holds the cause.
    Stopped,
}

impl Failure {
    /// A fault of the schema, which best-effort tool grammars go on after.
    pub fn is_schema(&self) -> bool {
        matches!(self, Self::Rejected(_) | Self::Empty(_))
    }
}

impl From<TryReserveError> for Failure {
    fn from(_: TryReserveError) -> Self {
        Self::NoMemory
    }
}

pub type Result<T> = std::result::Result<T, Failure>;

pub fn invalid<T>(reason: impl Into<String>) -> Result<T> {
    Err(Failure::Rejected(reason.into()))
}

pub fn empty<T>(reason: impl Into<String>) -> Result<T> {
    Err(Failure::Empty(reason.into()))
}

/// `None` where no value satisfies one alternative, which leaves the others.
pub fn possible<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(Failure::Empty(_)) => Ok(None),
        Err(failure) => Err(failure),
    }
}

/// `None` where the schema is at fault, for best-effort tool grammars.
pub fn supported<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(failure) if failure.is_schema() => Ok(None),
        Err(failure) => Err(failure),
    }
}
