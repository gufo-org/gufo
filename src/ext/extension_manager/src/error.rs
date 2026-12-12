//! How a command ends early. `Message` is what C++ printed as
//! `Error: <what()>`; the others become the statuses of the C interface.

use gufo_json::ValueError;
use std::collections::TryReserveError;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A refused command or a failed step, with the text gufo prints. A host
    /// `std::exception` arrives as its `what()`.
    Message(Vec<u8>),
    /// A callback recorded a C++ exception the caller rethrows.
    Stopped,
    NoMemory,
    /// A caller or crate bug.
    Internal,
}

pub type Result<T> = std::result::Result<T, Error>;

impl From<TryReserveError> for Error {
    fn from(_: TryReserveError) -> Self {
        Self::NoMemory
    }
}

/// A message from its parts.
pub fn fail(parts: &[&[u8]]) -> Error {
    Error::Message(parts.concat())
}

/// `json::parse`'s exception text, or the status it maps to.
pub fn json(error: ValueError) -> Error {
    match error {
        ValueError::Rejected(reason) => fail(&[b"JSON parse error: ", reason.as_bytes()]),
        ValueError::NoMemory => Error::NoMemory,
        ValueError::TooLarge | ValueError::Internal => Error::Internal,
    }
}

/// Parses JSON text as `json::parse` does.
pub fn parse(text: &[u8]) -> Result<gufo_json::Value> {
    gufo_json::parse_value(text, gufo_json::Limits::NONE).map_err(json)
}

/// Writes `value` as `json::Value::dump` does.
pub fn dump(value: &gufo_json::Value) -> Result<String> {
    Ok(gufo_json::dump(value, gufo_json::Numbers::Canonical)?)
}
