//! The rejection the C++ decoder answered with, and the other failures.

/// A rejected request, as `Error(status, message, code)` in
/// src/cli/serve/embeddings_api.cpp answers it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection {
    pub status: i32,
    pub code: &'static str,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    Rejected(Rejection),
    NoMemory,
    /// A callback failed; the host recorded why.
    Stopped,
    /// A caller or decoder bug.
    Internal,
}

pub type Outcome<T> = Result<T, Failure>;

impl From<std::collections::TryReserveError> for Failure {
    fn from(_: std::collections::TryReserveError) -> Self {
        Self::NoMemory
    }
}

/// `BadRequest(message, code)`.
pub fn bad_request<T>(code: &'static str, message: impl Into<String>) -> Outcome<T> {
    Err(Failure::Rejected(Rejection {
        status: 400,
        code,
        message: message.into(),
    }))
}
