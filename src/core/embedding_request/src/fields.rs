//! `json::Value` accessors as the C++ decoder used them, and the rejection
//! it answered with.

use gufo_json::Value;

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

/// `Optional(root, name)`: the first member named `name`, unless it is null.
pub fn optional<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
    value
        .get(name)
        .filter(|value| !matches!(value, Value::Null))
}

/// `as_double()`: the number, or 0 for other values.
pub fn as_double(value: &Value) -> f64 {
    value.as_number().map_or(0.0, |number| number.value())
}

/// `as_size(0)`: a nonnegative integral number below 2^bits(size_t), or 0.
pub fn as_size(value: &Value) -> usize {
    let Some(number) = value.as_number() else {
        return 0;
    };
    let number = number.value();
    // The exclusive bound, which the largest size_t rounds up to as a double.
    let bound = 2f64.powi(usize::BITS as i32);
    if !number.is_finite() || number < 0.0 || number.floor() != number || number >= bound {
        return 0;
    }
    number as usize
}
