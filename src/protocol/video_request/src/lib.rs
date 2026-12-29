//! Decodes `POST /v1/videos` bodies (JSON or multipart), with the checks, check
//! order and error messages of `CreateVideo` in C++ at Gufo 0.37. The checks
//! that need the provider's preset are the route's.
#![forbid(unsafe_code)]

mod body;
mod form;
mod options;

use std::borrow::Cow;

/// The most references a request may have, of all kinds together.
pub const MAX_REFERENCES: usize = 12;

/// A media file of the request: an image for the first or last frame, or a
/// reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attachment<'a> {
    None,
    Upload(&'a [u8]),
    /// A `data:` URL, not decoded.
    DataUrl(&'a [u8]),
    /// Something else, which the caller refuses.
    Invalid,
}

/// A decoded request, borrowed from the body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accepted<'a> {
    pub model: &'a [u8],
    pub prompt: &'a [u8],
    pub size: &'a [u8],
    /// Empty when the request leaves the length to the sound of its references.
    pub seconds: &'a [u8],
    pub preset: &'a [u8],
    pub output_format: &'a [u8],
    pub first_frame: Attachment<'a>,
    pub last_frame: Attachment<'a>,
    /// Images, videos and audio files in the order the prompt numbers them.
    /// None of them is `Attachment::None`.
    pub references: Vec<Attachment<'a>>,
    pub seed: u64,
    /// The frames of `seconds`; `None` when that is empty.
    pub duration_frames: Option<i32>,
    pub frames: Option<i32>,
    pub selected_frame: Option<i32>,
    /// Denoising steps instead of the preset's.
    pub steps: Option<i32>,
    /// The video's shape, "16:9"; empty for the size's own.
    pub aspect_ratio: &'a [u8],
}

/// Why a request was not accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// A status (400, or 415 for a body that is neither JSON nor a form),
    /// a code and a message.
    Rejected(i32, &'static str, Cow<'static, [u8]>),
    NoMemory,
    /// The host stopped the decode.
    Stopped,
    MultipartInternal,
    Internal,
}

pub type Outcome<T> = Result<T, Failure>;

pub fn reject<T>(
    status: i32,
    code: &'static str,
    message: impl Into<Cow<'static, [u8]>>,
) -> Outcome<T> {
    Err(Failure::Rejected(status, code, message.into()))
}

/// A 400 with `code` and a constant message.
pub fn bad_request<T>(code: &'static str, message: &'static str) -> Outcome<T> {
    reject(400, code, message.as_bytes())
}

/// What the decoder asks of the server.
pub trait Host {
    /// Whether `name` is another name of the server for "minimax-h3".
    fn is_alias(&mut self, name: &[u8]) -> Outcome<bool>;
    /// The frame count, or the provider's message for a 400.
    fn duration_frames(&mut self, seconds: &[u8]) -> Outcome<Result<i32, Vec<u8>>>;
    /// Takes the decoded request, borrowed from the body during the call.
    fn accept(&mut self, accepted: &Accepted<'_>) -> Outcome<()>;
}

/// Decodes `body`, read as a form when `content_type` names one; on
/// success `host` has accepted it.
pub fn decode(content_type: &[u8], body: &[u8], host: &mut impl Host) -> Outcome<()> {
    if let Some(fields) = form::read(content_type, body)? {
        return body::decode(form::Fields::Form(&fields), host);
    }
    match form::json(content_type, body)? {
        gufo_json::Value::Object(object) => body::decode(form::Fields::Json(&object), host),
        _ => bad_request("invalid_body", "request body must be a JSON object"),
    }
}

#[cfg(test)]
mod tests;
