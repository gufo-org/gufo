//! Decodes `POST /v1/embeddings`, `/embeddings` and `/embedding` bodies into
//! the inputs and options C++ embeds, with the checks, check order and error
//! messages of the C++ decoder it replaces (`Embed` in
//! src/serving/api/embeddings_api.cpp at Gufo 0.37). See
//! include/gufo/embedding_request.h.
#![forbid(unsafe_code)]

mod error;
mod input;
mod options;

use error::bad_request;
pub use error::{Failure, Outcome, Rejection};
use gufo_json::access::non_null;
use gufo_json::{Limits, Value, ValueError, parse_value};
use input::Draft;
pub use input::looks_like_audio;

pub const MAX_IMAGES: usize = 32;
pub const MAX_AUDIO: usize = 32;
pub const MAX_VIDEOS: usize = 32;
pub const MAX_IMAGE_SOFT_TOKENS: usize = 1120;

/// `ext::EmbeddingPart::Type`, plus one spelling of an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoEmbeddingPart {
    Text,
    Image,
    Audio,
    Video,
    /// A `multimodal_data` image: the caller prepends "data:image/jpeg;base64,".
    JpegBase64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GufoEmbeddingOptions {
    pub native: u8,
    pub base64: u8,
    pub truncate: u8,
    pub video_timestamps: u8,
    pub video_truncate_overflow: u8,
    pub image_soft_tokens: u32,
    pub video_max_soft_tokens: u32,
    pub dimensions: u64,
    pub video_max_frames: u64,
    pub video_fps: f64,
}

/// What the decoder asks of the server.
pub trait Host {
    fn serves_model(&mut self, name: &str) -> Outcome<bool>;
    /// The prefix of the prompt `name`, or `None` for an unknown name.
    fn prompt(&mut self, name: &[u8]) -> Outcome<Option<Vec<u8>>>;
    /// Starts the next input.
    fn input(&mut self) -> Outcome<()>;
    /// Appends a part to the current input.
    fn part(&mut self, kind: GufoEmbeddingPart, value: &[u8]) -> Outcome<()>;
}

/// `json::parse(body)` as `Embed` caught it: every failure is a 400
/// `parse_error` with the exception's message.
fn parse(body: &[u8]) -> Outcome<Value> {
    match parse_value(body, Limits::NONE) {
        Ok(value) => Ok(value),
        Err(ValueError::Rejected(reason)) => {
            bad_request("parse_error", format!("JSON parse error: {reason}"))
        }
        // libstdc++'s `std::bad_alloc::what()`.
        Err(ValueError::NoMemory) => bad_request("parse_error", "std::bad_alloc"),
        Err(ValueError::TooLarge | ValueError::Internal) => Err(Failure::Internal),
    }
}

/// Decodes `body` with `options` holding the route and defaults, emits the
/// inputs to `host`, and returns the decoded options.
pub fn decode(
    body: &[u8],
    default_prompt: &[u8],
    mut options: GufoEmbeddingOptions,
    host: &mut impl Host,
) -> Outcome<GufoEmbeddingOptions> {
    let root = parse(body)?;
    if !matches!(root, Value::Object(_)) {
        return bad_request("invalid_request_body", "request body must be a JSON object");
    }
    // As in llama.cpp, TEI, vLLM and Ollama, unknown members are ignored.
    if let Some(model) = non_null(&root, "model") {
        let Value::String(model) = model else {
            return bad_request("invalid_parameter_type", "'model' must be a string");
        };
        // An empty name selects the loaded model, as a missing one does.
        if !model.is_empty() && !host.serves_model(model)? {
            return Err(Failure::Rejected(Rejection {
                status: 404,
                code: "model_not_found",
                message: "requested embedding model is not loaded".into(),
            }));
        }
    }
    // As in llama.cpp, `input` takes precedence over the legacy `content`,
    // and `content` selects the native form on either route.
    let input = match non_null(&root, "input") {
        Some(input) => Some(input),
        None => {
            let content = non_null(&root, "content");
            options.native |= u8::from(content.is_some());
            content
        }
    };
    let Some(input) = input else {
        return bad_request("missing_input", "'input' or 'content' is required");
    };
    let draft = Draft::read(input, options.native != 0)?;
    options::output(&root, &mut options)?;
    let prompt = options::prompt(&root, default_prompt, host)?;
    options::encoding(&root, &mut options)?;
    draft.emit(prompt.as_ref(), host)?;
    Ok(options)
}

#[cfg(test)]
mod tests;
