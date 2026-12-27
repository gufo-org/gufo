//! Decodes `POST /v1/audio/speech` bodies into the text, voice and options to
//! synthesize.
#![forbid(unsafe_code)]

mod options;
mod voice;

use gufo_json::{Limits, Value, parse_value};
use std::borrow::Cow;

pub const MAX_INPUT_BYTES: usize = 16 << 10;
pub const MAX_NEW_TOKENS: usize = 8192;

/// Whether a request may, or must, bring a kind of conditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Unsupported,
    Optional,
    Required,
}

/// What a request sets besides its strings.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Options {
    pub pcm: bool,
    pub sse: bool,
    pub speaker_embedding_only: bool,
    pub sample: bool,
    pub predictor_sample: bool,
    pub seed: u32,
    pub max_new_tokens: usize,
    pub top_k: usize,
    pub predictor_top_k: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub predictor_temperature: f32,
    pub predictor_top_p: f32,
    pub repetition_penalty: f32,
}

/// The strings of a request. Those it does not have are empty.
#[derive(Debug, Clone, Copy)]
pub struct Strings<'a> {
    pub text: &'a [u8],
    pub speaker: &'a [u8],
    pub language: &'a [u8],
    pub instruct: &'a [u8],
    pub reference_text: &'a [u8],
}

/// A rejected request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection {
    pub status: u16,
    pub code: &'static str,
    pub message: Cow<'static, [u8]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    Rejected(Rejection),
    /// The host failed and knows why.
    Stopped,
}

pub type Outcome<T> = Result<T, Failure>;

pub fn reject<T>(
    status: u16,
    code: &'static str,
    message: impl Into<Cow<'static, [u8]>>,
) -> Outcome<T> {
    Err(Failure::Rejected(Rejection { status, code, message: message.into() }))
}

pub fn bad_request<T>(code: &'static str, message: &'static str) -> Outcome<T> {
    reject(400, code, message.as_bytes())
}

/// What the model can be told about the voice.
#[derive(Clone, Copy)]
pub struct Conditioning<'a> {
    pub voices: &'a [Vec<u8>],
    pub default_voice: &'a [u8],
    pub unconditioned: bool,
    pub require_voice: bool,
    pub reference_presets: bool,
    pub reference_audio: Mode,
    pub instructions: Mode,
}

/// What the decoder asks of the server.
pub trait Host {
    fn serves_model(&mut self, name: &str) -> Outcome<bool>;
    /// Whether `voice` names a preset.
    fn preset(&mut self, voice: &[u8]) -> Outcome<bool>;
    /// Decodes the reference WAV, or returns why it is invalid.
    fn reference_audio(&mut self, base64: &str) -> Outcome<Result<(), Vec<u8>>>;
    /// Takes the strings, once the whole request is valid.
    fn accept(&mut self, strings: &Strings<'_>) -> Outcome<()>;
}

/// Decodes `body` with `options` holding the defaults, hands the strings to
/// `host`, and returns the decoded options.
pub fn decode(
    body: &[u8],
    conditioning: &Conditioning<'_>,
    mut options: Options,
    host: &mut impl Host,
) -> Outcome<Options> {
    // C++ caught every `json::parse` exception, out of memory included.
    let Ok(root) = parse_value(body, Limits::NONE) else {
        return bad_request("parse_error", "request body must be valid JSON");
    };
    // As in vLLM and the other OpenAI-compatible servers, unknown members are
    // ignored.
    if !matches!(root, Value::Object(_)) {
        return bad_request("invalid_body", "request body must be a JSON object");
    }
    let voice = root.get("voice");
    let (Some(Value::String(model)), Some(Value::String(input)), None | Some(Value::String(_))) =
        (root.get("model"), root.get("input"), voice)
    else {
        let message = "'model' and 'input' must be strings; 'voice' must be a string when supplied";
        return bad_request("invalid_parameter_type", message);
    };
    if !host.serves_model(model)? {
        return bad_request("invalid_model", "unsupported audio speech model");
    }
    if input.is_empty() {
        return bad_request("missing_input", "'input' must not be empty");
    }
    if input.len() > MAX_INPUT_BYTES {
        let message = "audio speech input exceeds 16384 UTF-8 bytes";
        return reject(413, "input_too_large", message.as_bytes());
    }
    let voice = voice::select(&root, voice.and_then(Value::as_str), conditioning, host)?;
    options.speaker_embedding_only = voice.speaker_embedding_only;
    options::read(&root, &mut options)?;
    host.accept(&Strings {
        text: input.as_bytes(),
        speaker: voice.speaker,
        language: gufo_json::access::member_str(&root, "language").as_bytes(),
        instruct: voice.instruct.as_bytes(),
        reference_text: voice.reference_text,
    })?;
    Ok(options)
}

#[cfg(test)]
mod tests;
