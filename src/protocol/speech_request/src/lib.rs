//! Decodes `POST /v1/audio/speech` bodies into the text, voice and options C++
//! synthesizes. `include/gufo/speech_request.h` has the types C++ shares.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod options;
mod voice;

use gufo_json::{Limits, Value, parse_value};
use std::borrow::Cow;

pub const MAX_INPUT_BYTES: usize = 16 << 10;
pub const MAX_NEW_TOKENS: usize = 8192;

/// `GufoSpeechMode`, which C++ checks against `ext::TtsConditioningMode`.
pub const UNSUPPORTED: u8 = 0;
pub const REQUIRED: u8 = 2;

pub use gufo_ffi::Text as GufoSpeechText;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSpeechConditioning {
    pub voices: *const GufoSpeechText,
    pub voice_count: usize,
    pub default_voice: GufoSpeechText,
    pub unconditioned: u8,
    pub require_voice: u8,
    pub reference_presets: u8,
    pub reference_audio: u8,
    pub instructions: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GufoSpeechOptions {
    pub pcm: u8,
    pub sse: u8,
    pub speaker_embedding_only: u8,
    pub sample: u8,
    pub predictor_sample: u8,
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

#[repr(C)]
pub struct GufoSpeechStrings {
    pub text: GufoSpeechText,
    pub speaker: GufoSpeechText,
    pub language: GufoSpeechText,
    pub instruct: GufoSpeechText,
    pub reference_text: GufoSpeechText,
}

/// A rejected request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rejection<'a> {
    pub status: i32,
    pub code: &'static str,
    pub message: Cow<'a, [u8]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure<'a> {
    Rejected(Rejection<'a>),
    /// A callback failed; the host recorded why.
    Stopped,
    /// A caller or decoder bug.
    Internal,
}

pub type Outcome<'a, T> = Result<T, Failure<'a>>;

pub fn reject<'a, T>(
    status: i32,
    code: &'static str,
    message: impl Into<Cow<'a, [u8]>>,
) -> Outcome<'a, T> {
    Err(Failure::Rejected(Rejection { status, code, message: message.into() }))
}

pub fn bad_request<'a, T>(code: &'static str, message: &'static str) -> Outcome<'a, T> {
    reject(400, code, message.as_bytes())
}

/// The registered voices, each a byte range the caller keeps valid.
#[derive(Clone, Copy)]
pub struct Voices<'a>(&'a [GufoSpeechText]);

#[allow(unsafe_code)]
impl<'a> Voices<'a> {
    /// The voices, or `None` when an entry is null with a nonzero length.
    ///
    /// # Safety
    /// Each entry points to its length in bytes readable and unchanged for
    /// `'a`, or its length is 0.
    pub unsafe fn new(entries: &'a [GufoSpeechText]) -> Option<Self> {
        // SAFETY: the caller guarantees each entry.
        entries.iter().all(|entry| unsafe { entry.get() }.is_some()).then_some(Self(entries))
    }

    pub fn iter(self) -> impl Iterator<Item = &'a [u8]> {
        // SAFETY: `new` checked each entry under the caller's guarantee.
        self.0.iter().map(|entry| unsafe { entry.get() }.unwrap_or_default())
    }
}

/// `TtsService::conditioning()` with its voices.
#[derive(Clone, Copy)]
pub struct Conditioning<'a> {
    pub voices: Voices<'a>,
    pub default_voice: &'a [u8],
    pub unconditioned: bool,
    pub require_voice: bool,
    pub reference_presets: bool,
    pub reference_audio: u8,
    pub instructions: u8,
}

/// What the decoder asks of C++. `'h` bounds what the host lends back.
pub trait Host<'h> {
    fn serves_model(&mut self, name: &str) -> Outcome<'h, bool>;
    /// Whether `voice` names a preset.
    fn preset(&mut self, voice: &[u8]) -> Outcome<'h, bool>;
    /// Decodes the reference WAV, or returns why it is invalid.
    fn reference_audio(&mut self, base64: &str) -> Outcome<'h, Result<(), &'h [u8]>>;
    /// Takes the strings, valid during the call only.
    fn accept(&mut self, strings: &GufoSpeechStrings) -> Outcome<'h, ()>;
}

/// Decodes `body` with `options` holding the defaults, hands the strings to
/// `host`, and returns the decoded options.
pub fn decode<'h>(
    body: &[u8],
    conditioning: &Conditioning<'_>,
    mut options: GufoSpeechOptions,
    host: &mut impl Host<'h>,
) -> Outcome<'h, GufoSpeechOptions> {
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
    options.speaker_embedding_only = u8::from(voice.speaker_embedding_only);
    options::read(&root, &mut options)?;
    host.accept(&GufoSpeechStrings {
        text: GufoSpeechText::new(input.as_bytes()),
        speaker: GufoSpeechText::new(voice.speaker),
        language: GufoSpeechText::new(gufo_json::access::member_str(&root, "language").as_bytes()),
        instruct: GufoSpeechText::new(voice.instruct.as_bytes()),
        reference_text: GufoSpeechText::new(voice.reference_text),
    })?;
    Ok(options)
}

#[cfg(test)]
mod tests;
