//! Decodes `POST /v1/audio/speech` bodies into the text, voice and options C++
//! synthesizes, with the checks, check order and error messages of the C++
//! decoder it replaces (`Speech` in src/cli/serve/audio_tts_api.cpp at Gufo
//! 0.37). See include/gufo/speech_request.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod options;
mod voice;

use gufo_ffi::guard;
use gufo_json::{Limits, Value, parse_value};
use std::borrow::Cow;
use std::ffi::{c_int, c_void};

pub const MAX_INPUT_BYTES: usize = 16 << 10;
pub const MAX_NEW_TOKENS: usize = 8192;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoSpeechDecode {
    Accepted = 0,
    Rejected = 1,
    Stopped = 2,
    Internal = 3,
}

/// `GufoSpeechMode`, which C++ checks against `ext::TtsConditioningMode`.
pub const UNSUPPORTED: u8 = 0;
pub const REQUIRED: u8 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSpeechText {
    pub data: *const u8,
    pub len: usize,
}

#[repr(C)]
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

type Bytes = *const u8;

#[repr(C)]
pub struct GufoSpeechHost {
    pub serves_model: Option<unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int>,
    pub preset: Option<unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int>,
    pub reference_audio:
        Option<unsafe extern "C" fn(*mut c_void, Bytes, usize, *mut Bytes, *mut usize) -> c_int>,
    pub accept: Option<unsafe extern "C" fn(*mut c_void, *const GufoSpeechStrings) -> c_int>,
    pub reject: Option<unsafe extern "C" fn(*mut c_void, i32, Bytes, usize, Bytes, usize)>,
}

/// A rejected request, as `Error(status, reason, message, code)` in
/// src/cli/serve/audio_tts_api.cpp answers it.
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
    Err(Failure::Rejected(Rejection {
        status,
        code,
        message: message.into(),
    }))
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
        entries
            .iter()
            .all(|entry| unsafe { text(*entry) }.is_some())
            .then_some(Self(entries))
    }

    pub fn iter(self) -> impl Iterator<Item = &'a [u8]> {
        // SAFETY: `new` checked each entry under the caller's guarantee.
        self.0
            .iter()
            .map(|entry| unsafe { text(*entry) }.unwrap_or_default())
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
        text: borrow(input.as_bytes()),
        speaker: borrow(voice.speaker),
        language: borrow(gufo_json::access::member_str(&root, "language").as_bytes()),
        instruct: borrow(voice.instruct.as_bytes()),
        reference_text: borrow(voice.reference_text),
    })?;
    Ok(options)
}

/// The callbacks, each verified present, with the context they take.
struct Callbacks {
    context: *mut c_void,
    serves_model: unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int,
    preset: unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int,
    reference_audio:
        unsafe extern "C" fn(*mut c_void, Bytes, usize, *mut Bytes, *mut usize) -> c_int,
    accept: unsafe extern "C" fn(*mut c_void, *const GufoSpeechStrings) -> c_int,
    reject: unsafe extern "C" fn(*mut c_void, i32, Bytes, usize, Bytes, usize),
}

/// An empty buffer's pointer may dangle; C++ gets null instead.
fn pointer(bytes: &[u8]) -> Bytes {
    if bytes.is_empty() {
        std::ptr::null()
    } else {
        bytes.as_ptr()
    }
}

fn borrow(bytes: &[u8]) -> GufoSpeechText {
    GufoSpeechText {
        data: pointer(bytes),
        len: bytes.len(),
    }
}

/// # Safety
/// As `gufo_ffi::input`, for the lifetime the caller picks.
#[allow(unsafe_code)]
unsafe fn text<'a>(text: GufoSpeechText) -> Option<&'a [u8]> {
    // SAFETY: the caller guarantees the range.
    unsafe { gufo_ffi::input(text.data, text.len) }
}

// SAFETY (every call below): the caller of `gufo_speech_decode` allows
// calling its callbacks with `context` until it returns, and each byte range
// passed outlives the call.
#[allow(unsafe_code)]
impl Callbacks {
    fn new(host: &GufoSpeechHost, context: *mut c_void) -> Option<Self> {
        Some(Self {
            context,
            serves_model: host.serves_model?,
            preset: host.preset?,
            reference_audio: host.reference_audio?,
            accept: host.accept?,
            reject: host.reject?,
        })
    }

    fn reject(&mut self, rejection: &Rejection<'_>) {
        let (code, message) = (rejection.code.as_bytes(), &*rejection.message);
        // SAFETY: see the impl.
        unsafe {
            (self.reject)(
                self.context,
                rejection.status,
                pointer(code),
                code.len(),
                pointer(message),
                message.len(),
            )
        };
    }
}

#[allow(unsafe_code)]
impl<'h> Host<'h> for Callbacks {
    fn serves_model(&mut self, name: &str) -> Outcome<'h, bool> {
        let name = name.as_bytes();
        // SAFETY: see the impl.
        flag(unsafe { (self.serves_model)(self.context, pointer(name), name.len()) })
    }

    fn preset(&mut self, voice: &[u8]) -> Outcome<'h, bool> {
        // SAFETY: see the impl.
        flag(unsafe { (self.preset)(self.context, pointer(voice), voice.len()) })
    }

    fn reference_audio(&mut self, base64: &str) -> Outcome<'h, Result<(), &'h [u8]>> {
        let (mut data, mut len) = (std::ptr::null(), 0usize);
        let (base64, call) = (base64.as_bytes(), self.reference_audio);
        // SAFETY: see the impl; `data` and `len` outlive the call.
        match unsafe {
            call(
                self.context,
                pointer(base64),
                base64.len(),
                &mut data,
                &mut len,
            )
        } {
            0 => Ok(Ok(())),
            // SAFETY: the host returned `len` bytes valid until the decode
            // returns.
            1 => Ok(Err(
                unsafe { gufo_ffi::input(data, len) }.ok_or(Failure::Internal)?
            )),
            _ => Err(Failure::Stopped),
        }
    }

    fn accept(&mut self, strings: &GufoSpeechStrings) -> Outcome<'h, ()> {
        // SAFETY: see the impl; `strings` outlives the call.
        match unsafe { (self.accept)(self.context, strings) } {
            0 => Ok(()),
            _ => Err(Failure::Stopped),
        }
    }
}

/// 1 true, 0 false, anything else a failed callback.
fn flag<'h>(result: c_int) -> Outcome<'h, bool> {
    match result {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Failure::Stopped),
    }
}

/// Decodes `body`, handing the strings to `host`, or rejects it. See
/// include/gufo/speech_request.h.
///
/// # Safety
/// `body` and each range in `conditioning` point to their length in readable
/// bytes, unchanged during the call, or their length is 0; `conditioning`,
/// `options` and `host` point to valid values; each callback may be called
/// with `context` until this returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_speech_decode(
    body: *const u8,
    len: usize,
    conditioning: *const GufoSpeechConditioning,
    options: *mut GufoSpeechOptions,
    host: *const GufoSpeechHost,
    context: *mut c_void,
) -> GufoSpeechDecode {
    guard(GufoSpeechDecode::Internal, || {
        // SAFETY: the caller passes valid pointers, or null.
        let (Some(body), Some(raw), Some(options), Some(host)) = (
            unsafe { gufo_ffi::input(body, len) },
            unsafe { conditioning.as_ref() },
            unsafe { options.as_mut() },
            unsafe { host.as_ref() },
        ) else {
            return GufoSpeechDecode::Internal;
        };
        // SAFETY: the caller guarantees every range in `raw`. A mode out of
        // range is a caller error too.
        let (Some(voices), Some(default_voice), true) = (
            unsafe { gufo_ffi::input(raw.voices, raw.voice_count) }
                .and_then(|voices| unsafe { Voices::new(voices) }),
            unsafe { text(raw.default_voice) },
            raw.reference_audio <= REQUIRED && raw.instructions <= REQUIRED,
        ) else {
            return GufoSpeechDecode::Internal;
        };
        let conditioning = Conditioning {
            voices,
            default_voice,
            unconditioned: raw.unconditioned != 0,
            require_voice: raw.require_voice != 0,
            reference_presets: raw.reference_presets != 0,
            reference_audio: raw.reference_audio,
            instructions: raw.instructions,
        };
        let Some(mut callbacks) = Callbacks::new(host, context) else {
            return GufoSpeechDecode::Internal;
        };
        match decode(body, &conditioning, *options, &mut callbacks) {
            Ok(decoded) => {
                *options = decoded;
                GufoSpeechDecode::Accepted
            }
            Err(Failure::Rejected(rejection)) => {
                callbacks.reject(&rejection);
                GufoSpeechDecode::Rejected
            }
            Err(Failure::Stopped) => GufoSpeechDecode::Stopped,
            Err(Failure::Internal) => GufoSpeechDecode::Internal,
        }
    })
}

#[cfg(test)]
mod tests;
