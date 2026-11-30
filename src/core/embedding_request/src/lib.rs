//! Decodes `POST /v1/embeddings`, `/embeddings` and `/embedding` bodies into
//! the inputs and options C++ embeds, with the checks, check order and error
//! messages of the C++ decoder it replaces (`Embed` in
//! src/cli/serve/embeddings_api.cpp at Gufo 0.37). See
//! include/gufo/embedding_request.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod error;
mod input;
mod options;

use error::bad_request;
pub use error::{Failure, Outcome, Rejection};
use gufo_ffi::guard;
use gufo_json::access::non_null;
use gufo_json::{Limits, Value, ValueError, parse_value};
use input::Draft;
pub use input::looks_like_audio;
use std::ffi::{c_int, c_void};

pub const MAX_IMAGES: usize = 32;
pub const MAX_AUDIO: usize = 32;
pub const MAX_VIDEOS: usize = 32;
pub const MAX_IMAGE_SOFT_TOKENS: usize = 1120;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoEmbeddingDecode {
    Accepted = 0,
    Rejected = 1,
    NoMemory = 2,
    Stopped = 3,
    Internal = 4,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoEmbeddingPart {
    Text = 0,
    Image = 1,
    Audio = 2,
    Video = 3,
    JpegBase64 = 4,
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

type Bytes = *const u8;

#[repr(C)]
pub struct GufoEmbeddingHost {
    pub serves_model: Option<unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int>,
    pub prompt:
        Option<unsafe extern "C" fn(*mut c_void, Bytes, usize, *mut Bytes, *mut usize) -> c_int>,
    pub input: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    pub part: Option<unsafe extern "C" fn(*mut c_void, GufoEmbeddingPart, Bytes, usize) -> c_int>,
    pub reject: Option<unsafe extern "C" fn(*mut c_void, i32, Bytes, usize, Bytes, usize)>,
}

/// What the decoder asks of C++.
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
        if !host.serves_model(model)? {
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

/// The callbacks, each verified present, with the context they take.
struct Callbacks {
    context: *mut c_void,
    serves_model: unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int,
    prompt: unsafe extern "C" fn(*mut c_void, Bytes, usize, *mut Bytes, *mut usize) -> c_int,
    input: unsafe extern "C" fn(*mut c_void) -> c_int,
    part: unsafe extern "C" fn(*mut c_void, GufoEmbeddingPart, Bytes, usize) -> c_int,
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

// SAFETY (every call below): the caller of `gufo_embedding_decode` allows
// calling its callbacks with `context` until it returns, and each byte range
// passed outlives the call.
#[allow(unsafe_code)]
impl Callbacks {
    fn new(host: &GufoEmbeddingHost, context: *mut c_void) -> Option<Self> {
        Some(Self {
            context,
            serves_model: host.serves_model?,
            prompt: host.prompt?,
            input: host.input?,
            part: host.part?,
            reject: host.reject?,
        })
    }

    fn reject(&mut self, rejection: &Rejection) {
        let (code, message) = (rejection.code.as_bytes(), rejection.message.as_bytes());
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
impl Host for Callbacks {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        let name = name.as_bytes();
        // SAFETY: see the impl.
        match unsafe { (self.serves_model)(self.context, pointer(name), name.len()) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Failure::Stopped),
        }
    }

    fn prompt(&mut self, name: &[u8]) -> Outcome<Option<Vec<u8>>> {
        let (mut data, mut len) = (std::ptr::null(), 0usize);
        // SAFETY: see the impl; `data` and `len` outlive the call.
        match unsafe { (self.prompt)(self.context, pointer(name), name.len(), &mut data, &mut len) }
        {
            0 => Ok(None),
            1 => {
                // SAFETY: the host returned `len` bytes valid until the
                // decode returns.
                let prefix = unsafe { gufo_ffi::input(data, len) }.ok_or(Failure::Internal)?;
                let mut copy = Vec::new();
                copy.try_reserve_exact(prefix.len())?;
                copy.extend_from_slice(prefix);
                Ok(Some(copy))
            }
            _ => Err(Failure::Stopped),
        }
    }

    fn input(&mut self) -> Outcome<()> {
        // SAFETY: see the impl.
        match unsafe { (self.input)(self.context) } {
            0 => Ok(()),
            _ => Err(Failure::Stopped),
        }
    }

    fn part(&mut self, kind: GufoEmbeddingPart, value: &[u8]) -> Outcome<()> {
        // SAFETY: see the impl.
        match unsafe { (self.part)(self.context, kind, pointer(value), value.len()) } {
            0 => Ok(()),
            _ => Err(Failure::Stopped),
        }
    }
}

/// Decodes `body` and emits the inputs to `host`, or rejects it. See
/// include/gufo/embedding_request.h.
///
/// # Safety
/// Each byte range points to its length in readable bytes, unchanged during
/// the call, or its length is 0; `options` and `host` point to valid values;
/// each callback may be called with `context` until this returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embedding_decode(
    body: *const u8,
    len: usize,
    default_prompt_name: *const u8,
    default_prompt_name_len: usize,
    options: *mut GufoEmbeddingOptions,
    host: *const GufoEmbeddingHost,
    context: *mut c_void,
) -> GufoEmbeddingDecode {
    guard(GufoEmbeddingDecode::Internal, || {
        // SAFETY: the caller guarantees both byte ranges.
        let (Some(body), Some(default_prompt)) = (unsafe { gufo_ffi::input(body, len) }, unsafe {
            gufo_ffi::input(default_prompt_name, default_prompt_name_len)
        }) else {
            return GufoEmbeddingDecode::Internal;
        };
        // SAFETY: the caller passes valid `options` and `host`, or null.
        let (Some(options), Some(host)) = (unsafe { options.as_mut() }, unsafe { host.as_ref() })
        else {
            return GufoEmbeddingDecode::Internal;
        };
        let Some(mut callbacks) = Callbacks::new(host, context) else {
            return GufoEmbeddingDecode::Internal;
        };
        match decode(body, default_prompt, *options, &mut callbacks) {
            Ok(decoded) => {
                *options = decoded;
                GufoEmbeddingDecode::Accepted
            }
            Err(Failure::Rejected(rejection)) => {
                callbacks.reject(&rejection);
                GufoEmbeddingDecode::Rejected
            }
            Err(Failure::NoMemory) => GufoEmbeddingDecode::NoMemory,
            Err(Failure::Stopped) => GufoEmbeddingDecode::Stopped,
            Err(Failure::Internal) => GufoEmbeddingDecode::Internal,
        }
    })
}

#[cfg(test)]
mod tests;
