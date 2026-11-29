//! Decodes `POST /v1/videos` bodies (JSON or multipart) into the values C++
//! builds a `VideoJobRequest` from, with the checks, check order and error
//! messages of the C++ decoder it replaces (`CreateVideo` in src/cli/serve/
//! video_api.cpp at Gufo 0.37). The checks that need the provider's preset
//! stay in C++. See include/gufo/video_request.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod body;
mod form;
mod options;

pub use gufo_ffi::Text as GufoVideoText;
use std::borrow::Cow;
use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoVideoDecode {
    Accepted = 0,
    Rejected = 1,
    NoMemory = 2,
    Stopped = 3,
    MultipartInternal = 4,
    Internal = 5,
}

#[repr(C)]
pub struct GufoVideoRequest {
    pub content_type: GufoVideoText,
    pub body: GufoVideoText,
}

/// Borrowed; the keyframe sources are `GufoVideoKeyframe`.
#[repr(C)]
pub struct GufoVideoAccepted {
    pub model: GufoVideoText,
    pub prompt: GufoVideoText,
    pub size: GufoVideoText,
    pub seconds: GufoVideoText,
    pub preset: GufoVideoText,
    pub output_format: GufoVideoText,
    pub first_frame: GufoVideoText,
    pub last_frame: GufoVideoText,
    pub seed: u64,
    pub duration_frames: i32,
    pub frames: i32,
    pub selected_frame: i32,
    pub first_frame_source: u8,
    pub last_frame_source: u8,
}

type Bytes = *const u8;
type NormalizeModel = unsafe extern "C" fn(*mut c_void, Bytes, usize) -> c_int;
type Frames =
    unsafe extern "C" fn(*mut c_void, Bytes, usize, *mut i32, *mut GufoVideoText) -> c_int;
type Accept = unsafe extern "C" fn(*mut c_void, *const GufoVideoAccepted) -> c_int;
type Reject = unsafe extern "C" fn(*mut c_void, i32, Bytes, usize, Bytes, usize);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoVideoHost {
    pub normalize_model: Option<NormalizeModel>,
    pub duration_frames: Option<Frames>,
    pub accept: Option<Accept>,
    pub reject: Option<Reject>,
}

/// As `GufoVideoDecode`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// A status (400, or 415 for a body that is neither JSON nor a form),
    /// a code and a message.
    Rejected(i32, &'static str, Cow<'static, [u8]>),
    NoMemory,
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

/// What the decoder asks of C++.
pub trait Host {
    /// True when `VideoJobService::normalize_model` maps `name` to
    /// "minimax-h3", false when it keeps it.
    fn normalize_model(&mut self, name: &[u8]) -> Outcome<bool>;
    /// The frame count, or the provider's message for a 400.
    fn duration_frames(&mut self, seconds: &[u8]) -> Outcome<Result<i32, Vec<u8>>>;
    /// Takes the decoded request, borrowed from the body during the call.
    fn accept(&mut self, accepted: &GufoVideoAccepted) -> Outcome<()>;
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

/// The host's callbacks, each checked present before the decode, and its
/// context; their types tell them apart.
#[derive(Clone, Copy)]
struct Callbacks(NormalizeModel, Frames, Accept, *mut c_void);

// SAFETY (every call below): the caller of `gufo_video_decode` allows calling
// its callbacks with the context until it returns, and each pointer passed
// outlives the call.
#[allow(unsafe_code)]
impl Host for Callbacks {
    fn normalize_model(&mut self, name: &[u8]) -> Outcome<bool> {
        let (Self(call, _, _, context), name) = (*self, GufoVideoText::new(name));
        // SAFETY: see the impl.
        match unsafe { call(context, name.data, name.len) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Failure::Stopped),
        }
    }

    fn duration_frames(&mut self, seconds: &[u8]) -> Outcome<Result<i32, Vec<u8>>> {
        let (Self(_, call, _, context), seconds) = (*self, GufoVideoText::new(seconds));
        let (mut frames, mut error) = (0, seconds);
        // SAFETY: see the impl; `frames` and `error` outlive the call.
        match unsafe { call(context, seconds.data, seconds.len, &mut frames, &mut error) } {
            0 => Ok(Ok(frames)),
            // SAFETY: C++ keeps the message until the decode returns.
            1 => unsafe { error.get() }.map_or(Err(Failure::Internal), |m| Ok(Err(body::copy(m)?))),
            _ => Err(Failure::Stopped),
        }
    }

    fn accept(&mut self, accepted: &GufoVideoAccepted) -> Outcome<()> {
        let Self(_, _, call, context) = *self;
        // SAFETY: see the impl.
        match unsafe { call(context, accepted) } {
            0 => Ok(()),
            _ => Err(Failure::Stopped),
        }
    }
}

/// Decodes `request`, reporting through `host`. See
/// include/gufo/video_request.h.
///
/// # Safety
/// Each range in `request` points to its length in readable bytes, unchanged
/// during the call, or its length is 0; `request` and `host` point to valid
/// values; each callback may be called with `context` until this returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_video_decode(
    request: *const GufoVideoRequest,
    host: *const GufoVideoHost,
    context: *mut c_void,
) -> GufoVideoDecode {
    use GufoVideoDecode as Status;
    gufo_ffi::guard(Status::Internal, || {
        // SAFETY: the caller passes valid pointers, or null, and each range.
        let (Some(request), Some(&host)) = (unsafe { (request.as_ref(), host.as_ref()) }) else {
            return Status::Internal;
        };
        let (Some(normalize_model), Some(duration_frames), Some(accept), Some(reject)) = (
            host.normalize_model,
            host.duration_frames,
            host.accept,
            host.reject,
        ) else {
            return Status::Internal;
        };
        // SAFETY: as above.
        let (Some(content_type), Some(body)) =
            (unsafe { (request.content_type.get(), request.body.get()) })
        else {
            return Status::Internal;
        };
        let mut host = Callbacks(normalize_model, duration_frames, accept, context);
        match decode(content_type, body, &mut host) {
            Ok(()) => Status::Accepted,
            Err(Failure::Rejected(status, code, message)) => {
                let (c, m) = (code.as_bytes(), &message[..]);
                let (c, m) = (GufoVideoText::new(c), GufoVideoText::new(m));
                // SAFETY: the caller allows calling `reject` with `context`.
                unsafe { reject(context, status, c.data, c.len, m.data, m.len) };
                Status::Rejected
            }
            Err(Failure::NoMemory) => Status::NoMemory,
            Err(Failure::Stopped) => Status::Stopped,
            Err(Failure::MultipartInternal) => Status::MultipartInternal,
            Err(Failure::Internal) => Status::Internal,
        }
    })
}

#[cfg(test)]
mod tests;
