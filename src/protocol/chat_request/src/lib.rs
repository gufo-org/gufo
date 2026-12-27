//! Decodes Chat Completions, Responses and Messages request bodies into the
//! request C++ builds (`ChatRequest`), with the checks, check order, error
//! messages and image reads of the C++ decoders it replaces
//! (openai_chat.cpp and api_routes.cpp of Gufo 0.35). The
//! grammar compiler, the runtime's check of the sampling options and the
//! compatibility check of Responses and Messages stay C++ and run through the
//! host (`GufoChatHost`); see include/gufo/chat_request.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod anthropic;
mod chat;
mod compatibility;
pub mod completion;
mod content;
mod draft;
mod error;
mod fields;
mod host;
pub mod lora;
mod message;
mod options;
mod reasoning;
mod responses;
mod sampling;
mod stops;
mod tool_choice;
mod tools;

use draft::{Draft, Reasoning};
pub use error::{Failure, Outcome, Rejection};
pub use gufo_ffi::Text as GufoChatBytes;
use gufo_ffi::guard_or;
use host::{Callbacks, Host};
pub use host::{GufoChatEvent, GufoChatHost, GufoChatMessage, GufoChatRejection, HostField};
pub use options::*;
pub use sampling::GufoChatSampling;
use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoChatDecode {
    Accepted = 0,
    Rejected = 1,
    NoMemory = 2,
    Stopped = 3,
    Internal = 4,
}

/// `GufoChatApi`, as a raw value so unknown ones are a caller bug.
pub type GufoChatApi = i32;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoChatReasoning {
    pub enabled: i32,
    pub effort: i32,
    pub preserve_thinking: i32,
    pub has_budget: u8,
    pub budget_tokens: u64,
}

#[repr(C)]
pub struct GufoChatDefaults {
    pub model_id: GufoChatBytes,
    pub reasoning: GufoChatReasoning,
    pub lora_count: usize,
    pub max_tokens: u64,
}

/// The decode's view of `GufoChatDefaults`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Defaults {
    pub model_id: String,
    pub reasoning: Reasoning,
    pub lora_count: usize,
    /// Responses and Messages: the limit of a request without one.
    pub max_tokens: u64,
}

fn optional_bool(raw: i32) -> Option<Option<bool>> {
    match raw {
        -1 => Some(None),
        0 => Some(Some(false)),
        1 => Some(Some(true)),
        _ => None,
    }
}

impl GufoChatReasoning {
    fn decode(&self) -> Option<Reasoning> {
        Some(Reasoning {
            enabled: optional_bool(self.enabled)?,
            effort: match self.effort {
                -1 => None,
                raw => Some(u8::try_from(raw).ok().filter(|effort| *effort <= host::EFFORT_MAX)?),
            },
            preserve_thinking: optional_bool(self.preserve_thinking)?,
            budget_tokens: match self.has_budget {
                0 => None,
                1 => Some(self.budget_tokens),
                _ => return None,
            },
        })
    }
}

#[allow(unsafe_code)]
impl GufoChatDefaults {
    /// # Safety
    /// The byte range is readable for the call.
    unsafe fn decode(&self) -> Result<Defaults, GufoChatDecode> {
        // SAFETY: as the caller guarantees for `decode_inner`.
        let defaults = unsafe { self.decode_inner() }.ok_or(GufoChatDecode::Internal)?;
        defaults.map_err(|_| GufoChatDecode::NoMemory)
    }

    /// # Safety
    /// As for `decode`.
    unsafe fn decode_inner(&self) -> Option<Result<Defaults, Failure>> {
        // SAFETY: the caller guarantees the model id bytes.
        let model = unsafe { gufo_ffi::input(self.model_id.data, self.model_id.len) }?;
        let reasoning = self.reasoning.decode()?;
        let owned = || -> Result<Defaults, Failure> {
            // Served names are UTF-8; others reach messages as replacements.
            let model_id = match std::str::from_utf8(model) {
                Ok(model) => fields::copy(model)?,
                Err(_) => String::from_utf8_lossy(model).into_owned(),
            };
            Ok(Defaults {
                model_id,
                lora_count: self.lora_count,
                reasoning,
                max_tokens: self.max_tokens,
            })
        };
        Some(owned())
    }
}

/// Which body a decode reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Api {
    Chat,
    Responses,
    Messages,
}

impl Api {
    fn from_raw(raw: GufoChatApi) -> Option<Self> {
        Some(match raw {
            0 => Self::Chat,
            1 => Self::Responses,
            2 => Self::Messages,
            _ => return None,
        })
    }
}

/// Decodes `body` as `api` reads it; the draft is complete only on success.
pub fn decode(
    api: Api,
    body: &[u8],
    defaults: &Defaults,
    host: &mut impl Host,
) -> Result<Draft, Failure> {
    match api {
        Api::Chat => chat::decode(body, defaults, host),
        Api::Responses => responses::decode(body, defaults, host),
        Api::Messages => anthropic::decode(body, defaults, host),
    }
}

fn run(api: Api, body: &[u8], defaults: &Defaults, host: &mut Callbacks) -> GufoChatDecode {
    let result = decode(api, body, defaults, host).and_then(|draft| draft.emit(host));
    match result {
        Ok(()) => GufoChatDecode::Accepted,
        Err(Failure::Rejected(rejection)) => {
            host.reject(rejection.status, rejection.code, &rejection.message);
            GufoChatDecode::Rejected
        }
        Err(Failure::HostRejected) => GufoChatDecode::Rejected,
        // Every caller names its rejection; an unnamed one is a bug.
        Err(Failure::Invalid(_)) | Err(Failure::Internal) => GufoChatDecode::Internal,
        Err(Failure::NoMemory) => GufoChatDecode::NoMemory,
        Err(Failure::Stopped) => GufoChatDecode::Stopped,
    }
}

/// Decodes `body` as `api` reads it and emits the request to `host`, or
/// rejects it. See include/gufo/chat_request.h.
///
/// # Safety
/// `body` points to `len` readable bytes, unchanged during the call, or `len`
/// is 0; `defaults` and `host` point to valid values whose byte ranges are
/// readable; each callback may be called with `context` until this returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_chat_decode(
    api: GufoChatApi,
    body: *const u8,
    len: usize,
    defaults: *const GufoChatDefaults,
    host: *const GufoChatHost,
    context: *mut c_void,
) -> GufoChatDecode {
    guard_or(GufoChatDecode::Internal, || {
        let api = Api::from_raw(api)?;
        // SAFETY: the caller guarantees `len` readable bytes.
        let body = unsafe { gufo_ffi::input(body, len) }?;
        // SAFETY: the caller passes valid `defaults` and `host` or null.
        let (Some(defaults), Some(host)) = (unsafe { defaults.as_ref() }, unsafe { host.as_ref() })
        else {
            return None;
        };
        // SAFETY: the caller guarantees the byte ranges `defaults` names.
        let defaults = match unsafe { defaults.decode() } {
            Ok(defaults) => defaults,
            Err(status) => return Some(status),
        };
        let mut callbacks = Callbacks::new(host, context)?;
        Some(run(api, body, &defaults, &mut callbacks))
    })
}

#[cfg(test)]
mod tests;
