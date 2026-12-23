//! The option checks for C++ callers that hold a parsed body: raw
//! Completions, and the options of Responses and Messages. They pass the
//! members, not JSON text.
#![allow(unsafe_code)]

use crate::GufoChatDecode;
use crate::error::{Failure, Outcome};
use crate::host::{GufoChatRejection, rejection};
use crate::sampling::{GufoChatSampling, Kind, Members};
use crate::stops::{self, Format, Stops};
use gufo_ffi::{Text as GufoChatBytes, guard_or, input};
use std::ffi::c_void;

/// `GufoChatKind`.
pub const KIND_NULL: i32 = 1;
pub const KIND_BOOL: i32 = 2;
pub const KIND_NUMBER: i32 = 3;
pub const KIND_STRING: i32 = 4;
pub const KIND_ARRAY: i32 = 5;
pub const KIND_OBJECT: i32 = 6;

#[repr(C)]
pub struct GufoChatMember {
    pub name: GufoChatBytes,
    pub kind: i32,
    pub flag: i32,
    pub number: f64,
}

pub type GufoChatReject =
    Option<unsafe extern "C" fn(context: *mut c_void, rejection: *const GufoChatRejection)>;

/// # Safety
/// `members` points to `count` members, or `count` is 0, whose names are
/// readable for `'a`.
unsafe fn read<'a>(members: *const GufoChatMember, count: usize) -> Option<Members<'a>> {
    // SAFETY: as the caller guarantees.
    let members = unsafe { input(members, count) }?;
    let mut out = Members::default();
    for member in members {
        let kind = match member.kind {
            KIND_NULL => Kind::Null,
            KIND_BOOL => Kind::Bool(member.flag != 0),
            KIND_NUMBER => Kind::Number(member.number),
            KIND_STRING => Kind::Text,
            KIND_ARRAY => Kind::Array { texts: member.flag != 0 },
            KIND_OBJECT => Kind::Object { empty: member.flag != 0 },
            _ => return None,
        };
        // SAFETY: as the caller guarantees, for each name.
        out.add(unsafe { member.name.get() }?, kind);
    }
    Some(out)
}

/// Reports a rejection; the value of an accepted result goes to `accept`.
///
/// # Safety
/// `reject` may be called with `context`.
unsafe fn finish<T>(
    result: Outcome<T>,
    context: *mut c_void,
    reject: GufoChatReject,
    accept: impl FnOnce(T),
) -> Option<GufoChatDecode> {
    let reject = reject?;
    match result {
        Ok(value) => {
            accept(value);
            Some(GufoChatDecode::Accepted)
        }
        Err(Failure::Rejected(reason)) => {
            // SAFETY: as the caller guarantees; the rejection and its bytes
            // outlive the call.
            unsafe { reject(context, &rejection(reason.status, reason.code, &reason.message)) };
            Some(GufoChatDecode::Rejected)
        }
        Err(Failure::NoMemory) => Some(GufoChatDecode::NoMemory),
        Err(_) => None,
    }
}

/// Reads the sampling options of a body's members. See
/// include/gufo/chat_request.h.
///
/// # Safety
/// `members` points to `count` members with readable names, or `count` is 0;
/// `out` is writable; `reject` may be called with `context` during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_chat_read_sampling(
    members: *const GufoChatMember,
    count: usize,
    out: *mut GufoChatSampling,
    context: *mut c_void,
    reject: GufoChatReject,
) -> GufoChatDecode {
    guard_or(GufoChatDecode::Internal, || {
        // SAFETY: the caller guarantees the members and `out`.
        let (members, out) = unsafe { (read(members, count)?, out.as_mut()?) };
        // SAFETY: the caller allows the callback.
        unsafe { finish(members.sampling(), context, reject, |value| *out = value) }
    })
}

/// Reads the logprobs options of a body's members. See
/// include/gufo/chat_request.h.
///
/// # Safety
/// As for `gufo_chat_read_sampling`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_chat_read_logprobs(
    members: *const GufoChatMember,
    count: usize,
    chat: i32,
    out: *mut i64,
    context: *mut c_void,
    reject: GufoChatReject,
) -> GufoChatDecode {
    guard_or(GufoChatDecode::Internal, || {
        // SAFETY: the caller guarantees the members and `out`.
        let (members, out) = unsafe { (read(members, count)?, out.as_mut()?) };
        let result =
            if chat != 0 { members.chat_logprobs() } else { members.completion_logprobs() };
        // SAFETY: the caller allows the callback.
        unsafe { finish(result, context, reject, |value| *out = value.map_or(-1, i64::from)) }
    })
}

/// Checks a stop value given by its kind and string lengths. See
/// include/gufo/chat_request.h.
///
/// # Safety
/// `lengths` points to `count` values, or `count` is 0; `reject` may be
/// called with `context` during the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_chat_check_stops(
    anthropic: i32,
    kind: i32,
    lengths: *const i64,
    count: usize,
    context: *mut c_void,
    reject: GufoChatReject,
) -> GufoChatDecode {
    guard_or(GufoChatDecode::Internal, || {
        // SAFETY: the caller guarantees the lengths.
        let lengths = unsafe { input(lengths, count) }?;
        let items = lengths.iter().map(|length| usize::try_from(*length).ok());
        let stops = match kind {
            KIND_NULL => Stops::Null,
            KIND_STRING => Stops::One(items.clone().next()??),
            KIND_ARRAY => Stops::Many(items),
            KIND_BOOL | KIND_NUMBER | KIND_OBJECT => Stops::Other,
            _ => return None,
        };
        let format = if anthropic != 0 { Format::Anthropic } else { Format::OpenAi };
        let result = stops::check(format, stops).map_err(|error| error.with(400, "invalid_stop"));
        // SAFETY: the caller allows the callback.
        unsafe { finish(result, context, reject, |()| ()) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn keep(context: *mut c_void, rejection: *const GufoChatRejection) {
        // SAFETY: the tests pass a `String` as the context, and the callee
        // gets a rejection whose message is readable.
        unsafe {
            let rejection = &*rejection;
            let message = input(rejection.message, rejection.message_len).unwrap();
            *context.cast::<String>() = String::from_utf8(message.to_vec()).unwrap();
        }
    }

    fn member(name: &str, kind: i32, number: f64) -> GufoChatMember {
        GufoChatMember { name: GufoChatBytes::new(name.as_bytes()), kind, flag: 0, number }
    }

    fn sampling(members: &[GufoChatMember]) -> (GufoChatDecode, GufoChatSampling, String) {
        let (mut out, mut message) = (GufoChatSampling::default(), String::new());
        // SAFETY: the members, `out` and the message outlive the call.
        let status = unsafe {
            gufo_chat_read_sampling(
                members.as_ptr(),
                members.len(),
                &mut out,
                (&raw mut message).cast(),
                Some(keep),
            )
        };
        (status, out, message)
    }

    #[test]
    fn members_cross_the_boundary() {
        let (status, out, _) =
            sampling(&[member("seed", KIND_NUMBER, 7.0), member("top_p", KIND_NULL, 0.0)]);
        assert_eq!((status, out.seed), (GufoChatDecode::Accepted, 7));
        let (status, _, message) = sampling(&[member("draft_\0", KIND_NULL, 0.0)]);
        assert_eq!(status, GufoChatDecode::Rejected);
        assert_eq!(message, "request field 'draft_\0' is not supported");
        assert_eq!(sampling(&[member("x", 9, 0.0)]).0, GufoChatDecode::Internal);
        assert_eq!(sampling(&[member("x", 0, 0.0)]).0, GufoChatDecode::Internal);
    }

    #[test]
    fn missing_pointers_are_caller_bugs() {
        let null = std::ptr::null_mut();
        // SAFETY: null pointers and no callback are what is under test.
        unsafe {
            assert_eq!(
                gufo_chat_read_sampling(
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    null,
                    Some(keep)
                ),
                GufoChatDecode::Internal
            );
            assert_eq!(
                gufo_chat_read_logprobs(std::ptr::null(), 0, 1, &mut 0, null, None),
                GufoChatDecode::Internal
            );
            assert_eq!(
                gufo_chat_check_stops(0, KIND_STRING, std::ptr::null(), 0, null, Some(keep)),
                GufoChatDecode::Internal
            );
        }
    }
}
