//! What every part of the C interface, `include/gufo/media_service.h`, shares:
//! the text a callback writes and the statuses.

pub(crate) mod jobs;
mod service;
mod work;

use crate::work::Stop;
use gufo_ffi::{guard, input};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use std::ffi::{c_int, c_void};

/// What a call that can fail returns; callbacks return it as an integer.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoMediaStatus {
    Ok = 0,
    Failed = 1,
    Raised = 2,
}

/// Appends to the `Vec<u8>` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn append(context: *mut c_void, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: `written` passes this context, and the C++ side `len`
        // readable bytes.
        let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
        if let (Some(out), Some(bytes)) = (out, bytes) {
            out.extend_from_slice(bytes);
        }
    });
}

/// Runs `call` with a writer and returns what was written as well.
fn written<T>(call: impl FnOnce(GufoServeWriteFn, *mut c_void) -> T) -> (T, Vec<u8>) {
    let mut text = Vec::new();
    let result = call(append, (&raw mut text).cast());
    (result, text)
}

/// Runs a callback that returns a `GufoMediaStatus`.
fn checked(call: impl FnOnce(GufoServeWriteFn, *mut c_void) -> c_int) -> Result<(), Stop> {
    match written(call) {
        (0, _) => Ok(()),
        (1, reason) => Err(Stop::Failed(reason)),
        // GUFO_MEDIA_RAISED, or a value outside the enum.
        _ => Err(Stop::Raised),
    }
}

/// Runs a callback that returns whether it succeeded.
fn accepted(call: impl FnOnce(GufoServeWriteFn, *mut c_void) -> bool) -> Result<Vec<u8>, Vec<u8>> {
    let (accepted, text) = written(call);
    if accepted { Ok(text) } else { Err(text) }
}

/// The caller's writer.
#[derive(Clone, Copy)]
struct Writer {
    write: GufoServeWriteFn,
    context: *mut c_void,
}

impl Writer {
    fn new(write: Option<GufoServeWriteFn>, context: *mut c_void) -> Option<Self> {
        Some(Self { write: write?, context })
    }

    #[allow(unsafe_code)]
    fn put(&self, bytes: &[u8]) {
        // SAFETY: the caller's callback and context, with a range that
        // outlives the call.
        unsafe { (self.write)(self.context, gufo_ffi::pointer(bytes), bytes.len()) }
    }

    /// Writes why `result` is an error.
    fn accept(&self, result: Result<(), impl AsRef<[u8]>>) -> bool {
        result.map_err(|reason| self.put(reason.as_ref())).is_ok()
    }

    fn status(&self, result: Result<(), Stop>) -> GufoMediaStatus {
        match result {
            Ok(()) => GufoMediaStatus::Ok,
            Err(Stop::Failed(reason)) => {
                self.put(&reason);
                GufoMediaStatus::Failed
            }
            Err(Stop::Raised) => GufoMediaStatus::Raised,
        }
    }
}

fn lend(bytes: &[u8]) -> GufoServeBytes {
    GufoServeBytes::new(bytes)
}
