//! The C ABI in `include/gufo/media_url.h`.

use std::ffi::c_void;

use gufo_ffi::guard;

use crate::{Budget, Error, Kind};

pub use gufo_ffi::Text as GufoMediaUrlBytes;

const IMAGE: u32 = 0;
const AUDIO: u32 = 1;
const VIDEO: u32 = 2;

const INTERNAL: &[u8] = b"image download failed: internal_error";

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoMediaUrlStatus {
    Ok = 0,
    Invalid = 1,
    Internal = 2,
    NoMemory = 3,
}

/// The C `GufoMediaUrlSink`.
pub type GufoMediaUrlSink = Option<unsafe extern "C" fn(*mut c_void, GufoMediaUrlBytes)>;

/// Reads `url`; see the header.
///
/// # Safety
/// `url` is a valid range for the call. `budget` is null or valid and not
/// used by others during the call. `sink` accepts `context`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_url_read(
    kind: u32,
    url: GufoMediaUrlBytes,
    budget: *mut Budget,
    sink: GufoMediaUrlSink,
    context: *mut c_void,
) -> GufoMediaUrlStatus {
    let Some(sink) = sink else { return GufoMediaUrlStatus::Internal };
    let result = guard(Err(Error::Internal), || {
        let kind = match kind {
            IMAGE => Kind::Image,
            AUDIO => Kind::Audio,
            VIDEO => Kind::Video,
            _ => return Err(Error::Internal),
        };
        // SAFETY: the caller guarantees the range and the budget.
        let (url, budget) = unsafe { (url.get(), budget.as_mut()) };
        let (Some(url), Some(budget)) = (url, budget) else { return Err(Error::Internal) };
        crate::read(kind, url, budget)
    });
    let (status, bytes) = match &result {
        Ok(bytes) => (GufoMediaUrlStatus::Ok, &bytes[..]),
        Err(Error::Invalid(message)) => (GufoMediaUrlStatus::Invalid, &message[..]),
        Err(Error::Internal) => (GufoMediaUrlStatus::Internal, INTERNAL),
        Err(Error::NoMemory) => return GufoMediaUrlStatus::NoMemory,
    };
    // SAFETY: the bytes are valid for the call; the caller guarantees that
    // `sink` accepts `context`.
    unsafe { sink(context, GufoMediaUrlBytes::new(bytes)) };
    status
}

/// `is_public` for C.
///
/// # Safety
/// `address` is a valid range for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_media_url_is_public_address(address: GufoMediaUrlBytes) -> bool {
    // SAFETY: the caller guarantees the range.
    guard(false, || unsafe { address.get() }.is_some_and(crate::is_public))
}
