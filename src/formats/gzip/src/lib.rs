#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod decode;

pub use decode::{Error, decode, recorded_len};

use gufo_ffi::guard_or;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub enum GufoGzipStatus {
    Ok = 0,
    Truncated = 1,
    Corrupt = 2,
    Length = 3,
    Trailing = 4,
    Internal = 5,
}

fn status(error: Error) -> GufoGzipStatus {
    match error {
        Error::Truncated => GufoGzipStatus::Truncated,
        Error::Corrupt => GufoGzipStatus::Corrupt,
        Error::Length => GufoGzipStatus::Length,
        Error::Trailing => GufoGzipStatus::Trailing,
    }
}

/// Stores the decoded length that the gzip member in `len` bytes records
/// in `*decoded` (0 on an error).
///
/// # Safety
/// `bytes` points to `len` readable bytes, or `len` is 0. `decoded` points to
/// a writable value.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_gzip_recorded_len(
    bytes: *const u8,
    len: usize,
    decoded: *mut usize,
) -> GufoGzipStatus {
    guard_or(GufoGzipStatus::Internal, || {
        // SAFETY: the caller upholds the contract above; `as_mut` rejects null.
        let decoded = unsafe { decoded.as_mut() }?;
        *decoded = 0;
        // SAFETY: the caller guarantees `len` readable bytes.
        let bytes = unsafe { gufo_ffi::input(bytes, len) }?;
        Some(match decode::recorded_len(bytes) {
            Ok(value) => {
                *decoded = value;
                GufoGzipStatus::Ok
            }
            Err(error) => status(error),
        })
    })
}

/// Decodes the single gzip member in `len` bytes into all `out_len` bytes of
/// `out`, checking its CRC32 and length. On an error `out` holds unspecified
/// bytes.
///
/// # Safety
/// `bytes` points to `len` readable bytes, or `len` is 0. `out` points to
/// `out_len` initialized, writable bytes that do not overlap them, or
/// `out_len` is 0.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_gzip_decode(
    bytes: *const u8,
    len: usize,
    out: *mut u8,
    out_len: usize,
) -> GufoGzipStatus {
    guard_or(GufoGzipStatus::Internal, || {
        // SAFETY: the caller guarantees `len` readable bytes.
        let bytes = unsafe { gufo_ffi::input(bytes, len) }?;
        // SAFETY: the caller guarantees initialized writable bytes apart from `bytes`.
        let out = unsafe { gufo_ffi::output(out, out_len) }?;
        Some(match decode::decode(bytes, out) {
            Ok(()) => GufoGzipStatus::Ok,
            Err(error) => status(error),
        })
    })
}
