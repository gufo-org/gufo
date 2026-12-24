//! Shared contracts at the C boundary. No Rust panic may cross it.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

use std::borrow::Cow;
use std::collections::TryReserveError;

#[cfg(feature = "testing")]
pub mod testing;

#[cfg(panic = "abort")]
compile_error!("C boundary guards require panic = \"unwind\"");

/// Catch an unexpected panic and report the caller's internal error value.
/// Captured state must be discarded or remain valid after a panic.
pub fn guard<T>(fallback: T, call: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).unwrap_or(fallback)
}

/// `guard` for a call whose `None` means the internal error value: the
/// call can use `?` on each input it must have.
pub fn guard_or<T: Copy>(fallback: T, call: impl FnOnce() -> Option<T>) -> T {
    guard(fallback, || call().unwrap_or(fallback))
}

/// Moves `value` to the heap like `Box::new`, but returns null when memory
/// runs out instead of aborting the process.
pub fn try_box<T>(value: T) -> *mut T {
    let mut slot = Vec::new();
    if slot.try_reserve_exact(1).is_err() {
        return std::ptr::null_mut();
    }
    slot.push(value);
    // One element fills the reserved capacity, so no reallocation happens,
    // and `[T; 1]` has the layout of `T`: `Box::<T>::from_raw` frees it.
    Box::<[T; 1]>::try_from(slot.into_boxed_slice())
        .map_or(std::ptr::null_mut(), |boxed| Box::into_raw(boxed).cast())
}

/// A copy of `bytes` like that of `String::from_utf8_lossy`, or an error
/// without memory for it.
pub fn try_lossy(bytes: &[u8]) -> Result<String, TryReserveError> {
    let mut out = String::new();
    out.try_reserve_exact(bytes.len())?;
    // Text is almost always valid, and this check is much faster.
    if let Ok(text) = std::str::from_utf8(bytes) {
        out.push_str(text);
        return Ok(out);
    }
    for chunk in bytes.utf8_chunks() {
        let invalid = if chunk.invalid().is_empty() { "" } else { "\u{fffd}" };
        out.try_reserve(chunk.valid().len() + invalid.len())?;
        out.push_str(chunk.valid());
        out.push_str(invalid);
    }
    Ok(out)
}

/// Drops a boxed handle; null is a no-op, and a panic in `Drop` is caught.
///
/// # Safety
/// `handle` is null, or came from `try_box` or `Box::into_raw` for `T` and is
/// not used afterwards.
#[allow(unsafe_code)]
pub unsafe fn free_box<T>(handle: *mut T) {
    guard((), || {
        if !handle.is_null() {
            // SAFETY: the caller transfers ownership of a live box once.
            drop(unsafe { Box::from_raw(handle) });
        }
    });
}

/// Exports `name(handle: *mut T)`, which frees a handle through `free_box`.
/// The doc comments passed in name the constructor that made the handle.
#[macro_export]
macro_rules! export_free {
    ($(#[$meta:meta])* $name:ident($handle:ty)) => {
        $(#[$meta])*
        ///
        /// # Safety
        /// `handle` is null, or came from the constructor named above and is
        /// not used afterwards.
        #[allow(unsafe_code)]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(handle: *mut $handle) {
            // SAFETY: this function's contract is `free_box`'s.
            unsafe { $crate::free_box(handle) }
        }
    };
}

/// Borrow a C input, accepting null only for an empty slice.
///
/// # Safety
/// For nonzero `len`, a non-null `data` must be aligned and point to `len`
/// initialized values in one allocation, readable for the returned lifetime.
/// The size must not exceed `isize::MAX`, and no mutation may alias the borrow.
#[allow(unsafe_code)]
pub unsafe fn input<'a, T>(data: *const T, len: usize) -> Option<&'a [T]> {
    match (data.is_null(), len) {
        (_, 0) => Some(&[]),
        (true, _) => None,
        // SAFETY: the caller supplies a valid, readable allocation.
        (false, _) => Some(unsafe { std::slice::from_raw_parts(data, len) }),
    }
}

/// Borrow a C output, accepting null only for an empty slice.
///
/// # Safety
/// For nonzero `len`, a non-null `data` must be aligned and point to `len`
/// initialized values in one allocation, writable for the returned lifetime.
/// The size must not exceed `isize::MAX`, and the borrow must be exclusive.
#[allow(unsafe_code)]
pub unsafe fn output<'a, T>(data: *mut T, len: usize) -> Option<&'a mut [T]> {
    match (data.is_null(), len) {
        (_, 0) => Some(&mut []),
        (true, _) => None,
        // SAFETY: the caller supplies a valid, exclusively writable allocation.
        (false, _) => Some(unsafe { std::slice::from_raw_parts_mut(data, len) }),
    }
}

/// A C byte range, `{ const uint8_t* data; size_t len; }` in each header;
/// `data` may be null only when `len` is 0.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Text {
    pub data: *const u8,
    pub len: usize,
}

impl Text {
    /// The empty range, with a null `data`.
    pub const EMPTY: Self = Self { data: std::ptr::null(), len: 0 };

    /// Lends `bytes` to C for as long as they live.
    pub const fn new(bytes: &[u8]) -> Self {
        Self { data: pointer(bytes), len: bytes.len() }
    }

    /// Lends `bytes` to C with their address even when empty, as a range
    /// inside a buffer C owns.
    pub fn within(bytes: &[u8]) -> Self {
        Self { data: bytes.as_ptr(), len: bytes.len() }
    }

    /// The bytes, or `None` when `data` is null with a nonzero length.
    ///
    /// # Safety
    /// As `input`, for the lifetime the caller picks.
    #[allow(unsafe_code)]
    pub unsafe fn get<'a>(self) -> Option<&'a [u8]> {
        // SAFETY: the caller guarantees the range.
        unsafe { input(self.data, self.len) }
    }

    /// The bytes as text, invalid UTF-8 replaced, or `None` as for `get`.
    ///
    /// # Safety
    /// As `input`, for the lifetime the caller picks.
    #[allow(unsafe_code)]
    pub unsafe fn str_lossy<'a>(self) -> Option<Cow<'a, str>> {
        // SAFETY: the caller guarantees the range.
        unsafe { self.get() }.map(String::from_utf8_lossy)
    }
}

/// The address of `bytes` for C: an empty slice's may dangle, so C gets null.
pub const fn pointer(bytes: &[u8]) -> *const u8 {
    if bytes.is_empty() { std::ptr::null() } else { bytes.as_ptr() }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;

    #[test]
    fn panic_reports_fallback() {
        assert_eq!(guard(7, || 3), 3);
        assert_eq!(guard(7, || panic!("boundary failure")), 7);
        assert_eq!(guard_or(7, || Some(3)), 3);
        assert_eq!(guard_or(7, || None), 7);
        assert_eq!(guard_or(7, || panic!("boundary failure")), 7);
    }

    export_free! {
        /// Frees a handle from `try_box`.
        gufo_ffi_test_free(Vec<u8>)
    }

    #[test]
    fn frees_null_and_boxed_handles() {
        // SAFETY: null is a no-op, and `try_box` made the other handle.
        unsafe {
            gufo_ffi_test_free(std::ptr::null_mut());
            let handle = try_box(vec![1u8, 2]);
            assert!(!handle.is_null());
            assert_eq!(*handle, [1, 2]);
            gufo_ffi_test_free(handle);
        }
    }

    #[test]
    fn null_and_nonempty_buffers() {
        // SAFETY: null is explicitly supported; the arrays live throughout.
        unsafe {
            assert_eq!(input::<u8>(std::ptr::null(), 0), Some(&[][..]));
            assert!(input::<u8>(std::ptr::null(), 1).is_none());
            assert_eq!(output::<u8>(std::ptr::null_mut(), 0), Some(&mut [][..]));
            assert!(output::<u8>(std::ptr::null_mut(), 1).is_none());
            let mut values = [1u32, 2];
            assert_eq!(input(values.as_ptr(), 2), Some(&values[..]));
            output(values.as_mut_ptr(), 2).unwrap()[1] = 9;
            assert_eq!(values, [1, 9]);
            assert!(Text::new(&[]).data.is_null());
            assert!(Text::EMPTY.get().is_some_and(<[u8]>::is_empty));
            let bytes = *b"ab\xff";
            assert_eq!(Text::within(&bytes[..0]).data, bytes.as_ptr());
            assert_eq!(Text::new(&bytes).str_lossy().as_deref(), Some("ab\u{fffd}"));
            assert_eq!(Text::new(b"ab").get(), Some(&b"ab"[..]));
            assert!(Text { data: std::ptr::null(), len: 1 }.get().is_none());
        }
    }

    #[test]
    fn lossy_copies_read_as_those_of_the_standard_library() {
        for bytes in [&b""[..], b"plain", b"\xff", b"a\xffb\xe2\x82", b"\xf0\x9f\x98\x80\xf0\x9f"] {
            assert_eq!(super::try_lossy(bytes).unwrap(), String::from_utf8_lossy(bytes));
        }
    }
}
