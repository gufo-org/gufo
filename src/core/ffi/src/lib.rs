//! Shared contracts at the C boundary. No Rust panic may cross it.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[cfg(panic = "abort")]
compile_error!("C boundary guards require panic = \"unwind\"");

/// Catch an unexpected panic and report the caller's internal error value.
/// Captured state must be discarded or remain valid after a panic.
pub fn guard<T>(fallback: T, call: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).unwrap_or(fallback)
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
    /// Lends `bytes` to C for as long as they live.
    pub fn new(bytes: &[u8]) -> Self {
        Self {
            data: pointer(bytes),
            len: bytes.len(),
        }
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
}

/// The address of `bytes` for C: an empty slice's may dangle, so C gets null.
pub fn pointer(bytes: &[u8]) -> *const u8 {
    if bytes.is_empty() {
        std::ptr::null()
    } else {
        bytes.as_ptr()
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;

    #[test]
    fn panic_reports_fallback() {
        assert_eq!(guard(7, || 3), 3);
        assert_eq!(guard(7, || panic!("boundary failure")), 7);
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
            assert_eq!(Text::new(b"ab").get(), Some(&b"ab"[..]));
            assert!(
                Text {
                    data: std::ptr::null(),
                    len: 1
                }
                .get()
                .is_none()
            );
        }
    }
}
