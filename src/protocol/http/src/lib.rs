#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod multipart;
pub mod request;

use gufo_ffi::guard_or;
use std::ffi::{c_int, c_void};

use request::Parsed;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoHttpParse {
    Complete = 0,
    Partial = 1,
    Malformed = 2,
    Internal = 3,
    TooManyFields = 4,
}

/// Bytes inside the caller's buffer.
pub use gufo_ffi::Text as GufoHttpSlice;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoHttpHead {
    pub len: usize,
    pub method: GufoHttpSlice,
    pub path: GufoHttpSlice,
    pub query: GufoHttpSlice,
    pub http11: c_int,
    pub framing_valid: c_int,
    pub content_length: u64,
    pub expect_continue: c_int,
}

/// Takes one header field, in order; returns nonzero to give up.
pub type GufoHttpFieldFn = unsafe extern "C" fn(
    context: *mut c_void,
    name: *const u8,
    name_len: usize,
    value: *const u8,
    value_len: usize,
) -> c_int;

/// Parses the request head at the start of `buffer`. `known_partial` is a
/// length of the same buffer that already parsed as `Partial` (0 at first),
/// so that only the new bytes are searched for the end of the head. On
/// `Complete`, `*head` describes it, its slices point into `buffer`, and
/// `field` was called for each header field in order; otherwise neither is
/// touched.
///
/// # Safety
/// `buffer` points to `len` readable bytes, or `len` is 0; `head` points to a
/// writable value; `field` may be called with `context` until this returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_parse_head(
    buffer: *const u8,
    len: usize,
    known_partial: usize,
    head: *mut GufoHttpHead,
    field: Option<GufoHttpFieldFn>,
    context: *mut c_void,
) -> GufoHttpParse {
    guard_or(GufoHttpParse::Internal, || {
        // SAFETY: the caller guarantees `len` readable bytes.
        let buffer = unsafe { gufo_ffi::input(buffer, len) }?;
        // SAFETY: the caller passes a writable `head`; `as_mut` rejects null.
        let out = unsafe { head.as_mut() }?;
        let field = field?;
        let parsed = match request::parse_head(buffer, known_partial) {
            Parsed::Partial => return Some(GufoHttpParse::Partial),
            Parsed::Malformed => return Some(GufoHttpParse::Malformed),
            Parsed::TooManyFields => return Some(GufoHttpParse::TooManyFields),
            Parsed::NoMemory => return None,
            Parsed::Complete(parsed) => parsed,
        };
        for httparse::Header { name, value } in &parsed.headers {
            // SAFETY: the caller allows calling `field` with `context` here;
            // both slices live in `buffer` during the call.
            let stop =
                unsafe { field(context, name.as_ptr(), name.len(), value.as_ptr(), value.len()) };
            if stop != 0 {
                return None;
            }
        }
        *out = GufoHttpHead {
            len: parsed.len,
            method: GufoHttpSlice::within(parsed.method.as_bytes()),
            path: GufoHttpSlice::within(parsed.path.as_bytes()),
            query: GufoHttpSlice::within(parsed.query.as_bytes()),
            http11: c_int::from(parsed.http11),
            framing_valid: c_int::from(parsed.content_length.is_some()),
            content_length: parsed.content_length.unwrap_or(0),
            expect_continue: c_int::from(parsed.expect_continue),
        };
        Some(GufoHttpParse::Complete)
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;

    unsafe extern "C" fn keep_field(
        context: *mut c_void,
        _name: *const u8,
        _name_len: usize,
        _value: *const u8,
        _value_len: usize,
    ) -> c_int {
        // SAFETY: the tests pass a `usize` counter as the context.
        let count = unsafe { &mut *context.cast::<usize>() };
        *count += 1;
        0
    }

    unsafe extern "C" fn refuse_field(
        _context: *mut c_void,
        _name: *const u8,
        _name_len: usize,
        _value: *const u8,
        _value_len: usize,
    ) -> c_int {
        1
    }

    fn parse(
        text: &[u8],
        field: Option<GufoHttpFieldFn>,
        head: *mut GufoHttpHead,
    ) -> (GufoHttpParse, usize) {
        let mut count = 0usize;
        // SAFETY: `text` is readable; `head` is null or writable; the
        // callbacks take the counter passed as the context.
        let parsed = unsafe {
            gufo_http_parse_head(text.as_ptr(), text.len(), 0, head, field, (&raw mut count).cast())
        };
        (parsed, count)
    }

    #[test]
    fn head_results_and_caller_errors() {
        let text = b"GET /a?b HTTP/1.1\r\nHost: h\r\nX: y\r\n\r\n";
        let mut head = GufoHttpHead {
            len: 0,
            method: GufoHttpSlice::within(b""),
            path: GufoHttpSlice::within(b""),
            query: GufoHttpSlice::within(b""),
            http11: 0,
            framing_valid: 0,
            content_length: 0,
            expect_continue: 0,
        };
        assert_eq!(parse(text, Some(keep_field), &raw mut head), (GufoHttpParse::Complete, 2));
        assert_eq!((head.len, head.http11, head.framing_valid), (text.len(), 1, 1));
        assert_eq!(parse(text, Some(refuse_field), &raw mut head).0, GufoHttpParse::Internal);
        assert_eq!(parse(text, None, &raw mut head).0, GufoHttpParse::Internal);
        assert_eq!(parse(text, Some(keep_field), std::ptr::null_mut()).0, GufoHttpParse::Internal);
        let many = [&b"GET / HTTP/1.1\r\n"[..], &b"X: y\r\n".repeat(101), b"\r\n"].concat();
        assert_eq!(
            parse(&many, Some(keep_field), &raw mut head),
            (GufoHttpParse::TooManyFields, 0)
        );
        // SAFETY: a null buffer with a length is the caller error under test.
        let null = unsafe {
            gufo_http_parse_head(
                std::ptr::null(),
                4,
                0,
                &raw mut head,
                Some(keep_field),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(null, GufoHttpParse::Internal);
    }
}
