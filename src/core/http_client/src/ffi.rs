//! The C ABI in `include/gufo/http_client.h`.

use std::ffi::{c_char, c_int, c_void};
use std::time::Duration;

use gufo_ffi::{Text, guard, input, pointer};

use crate::{Abort, Error, Method, Request};

const OK: i32 = 0;
const FAILED: i32 = 1;
const CALLBACK_FAILED: i32 = 2;
const HTTPS_ONLY: u32 = 2;

/// `GufoHttpHeader`.
#[repr(C)]
pub struct Header {
    name: Text,
    value: Text,
}

/// `GufoHttpRequest`.
#[repr(C)]
pub struct FetchRequest {
    pub(crate) method: u32,
    pub(crate) url: Text,
    pub(crate) headers: *const Header,
    pub(crate) header_count: usize,
    pub(crate) body: Text,
    pub(crate) connect_timeout_ms: u64,
    pub(crate) total_timeout_ms: u64,
    pub(crate) max_body_bytes: u64,
    pub(crate) flags: u32,
    pub(crate) max_redirects: u32,
}

#[cfg(test)]
impl FetchRequest {
    pub(crate) fn for_test(url: Text, method: u32, total_timeout_ms: u64) -> Self {
        let (headers, body) = (std::ptr::null(), Text::new(b""));
        let (header_count, connect_timeout_ms, max_body_bytes) = (0, 1000, 64);
        Self {
            method,
            url,
            headers,
            header_count,
            body,
            connect_timeout_ms,
            total_timeout_ms,
            max_body_bytes,
            flags: 0,
            max_redirects: 0,
        }
    }
}

/// The C `GufoHttpBodySink`.
pub type GufoHttpBodySink = Option<unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int>;

/// Sends `request`; see the header.
///
/// # Safety
/// `request` is null or valid, with every byte range and header array valid
/// for the call. `status_code` and `error_code` are null or writable. `sink`
/// accepts `context` for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_http_fetch(
    request: *const FetchRequest,
    sink: GufoHttpBodySink,
    context: *mut c_void,
    status_code: *mut u16,
    error_code: *mut *const c_char,
) -> i32 {
    if status_code.is_null() || error_code.is_null() {
        return FAILED;
    }
    // SAFETY: non-null and writable, as the caller guarantees.
    unsafe { *error_code = Error::InternalError.code().as_ptr() };
    let result = guard(Err(Error::InternalError), || {
        // SAFETY: the caller guarantees a null or valid request for the call.
        let request = unsafe { request.as_ref() }.ok_or(Error::InvalidRequest)?;
        let sink = sink.ok_or(Error::InvalidRequest)?;
        // SAFETY: the caller guarantees the ranges and the header array.
        let (url, body, headers) = unsafe {
            (request.url.get(), request.body.get(), input(request.headers, request.header_count))
        };
        let pairs = headers
            .ok_or(Error::InvalidRequest)?
            .iter()
            // SAFETY: the caller guarantees each header's ranges.
            .map(|header| unsafe { Some((header.name.get()?, header.value.get()?)) })
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::InvalidRequest)?;
        let url = url.and_then(|url| std::str::from_utf8(url).ok()).ok_or(Error::InvalidRequest)?;
        let method = match request.method {
            0 => Method::Get,
            1 => Method::Post,
            _ => return Err(Error::InvalidRequest),
        };
        if request.connect_timeout_ms == 0
            || request.total_timeout_ms == 0
            || request.flags & !HTTPS_ONLY != 0
        {
            return Err(Error::InvalidRequest);
        }
        let request = Request {
            method,
            url,
            headers: &pairs,
            body: body.ok_or(Error::InvalidRequest)?,
            connect_timeout: Duration::from_millis(request.connect_timeout_ms),
            total_timeout: Duration::from_millis(request.total_timeout_ms),
            max_body_bytes: request.max_body_bytes,
            https_only: request.flags & HTTPS_ONLY != 0,
            max_redirects: request.max_redirects,
        };
        crate::fetch(&request, &mut |bytes| {
            // SAFETY: the bytes are valid for the call; the caller guarantees
            // that `sink` accepts `context`.
            match unsafe { sink(context, pointer(bytes), bytes.len()) } {
                0 => Ok(()),
                _ => Err(Abort),
            }
        })
    });
    match result {
        Ok(status) => {
            // SAFETY: checked non-null above.
            unsafe { *status_code = status };
            OK
        }
        Err(Error::Aborted) => CALLBACK_FAILED,
        Err(error) => {
            // SAFETY: checked non-null above.
            unsafe { *error_code = error.code().as_ptr() };
            FAILED
        }
    }
}
