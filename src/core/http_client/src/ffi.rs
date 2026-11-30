//! The C ABI in `include/gufo/http_client.h`.

use std::ffi::{c_char, c_int, c_void};
use std::net::IpAddr;
use std::time::Duration;

use gufo_ffi::{Text, guard, input, pointer};

use crate::{Abort, Error, Head, Hooks, Method, Request};

const OK: i32 = 0;
const FAILED: i32 = 1;
const CALLBACK_FAILED: i32 = 2;
const DIRECT: u32 = 1;
const HTTPS_ONLY: u32 = 2;

/// `GufoHttpHeader`.
#[repr(C)]
pub struct Header {
    pub(crate) name: Text,
    pub(crate) value: Text,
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
    pub(crate) head: GufoHttpHeadSink,
    pub(crate) allow_address: GufoHttpAddressFilter,
    pub(crate) low_speed_bytes: u32,
    pub(crate) low_speed_seconds: u32,
    pub(crate) cancelled: GufoHttpCancelled,
}

/// `GufoHttpResponse`.
#[repr(C)]
pub struct Response {
    pub(crate) status: u16,
    pub(crate) url: Text,
    pub(crate) headers: *const Header,
    pub(crate) header_count: usize,
}

/// The C `GufoHttpBodySink`.
pub type GufoHttpBodySink = Option<unsafe extern "C" fn(*mut c_void, *const u8, usize) -> c_int>;
/// The C `GufoHttpHeadSink`.
pub type GufoHttpHeadSink = Option<unsafe extern "C" fn(*mut c_void, *const Response) -> c_int>;
/// The C `GufoHttpCancelled`.
pub type GufoHttpCancelled = Option<unsafe extern "C" fn(*mut c_void) -> c_int>;
/// The C `GufoHttpAddressFilter`.
pub type GufoHttpAddressFilter =
    Option<unsafe extern "C" fn(*mut c_void, *const u8, usize, u32) -> c_int>;

/// Maps a C callback's result: nonzero stops the transfer.
fn verdict(result: c_int) -> Result<(), Abort> {
    if result == 0 { Ok(()) } else { Err(Abort) }
}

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
        let watched = request.low_speed_seconds > 0 || request.cancelled.is_some();
        if request.connect_timeout_ms == 0
            || request.total_timeout_ms == 0 && !watched
            || request.flags & !(DIRECT | HTTPS_ONLY) != 0
        {
            return Err(Error::InvalidRequest);
        }
        let (request_head, allow_address) = (request.head, request.allow_address);
        let poll = request.cancelled;
        let request = Request {
            method,
            url,
            headers: &pairs,
            body: body.ok_or(Error::InvalidRequest)?,
            connect_timeout: Duration::from_millis(request.connect_timeout_ms),
            total_timeout: Some(Duration::from_millis(request.total_timeout_ms))
                .filter(|_| request.total_timeout_ms > 0),
            max_body_bytes: request.max_body_bytes,
            https_only: request.flags & HTTPS_ONLY != 0,
            direct: request.flags & DIRECT != 0,
            max_redirects: request.max_redirects,
            low_speed: (request.low_speed_seconds > 0).then(|| {
                let seconds = u64::from(request.low_speed_seconds);
                (u64::from(request.low_speed_bytes) * seconds, Duration::from_secs(seconds))
            }),
        };
        let mut head = |head: &Head| {
            let Some(call) = request_head else { return Ok(()) };
            let headers: Vec<Header> = head
                .headers
                .iter()
                .map(|(name, value)| Header {
                    name: Text::new(name.as_str().as_bytes()),
                    value: Text::new(value.as_bytes()),
                })
                .collect();
            let response = Response {
                status: head.status,
                url: Text::new(head.url.as_bytes()),
                headers: headers.as_ptr(),
                header_count: headers.len(),
            };
            // SAFETY: the response and its ranges are valid for the call; the
            // caller guarantees that the callback accepts `context`.
            verdict(unsafe { call(context, &response) })
        };
        let mut body = |bytes: &[u8]| {
            // SAFETY: the bytes are valid for the call; the caller guarantees
            // that `sink` accepts `context`.
            verdict(unsafe { sink(context, pointer(bytes), bytes.len()) })
        };
        let filter = |ip: IpAddr, scope: u32| {
            let octets = match ip {
                IpAddr::V4(v4) => v4.octets().to_vec(),
                IpAddr::V6(v6) => v6.octets().to_vec(),
            };
            // SAFETY: the octets are valid for the call; the caller
            // guarantees that the filter accepts `context`.
            allow_address
                .is_some_and(|f| unsafe { f(context, octets.as_ptr(), octets.len(), scope) } != 0)
        };
        let allow = allow_address.map(|_| &filter as &dyn Fn(IpAddr, u32) -> bool);
        // SAFETY: the caller guarantees that the callback accepts `context`.
        let stop = || poll.is_some_and(|poll| unsafe { poll(context) } != 0);
        let cancelled = poll.map(|_| &stop as &dyn Fn() -> bool);
        crate::fetch(&request, Hooks { head: Some(&mut head), body: &mut body, allow, cancelled })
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
