use std::ffi::{CStr, c_char, c_int, c_void};

use gufo_ffi::Text;

use super::serve;
use crate::error::Error;
use crate::ffi::{FetchRequest, Header, Response, gufo_http_fetch};

impl FetchRequest {
    fn for_test(url: Text, method: u32, total_timeout_ms: u64) -> Self {
        let (headers, body, connect_timeout_ms, max_body_bytes) =
            (std::ptr::null(), Text::new(b""), 1000, 64);
        Self {
            method,
            url,
            headers,
            header_count: 0,
            body,
            connect_timeout_ms,
            total_timeout_ms,
            max_body_bytes,
            flags: 0,
            max_redirects: 0,
            head: None,
            allow_address: None,
            low_speed_bytes: 0,
            low_speed_seconds: 0,
            cancelled: None,
        }
    }
}

unsafe extern "C" fn abort_sink(context: *mut c_void, _: *const u8, _: usize) -> c_int {
    // SAFETY: the test passes the error-code slot as the context.
    let code = unsafe { CStr::from_ptr(*context.cast::<*const c_char>()) };
    // The failure name is preset before the guarded body runs.
    assert_eq!(code, Error::InternalError.code());
    1
}

fn call(request: Option<&FetchRequest>) -> (i32, u16, String) {
    let (mut status, mut code) = (0u16, std::ptr::null::<c_char>());
    let slot = &raw mut code;
    let request = request.map_or(std::ptr::null(), |request| request as *const _);
    // SAFETY: every pointer is valid or null, as the header allows.
    let result =
        unsafe { gufo_http_fetch(request, Some(abort_sink), slot.cast(), &mut status, slot) };
    // SAFETY: the name is a static C string once set.
    let name =
        unsafe { code.as_ref().map(|code| CStr::from_ptr(code).to_str().unwrap().to_owned()) };
    (result, status, name.unwrap_or_default())
}

#[test]
fn ffi_rejects_bad_input_and_reports_aborts() {
    let port = serve(Some(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}".to_vec()));
    let url = format!("http://127.0.0.1:{port}/");
    let good = FetchRequest::for_test(Text::new(url.as_bytes()), 0, 1000);
    assert_eq!(call(Some(&good)), (2, 0, "internal_error".into()));
    assert_eq!(call(None), (1, 0, "invalid_request".into()));
    let mut flags = FetchRequest::for_test(Text::new(url.as_bytes()), 0, 1000);
    flags.flags = 4;
    for bad in [
        FetchRequest::for_test(Text::new(b""), 0, 1000),
        FetchRequest::for_test(Text { data: std::ptr::null(), len: 3 }, 0, 1000),
        FetchRequest::for_test(Text::new(url.as_bytes()), 2, 1000),
        FetchRequest::for_test(Text::new(url.as_bytes()), 0, 0),
        flags,
    ] {
        assert_eq!(call(Some(&bad)), (1, 0, "invalid_request".into()));
    }
    let (mut status, null) = (0, std::ptr::null_mut());
    // SAFETY: a null error slot is rejected before any write.
    let result = unsafe { gufo_http_fetch(&good, None, null, &mut status, null.cast()) };
    assert_eq!(result, 1);
}

unsafe extern "C" fn refuse_head(context: *mut c_void, response: *const Response) -> c_int {
    // SAFETY: the client passes a valid response; the test passes a counter.
    let (response, seen) = unsafe { (&*response, &mut *context.cast::<Vec<String>>()) };
    // SAFETY: the ranges are valid for the call.
    let url = unsafe { response.url.get() }.unwrap();
    // SAFETY: the header array is valid for the call.
    let headers = unsafe { std::slice::from_raw_parts(response.headers, response.header_count) };
    // SAFETY: as above.
    let name = |header: &Header| unsafe { header.name.get() }.unwrap().to_vec();
    let names = headers.iter().map(|header| String::from_utf8(name(header)).unwrap());
    seen.push(format!("{} {}", response.status, String::from_utf8_lossy(url)));
    seen.extend(names);
    1
}

unsafe extern "C" fn never(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    unreachable!("the head sink stops the transfer first")
}

#[test]
fn ffi_head_sink_sees_the_final_response_and_can_stop_it() {
    let port = serve(Some(b"HTTP/1.1 201 OK\r\nX-One: 1\r\nContent-Length: 2\r\n\r\n{}".to_vec()));
    let url = format!("http://127.0.0.1:{port}");
    let mut request = FetchRequest::for_test(Text::new(url.as_bytes()), 0, 1000);
    request.head = Some(refuse_head);
    let (mut status, mut code, mut seen) = (0u16, std::ptr::null(), Vec::<String>::new());
    let context = (&raw mut seen).cast();
    // SAFETY: every pointer is valid for the call.
    let result = unsafe { gufo_http_fetch(&request, Some(never), context, &mut status, &mut code) };
    assert_eq!(result, 2);
    assert_eq!(seen, [format!("201 {url}/"), "x-one".into(), "content-length".into()]);
}

unsafe extern "C" fn only_v4_loopback(
    _: *mut c_void,
    address: *const u8,
    len: usize,
    _: u32,
) -> c_int {
    // SAFETY: the client passes `len` valid bytes.
    c_int::from(unsafe { std::slice::from_raw_parts(address, len) } == [127, 0, 0, 1])
}

#[test]
fn ffi_address_filter_needs_direct() {
    let port = serve(Some(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".to_vec()));
    let (good, bad) = (format!("http://127.0.0.1:{port}/"), format!("http://127.0.0.2:{port}/"));
    let mut request = FetchRequest::for_test(Text::new(bad.as_bytes()), 0, 1000);
    request.allow_address = Some(only_v4_loopback);
    assert_eq!(call(Some(&request)), (1, 0, "invalid_request".into()));
    request.flags = 1;
    assert_eq!(call(Some(&request)), (1, 0, "address_refused".into()));
    request.url = Text::new(good.as_bytes());
    assert_eq!(call(Some(&request)), (0, 200, "internal_error".into()));
}

unsafe extern "C" fn stop(_: *mut c_void) -> c_int {
    1
}

#[test]
fn ffi_cancel_allows_no_total_and_stops_the_call() {
    let url = format!("http://127.0.0.1:{}/", serve(None));
    let mut request = FetchRequest::for_test(Text::new(url.as_bytes()), 0, 0);
    request.cancelled = Some(stop);
    assert_eq!(call(Some(&request)), (2, 0, "internal_error".into()));
    let url = format!("http://127.0.0.1:{}/", serve(None));
    request.url = Text::new(url.as_bytes());
    request.cancelled = None;
    (request.low_speed_bytes, request.low_speed_seconds) = (1, 1);
    assert_eq!(call(Some(&request)), (1, 0, "transfer_too_slow".into()));
}
