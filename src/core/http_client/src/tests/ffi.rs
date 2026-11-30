use std::ffi::{CStr, c_char, c_int, c_void};

use gufo_ffi::Text;

use super::serve;
use crate::error::Error;
use crate::ffi::{FetchRequest, gufo_http_fetch};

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
