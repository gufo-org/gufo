//! Only for tests, with the cargo feature `test-interface` of gufo-rust: one
//! request of the `gufo eval` client for C++, as `gufo/eval_client_testing.h`
//! declares it. A crate of its own, as an object of gufo-rust brings `main`.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

use std::ffi::c_void;
use std::time::Duration;

use gufo_eval::HttpClient;
use gufo_ffi::{Text, guard};

/// `GufoEvalBytes`.
pub type GufoEvalBytes = Text;

#[repr(C)]
pub struct GufoEvalRequest {
    base_url: GufoEvalBytes,
    token: GufoEvalBytes,
    path: GufoEvalBytes,
    post: bool,
    body: GufoEvalBytes,
    timeout_ms: u64,
}

#[repr(C)]
pub struct GufoEvalResult {
    transport_ok: bool,
    status_code: u16,
    body: GufoEvalBytes,
    transport_code: GufoEvalBytes,
}

pub type GufoEvalResultFn = Option<unsafe extern "C" fn(*mut c_void, *const GufoEvalResult)>;

/// # Safety
/// `request` is null or valid, with every byte range valid for the call, and
/// `done` accepts `context`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_eval_client_request(
    request: *const GufoEvalRequest,
    done: GufoEvalResultFn,
    context: *mut c_void,
) {
    let answer = || {
        // SAFETY: the caller guarantees a null or valid request and its ranges.
        let (request, [base_url, token, path, body]) = unsafe {
            let request = request.as_ref()?;
            let ranges = [request.base_url, request.token, request.path, request.body];
            let [base_url, token, path, body] = ranges.map(|range| range.get());
            (request, [base_url?, token?, path?, body?])
        };
        let text = |bytes| std::str::from_utf8(bytes).ok();
        let timeout = Duration::from_millis(request.timeout_ms);
        let client = HttpClient::new(text(base_url)?, text(token)?, timeout);
        let path = text(path)?;
        Some(if request.post { client.post_json(path, body) } else { client.get(path) })
    };
    let (Some(result), Some(done)) = (guard(None, answer), done) else { return };
    let result = GufoEvalResult {
        transport_ok: result.transport_ok,
        status_code: result.status_code,
        body: Text::new(&result.body),
        transport_code: Text::new(result.transport_code.as_bytes()),
    };
    // SAFETY: the result lives through the call; the caller guarantees that
    // `done` accepts `context`.
    unsafe { done(context, &result) };
}
