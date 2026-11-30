//! Client-sized allocations fail without aborting. A global allocator refuses
//! a second live block of 8 MiB or more while armed, so the first large value
//! the parser builds fits and the next one fails.
#![allow(unsafe_code)]

use gufo_embedding_request::{
    GufoEmbeddingDecode, GufoEmbeddingHost, GufoEmbeddingOptions, GufoEmbeddingPart,
    gufo_embedding_decode,
};
use gufo_ffi::testing::{OneBigBlock, armed};
use std::ffi::{c_int, c_void};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

unsafe extern "C" fn serves(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    1
}
unsafe extern "C" fn prompt(
    _: *mut c_void,
    _: *const u8,
    _: usize,
    _: *mut *const u8,
    _: *mut usize,
) -> c_int {
    0
}
unsafe extern "C" fn input(_: *mut c_void) -> c_int {
    0
}
unsafe extern "C" fn part(_: *mut c_void, _: GufoEmbeddingPart, _: *const u8, _: usize) -> c_int {
    0
}
unsafe extern "C" fn reject(
    context: *mut c_void,
    status: i32,
    code: *const u8,
    code_len: usize,
    message: *const u8,
    message_len: usize,
) {
    // SAFETY: the context is the test's `String`, and the decoder passes
    // readable byte ranges.
    unsafe {
        let out = &mut *context.cast::<String>();
        let code = std::slice::from_raw_parts(code, code_len);
        let message = std::slice::from_raw_parts(message, message_len);
        *out = format!(
            "{status} {} {}",
            String::from_utf8_lossy(code),
            String::from_utf8_lossy(message)
        );
    }
}

fn decode(body: &[u8]) -> (GufoEmbeddingDecode, String) {
    let host = GufoEmbeddingHost {
        serves_model: Some(serves),
        prompt: Some(prompt),
        input: Some(input),
        part: Some(part),
        reject: Some(reject),
    };
    let mut options = GufoEmbeddingOptions::default();
    let mut rejection = String::new();
    // SAFETY: every pointer is valid for the call.
    let status = armed(|| unsafe {
        gufo_embedding_decode(
            body.as_ptr(),
            body.len(),
            std::ptr::null(),
            0,
            &mut options,
            &host,
            (&raw mut rejection).cast(),
        )
    });
    (status, rejection)
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn large_bodies_fail_without_aborting() {
    // The second large string fails while the parser builds it, which C++
    // answered as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"input":["{big}","{big}"]}}"#);
    assert_eq!(
        decode(body.as_bytes()),
        (
            GufoEmbeddingDecode::Rejected,
            "400 parse_error std::bad_alloc".into()
        )
    );
    // The parsed content array is one large block; the parts that borrow
    // from it need a second.
    let part = r#"{"type":"text","text":"a"},"#;
    let mut body = String::from(r#"{"input":[{"content":["#);
    body.push_str(&part.repeat(400_000));
    body.pop();
    body.push_str("]}]}");
    assert_eq!(
        decode(body.as_bytes()),
        (GufoEmbeddingDecode::NoMemory, String::new())
    );
}
