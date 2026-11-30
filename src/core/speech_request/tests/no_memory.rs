//! No client-sized allocation follows the parse, and the parse fails
//! without aborting. A global allocator refuses
//! a second live block of 8 MiB or more while armed, so the first large value
//! the parser builds fits and the next one fails.
#![allow(unsafe_code)]

use gufo_ffi::testing::{OneBigBlock, armed};
use gufo_speech_request::{
    GufoSpeechConditioning, GufoSpeechDecode, GufoSpeechHost, GufoSpeechOptions, GufoSpeechStrings,
    GufoSpeechText, gufo_speech_decode,
};
use std::ffi::{c_int, c_void};

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

unsafe extern "C" fn serves(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    1
}
unsafe extern "C" fn no_preset(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    0
}
unsafe extern "C" fn audio(
    _: *mut c_void,
    _: *const u8,
    _: usize,
    _: *mut *const u8,
    _: *mut usize,
) -> c_int {
    0
}
unsafe extern "C" fn accept(_: *mut c_void, _: *const GufoSpeechStrings) -> c_int {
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

fn decode(body: &[u8]) -> (GufoSpeechDecode, String) {
    let host = GufoSpeechHost {
        serves_model: Some(serves),
        preset: Some(no_preset),
        reference_audio: Some(audio),
        accept: Some(accept),
        reject: Some(reject),
    };
    let voice = b"v";
    let voices = [GufoSpeechText {
        data: voice.as_ptr(),
        len: voice.len(),
    }];
    let conditioning = GufoSpeechConditioning {
        voices: voices.as_ptr(),
        voice_count: voices.len(),
        default_voice: voices[0],
        unconditioned: 1,
        require_voice: 0,
        reference_presets: 0,
        reference_audio: 0,
        instructions: 1,
    };
    let mut options = GufoSpeechOptions {
        max_new_tokens: 3000,
        temperature: 1.0,
        top_p: 1.0,
        predictor_temperature: 1.0,
        predictor_top_p: 1.0,
        repetition_penalty: 1.0,
        ..GufoSpeechOptions::default()
    };
    let mut rejection = String::new();
    // SAFETY: every pointer is valid for the call.
    let status = armed(|| unsafe {
        gufo_speech_decode(
            body.as_ptr(),
            body.len(),
            &conditioning,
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
    let body = format!(r#"{{"input":"{big}","instructions":"{big}"}}"#);
    assert_eq!(
        decode(body.as_bytes()),
        (
            GufoSpeechDecode::Rejected,
            "400 parse_error request body must be valid JSON".into()
        )
    );
    // One large string parses; everything after the parse borrows it.
    let body = format!(r#"{{"model":"m","input":"hi","instructions":"{big}"}}"#);
    assert_eq!(
        decode(body.as_bytes()),
        (GufoSpeechDecode::Accepted, String::new())
    );
}
