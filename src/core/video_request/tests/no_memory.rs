//! Allocation failures never abort. A global allocator refuses a second live
//! block of 8 MiB or more while armed, so the first large value the parser
//! builds fits and the next one fails; in `ALL` mode it refuses every block.
#![allow(unsafe_code)]

use gufo_video_request::{
    GufoVideoAccepted, GufoVideoDecode, GufoVideoHost, GufoVideoRequest, GufoVideoText,
    gufo_video_decode,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

const BIG: usize = 8 << 20;
static ARMED: AtomicBool = AtomicBool::new(false);
static ALL: AtomicBool = AtomicBool::new(false);
/// `normalize_model` sets `ALL`, failing every allocation after the parse.
static ALL_AFTER_PARSE: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// Takes one more big block, or refuses it.
fn take_big() -> bool {
    if LIVE.fetch_add(1, SeqCst) >= 1 {
        LIVE.fetch_sub(1, SeqCst);
        return false;
    }
    true
}

struct OneBigBlock;

// SAFETY: every call forwards to `System` with the same arguments, or
// returns null, which `GlobalAlloc` allows for a failed allocation.
unsafe impl GlobalAlloc for OneBigBlock {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ALL.load(SeqCst) || layout.size() >= BIG && ARMED.load(SeqCst) && !take_big() {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's layout contract holds for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        if layout.size() >= BIG && ARMED.load(SeqCst) {
            LIVE.fetch_sub(1, SeqCst);
        }
        // SAFETY: `block` came from `System` with `layout`.
        unsafe { System.dealloc(block, layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ALL.load(SeqCst) {
            return std::ptr::null_mut();
        }
        if ARMED.load(SeqCst) {
            let (was, will) = (layout.size() >= BIG, size >= BIG);
            if will && !was && !take_big() {
                return std::ptr::null_mut();
            }
            if was && !will {
                LIVE.fetch_sub(1, SeqCst);
            }
        }
        // SAFETY: as in `alloc` and `dealloc`.
        unsafe { System.realloc(block, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: OneBigBlock = OneBigBlock;

unsafe extern "C" fn normalize(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    if ALL_AFTER_PARSE.load(SeqCst) {
        ALL.store(true, SeqCst);
    }
    0
}
unsafe extern "C" fn duration(
    _: *mut c_void,
    _: *const u8,
    _: usize,
    frames: *mut i32,
    _: *mut GufoVideoText,
) -> c_int {
    // SAFETY: the decoder passes a writable frame count.
    unsafe { *frames = 22 };
    0
}
unsafe extern "C" fn accept(_: *mut c_void, _: *const GufoVideoAccepted) -> c_int {
    0
}
unsafe extern "C" fn reject(
    context: *mut c_void,
    status: i32,
    code: *const u8,
    code_len: usize,
    message: *const u8,
    len: usize,
) {
    // SAFETY: the context is the test's `Vec`, reserved beforehand; the
    // decoder passes readable byte ranges.
    unsafe {
        let out = &mut *context.cast::<Vec<u8>>();
        out.extend_from_slice(status.to_string().as_bytes());
        out.push(b' ');
        out.extend_from_slice(std::slice::from_raw_parts(code, code_len));
        out.push(b' ');
        out.extend_from_slice(std::slice::from_raw_parts(message, len));
    }
}

fn decode(
    content_type: &[u8],
    body: &[u8],
    all: bool,
    after_parse: bool,
) -> (GufoVideoDecode, String) {
    let host = GufoVideoHost {
        normalize_model: Some(normalize),
        duration_frames: Some(duration),
        accept: Some(accept),
        reject: Some(reject),
    };
    let request = GufoVideoRequest {
        content_type: GufoVideoText::new(content_type),
        body: GufoVideoText::new(body),
    };
    let mut rejection = Vec::with_capacity(256);
    ARMED.store(true, SeqCst);
    ALL.store(all, SeqCst);
    ALL_AFTER_PARSE.store(after_parse, SeqCst);
    // SAFETY: every pointer is valid for the call.
    let status = unsafe { gufo_video_decode(&request, &host, (&raw mut rejection).cast()) };
    ALL_AFTER_PARSE.store(false, SeqCst);
    ALL.store(false, SeqCst);
    ARMED.store(false, SeqCst);
    (status, String::from_utf8_lossy(&rejection).into_owned())
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn allocation_failures_do_not_abort() {
    let rejected = |message: &str| (GufoVideoDecode::Rejected, message.to_string());
    // The second large string fails while the parser builds it, which C++
    // caught as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"model":"{big}","prompt":"{big}"}}"#);
    assert_eq!(
        decode(b"", body.as_bytes(), false, false),
        rejected("400 parse_error request body must be valid JSON")
    );
    // The same in the multipart `gufo` field.
    let form =
        format!("--b\r\nContent-Disposition: form-data; name=\"gufo\"\r\n\r\n{body}\r\n--b--\r\n");
    let content_type = b"multipart/form-data; boundary=b";
    assert_eq!(
        decode(content_type, form.as_bytes(), false, false),
        rejected("400 invalid_multipart_form multipart 'gufo' field must contain valid JSON")
    );
    // The multipart parser copies each field name.
    let form = b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--b--\r\n";
    assert_eq!(
        decode(content_type, form, true, false),
        (GufoVideoDecode::MultipartInternal, String::new())
    );
    // After the parse, writing numeric seconds fails.
    let body = br#"{"model":"minimax-h3","prompt":"p","seconds":5}"#;
    assert_eq!(
        decode(b"", body, false, true),
        (GufoVideoDecode::NoMemory, String::new())
    );
}
