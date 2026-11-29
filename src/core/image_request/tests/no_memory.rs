//! Allocation failures never abort. A global allocator refuses a second live
//! block of 8 MiB or more while armed, so the first large value the parser
//! builds fits and the next one fails; in `ALL` mode it refuses every block.
#![allow(unsafe_code)]

use gufo_image_request::{
    GufoImageAccepted, GufoImageDecode, GufoImageHost, GufoImageLoras, GufoImageOptions,
    GufoImageRequest, GufoImageText, gufo_image_decode,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

const BIG: usize = 8 << 20;
static ARMED: AtomicBool = AtomicBool::new(false);
static ALL: AtomicBool = AtomicBool::new(false);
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

unsafe extern "C" fn serves(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    1
}
unsafe extern "C" fn load(
    _: *mut c_void,
    _: i32,
    _: *const u8,
    _: usize,
    _: *mut i32,
    _: *mut i32,
) -> c_int {
    0
}
unsafe extern "C" fn accept(_: *mut c_void, _: *const GufoImageAccepted) -> c_int {
    0
}
unsafe extern "C" fn reject(context: *mut c_void, status: i32, message: *const u8, len: usize) {
    // SAFETY: the context is the test's `String`, and the decoder passes a
    // readable byte range.
    unsafe {
        let message = std::slice::from_raw_parts(message, len);
        *context.cast::<String>() = format!("{status} {}", String::from_utf8_lossy(message));
    }
}

fn decode(api: i32, content_type: &[u8], body: &[u8], all: bool) -> (GufoImageDecode, String) {
    let host = GufoImageHost {
        serves_model: Some(serves),
        load_image: Some(load),
        accept: Some(accept),
        reject: Some(reject),
    };
    let request = GufoImageRequest {
        api,
        content_type: GufoImageText::new(content_type),
        body: GufoImageText::new(body),
        loras: GufoImageLoras {
            names: std::ptr::null(),
            paths: std::ptr::null(),
            count: 0,
        },
    };
    let mut options = GufoImageOptions::default();
    let mut rejection = String::with_capacity(64);
    ARMED.store(true, SeqCst);
    ALL.store(all, SeqCst);
    // SAFETY: every pointer is valid for the call.
    let status =
        unsafe { gufo_image_decode(&request, &mut options, &host, (&raw mut rejection).cast()) };
    ALL.store(false, SeqCst);
    ARMED.store(false, SeqCst);
    (status, rejection)
}

// One test, so no other test arms the allocator meanwhile.
#[test]
fn allocation_failures_do_not_abort() {
    // The second large string fails while the parser builds it, which C++
    // answered as the exception `json::parse` threw.
    let big = "x".repeat(9 << 20);
    let body = format!(r#"{{"prompt":"{big}","user":"{big}"}}"#);
    let rejected = |message: &str| (GufoImageDecode::Rejected, message.to_string());
    assert_eq!(
        decode(0, b"", body.as_bytes(), false),
        rejected("400 std::bad_alloc")
    );
    assert_eq!(
        decode(2, b"", body.as_bytes(), false),
        rejected("400 invalid JSON: std::bad_alloc")
    );
    // The parsed array is one large block; the adapters reserved for it are
    // a second one.
    let entries = vec!["0"; 600_000].join(",");
    let body = format!(r#"{{"prompt":"p","loras":[{entries}]}}"#);
    assert_eq!(
        decode(0, b"", body.as_bytes(), false),
        (GufoImageDecode::NoMemory, String::new())
    );
    // The multipart parser copies the boundary first.
    let form = b"--b\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\np\r\n--b--\r\n";
    let content_type = b"multipart/form-data; boundary=b";
    assert_eq!(
        decode(1, content_type, form, true),
        (GufoImageDecode::MultipartInternal, String::new())
    );
}
