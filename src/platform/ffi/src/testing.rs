//! Test support, behind the `testing` feature that only `[dev-dependencies]`
//! enable. `OneBigBlock` is a global allocator for allocation failure tests:
//! while armed, it refuses a second live block of `BIG` bytes or more, so the
//! first large value fits and the next one fails; `refuse_all` makes it
//! refuse every block.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

pub const BIG: usize = 8 << 20;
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

pub struct OneBigBlock;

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

/// Runs `call` with the allocator armed, and disarms it afterwards, also
/// when `call` panics. Arm it from one test only, so no other test runs then.
pub fn armed<R>(call: impl FnOnce() -> R) -> R {
    struct Disarm;
    impl Drop for Disarm {
        fn drop(&mut self) {
            ALL.store(false, SeqCst);
            ARMED.store(false, SeqCst);
        }
    }
    ARMED.store(true, SeqCst);
    let _disarm = Disarm;
    call()
}

/// While armed, refuse every block from now on (`true`) or only a second big
/// one (`false`).
pub fn refuse_all(all: bool) {
    ALL.store(all, SeqCst);
}
