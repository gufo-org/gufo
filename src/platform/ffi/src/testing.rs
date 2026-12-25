//! Test support, behind the `testing` feature that only `[dev-dependencies]`
//! enable. `OneBigBlock` is a global allocator for allocation failure tests:
//! while armed, it refuses a second live block of `BIG` bytes or more, so the
//! first large value fits and the next one fails; `refuse_all` makes it
//! refuse every block. `OneRefusal` is one that refuses a single block, the
//! first, second and so on, for the calling thread alone, so its tests may run
//! beside others and reach every allocation in turn.
#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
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

/// Smaller blocks hold fixed texts and are never refused.
const SOME: usize = 1024;

thread_local! {
    /// Blocks of `SOME` bytes or more until one is refused; 0 refuses none.
    static LEFT: Cell<usize> = const { Cell::new(0) };
    static PAUSED: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread may have a block of `size` bytes.
fn allowed(size: usize) -> bool {
    if size < SOME || PAUSED.try_with(Cell::get) == Ok(true) {
        return true;
    }
    // A thread that is ending is past any test.
    let left = LEFT.try_with(|left| left.replace(left.get().saturating_sub(1)));
    left != Ok(1)
}

pub struct OneRefusal;

// SAFETY: as for `OneBigBlock`.
unsafe impl GlobalAlloc for OneRefusal {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !allowed(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's layout contract holds for `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        // SAFETY: `block` came from `System` with `layout`.
        unsafe { System.dealloc(block, layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if !allowed(size) {
            return std::ptr::null_mut();
        }
        // SAFETY: as in `alloc` and `dealloc`.
        unsafe { System.realloc(block, layout, size) }
    }
}

/// Neither counts nor refuses this thread's blocks while paused, for code that
/// cannot do without them.
pub fn pause_refusal(paused: bool) {
    PAUSED.set(paused);
}

/// Runs `call` with its `nth` block of 1 KiB or more refused, counted from 1,
/// and tells whether it asked for so many.
pub fn refuse_nth<R>(nth: usize, call: impl FnOnce() -> R) -> (R, bool) {
    struct Lift;
    impl Drop for Lift {
        fn drop(&mut self) {
            LEFT.set(0);
            PAUSED.set(false);
        }
    }
    PAUSED.set(false);
    LEFT.set(nth);
    let lift = Lift;
    let result = call();
    let refused = LEFT.get() == 0;
    drop(lift);
    (result, refused)
}
