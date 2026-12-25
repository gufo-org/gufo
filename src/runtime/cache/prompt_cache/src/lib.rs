//! The prompt cache's core: which bytes it holds and which checkpoint ends
//! where, and which leaves first. The C++ classes in `src/runtime/cache` own
//! the handles, the payloads and the disk store. This module and the `_ffi`
//! ones are the C boundary, declared in `include/gufo/prompt_cache.h`; the
//! others contain no unsafe code.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod catalog;
pub mod catalog_ffi;
pub mod index;
pub mod ledger;
pub mod retention;
pub mod retention_ffi;
pub mod trie;

use gufo_ffi::{export_free, guard, guard_or, input, output, try_box};
use index::Index;
use ledger::{Category, Charge, Ledger, Limits, LockCost, Pin, Refusal, STEPS, Snapshot, Step};
use std::ffi::c_void;
use std::sync::Arc;

/// `GufoLedgerStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub enum GufoLedgerStatus {
    Ok = 0,
    Exhausted = 1,
    NoMemory = 2,
    LimitIncrease = 3,
    ZeroResize = 4,
    NotHostCharge = 5,
    ResizePinned = 6,
    NotPoolBacking = 7,
    SpansLedgers = 8,
    DuplicateBlock = 9,
    NotPinnable = 10,
    Internal = 11,
}
use GufoLedgerStatus as Status;

impl From<Refusal> for Status {
    fn from(refusal: Refusal) -> Self {
        match refusal {
            Refusal::Exhausted => Self::Exhausted,
            Refusal::NoMemory => Self::NoMemory,
            Refusal::LimitIncrease => Self::LimitIncrease,
            Refusal::ZeroResize => Self::ZeroResize,
            Refusal::NotHostCharge => Self::NotHostCharge,
            Refusal::ResizePinned => Self::ResizePinned,
            Refusal::NotPoolBacking => Self::NotPoolBacking,
            Refusal::SpansLedgers => Self::SpansLedgers,
            Refusal::DuplicateBlock => Self::DuplicateBlock,
            Refusal::NotPinnable => Self::NotPinnable,
        }
    }
}

/// The opaque handles.
pub type GufoLedger = Ledger;
pub type GufoCharge = Charge;
pub type GufoChargePin = Pin;
pub type GufoCacheIndex = Index;
pub type GufoCatalog = catalog::Catalog;
pub type GufoRetention = retention::Retention;
/// `GufoLedgerLimits`.
pub type GufoLedgerLimits = Limits;
/// `GufoLedgerSnapshot`.
pub type GufoLedgerSnapshot = Snapshot;
/// `GufoLedgerLockCost`.
pub type GufoLedgerLockCost = LockCost;

/// `GufoChargeInfo`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct GufoChargeInfo {
    pub category: u8,
    pub bytes: usize,
    pub reserved: i32,
    pub pool_backing: i32,
    pub assigned_backing: i32,
    pub persistence_pinned: i32,
}

/// Writes a call's value through `out`, or returns why there is none.
/// A missing `out` is an internal error, found before the call changes
/// anything.
fn write<T>(out: Option<&mut T>, call: impl FnOnce() -> Option<Result<T, Refusal>>) -> Status {
    guard_or(Status::Internal, || {
        let out = out?;
        Some(match call()? {
            Ok(value) => {
                *out = value;
                Status::Ok
            }
            Err(refusal) => refusal.into(),
        })
    })
}

fn status(result: Result<(), Refusal>) -> Status {
    result.map_or_else(Status::from, |()| Status::Ok)
}

/// # Safety
/// `limits` is null or points to a readable value.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_new(
    limits: *const GufoLedgerLimits,
    timing: i32,
) -> *const Ledger {
    guard(std::ptr::null(), || {
        // SAFETY: the caller guarantees a readable value or passes null.
        let Some(limits) = (unsafe { limits.as_ref() }) else { return std::ptr::null() };
        Arc::into_raw(Arc::new(Ledger::new(*limits, timing != 0)))
    })
}

/// Frees one shared handle, null being none.
///
/// # Safety
/// `handle` is null or came from `Arc::into_raw` and is not used afterwards.
#[allow(unsafe_code)]
unsafe fn free_shared<T>(handle: *const T) {
    guard((), || {
        if !handle.is_null() {
            // SAFETY: the caller transfers one strong reference.
            drop(unsafe { Arc::from_raw(handle) });
        }
    });
}

/// Another reference to a shared handle.
///
/// # Safety
/// `handle` is null or a live handle from `Arc::into_raw`.
#[allow(unsafe_code)]
unsafe fn share<T>(handle: *const T) -> Option<Arc<T>> {
    if handle.is_null() {
        return None;
    }
    // SAFETY: the caller's handle keeps one strong reference during the call,
    // and the added reference is the one the new `Arc` owns.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

/// # Safety
/// `ledger` is null or came from `gufo_ledger_new` and is not used afterwards.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_free(ledger: *const Ledger) {
    // SAFETY: this function's contract is `free_shared`'s.
    unsafe { free_shared(ledger) }
}

/// # Safety
/// `ledger` is null or live; `limits` is null or readable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_constrain(
    ledger: *const Ledger,
    limits: *const GufoLedgerLimits,
) -> GufoLedgerStatus {
    guard_or(Status::Internal, || {
        // SAFETY: the caller guarantees both, or passes null.
        let (ledger, limits) = unsafe { (ledger.as_ref()?, limits.as_ref()?) };
        Some(status(ledger.constrain(*limits)))
    })
}

/// # Safety
/// `ledger` is null or live; `limits` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_limits(
    ledger: *const Ledger,
    limits: *mut GufoLedgerLimits,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees both, or passes null.
    let (ledger, limits) = unsafe { (ledger.as_ref(), limits.as_mut()) };
    write(limits, || Some(Ok(ledger?.limits())))
}

/// # Safety
/// `ledger` is null or live; `snapshot` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_snapshot(
    ledger: *const Ledger,
    reset_peaks: i32,
    snapshot: *mut GufoLedgerSnapshot,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees both, or passes null.
    let (ledger, snapshot) = unsafe { (ledger.as_ref(), snapshot.as_mut()) };
    write(snapshot, || {
        let ledger = ledger?;
        Some(Ok(match reset_peaks {
            0 => ledger.snapshot(),
            _ => ledger.snapshot_and_reset_peaks(),
        }))
    })
}

/// # Safety
/// `ledger` is null or live; `costs` is null or points to 4 writable values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_lock_costs(
    ledger: *const Ledger,
    costs: *mut GufoLedgerLockCost,
) -> GufoLedgerStatus {
    guard_or(Status::Internal, || {
        // SAFETY: the caller guarantees both, or passes null.
        let (ledger, costs) = unsafe { (ledger.as_ref()?, output(costs, STEPS)?) };
        costs.copy_from_slice(&ledger.lock_costs());
        Some(Status::Ok)
    })
}

/// # Safety
/// `ledger` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_fail_after(
    ledger: *const Ledger,
    step: i32,
    count: usize,
) -> GufoLedgerStatus {
    guard_or(Status::Internal, || {
        // SAFETY: the caller guarantees a live ledger or passes null.
        let ledger = unsafe { ledger.as_ref() }?;
        match step {
            0 => ledger.fail_after(Step::Reserve, count),
            1 => ledger.fail_after(Step::Convert, count),
            2 => ledger.fail_after(Step::Pin, count),
            ..0 => ledger.clear_faults(),
            _ => return None,
        }
        Some(Status::Ok)
    })
}

/// # Safety
/// `ledger` is null or live; `charge` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_ledger_reserve(
    ledger: *const Ledger,
    category: u8,
    bytes: usize,
    charge: *mut *const Charge,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees `charge` or passes null.
    write(unsafe { charge.as_mut() }, || {
        // SAFETY: the caller guarantees a live ledger or passes null.
        let ledger = unsafe { share(ledger) }?;
        Some(Charge::reserve(ledger, Category::from_index(category)?, bytes).map(Arc::into_raw))
    })
}

/// # Safety
/// `blocks` points to `count` pointers, each null or a live charge; `charge`
/// is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_charge_assign(
    blocks: *const *const Charge,
    count: usize,
    category: u8,
    charge: *mut *const Charge,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees `charge` or passes null.
    write(unsafe { charge.as_mut() }, || {
        // SAFETY: the caller guarantees `count` readable pointers.
        let handles = unsafe { input(blocks, count) }?;
        let category = Category::from_index(category)?;
        // SAFETY: the caller guarantees each handle is live or null.
        let mut blocks = handles.iter().map(|&handle| unsafe { share(handle) });
        let Some(first) = blocks.next().flatten() else {
            return Some(Err(Refusal::NotPoolBacking));
        };
        let mut rest = Vec::new();
        if rest.try_reserve_exact(blocks.len()).is_err() {
            return Some(Err(Refusal::NoMemory));
        }
        for block in blocks {
            let Some(block) = block else { return Some(Err(Refusal::NotPoolBacking)) };
            rest.push(block);
        }
        Some(Charge::assign(first, rest, category).map(Arc::into_raw))
    })
}

/// # Safety
/// `charge` is null or came from this interface and is not used afterwards.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_charge_free(charge: *const Charge) {
    // SAFETY: this function's contract is `free_shared`'s.
    unsafe { free_shared(charge) }
}

/// # Safety
/// `charge` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_charge_convert(charge: *const Charge) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees a live charge or passes null.
    guard_or(Status::Internal, || Some(status(unsafe { charge.as_ref() }?.convert())))
}

/// # Safety
/// `charge` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_charge_resize(
    charge: *const Charge,
    bytes: usize,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees a live charge or passes null.
    guard_or(Status::Internal, || Some(status(unsafe { charge.as_ref() }?.resize(bytes))))
}

/// # Safety
/// `charge` is null or live; `info` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_charge_info(
    charge: *const Charge,
    info: *mut GufoChargeInfo,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees both, or passes null.
    let (charge, info) = unsafe { (charge.as_ref(), info.as_mut()) };
    write(info, || {
        let info = charge?.info()?;
        Some(Ok(GufoChargeInfo {
            category: info.category as u8,
            bytes: info.bytes,
            reserved: info.reserved.into(),
            pool_backing: info.pool_backing.into(),
            assigned_backing: info.assigned_backing.into(),
            persistence_pinned: info.persistence_pinned.into(),
        }))
    })
}

/// # Safety
/// `blocks` points to `count` pointers, each null or a live charge; `run` and
/// `visited` are null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_charge_find_free(
    blocks: *const *const Charge,
    count: usize,
    wanted: usize,
    run: *mut usize,
    visited: *mut usize,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees `visited` or passes null.
    write(unsafe { visited.as_mut() }, || {
        // SAFETY: the caller guarantees `count` readable pointers and `run`.
        let (handles, run) = unsafe { (input(blocks, count)?, run.as_mut()?) };
        // SAFETY: the caller guarantees each is live or null.
        let mut blocks = handles.iter().map(|&handle| unsafe { handle.as_ref() });
        let Some(first) = blocks.clone().next().flatten() else {
            return Some(Err(Refusal::NotPoolBacking));
        };
        Some(Charge::find_free(first, &mut blocks, wanted, run).map(Option::unwrap_or_default))
    })
}

/// # Safety
/// `charge` is null or live; `pin` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_charge_pin(
    charge: *const Charge,
    pin: *mut *mut Pin,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees `pin` or passes null.
    write(unsafe { pin.as_mut() }, || {
        // SAFETY: the caller guarantees a live charge or passes null.
        let charge = unsafe { share(charge) }?;
        Some(Pin::new(charge).and_then(|pin| {
            let pin = try_box(pin);
            if pin.is_null() { Err(Refusal::NoMemory) } else { Ok(pin) }
        }))
    })
}

export_free! {
    /// Frees a pin of `gufo_charge_pin`.
    gufo_charge_pin_free(Pin)
}

/// # Safety
/// `ledger` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_new(
    ledger: *const Ledger,
    node_bytes: usize,
) -> *mut Index {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees a live ledger or passes null.
        let Some(ledger) = (unsafe { share(ledger) }) else { return std::ptr::null_mut() };
        try_box(Index::new(ledger, node_bytes))
    })
}

export_free! {
    /// Frees an index of `gufo_cache_index_new`; its owners stay the caller's.
    gufo_cache_index_free(Index)
}

/// # Safety
/// `index` is null or live and unshared; `tree` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_add_tree(
    index: *mut Index,
    tree: *mut u32,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees both, or passes null.
    let (index, tree) = unsafe { (index.as_mut(), tree.as_mut()) };
    write(tree, || Some(index?.add_tree()))
}

/// # Safety
/// `index` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_remove_tree(index: *mut Index, tree: u32) -> i32 {
    // SAFETY: the caller guarantees a live index or passes null.
    guard_or(0, || Some(unsafe { index.as_mut() }?.remove_tree(tree).into()))
}

/// # Safety
/// `index` is null or live and unshared; `tokens` points to `count` readable
/// values; `id` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_insert(
    index: *mut Index,
    tree: u32,
    tokens: *const u32,
    count: usize,
    owner: *mut c_void,
    record_bytes: usize,
    id: *mut u64,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees all three, or passes null.
    let (index, tokens, id) = unsafe { (index.as_mut(), input(tokens, count), id.as_mut()) };
    write(id, || Some(index?.insert(tree, tokens?, owner, record_bytes)))
}

/// # Safety
/// `index` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_find(index: *const Index, id: u64) -> *mut c_void {
    // SAFETY: the caller guarantees a live index or passes null.
    guard_or(std::ptr::null_mut(), || unsafe { index.as_ref() }?.owner(id))
}

/// # Safety
/// `index` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_erase(index: *mut Index, id: u64) {
    guard((), || {
        // SAFETY: the caller guarantees a live index or passes null.
        if let Some(index) = unsafe { index.as_mut() } {
            index.erase(id);
        }
    });
}

/// # Safety
/// `index` is null or live; `id` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_next(index: *const Index, id: *mut u64) -> *mut c_void {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees both, or passes null.
        let (index, id) = unsafe { (index.as_ref()?, id.as_mut()?) };
        let entry = index.next(*id)?;
        *id = entry.id;
        Some(entry.owner)
    })
}

/// # Safety
/// `index` is null or live; `tokens` points to `count` readable values and
/// `owners` to `capacity` writable ones.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_prefixes(
    index: *const Index,
    tree: u32,
    tokens: *const u32,
    count: usize,
    owners: *mut *mut c_void,
    capacity: usize,
) -> usize {
    guard_or(0, || {
        // SAFETY: the caller guarantees a live index or passes null.
        let index = unsafe { index.as_ref() }?;
        // SAFETY: the caller guarantees the readable and writable counts.
        let (tokens, owners) = unsafe { (input(tokens, count)?, output(owners, capacity)?) };
        let mut found = 0;
        index.for_each_prefix(tree, tokens, |entry| {
            if let Some(owner) = owners.get_mut(found) {
                *owner = entry.owner;
            }
            found += 1;
        });
        Some(found)
    })
}

/// `GufoCacheAcceptsFn`.
pub type GufoCacheAcceptsFn = unsafe extern "C" fn(context: *mut c_void, owner: *mut c_void) -> i32;

/// # Safety
/// `index` is null or live; `tokens` points to `count` readable values;
/// `accepts` may be called with `context` and any owner until this returns,
/// and does not call back into the index; `shared` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_agreement(
    index: *const Index,
    tree: u32,
    tokens: *const u32,
    count: usize,
    accepts: Option<GufoCacheAcceptsFn>,
    context: *mut c_void,
    shared: *mut usize,
) -> GufoLedgerStatus {
    // SAFETY: the caller guarantees all three, or passes null.
    let (index, tokens, shared) =
        unsafe { (index.as_ref(), input(tokens, count), shared.as_mut()) };
    write(shared, || {
        let accepts = accepts?;
        // SAFETY: the caller allows these calls until this returns.
        Some(index?.longest_agreement(
            tree,
            tokens?,
            |owner| unsafe { accepts(context, owner) } != 0,
        ))
    })
}

/// # Safety
/// `index` is null or live; `tokens` points to `count` writable values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_tokens(
    index: *const Index,
    id: u64,
    tokens: *mut u32,
    count: usize,
) -> i32 {
    guard_or(0, || {
        // SAFETY: the caller guarantees both, or passes null.
        let (index, tokens) = unsafe { (index.as_ref()?, output(tokens, count)?) };
        Some(index.copy_tokens(id, tokens).into())
    })
}

/// # Safety
/// `index` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cache_index_bytes(index: *const Index) -> usize {
    // SAFETY: the caller guarantees a live index or passes null.
    guard_or(0, || Some(unsafe { index.as_ref() }?.charged()))
}
