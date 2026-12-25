//! The C boundary of the retention rules, declared in
//! `include/gufo/prompt_cache.h`.

use crate::ledger::{Ledger, Refusal};
use crate::retention::{
    Admission, Ask, Chunk, Component, Purpose, Question, Request, Retention, Reuse, Sequence,
};
use crate::{GufoLedgerStatus, GufoLedgerStatus as Status, share};
use gufo_ffi::{export_free, guard, guard_or, input, try_box};
use std::ffi::c_void;

/// `GufoCacheSequence`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct GufoCacheSequence {
    pub tokens: *const u32,
    pub token_count: usize,
    pub compatibility: *const u8,
    pub compatibility_len: usize,
    pub input: *const u8,
    pub input_len: usize,
}

/// `GufoRetentionRequest`.
#[repr(C)]
pub struct GufoRetentionRequest {
    pub sequence: GufoCacheSequence,
    pub purpose: u8,
    pub source: u64,
    pub protected_ids: *const u64,
    pub protected_count: usize,
    pub preserve_source: i32,
    pub reused: i32,
    pub reused_tokens: u64,
    pub optional_frontier: i32,
    pub supersedes_prefixes: i32,
}

/// `GufoRetentionChunk`.
pub type GufoRetentionChunk = Chunk;

/// `GufoRetentionComponent`.
#[repr(C)]
pub struct GufoRetentionComponent {
    pub id: u32,
    pub first_chunk: usize,
    pub chunk_count: usize,
}

/// `GufoRetentionAdmission`.
#[repr(C)]
pub struct GufoRetentionAdmission {
    pub id: u64,
    pub generated: i32,
    pub persistable: i32,
    pub purpose: u8,
    pub stable: u64,
    pub turn: u64,
    pub reused: i32,
    pub reused_tokens: u64,
    pub inherits_reuse: i32,
    pub inherited_reused_at: u64,
    pub inherited_frontier_used: i32,
    pub inherited_turn_reused: i32,
    pub row_bytes: usize,
    pub state_bytes: usize,
    pub own_bytes: usize,
    pub components: *const GufoRetentionComponent,
    pub component_count: usize,
    pub chunks: *const GufoRetentionChunk,
    pub chunk_count: usize,
}

/// `GufoRetentionRecord`.
#[repr(C)]
pub struct GufoRetentionRecord {
    pub id: u64,
    pub boundary: u64,
    pub purpose: u8,
    pub persistable: i32,
    pub last_used: u64,
    pub was_reused: i32,
    pub reused_at: u64,
    pub frontier_used: i32,
    pub turn_reused: i32,
}

/// `GufoRetentionAskFn`.
pub type GufoRetentionAskFn =
    unsafe extern "C" fn(context: *mut c_void, question: u8, slot: usize) -> i32;

pub const GUFO_RETENTION_PERSISTING: u8 = 0;
pub const GUFO_RETENTION_RETURNS_MEMORY: u8 = 1;
pub const GUFO_RETENTION_DURABLE: u8 = 2;
pub const GUFO_RETENTION_DURABLE_COPY: u8 = 3;
const _: () = assert!(
    GUFO_RETENTION_PERSISTING == Question::Persisting as u8
        && GUFO_RETENTION_RETURNS_MEMORY == Question::ReturnsMemory as u8
        && GUFO_RETENTION_DURABLE == Question::Durable as u8
        && GUFO_RETENTION_DURABLE_COPY == Question::DurableCopy as u8
);

/// # Safety
/// Each pointer of `sequence` has its count of values, readable for `'a`.
#[allow(unsafe_code)]
unsafe fn sequence<'a>(sequence: &GufoCacheSequence) -> Option<Sequence<'a>> {
    // SAFETY: this function's contract is `input`'s for all three.
    unsafe {
        Some(Sequence {
            tokens: input(sequence.tokens, sequence.token_count)?,
            compatibility: input(sequence.compatibility, sequence.compatibility_len)?,
            input: input(sequence.input, sequence.input_len)?,
        })
    }
}

/// # Safety
/// `values` is null or points to one readable sequence for each slot, as for
/// `sequence`.
#[allow(unsafe_code)]
unsafe fn sequences<'a>(
    policy: &Retention,
    values: *const GufoCacheSequence,
) -> Option<Vec<Sequence<'a>>> {
    // SAFETY: the caller guarantees one value for each slot.
    let values = unsafe { input(values, policy.limit()) }?;
    // SAFETY: the caller guarantees each value's counts.
    values.iter().map(|value| unsafe { sequence(value) }).collect()
}

/// # Safety
/// `request` is null or readable, with the counts it names, for `'a`.
#[allow(unsafe_code)]
unsafe fn request<'a>(request: *const GufoRetentionRequest) -> Option<Request<'a>> {
    // SAFETY: the caller guarantees a readable value or passes null.
    let r = unsafe { request.as_ref() }?;
    // SAFETY: the caller guarantees the request's counts.
    let (sequence, protected) =
        unsafe { (sequence(&r.sequence)?, input(r.protected_ids, r.protected_count)?) };
    Some(Request {
        sequence,
        purpose: Purpose::from_index(r.purpose)?,
        source: r.source,
        protected,
        preserve_source: r.preserve_source != 0,
        reused: r.reused != 0,
        reused_tokens: r.reused_tokens,
        optional_frontier: r.optional_frontier != 0,
        supersedes_prefixes: r.supersedes_prefixes != 0,
    })
}

/// # Safety
/// `ledger` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_new(ledger: *const Ledger, limit: usize) -> *mut Retention {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees a live ledger or passes null.
        let policy = unsafe { share(ledger) }.and_then(|ledger| Retention::new(ledger, limit));
        policy.map_or(std::ptr::null_mut(), try_box)
    })
}

export_free! {
    /// Frees a policy of `gufo_retention_new`.
    gufo_retention_free(Retention)
}

/// Runs a query for a slot; its `None` and a failure are the limit.
///
/// # Safety
/// `policy` is null or live.
#[allow(unsafe_code)]
unsafe fn slot(policy: *const Retention, query: impl FnOnce(&Retention) -> Option<usize>) -> usize {
    // SAFETY: the caller guarantees a live policy or passes null.
    let Some(policy) = (unsafe { policy.as_ref() }) else { return 0 };
    guard_or(policy.limit(), || query(policy))
}

/// # Safety
/// `policy` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_find(policy: *const Retention, id: u64) -> usize {
    // SAFETY: this function's contract is `slot`'s.
    unsafe { slot(policy, |policy| policy.find(id)) }
}

/// # Safety
/// `policy` is null or live; `record` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_record(
    policy: *const Retention,
    slot: usize,
    record: *mut GufoRetentionRecord,
) -> i32 {
    guard_or(0, || {
        // SAFETY: the caller guarantees both, or passes null.
        let (policy, out) = unsafe { (policy.as_ref()?, record.as_mut()?) };
        let e = policy.get(slot)?;
        *out = GufoRetentionRecord {
            id: e.id,
            boundary: e.boundary,
            purpose: e.purpose as u8,
            persistable: e.persistable.into(),
            last_used: e.last_used,
            was_reused: e.reuse.reused_at.is_some().into(),
            reused_at: e.reuse.reused_at.unwrap_or_default(),
            frontier_used: e.reuse.frontier_used.into(),
            turn_reused: e.reuse.turn_reused.into(),
        };
        Some(1)
    })
}

/// # Safety
/// `policy` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_payload_bytes(policy: *const Retention) -> usize {
    // SAFETY: the caller guarantees a live policy or passes null.
    guard_or(0, || Some(unsafe { policy.as_ref() }?.payload_bytes()))
}

/// # Safety
/// `policy` is null or live; `values` holds a readable sequence for each
/// slot; `incoming` is null or a readable request.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_rank(
    policy: *const Retention,
    slot: usize,
    values: *const GufoCacheSequence,
    incoming: *const GufoRetentionRequest,
) -> u32 {
    guard_or(3, || {
        // SAFETY: the caller guarantees a live policy or passes null.
        let policy = unsafe { policy.as_ref() }?;
        policy.get(slot)?;
        if incoming.is_null() {
            return Some(policy.rank(slot, &[], None));
        }
        // SAFETY: the caller guarantees both values and their counts.
        let (sequences, request) = unsafe { (sequences(policy, values)?, request(incoming)?) };
        Some(policy.rank(slot, &sequences, Some(&request)))
    })
}

/// # Safety
/// `policy` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_is_unused_frontier(
    policy: *const Retention,
    slot: usize,
) -> i32 {
    // SAFETY: the caller guarantees a live policy or passes null.
    guard_or(0, || Some(unsafe { policy.as_ref() }?.is_unused_frontier(slot).into()))
}

/// # Safety
/// `policy` is null or live; `values` holds a readable sequence for each
/// slot, `wanted` is null or a readable one, `branch` null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_exact(
    policy: *const Retention,
    values: *const GufoCacheSequence,
    wanted: *const GufoCacheSequence,
    branch: *mut i32,
) -> usize {
    let query = |policy: &Retention| {
        // SAFETY: the caller guarantees all three, or passes null.
        let (sequences, wanted, branch) =
            unsafe { (sequences(policy, values)?, sequence(wanted.as_ref()?)?, branch.as_mut()?) };
        let (slot, is_branch) = policy.exact(&sequences, &wanted)?;
        *branch = is_branch.into();
        Some(slot)
    };
    // SAFETY: the caller guarantees a live policy or passes null.
    unsafe { slot(policy, query) }
}

/// # Safety
/// `policy` is null or live; `values` holds a readable sequence for each
/// slot; `incoming` is null or a readable request.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_edited(
    policy: *const Retention,
    values: *const GufoCacheSequence,
    incoming: *const GufoRetentionRequest,
    victim: usize,
) -> i32 {
    guard_or(0, || {
        // SAFETY: the caller guarantees a live policy or passes null.
        let policy = unsafe { policy.as_ref() }?;
        // SAFETY: the caller guarantees both values and their counts.
        let (sequences, request) = unsafe { (sequences(policy, values)?, request(incoming)?) };
        policy.get(victim)?;
        Some(policy.edited(&sequences, &request, victim).into())
    })
}

/// # Safety
/// `policy` is null or live; `values` holds a readable sequence for each
/// slot; `incoming` is null or a readable request; `ask` may be called with
/// `context` and any occupied slot until this returns, and does not call back
/// into the policy.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_victim(
    policy: *const Retention,
    values: *const GufoCacheSequence,
    incoming: *const GufoRetentionRequest,
    record_pressure: i32,
    ask: Option<GufoRetentionAskFn>,
    context: *mut c_void,
) -> usize {
    let query = |policy: &Retention| {
        let ask = ask?;
        // SAFETY: the caller allows these calls until this returns.
        let ask: Ask = &|question, slot| unsafe { ask(context, question as u8, slot) } != 0;
        // SAFETY: the caller guarantees both values and their counts.
        let (sequences, request) = unsafe { (sequences(policy, values)?, request(incoming)?) };
        policy.victim(&sequences, &request, record_pressure != 0, ask)
    };
    // SAFETY: the caller guarantees a live policy or passes null.
    unsafe { slot(policy, query) }
}

/// # Safety
/// `policy` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_free_slot(policy: *const Retention) -> usize {
    // SAFETY: this function's contract is `slot`'s.
    unsafe { slot(policy, Retention::free_slot) }
}

/// # Safety
/// `a` is readable with the counts it names.
#[allow(unsafe_code)]
unsafe fn admission(a: &GufoRetentionAdmission) -> Option<Result<Admission, Refusal>> {
    // SAFETY: the caller guarantees both counts.
    let (parts, mut chunks) =
        unsafe { (input(a.components, a.component_count)?, input(a.chunks, a.chunk_count)?) };
    let mut components = Vec::new();
    if components.try_reserve_exact(parts.len()).is_err() {
        return Some(Err(Refusal::NoMemory));
    }
    for part in parts {
        let (own, rest) = chunks.split_at_checked(part.chunk_count)?;
        chunks = rest;
        let mut component = Component { id: part.id, first: part.first_chunk, chunks: Vec::new() };
        if component.chunks.try_reserve_exact(own.len()).is_err() {
            return Some(Err(Refusal::NoMemory));
        }
        component.chunks.extend_from_slice(own);
        components.push(component);
    }
    Some(Ok(Admission {
        id: a.id,
        generated: a.generated != 0,
        persistable: a.persistable != 0,
        purpose: Purpose::from_index(a.purpose)?,
        stable: a.stable,
        turn: a.turn,
        reused: a.reused != 0,
        reused_tokens: a.reused_tokens,
        inherited: Reuse {
            reused_at: (a.inherits_reuse != 0).then_some(a.inherited_reused_at),
            frontier_used: a.inherited_frontier_used != 0,
            turn_reused: a.inherited_turn_reused != 0,
        },
        row_bytes: a.row_bytes,
        state_bytes: a.state_bytes,
        own_bytes: a.own_bytes,
        components,
    }))
}

/// # Safety
/// `policy` is null or live and unshared; `new` is null or readable with the
/// counts it names; `values` holds a readable sequence for each slot, the
/// free one's being the admitted; `rank` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_admit(
    policy: *mut Retention,
    new: *const GufoRetentionAdmission,
    values: *const GufoCacheSequence,
    rank: *mut u32,
) -> GufoLedgerStatus {
    guard_or(Status::Internal, || {
        // SAFETY: the caller guarantees all three, or passes null.
        let (policy, new, rank) = unsafe { (policy.as_mut()?, new.as_ref()?, rank.as_mut()?) };
        // SAFETY: the caller guarantees each value's counts.
        let (new, sequences) = unsafe { (admission(new)?, sequences(policy, values)?) };
        match new {
            Ok(new) => *rank = policy.admit(new, &sequences)?.1,
            Err(refusal) => return Some(refusal.into()),
        }
        Some(Status::Ok)
    })
}

/// # Safety
/// `policy` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_erase(policy: *mut Retention, slot: usize) {
    guard((), || {
        // SAFETY: the caller guarantees a live policy or passes null.
        if let Some(policy) = unsafe { policy.as_mut() } {
            policy.erase(slot);
        }
    });
}

/// # Safety
/// `policy` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_retention_touch(policy: *mut Retention, slot: usize) {
    guard((), || {
        // SAFETY: the caller guarantees a live policy or passes null.
        if let Some(policy) = unsafe { policy.as_mut() } {
            policy.touch(slot);
        }
    });
}
