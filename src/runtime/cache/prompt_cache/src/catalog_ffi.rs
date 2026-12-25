//! The C boundary of the disk catalog, declared in
//! `include/gufo/prompt_cache.h`.

use crate::catalog::{Catalog, File, Incoming, New, Payload, Purpose};
use crate::ledger::{Ledger, Refusal};
use crate::{GufoLedgerStatus, GufoLedgerStatus as Status, share, status};
use gufo_ffi::{export_free, guard, guard_or, input, output, try_box};

/// `GufoCatalogPayload`.
#[repr(C)]
pub struct GufoCatalogPayload {
    pub file: [u8; 16],
    pub bytes: u64,
    pub private_file: i32,
}

pub const GUFO_CATALOG_PROMPT: u8 = 0;
pub const GUFO_CATALOG_LEARNED: u8 = 1;
pub const GUFO_CATALOG_GENERATED: u8 = 2;

/// `GufoCatalogPublication`.
#[repr(C)]
pub struct GufoCatalogPublication {
    pub id: u64,
    pub epoch: u64,
    pub digest: [u8; 32],
    pub lineage: u64,
    pub purpose: u8,
    pub input: *const u8,
    pub input_len: usize,
    pub tokens: *const u32,
    pub token_count: usize,
    pub take_pending: i32,
    pub payloads: *const GufoCatalogPayload,
    pub payload_count: usize,
    pub store_bytes: usize,
    pub used: u64,
    pub used_at: i64,
    pub has_reuse: i32,
    pub reused_at: u64,
    pub recovered: i32,
}

/// `GufoCatalogRecord`.
#[repr(C)]
pub struct GufoCatalogRecord {
    pub used: u64,
    pub published: u64,
    pub used_at: i64,
    pub has_reuse: i32,
    pub reused_at: u64,
    pub invalid: i32,
    pub use_dirty: i32,
    pub tokens: usize,
    pub branch: usize,
    pub order: [u64; 5],
    pub unique_bytes: u64,
}

/// # Safety
/// `ledger` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_new(ledger: *const Ledger) -> *mut Catalog {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller guarantees a live ledger or passes null.
        let ledger = unsafe { share(ledger) };
        ledger.map_or(std::ptr::null_mut(), |ledger| try_box(Catalog::new(ledger)))
    })
}

export_free! {
    /// Frees a catalog of `gufo_catalog_new`.
    gufo_catalog_free(Catalog)
}

/// Runs a query, whose `None` and failure are `fallback`.
///
/// # Safety
/// `catalog` is null or live.
#[allow(unsafe_code)]
unsafe fn read<T: Copy>(
    catalog: *const Catalog,
    fallback: T,
    query: impl FnOnce(&Catalog) -> Option<T>,
) -> T {
    // SAFETY: the caller guarantees a live catalog or passes null.
    guard_or(fallback, || query(unsafe { catalog.as_ref() }?))
}

/// The same for a change.
///
/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
unsafe fn change<T: Copy>(
    catalog: *mut Catalog,
    fallback: T,
    call: impl FnOnce(&mut Catalog) -> Option<T>,
) -> T {
    // SAFETY: the caller guarantees a live catalog or passes null.
    guard_or(fallback, || call(unsafe { catalog.as_mut() }?))
}

/// # Safety
/// `publication` is null or readable with the counts it names. `use_new` gets
/// the borrowed values.
#[allow(unsafe_code)]
unsafe fn with_new<T>(
    publication: *const GufoCatalogPublication,
    use_new: impl FnOnce(&New) -> T,
) -> Option<Result<T, Refusal>> {
    // SAFETY: the caller guarantees a readable value or passes null.
    let p = unsafe { publication.as_ref() }?;
    // SAFETY: the caller guarantees the publication's counts.
    let (own, tokens, from) = unsafe {
        (
            input(p.input, p.input_len)?,
            input(p.tokens, p.token_count)?,
            input(p.payloads, p.payload_count)?,
        )
    };
    let mut payloads = Vec::new();
    if payloads.try_reserve_exact(from.len()).is_err() {
        return Some(Err(Refusal::NoMemory));
    }
    payloads.extend(from.iter().map(|payload| Payload {
        file: File { private: payload.private_file != 0, id: payload.file },
        bytes: payload.bytes,
    }));
    Some(Ok(use_new(&New {
        id: p.id,
        epoch: p.epoch,
        digest: p.digest,
        lineage: p.lineage,
        purpose: match p.purpose {
            GUFO_CATALOG_PROMPT => Purpose::Prompt,
            GUFO_CATALOG_LEARNED => Purpose::Learned,
            GUFO_CATALOG_GENERATED => Purpose::Generated,
            _ => return None,
        },
        input: own,
        tokens: (p.take_pending == 0).then_some(tokens),
        payloads: &payloads,
        store_bytes: p.store_bytes,
        used: p.used,
        used_at: p.used_at,
        reused_at: (p.has_reuse != 0).then_some(p.reused_at),
        recovered: p.recovered != 0,
    })))
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_set_turnover(catalog: *mut Catalog, bytes: u64) {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, (), |catalog| {
            catalog.set_turnover(bytes);
            Some(())
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared; `digest` points to 32 readable
/// bytes and `tokens` to `count` values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_add_pending(
    catalog: *mut Catalog,
    epoch: u64,
    digest: *const u8,
    id: u64,
    tokens: *const u32,
    count: usize,
) -> GufoLedgerStatus {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, Status::Internal, |catalog| {
            // SAFETY: the caller guarantees both.
            let (digest, tokens) = (digest.cast::<[u8; 32]>().as_ref()?, input(tokens, count)?);
            Some(status(catalog.add_pending(epoch, digest, id, tokens)))
        })
    }
}

/// # Safety
/// `catalog` is null or live; `digest` points to 32 readable bytes.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_pending(
    catalog: *const Catalog,
    epoch: u64,
    digest: *const u8,
    id: u64,
    count: usize,
) -> i32 {
    // SAFETY: this function's contract is `read`'s.
    unsafe {
        read(catalog, 0, |catalog| {
            // SAFETY: the caller guarantees 32 readable bytes.
            let matches = catalog.pending(epoch, digest.cast::<[u8; 32]>().as_ref()?, id, count);
            Some(matches.map_or(0, |matches| if matches { 1 } else { -1 }))
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_release_pending(catalog: *mut Catalog) {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, (), |catalog| {
            catalog.release_pending();
            Some(())
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_tick(catalog: *mut Catalog) -> u64 {
    // SAFETY: this function's contract is `change`'s.
    unsafe { change(catalog, 0, Catalog::tick) }
}

/// # Safety
/// `catalog` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_admitted_bytes(catalog: *const Catalog) -> u64 {
    // SAFETY: this function's contract is `read`'s.
    unsafe { read(catalog, 0, |catalog| Some(catalog.admitted_bytes())) }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_restore_admitted_bytes(catalog: *mut Catalog, bytes: u64) {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, (), |catalog| {
            catalog.restore_admitted_bytes(bytes);
            Some(())
        })
    }
}

/// # Safety
/// `catalog` is null or live; `publication` is null or
/// readable with the counts it names.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_preview(
    catalog: *const Catalog,
    publication: *const GufoCatalogPublication,
) -> usize {
    // SAFETY: this function's contract is `read`'s.
    unsafe {
        read(catalog, 0, |catalog| {
            // SAFETY: the caller guarantees the publication.
            with_new(publication, |new| catalog.preview(new))?.ok()
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared; `publication` is null or
/// readable with the counts it names.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_add(
    catalog: *mut Catalog,
    publication: *const GufoCatalogPublication,
) -> GufoLedgerStatus {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, Status::Internal, |catalog| {
            // SAFETY: the caller guarantees the publication.
            let added = with_new(publication, |new| catalog.add(new))?;
            Some(status(added.and_then(|added| added)))
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_erase(catalog: *mut Catalog, id: u64) {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, (), |catalog| {
            catalog.erase(id);
            Some(())
        })
    }
}

/// # Safety
/// `catalog` is null or live; `record` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_record(
    catalog: *const Catalog,
    id: u64,
    record: *mut GufoCatalogRecord,
) -> i32 {
    // SAFETY: this function's contract is `read`'s.
    unsafe {
        read(catalog, 0, |catalog| {
            let r = catalog.get(id)?;
            // SAFETY: the caller guarantees a writable value or passes null.
            *record.as_mut()? = GufoCatalogRecord {
                used: r.used,
                published: r.published,
                used_at: r.used_at,
                has_reuse: r.reused_at.is_some().into(),
                reused_at: r.reused_at.unwrap_or_default(),
                invalid: r.invalid.into(),
                use_dirty: catalog.use_dirty(id).into(),
                tokens: r.tokens,
                branch: r.branch,
                order: r.order,
                unique_bytes: r.unique_bytes,
            };
            Some(1)
        })
    }
}

/// # Safety
/// `catalog` is null or live; `tokens` points to `count` readable
/// values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_is_prefix(
    catalog: *const Catalog,
    id: u64,
    epoch: u64,
    tokens: *const u32,
    count: usize,
) -> i32 {
    // SAFETY: this function's contract is `read`'s.
    unsafe {
        read(catalog, 0, |catalog| {
            // SAFETY: the caller guarantees `count` values.
            Some(catalog.is_prefix_of(id, epoch, input(tokens, count)?).into())
        })
    }
}

/// # Safety
/// `catalog` is null or live; `tokens` points to `count` writable
/// values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_tokens(
    catalog: *const Catalog,
    id: u64,
    tokens: *mut u32,
    count: usize,
) -> i32 {
    // SAFETY: this function's contract is `read`'s.
    unsafe {
        read(catalog, 0, |catalog| {
            // SAFETY: the caller guarantees `count` values.
            Some(catalog.copy_tokens(id, output(tokens, count)?).into())
        })
    }
}

/// # Safety
/// `catalog` is null or live; `file` points to 16 readable bytes
/// and `ids` to `capacity` writable values.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_references(
    catalog: *const Catalog,
    private_file: i32,
    file: *const u8,
    ids: *mut u64,
    capacity: usize,
) -> usize {
    // SAFETY: this function's contract is `read`'s.
    unsafe {
        read(catalog, 0, |catalog| {
            // SAFETY: the caller guarantees both.
            let (id, out) = (*file.cast::<[u8; 16]>().as_ref()?, output(ids, capacity)?);
            let ids = catalog.references(&File { private: private_file != 0, id });
            out.iter_mut().zip(ids).for_each(|(out, &id)| *out = id);
            Some(ids.len())
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_invalidate(catalog: *mut Catalog, id: u64) {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, (), |catalog| {
            catalog.invalidate(id);
            Some(())
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_touch(catalog: *mut Catalog, id: u64, used_at: i64) -> i32 {
    // SAFETY: this function's contract is `change`'s.
    unsafe { change(catalog, -1, |catalog| Some(catalog.touch(id, used_at)?.into())) }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_use_flushed(catalog: *mut Catalog, id: u64) {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, (), |catalog| {
            catalog.use_flushed(id);
            Some(())
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_rank(catalog: *mut Catalog) -> GufoLedgerStatus {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, Status::Internal, |catalog| {
            catalog.rank();
            Some(Status::Ok)
        })
    }
}

/// # Safety
/// `catalog` is null or live and unshared; `digest` is null or points to
/// 32 readable bytes, `tokens` to `count` values; `id` and `tier` are null or
/// writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_next_victim(
    catalog: *mut Catalog,
    digest: *const u8,
    tokens: *const u32,
    count: usize,
    id: *mut u64,
    tier: *mut u64,
) -> i32 {
    // SAFETY: this function's contract is `change`'s.
    unsafe {
        change(catalog, 0, |catalog| {
            // SAFETY: the caller guarantees each, or null.
            let (id, tier) = (id.as_mut()?, tier.as_mut()?);
            let tokens = input(tokens, count)?;
            let incoming =
                digest.cast::<[u8; 32]>().as_ref().map(|digest| Incoming { digest, tokens });
            (*id, *tier) = catalog.next_victim(incoming.as_ref())?;
            Some(1)
        })
    }
}

/// # Safety
/// `catalog` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_metadata_bytes(catalog: *const Catalog) -> usize {
    // SAFETY: this function's contract is `read`'s.
    unsafe { read(catalog, 0, |catalog| Some(catalog.metadata_bytes())) }
}

/// # Safety
/// `catalog` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_token_bytes(catalog: *const Catalog) -> usize {
    // SAFETY: this function's contract is `read`'s.
    unsafe { read(catalog, 0, |catalog| Some(catalog.token_bytes())) }
}

/// # Safety
/// `catalog` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_catalog_is_consistent(catalog: *const Catalog) -> i32 {
    // SAFETY: this function's contract is `read`'s.
    unsafe { read(catalog, 0, |catalog| Some(catalog.is_consistent().into())) }
}
