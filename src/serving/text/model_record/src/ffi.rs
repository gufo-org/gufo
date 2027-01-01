//! The C interface, `include/gufo/model_record.h`.

use crate::record::ModelRecord;
use gufo_chat_request::{GufoChatReasoning, GufoChatSampling};
use gufo_ffi::{guard, guard_or, input};
use gufo_serve_host::{ServedNames, copy};
use std::ffi::c_int;
use std::sync::Arc;

pub use gufo_ffi::Text as GufoModelBytes;

/// The C name of a version.
pub type GufoModelRecord = ModelRecord;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoModelSettings {
    pub context: usize,
    pub images: bool,
    pub lora_count: usize,
    pub max_tokens: usize,
    pub reasoning: GufoChatReasoning,
    pub sampling: [GufoChatSampling; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoModelFacts {
    pub names: *const GufoModelBytes,
    pub names_len: usize,
    pub path: GufoModelBytes,
    pub version: GufoModelBytes,
    pub ftype: GufoModelBytes,
    pub settings: GufoModelSettings,
}

/// # Safety
/// The bytes of `facts` are readable for the call.
#[allow(unsafe_code)]
unsafe fn read(facts: &GufoModelFacts) -> Option<ModelRecord> {
    // SAFETY: as the caller guarantees; so for the bytes below.
    let views = unsafe { input(facts.names, facts.names_len) }?;
    // SAFETY: as above.
    let owned = |bytes: GufoModelBytes| copy(unsafe { bytes.get() }?).ok();
    let mut names = Vec::new();
    names.try_reserve_exact(views.len()).ok()?;
    for name in views {
        names.push(owned(*name)?);
    }
    if names.is_empty() || !(-1..=1).contains(&facts.settings.reasoning.enabled) {
        return None;
    }
    Some(ModelRecord {
        names: ServedNames::new(names),
        path: owned(facts.path)?,
        version: owned(facts.version)?,
        ftype: owned(facts.ftype)?,
        settings: facts.settings,
    })
}

/// # Safety
/// `facts` is null or valid for the call, with the bytes it names.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_record_new(
    facts: *const GufoModelFacts,
) -> *const GufoModelRecord {
    guard_or(std::ptr::null(), || {
        // SAFETY: as the caller guarantees.
        let record = unsafe { read(facts.as_ref()?) }?;
        Some(Arc::into_raw(Arc::new(record)))
    })
}

/// # Safety
/// `record` is null or a version the caller has a reference to.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_record_retain(record: *const GufoModelRecord) {
    guard((), || {
        if !record.is_null() {
            // SAFETY: `gufo_model_record_new` made it with `Arc::into_raw`, and
            // the caller's reference keeps it alive.
            unsafe { Arc::increment_strong_count(record) };
        }
    });
}

/// # Safety
/// As for `gufo_model_record_retain`; the reference is gone afterwards.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_record_release(record: *const GufoModelRecord) {
    guard((), || {
        // SAFETY: as the caller guarantees.
        drop(unsafe { take(record) });
    });
}

/// The version behind a reference that C++ gave away; `None` for null.
///
/// # Safety
/// `record` is null or carries a reference that nobody else gives back.
#[allow(unsafe_code)]
pub unsafe fn take(record: *const GufoModelRecord) -> Option<Arc<ModelRecord>> {
    // SAFETY: every version comes from `Arc::into_raw`.
    (!record.is_null()).then(|| unsafe { Arc::from_raw(record) })
}

/// # Safety
/// `record` is null or a version that lives for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_record_name(record: *const GufoModelRecord) -> GufoModelBytes {
    guard_or(GufoModelBytes::new(b""), || {
        // SAFETY: as the caller guarantees.
        let record = unsafe { record.as_ref() }?;
        Some(GufoModelBytes::new(&record.names.primary))
    })
}

/// # Safety
/// As for `gufo_model_record_name`; the bytes of `name` are readable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_record_serves(
    record: *const GufoModelRecord,
    name: GufoModelBytes,
) -> c_int {
    guard_or(-1, || {
        // SAFETY: as the caller guarantees.
        let (record, name) = unsafe { (record.as_ref()?, name.get()?) };
        Some(c_int::from(record.names.serves(name)))
    })
}

/// # Safety
/// As for `gufo_model_record_name`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_record_settings(
    record: *const GufoModelRecord,
) -> *const GufoModelSettings {
    guard_or(std::ptr::null(), || {
        // SAFETY: as the caller guarantees.
        Some(std::ptr::from_ref(&unsafe { record.as_ref() }?.settings))
    })
}
