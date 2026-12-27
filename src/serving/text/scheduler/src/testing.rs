//! The C interface that only C++ tests use, `include/gufo/text_scheduler_testing.h`:
//! it reads the text model's metrics.

use crate::abi::{GufoSchedulerBytes, GufoSchedulerNumbers};
use crate::metrics::TextMetrics;
use gufo_ffi::{guard, guard_or};
use std::ffi::c_void;
use std::sync::Arc;

/// Adds a request that did not run on a scheduler.
///
/// # Safety
/// `numbers` is valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_metrics_record(numbers: *const GufoSchedulerNumbers) {
    guard((), || {
        // SAFETY: the caller's contract.
        if let Some(numbers) = unsafe { numbers.as_ref() } {
            TextMetrics::get().record_generated(numbers);
        }
    });
}

/// Makes the series of sessions 0 to `count`, unless they exist.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_text_metrics_slots(count: usize) {
    guard((), || drop(TextMetrics::get().slots(count)));
}

/// Shows or leaves out the families about shared session state.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_text_metrics_show_shared_state(visible: bool) {
    guard((), || TextMetrics::get().show_shared_state(visible));
}

/// Shows or leaves out the families about host memory for prompts.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_text_metrics_show_prompt_state(visible: bool) {
    guard((), || TextMetrics::get().show_prompt_state(visible));
}

/// The registry, as `GufoMetricsRegistry`; never freed.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_text_metrics_registry() -> *const c_void {
    guard(std::ptr::null(), || (&raw const TextMetrics::get().registry).cast())
}

/// A series, as `GufoMetricsCell`; null when there is none.
///
/// # Safety
/// `family` and `label` are valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_metrics_series(
    family: GufoSchedulerBytes,
    label: GufoSchedulerBytes,
) -> *const c_void {
    guard_or(std::ptr::null(), || {
        // SAFETY: the caller's contract.
        let (family, label) = unsafe { (family.str_lossy()?, label.str_lossy()?) };
        let series = TextMetrics::get().registry.series(&family, &label)?;
        // The registry keeps it.
        Some(Arc::as_ptr(&series).cast())
    })
}
