//! The C interface, `include/gufo/text_scheduler.h`.

use crate::abi::*;
use crate::host::{Host, Settings};
use crate::metrics::TextMetrics;
use crate::request::Watch;
use crate::scheduler::Scheduler;
use gufo_ffi::{export_free, guard, guard_or, input};

export_free! {
    /// Frees the watch a `GufoSchedulerAdmit` handed over.
    gufo_scheduler_watch_free(Watch)
}

impl Scheduler {
    /// Starts the worker; `None` for options that are not complete.
    ///
    /// # Safety
    /// The options and what they point to are valid for the call, and the host
    /// table's functions until the scheduler is dropped.
    #[allow(unsafe_code)]
    pub unsafe fn from_options(options: *const GufoSchedulerOptions) -> Option<Self> {
        // SAFETY: the caller's contract.
        unsafe {
            let options = *options.as_ref()?;
            let plans = input(options.plans, options.capacity)?.to_vec();
            let host = Host::new(*options.host.as_ref()?);
            Self::start(host, Settings::new(options), TextMetrics::get(), plans)
        }
    }
}

/// Whether the runner should stop working on the request.
///
/// # Safety
/// `watch` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_watch_stopped(watch: *const Watch) -> i32 {
    // SAFETY: the caller's contract.
    guard_or(YES, || match unsafe { watch.as_ref() }?.stopped() {
        Ok(stopped) => Some(if stopped { YES } else { NO }),
        Err(_) => Some(FAILED),
    })
}

/// Counts the rows of one decode call of a runner.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub extern "C" fn gufo_text_metrics_decode_rows(rows: f64) {
    guard((), || TextMetrics::get().decode_rows(rows));
}
