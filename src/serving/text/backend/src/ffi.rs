//! The Rust side of `gufo/text_model.h`.

use crate::calls::Model;
use crate::model::GufoTextBackendOptions;
use crate::request::Backend;
use crate::scheduled::{Limits, OnScheduler, Owner, Requests};
use gufo_ffi::{export_free, guard, guard_or, try_box};
use gufo_text_scheduler::Scheduler;
use std::sync::Arc;
use std::time::Duration;

export_free! {
    /// Frees a backend from `gufo_text_backend_new`. Its scheduler ends with
    /// its last request.
    gufo_text_backend_free(Backend)
}

/// Starts the scheduler that the options describe.
///
/// # Safety
/// As for `gufo_text_backend_new`.
#[allow(unsafe_code)]
pub(crate) unsafe fn requests(options: *const GufoTextBackendOptions) -> Option<Arc<Requests>> {
    // SAFETY: the caller's contract.
    unsafe {
        let options = options.as_ref()?;
        // First: it is released on every way out, after the scheduler.
        let owner = Owner { release: options.release, owner: options.owner };
        let model = Model::new(*options.model.as_ref()?);
        let scheduler = Scheduler::from_options(options.scheduler)?;
        let limits = Limits {
            max_context: options.max_context,
            state_bytes_per_token: options.state_bytes_per_token,
            state_budget_bytes: options.state_budget_bytes,
            request_timeout: Duration::from_millis(options.request_timeout_ms),
            stream_start_delay: Duration::from_millis(options.stream_start_delay_ms),
        };
        Some(Arc::new(Requests { model, limits, scheduler, owner }))
    }
}

/// Starts the scheduler; null after an internal failure.
///
/// # Safety
/// The options and what they point to are valid for the call, the scheduler's
/// table until `release` is called, and the model's table until the backend
/// and every request of it are gone.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_new(
    options: *const GufoTextBackendOptions,
) -> *mut Backend {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller's contract.
        let requests = unsafe { requests(options) }?;
        Some(try_box(Backend::new(requests.model, OnScheduler(requests))))
    })
}

/// Starts another scheduler for new requests; false after an internal failure.
///
/// # Safety
/// `backend` is live; otherwise as for `gufo_text_backend_new`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_replace(
    backend: *const Backend,
    options: *const GufoTextBackendOptions,
) -> bool {
    guard(false, || {
        // SAFETY: the caller's contract.
        let (requests, backend) = unsafe { (requests(options), backend.as_ref()) };
        let (Some(requests), Some(backend)) = (requests, backend) else { return false };
        backend.replace(OnScheduler(requests));
        true
    })
}

/// Refuses new requests and ends the scheduler.
///
/// # Safety
/// `backend` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_stop(backend: *const Backend) {
    guard((), || {
        // SAFETY: the caller's contract.
        if let Some(backend) = unsafe { backend.as_ref() } {
            backend.stop();
        }
    });
}

/// # Safety
/// `backend` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_text_backend_device_lost(backend: *const Backend) -> bool {
    guard(false, || {
        // SAFETY: the caller's contract.
        unsafe { backend.as_ref() }.is_some_and(|backend| backend.source().device_lost())
    })
}
