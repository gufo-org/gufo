//! The C interface, `include/gufo/decision.h`: a service behind an opaque
//! handle and, for tests, its creation.

use crate::service::Service;
use gufo_ffi::{guard_or, try_box};
use gufo_serve_host::{GufoServeBytes, HostRef, served_names};

/// The service handle.
pub struct GufoDecisionService {
    service: Service,
}

impl From<Service> for GufoDecisionService {
    fn from(service: Service) -> Self {
        Self { service }
    }
}

impl GufoDecisionService {
    pub fn service(&self) -> &Service {
        &self.service
    }
}

/// The modality of a decision launch's `GufoServeHost`.
#[repr(C)]
pub(crate) struct GufoDecisionLaunch {
    pub(crate) context_tokens: usize,
}

/// The longest prompt of the runner `host` opened; 0 without a modality.
///
/// # Safety
/// The modality of `host` is null or a `GufoDecisionLaunch`.
#[allow(unsafe_code)]
pub unsafe fn loaded_context(host: &HostRef) -> usize {
    // SAFETY: as the caller guarantees.
    unsafe { host.modality().cast::<GufoDecisionLaunch>().as_ref() }
        .map_or(0, |launch| launch.context_tokens)
}

/// Creates a service; null after an internal failure.
///
/// # Safety
/// `names`, `runner_name` and their ranges are valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_decision_service_new(
    names: *const GufoServeBytes,
    name_count: usize,
    runner_name: GufoServeBytes,
) -> *mut GufoDecisionService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let (names, runner_name) =
            unsafe { (served_names(names, name_count)?, runner_name.get()?.to_vec()) };
        Some(try_box(GufoDecisionService { service: Service::new(names, runner_name) }))
    })
}

gufo_ffi::export_free! {
    /// Frees a service from `gufo_decision_service_new`. No request is
    /// running or waiting.
    gufo_decision_service_free(GufoDecisionService)
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn broken_input_gives_no_service() {
        let broken = GufoServeBytes { data: null(), len: 3 };
        // SAFETY: null handles and ranges are refused; the service is live
        // until it is freed here, once.
        unsafe {
            assert!(gufo_decision_service_new(null(), 1, GufoServeBytes::EMPTY).is_null());
            assert!(gufo_decision_service_new(null(), 0, broken).is_null());
            let service = gufo_decision_service_new(null(), 0, GufoServeBytes::new(b"m\xff"));
            assert_eq!((*service).service().names().primary, b"m\xff");
            gufo_decision_service_free(service);
            gufo_decision_service_free(null_mut());
        }
    }
}
