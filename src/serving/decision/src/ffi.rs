//! The C interface, `include/gufo/decision.h`: a service behind an opaque
//! handle.

use crate::launch::{LaunchConfig, launch};
use crate::service::Service;
use gufo_ffi::{guard_or, try_box};
use gufo_serve_host::{
    Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, served_names,
};
use std::ffi::c_void;

/// The service handle.
pub struct GufoDecisionService {
    service: Service,
}

impl GufoDecisionService {
    pub fn service(&self) -> &Service {
        &self.service
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoDecisionLaunch {
    pub model: GufoServeBytes,
    pub served_model_names: *const GufoServeBytes,
    pub served_model_name_count: usize,
    pub context_tokens: usize,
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
    /// Frees a service from `gufo_decision_service_new` or
    /// `gufo_decision_launch`. No request is running or waiting.
    gufo_decision_service_free(GufoDecisionService)
}

/// Whether `call` succeeded with the service behind `service`.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
unsafe fn with(
    service: *const GufoDecisionService,
    call: impl FnOnce(&Service) -> Option<bool>,
) -> bool {
    // SAFETY: as the caller guarantees.
    guard_or(false, || call(&unsafe { service.as_ref() }?.service))
}

/// Writes the primary name in one call.
///
/// # Safety
/// `service` is null or live; `write` is null or valid with `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_decision_service_model_id(
    service: *const GufoDecisionService,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        let name = &service.names().primary;
        // SAFETY: the caller's callback and context, with a live range.
        unsafe { write?(write_ctx, gufo_ffi::pointer(name), name.len()) };
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, call) }
}

/// Writes each alias in one call.
///
/// # Safety
/// As `gufo_decision_service_model_id`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_decision_service_aliases(
    service: *const GufoDecisionService,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        let write = write?;
        for alias in &service.names().aliases {
            // SAFETY: the caller's callback and context, with a live range.
            unsafe { write(write_ctx, gufo_ffi::pointer(alias), alias.len()) };
        }
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, call) }
}

/// Whether a request may ask for the model `name`.
///
/// # Safety
/// `service` is null or live, and `name` valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_decision_service_serves(
    service: *const GufoDecisionService,
    name: GufoServeBytes,
) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, |service| Some(service.names().serves(name.get()?))) }
}

/// Calls `decide` on this thread once no other request runs.
///
/// # Safety
/// `service` is null or live; `decide` is null or accepts `context`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_decision_service_run(
    service: *const GufoDecisionService,
    decide: Option<unsafe extern "C" fn(context: *mut c_void)>,
    context: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        let decide = decide?;
        // SAFETY: as the caller guarantees.
        service.run(|| unsafe { decide(context) });
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, call) }
}

/// Runs a launch; sets `service` when the server should start.
///
/// # Safety
/// `host` and `launch` are null or valid for the call with their ranges and
/// callbacks; `service` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_decision_launch(
    host: *const GufoServeHost,
    launch: *const GufoDecisionLaunch,
    service: *mut *mut GufoDecisionService,
) -> i32 {
    guard_or(Exit::RETHROW.0, || {
        // SAFETY: as the caller guarantees, here and for the ranges below.
        let (host, options, service) =
            unsafe { (HostRef::from_ptr(host)?, launch.as_ref()?, service.as_mut()?) };
        *service = std::ptr::null_mut();
        // SAFETY: as above.
        let config = unsafe {
            LaunchConfig {
                model: options.model.get()?,
                served_model_names: served_names(
                    options.served_model_names,
                    options.served_model_name_count,
                )?,
                context_tokens: options.context_tokens,
            }
        };
        match self::launch(&host, config) {
            Ok(loaded) => {
                *service = try_box(GufoDecisionService { service: loaded });
                (!service.is_null()).then_some(0)
            }
            Err(exit) => Some(exit.0),
        }
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    unsafe extern "C" fn count(context: *mut c_void) {
        // SAFETY: the tests pass a `u32`.
        unsafe { *context.cast::<u32>() += 1 };
    }

    #[test]
    fn broken_input_is_refused_and_runs_nothing() {
        let mut calls = 0u32;
        let context = (&raw mut calls).cast();
        let broken = GufoServeBytes { data: null(), len: 3 };
        // SAFETY: null handles, callbacks and ranges are refused; the
        // service is live until it is freed here, once.
        unsafe {
            assert!(gufo_decision_service_new(null(), 1, GufoServeBytes::EMPTY).is_null());
            assert!(gufo_decision_service_new(null(), 0, broken).is_null());
            assert!(!gufo_decision_service_run(null(), Some(count), context));
            let service = gufo_decision_service_new(null(), 0, GufoServeBytes::new(b"m\xff"));
            assert!(gufo_decision_service_serves(service, GufoServeBytes::new(b"m\xff")));
            assert!(!gufo_decision_service_serves(service, broken));
            assert!(!gufo_decision_service_run(service, None, context));
            assert!(!gufo_decision_service_model_id(service, None, null_mut()));
            assert!(!gufo_decision_service_aliases(service, None, null_mut()));
            assert_eq!(calls, 0);
            assert!(gufo_decision_service_run(service, Some(count), context));
            assert_eq!(calls, 1);
            let mut started = service;
            assert_eq!(gufo_decision_launch(null(), null(), &mut started), Exit::RETHROW.0);
            gufo_decision_service_free(service);
            gufo_decision_service_free(null_mut());
        }
    }
}
