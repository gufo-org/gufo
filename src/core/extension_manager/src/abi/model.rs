//! `gufo_model_run` and `gufo_model_resolve_arguments`: `gufo model` and the
//! `--model <id>` replacement in src/cli/model/model.cpp.

use super::host::Callbacks;
use super::run::{decode, run};
use super::types::*;
use super::{GufoExtensionSink, report};
use crate::error::Error;
use crate::model;
use gufo_ffi::guard;
use std::ffi::{c_int, c_void};

type Replace = unsafe extern "C" fn(*mut c_void, usize, GufoExtensionBytes) -> c_int;

/// Runs `gufo model` with `args` (after `model`); as `gufo_extension_run`.
///
/// # Safety
/// As for `gufo_extension_run`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_run(
    args: *const GufoExtensionBytes,
    count: usize,
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    exit_code: *mut i32,
) -> GufoExtensionStatus {
    // SAFETY: as the caller guarantees.
    unsafe {
        run(args, count, config, host, exit_code, |h, c, a| {
            model::run(h, c, a)
        })
    }
}

/// Reports each argument of the whole command line `args` to replace with
/// an installed model's path; a known model that is not installed fails with
/// its message. See include/gufo/extension_manager.h.
///
/// # Safety
/// As for `gufo_extension_run`; `replace` and `message` may be called with
/// `context` until this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_model_resolve_arguments(
    args: *const GufoExtensionBytes,
    count: usize,
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    replace: Option<Replace>,
    message: GufoExtensionSink,
    context: *mut c_void,
) -> GufoExtensionStatus {
    guard(GufoExtensionStatus::Internal, || {
        let (Some(replace), Some(_)) = (replace, message) else {
            return GufoExtensionStatus::Internal;
        };
        // SAFETY: as the caller guarantees.
        let (views, config, table) = match unsafe { decode(args, count, config, host) } {
            Ok(decoded) => decoded,
            Err(status) => return status,
        };
        let mut report_one = |index: usize, path: &[u8]| {
            // SAFETY: the caller allows calling `replace` with `context`;
            // `path` outlives the call.
            match unsafe { replace(context, index, GufoExtensionBytes::new(path)) } {
                0 => Ok(()),
                _ => Err(Error::Stopped),
            }
        };
        let mut host = Callbacks::new(table);
        match model::resolve_arguments(&mut host, &config, &views, &mut report_one) {
            Ok(()) => GufoExtensionStatus::Ok,
            // SAFETY: the caller allows calling `message` with `context`.
            Err(error) => unsafe { report(error, message, context) },
        }
    })
}
