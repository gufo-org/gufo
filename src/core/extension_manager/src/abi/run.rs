//! `gufo_extension_run`: the whole command.

use super::host::Callbacks;
use super::types::*;
use crate::command;
use crate::error::Error;
use gufo_ffi::guard;

/// Runs `gufo extension` with `args` (after `extension`); `exit_code` gets
/// 0, 1 or 2 when the call returns OK. See include/gufo/extension_manager.h.
///
/// # Safety
/// `args` points to `count` values whose byte ranges are readable for the
/// call, or `count` is 0; `config` and `host` point to valid values whose
/// byte ranges are readable; each callback may be called with the host's
/// context until this returns; `exit_code` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_extension_run(
    args: *const GufoExtensionBytes,
    count: usize,
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    exit_code: *mut i32,
) -> GufoExtensionStatus {
    guard(GufoExtensionStatus::Internal, || {
        // SAFETY: the caller passes `count` readable values.
        let Some(args) = (unsafe { gufo_ffi::input(args, count) }) else {
            return GufoExtensionStatus::Internal;
        };
        let mut views = Vec::new();
        if views.try_reserve_exact(args.len()).is_err() {
            return GufoExtensionStatus::NoMemory;
        }
        for arg in args {
            // SAFETY: as the caller guarantees for each argument.
            let Some(view) = (unsafe { gufo_ffi::input(arg.data, arg.len) }) else {
                return GufoExtensionStatus::Internal;
            };
            views.push(view);
        }
        // SAFETY: the caller passes valid values or null.
        let (Some(config), Some(table), false) = (
            unsafe { config.as_ref() },
            unsafe { host.as_ref() },
            exit_code.is_null(),
        ) else {
            return GufoExtensionStatus::Internal;
        };
        // SAFETY: the caller guarantees the configuration's byte ranges.
        let Some(config) = (unsafe { config.decode() }) else {
            return GufoExtensionStatus::Internal;
        };
        #[cfg(test)]
        if views.first().copied() == Some(b"--test-panic".as_slice()) {
            panic!("test panic");
        }
        let mut callbacks = Callbacks::new(table);
        match command::run(&mut callbacks, &config, &views) {
            Ok(code) => {
                // SAFETY: checked non-null; the caller passes a writable value.
                unsafe { exit_code.write(code) };
                GufoExtensionStatus::Ok
            }
            Err(Error::Stopped) => GufoExtensionStatus::Stopped,
            Err(Error::NoMemory) => GufoExtensionStatus::NoMemory,
            // Only a failed write of `Error: …` leaves a message here.
            Err(Error::Message(_) | Error::Internal) => GufoExtensionStatus::Internal,
        }
    })
}
