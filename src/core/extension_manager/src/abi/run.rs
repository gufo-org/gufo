//! `gufo_extension_run`: the whole command, and the argument and status
//! handling `gufo_model_run` shares.

use super::host::Callbacks;
use super::types::*;
use crate::command;
use crate::config::Config;
use crate::error::{Error, Result};
use gufo_ffi::guard;

/// The decoded arguments of a run, or the status that ends it.
///
/// # Safety
/// As for `gufo_extension_run`.
pub unsafe fn decode<'a>(
    args: *const GufoExtensionBytes,
    count: usize,
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
) -> std::result::Result<(Vec<&'a [u8]>, Config, &'a GufoExtensionHost), GufoExtensionStatus> {
    // SAFETY: the caller passes `count` readable values.
    let args = unsafe { gufo_ffi::input(args, count) }.ok_or(GufoExtensionStatus::Internal)?;
    let mut views = Vec::new();
    if views.try_reserve_exact(args.len()).is_err() {
        return Err(GufoExtensionStatus::NoMemory);
    }
    for arg in args {
        // SAFETY: as the caller guarantees for each argument.
        views.push(
            unsafe { gufo_ffi::input(arg.data, arg.len) }.ok_or(GufoExtensionStatus::Internal)?,
        );
    }
    // SAFETY: the caller passes valid values or null.
    let (Some(config), Some(table)) = (unsafe { config.as_ref() }, unsafe { host.as_ref() }) else {
        return Err(GufoExtensionStatus::Internal);
    };
    // SAFETY: the caller guarantees the configuration's byte ranges.
    let config = unsafe { config.decode() }.ok_or(GufoExtensionStatus::Internal)?;
    #[cfg(test)]
    if views.iter().any(|view| *view == b"--test-panic") {
        panic!("test panic");
    }
    Ok((views, config, table))
}

/// Runs `command`; see `gufo_extension_run`.
///
/// # Safety
/// As for `gufo_extension_run`.
pub unsafe fn run(
    args: *const GufoExtensionBytes,
    count: usize,
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    exit_code: *mut i32,
    command: fn(&mut Callbacks, &Config, &[&[u8]]) -> Result<i32>,
) -> GufoExtensionStatus {
    guard(GufoExtensionStatus::Internal, || {
        if exit_code.is_null() {
            return GufoExtensionStatus::Internal;
        }
        // SAFETY: as the caller guarantees.
        let (views, config, table) = match unsafe { decode(args, count, config, host) } {
            Ok(decoded) => decoded,
            Err(status) => return status,
        };
        match command(&mut Callbacks::new(table), &config, &views) {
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
    // SAFETY: as the caller guarantees.
    unsafe {
        run(args, count, config, host, exit_code, |h, c, a| {
            command::run(h, c, a)
        })
    }
}
