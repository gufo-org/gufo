//! `extension_run`: the whole `gufo extension` command over a C host, and
//! the argument and status handling `model_run` shares. `gufo-cli` calls
//! these from Rust with the host C++ lends it.

use super::host::Callbacks;
use super::types::*;
use crate::command;
use crate::config::Config;
use crate::error::{Error, Result};
use gufo_ffi::guard;

/// The decoded configuration and host of a run, or the status that ends it.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn decode<'a>(
    args: &[&[u8]],
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
) -> std::result::Result<(Config, &'a GufoExtensionHost), GufoExtensionStatus> {
    // SAFETY: the caller passes valid values or null.
    let (Some(config), Some(table)) = (unsafe { config.as_ref() }, unsafe { host.as_ref() }) else {
        return Err(GufoExtensionStatus::Internal);
    };
    // SAFETY: the caller guarantees the configuration's byte ranges.
    let config = unsafe { config.decode() }.ok_or(GufoExtensionStatus::Internal)?;
    #[cfg(test)]
    if args.iter().any(|arg| *arg == b"--test-panic") {
        panic!("test panic");
    }
    let _ = args;
    Ok((config, table))
}

/// Runs `command`; see `extension_run`.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn run(
    args: &[&[u8]],
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    command: fn(&mut Callbacks, &Config, &[&[u8]]) -> Result<i32>,
) -> (GufoExtensionStatus, i32) {
    guard((GufoExtensionStatus::Internal, 1), || {
        // SAFETY: as the caller guarantees.
        let (config, table) = match unsafe { decode(args, config, host) } {
            Ok(decoded) => decoded,
            Err(status) => return (status, 1),
        };
        let mut callbacks = Callbacks::new(table, config.user_cache_directory.clone());
        match command(&mut callbacks, &config, args) {
            Ok(code) => (GufoExtensionStatus::Ok, code),
            Err(Error::Stopped) => (GufoExtensionStatus::Stopped, 1),
            Err(Error::NoMemory) => (GufoExtensionStatus::NoMemory, 1),
            // Only a failed write of `Error: …` leaves a message here.
            Err(Error::Message(_) | Error::Internal) => (GufoExtensionStatus::Internal, 1),
        }
    })
}

/// Runs `gufo extension` with `args` (after `extension`): `Ok` with the exit
/// code 0, 1 or 2 after the command printed its own `Error: ...`, else the
/// status that ended it.
///
/// # Safety
/// `config` and `host` point to valid values whose byte ranges are
/// readable, or are null; each callback may be called with the host's
/// context until this returns.
pub unsafe fn extension_run(
    args: &[&[u8]],
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
) -> (GufoExtensionStatus, i32) {
    // SAFETY: as the caller guarantees.
    unsafe { run(args, config, host, |h, c, a| command::run(h, c, a)) }
}
