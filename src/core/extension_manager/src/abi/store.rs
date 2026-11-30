//! `gufo_extension_store_read`: the store directory and installed.json for
//! modules.cpp and catalog.cpp.

use super::types::*;
use super::{GufoExtensionSink, report};
use crate::error::{Error, Result};
use crate::fs;
use crate::store;
use gufo_ffi::guard;
use std::ffi::{c_int, c_void};

type Directory = unsafe extern "C" fn(*mut c_void, GufoExtensionBytes) -> c_int;
type Entry = unsafe extern "C" fn(*mut c_void, *const GufoExtensionInstalled) -> c_int;

/// # Safety
/// As for `gufo_extension_store_read`.
unsafe fn read(
    config: &GufoExtensionConfig,
    directory: Directory,
    entry: Entry,
    context: *mut c_void,
) -> Result<()> {
    // SAFETY: the caller guarantees the configuration's byte ranges.
    let config = unsafe { config.decode() }.ok_or(Error::Internal)?;
    let path = store::directory(&config)?;
    // SAFETY: the caller allows calling `directory` with `context`; the
    // bytes outlive the call.
    if unsafe { directory(context, GufoExtensionBytes::new(fs::bytes(&path))) } != 0 {
        return Err(Error::Stopped);
    }
    for installed in store::read(&path)? {
        let view = GufoExtensionInstalled {
            name: GufoExtensionBytes::new(installed.name.as_bytes()),
            version: GufoExtensionBytes::new(installed.version.as_bytes()),
            kind: GufoExtensionBytes::new(installed.source.kind.as_bytes()),
            location: GufoExtensionBytes::new(installed.source.location.as_bytes()),
            revision: GufoExtensionBytes::new(installed.source.revision.as_bytes()),
            digest: GufoExtensionBytes::new(installed.digest.as_bytes()),
            replace_builtin: u8::from(installed.replace_builtin),
        };
        // SAFETY: as for `directory`; `view` and its bytes outlive the call.
        if unsafe { entry(context, &view) } != 0 {
            return Err(Error::Stopped);
        }
    }
    Ok(())
}

/// Reports the store directory once, then each installed extension; a
/// failure's text goes to `message`. See include/gufo/extension_manager.h.
///
/// # Safety
/// `config` points to a valid value whose byte ranges are readable; the
/// callbacks may be called with `context` until this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_extension_store_read(
    config: *const GufoExtensionConfig,
    directory: Option<Directory>,
    entry: Option<Entry>,
    message: GufoExtensionSink,
    context: *mut c_void,
) -> GufoExtensionStatus {
    guard(GufoExtensionStatus::Internal, || {
        // SAFETY: the caller passes a valid value or null.
        let (Some(config), Some(directory), Some(entry), Some(_)) =
            (unsafe { config.as_ref() }, directory, entry, message)
        else {
            return GufoExtensionStatus::Internal;
        };
        // SAFETY: as the caller guarantees.
        match unsafe { read(config, directory, entry, context) } {
            Ok(()) => GufoExtensionStatus::Ok,
            // SAFETY: the caller allows calling `message` with `context`.
            Err(error) => unsafe { report(error, message, context) },
        }
    })
}
