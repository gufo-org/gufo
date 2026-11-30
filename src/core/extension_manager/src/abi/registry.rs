//! `gufo_extension_registry_list`: the registry listing for catalog.cpp.

use super::host::Callbacks;
use super::types::*;
use super::{GufoExtensionSink, report};
use crate::error::{Error, Result};
use crate::index;
use gufo_ffi::guard;
use std::ffi::{c_int, c_void};

type Each = unsafe extern "C" fn(*mut c_void, *const GufoExtensionListing) -> c_int;

/// # Safety
/// As for `gufo_extension_registry_list`.
unsafe fn list(
    config: &GufoExtensionConfig,
    table: &GufoExtensionHost,
    each: Each,
    context: *mut c_void,
) -> Result<()> {
    // SAFETY: the caller guarantees the configuration's byte ranges.
    let config = unsafe { config.decode() }.ok_or(Error::Internal)?;
    let mut host = Callbacks::new(table);
    for listing in index::list(&mut host, &config)? {
        let (release, reason) = match &listing.release {
            Ok(release) => (
                Some(GufoExtensionRelease {
                    name: GufoExtensionBytes::of(release.name.as_bytes()),
                    version: GufoExtensionBytes::of(release.version.as_bytes()),
                    source: GufoExtensionBytes::of(release.source.as_bytes()),
                    revision: GufoExtensionBytes::of(release.revision.as_bytes()),
                    digest: GufoExtensionBytes::of(release.digest.as_bytes()),
                }),
                &[][..],
            ),
            Err(reason) => (None, reason.as_bytes()),
        };
        let view = GufoExtensionListing {
            name: GufoExtensionBytes::of(listing.name.as_bytes()),
            description: GufoExtensionBytes::of(listing.description.as_bytes()),
            reason: GufoExtensionBytes::of(reason),
            release: release
                .as_ref()
                .map_or(std::ptr::null(), |release| release as *const _),
        };
        // SAFETY: the caller allows calling `each` with `context`; `view`
        // and what it borrows outlive the call.
        if unsafe { each(context, &view) } != 0 {
            return Err(Error::Stopped);
        }
    }
    Ok(())
}

/// Lists each registry extension with its newest compatible release, or
/// null and the reason; a failure's text goes to `message`. Only the host's
/// `http_get` and `message` are called. See include/gufo/extension_manager.h.
///
/// # Safety
/// `config` and `host` point to valid values whose byte ranges are readable;
/// the host's callbacks may be called with its context, and `each` and
/// `message` with `context`, until this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_extension_registry_list(
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    each: Option<Each>,
    message: GufoExtensionSink,
    context: *mut c_void,
) -> GufoExtensionStatus {
    guard(GufoExtensionStatus::Internal, || {
        // SAFETY: the caller passes valid values or null.
        let (Some(config), Some(table), Some(each), Some(_)) = (
            unsafe { config.as_ref() },
            unsafe { host.as_ref() },
            each,
            message,
        ) else {
            return GufoExtensionStatus::Internal;
        };
        // SAFETY: as the caller guarantees.
        match unsafe { list(config, table, each, context) } {
            Ok(()) => GufoExtensionStatus::Ok,
            // SAFETY: the caller allows calling `message` with `context`.
            Err(error) => unsafe { report(error, message, context) },
        }
    })
}
