//! `model_run` and `model_resolve_arguments`: `gufo model` and the
//! `--model <id>` replacement `gufo-cli` runs before dispatching.

use super::host::Callbacks;
use super::run::{decode, run};
use super::types::*;
use crate::error::Error;
use crate::model::{self, ComponentPath};
use gufo_ffi::guard;

/// Runs `gufo model` with `args` (after `model`); as `extension_run`.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn model_run(
    args: &[&[u8]],
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
) -> (GufoExtensionStatus, i32) {
    // SAFETY: as the caller guarantees.
    unsafe { run(args, config, host, |h, c, a| model::run(h, c, a)) }
}

/// Calls `replace(index, path)` for each argument of the whole command line
/// `args` to replace with an installed model's path, and `component` for
/// each of the model's other installed components, the default draft model
/// before any other. `Rejected` comes with the message of a known model that
/// is not installed.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn model_resolve_arguments(
    args: &[&[u8]],
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    replace: &mut dyn FnMut(usize, &[u8]),
    component: &mut dyn FnMut(ComponentPath<'_>),
) -> (GufoExtensionStatus, Vec<u8>) {
    guard((GufoExtensionStatus::Internal, Vec::new()), || {
        // SAFETY: as the caller guarantees.
        let (config, table) = match unsafe { decode(args, config, host) } {
            Ok(decoded) => decoded,
            Err(status) => return (status, Vec::new()),
        };
        let mut report_one = |index: usize, path: &[u8]| {
            replace(index, path);
            Ok(())
        };
        let mut report_component = |found: ComponentPath<'_>| {
            component(found);
            Ok(())
        };
        let mut host = Callbacks::new(table, config.user_cache_directory.clone());
        let resolved = model::resolve_arguments(
            &mut host,
            &config,
            args,
            &mut report_one,
            &mut report_component,
        );
        match resolved {
            Ok(()) => (GufoExtensionStatus::Ok, Vec::new()),
            Err(Error::Message(text)) => (GufoExtensionStatus::Rejected, text),
            Err(Error::Stopped) => (GufoExtensionStatus::Stopped, Vec::new()),
            Err(Error::NoMemory) => (GufoExtensionStatus::NoMemory, Vec::new()),
            Err(Error::Internal) => (GufoExtensionStatus::Internal, Vec::new()),
        }
    })
}
