//! `model_run`, `model_resolve_arguments` and `model_ensure`: `gufo model`,
//! the `--model <id>` replacement `gufo-cli` runs before dispatching and the
//! download of a model to serve.

use super::host::Callbacks;
use super::run::{decode, run};
use super::types::*;
use crate::error::{Error, Result};
use crate::model::{self, Found};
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

/// The status and message of a call without an exit code.
fn outcome(result: Result<()>) -> (GufoExtensionStatus, Vec<u8>) {
    match result {
        Ok(()) => (GufoExtensionStatus::Ok, Vec::new()),
        Err(Error::Message(text)) => (GufoExtensionStatus::Rejected, text),
        Err(Error::Stopped) => (GufoExtensionStatus::Stopped, Vec::new()),
        Err(Error::NoMemory) => (GufoExtensionStatus::NoMemory, Vec::new()),
        Err(Error::Internal) => (GufoExtensionStatus::Internal, Vec::new()),
    }
}

/// Reports what the whole command line `args` resolves to: installed models'
/// paths, their other components and, with `missing`, the known models that
/// are not installed. Without it, `Rejected` comes with the message of the
/// first such model.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn model_resolve_arguments(
    args: &[&[u8]],
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
    missing: bool,
    report: &mut dyn FnMut(Found<'_>),
) -> (GufoExtensionStatus, Vec<u8>) {
    guard((GufoExtensionStatus::Internal, Vec::new()), || {
        // SAFETY: as the caller guarantees.
        let (config, table) = match unsafe { decode(args, config, host) } {
            Ok(decoded) => decoded,
            Err(status) => return (status, Vec::new()),
        };
        let mut host = Callbacks::new(table, config.user_cache_directory.clone());
        outcome(model::resolve_arguments(&mut host, &config, args, missing, report))
    })
}

/// Installs the known model `id` unless it is installed, with the optional
/// draft model whose option is `draft`, if any. `Rejected` comes with the
/// message of a failed download.
///
/// # Safety
/// As for `extension_run`.
pub unsafe fn model_ensure(
    id: &[u8],
    draft: &[u8],
    config: *const GufoExtensionConfig,
    host: *const GufoExtensionHost,
) -> (GufoExtensionStatus, Vec<u8>) {
    guard((GufoExtensionStatus::Internal, Vec::new()), || {
        // SAFETY: as the caller guarantees.
        let (config, table) = match unsafe { decode(&[id], config, host) } {
            Ok(decoded) => decoded,
            Err(status) => return (status, Vec::new()),
        };
        let mut host = Callbacks::new(table, config.user_cache_directory.clone());
        outcome(model::ensure(&mut host, &config, id, draft))
    })
}
