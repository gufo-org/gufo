//! The C interface: include/gufo/extension_manager.h.
#![allow(unsafe_code)]

mod host;
mod model;
mod registry;
mod run;
mod store;
mod types;

pub use model::{gufo_model_resolve_arguments, gufo_model_run};
pub use registry::gufo_extension_registry_list;
pub use run::gufo_extension_run;
pub use store::gufo_extension_store_read;
pub use types::{
    GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionInstalled,
    GufoExtensionListing, GufoExtensionRelease, GufoExtensionStatus, GufoModelItem,
};

use crate::config::Config;
use crate::error::Error;
use crate::fs;
use std::ffi::c_void;
use types::GufoExtensionSink;

/// A copy of borrowed C bytes; `None` for null with a nonzero length.
///
/// # Safety
/// `bytes` names `len` readable bytes for the call, or null and 0.
unsafe fn owned(bytes: GufoExtensionBytes) -> Option<Vec<u8>> {
    // SAFETY: as the caller guarantees.
    unsafe { gufo_ffi::input(bytes.data, bytes.len) }.map(<[u8]>::to_vec)
}

impl GufoExtensionConfig {
    /// # Safety
    /// Every byte range is readable for the call.
    unsafe fn decode(&self) -> Option<Config> {
        let [build_id, api_version, os_name, module_suffix, user, models] = [
            self.build_id,
            self.api_version,
            self.os_name,
            self.module_suffix,
            self.user_data_directory,
            self.builtin_models,
        ]
        // SAFETY: as the caller guarantees, for each range.
        .map(|bytes| unsafe { owned(bytes) });
        let text = |bytes: Option<Vec<u8>>| String::from_utf8(bytes?).ok();
        let user = user?;
        Some(Config {
            build_id: text(build_id)?,
            api_version: text(api_version)?,
            os_name: text(os_name)?,
            module_suffix: text(module_suffix)?,
            user_data_directory: (!user.is_empty()).then(|| fs::path(&user)),
            builtin_models: models?,
        })
    }
}

/// The status an error ends a call with; a message goes to `sink`.
///
/// # Safety
/// `sink` may be called with `context` for the call.
unsafe fn report(
    error: Error,
    sink: GufoExtensionSink,
    context: *mut c_void,
) -> GufoExtensionStatus {
    match error {
        Error::Message(text) => match sink {
            Some(sink) => {
                // SAFETY: as the caller guarantees; `text` outlives the call.
                unsafe { sink(context, GufoExtensionBytes::of(&text).data, text.len()) };
                GufoExtensionStatus::Rejected
            }
            None => GufoExtensionStatus::Internal,
        },
        Error::Stopped => GufoExtensionStatus::Stopped,
        Error::NoMemory => GufoExtensionStatus::NoMemory,
        Error::Internal => GufoExtensionStatus::Internal,
    }
}

#[cfg(test)]
mod tests;
