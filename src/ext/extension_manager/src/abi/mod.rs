//! The C interface: include/gufo/extension_manager.h.
#![allow(unsafe_code)]

mod host;
mod hub;
mod model;
mod run;
mod store;
mod types;

pub use hub::{
    gufo_model_fetch, gufo_model_hub_endpoint, gufo_model_hub_escape, gufo_model_hub_get,
};
pub use model::{model_ensure, model_resolve_arguments, model_run};
pub use run::extension_run;
pub use store::gufo_extension_store_read;
pub use types::{
    GufoExtensionBytes, GufoExtensionConfig, GufoExtensionHost, GufoExtensionInstalled,
    GufoExtensionStatus, GufoModelItem,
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
        let [build_id, api_version, os_name, module_suffix, user, models, cache] = [
            self.build_id,
            self.api_version,
            self.os_name,
            self.module_suffix,
            self.user_data_directory,
            self.builtin_models,
            self.user_cache_directory,
        ]
        // SAFETY: as the caller guarantees, for each range.
        .map(|bytes| unsafe { owned(bytes) });
        let text = |bytes: Option<Vec<u8>>| String::from_utf8(bytes?).ok();
        let (user, cache) = (user?, cache?);
        Some(Config {
            build_id: text(build_id)?,
            api_version: text(api_version)?,
            os_name: text(os_name)?,
            module_suffix: text(module_suffix)?,
            user_data_directory: (!user.is_empty()).then(|| fs::path(&user)),
            builtin_models: models?,
            user_cache_directory: (!cache.is_empty()).then(|| fs::path(&cache)),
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
                unsafe { sink(context, GufoExtensionBytes::new(&text).data, text.len()) };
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
