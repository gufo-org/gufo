//! One version of the served model.

use crate::ffi::GufoModelSettings;
use gufo_chat_request::GufoChatSampling;
use gufo_serve_host::ServedNames;

#[derive(Debug, Clone)]
pub struct ModelRecord {
    pub names: ServedNames,
    /// Empty when unknown, as are the version and the quantization.
    pub path: Vec<u8>,
    pub version: Vec<u8>,
    pub ftype: Vec<u8>,
    pub settings: GufoModelSettings,
}

impl ModelRecord {
    /// What a request gets that sets neither its thinking mode nor a sampling
    /// option.
    pub fn default_sampling(&self) -> &GufoChatSampling {
        // The modes in the order of the record: not set, off and on.
        let [unset, off, on] = &self.settings.sampling;
        match self.settings.reasoning.enabled {
            0 => off,
            1 => on,
            _ => unset,
        }
    }
}
