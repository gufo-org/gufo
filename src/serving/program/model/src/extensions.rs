use std::ffi::c_void;

use crate::GufoCliBytes;
use crate::registry::GufoCliCapability;

#[repr(C)]
pub struct GufoCliExtension {
    pub name: GufoCliBytes,
    pub version: GufoCliBytes,
    pub source: GufoCliBytes,
    pub revision: GufoCliBytes,
    pub dirty: bool,
    pub reason: GufoCliBytes,
    pub keys: *const GufoCliBytes,
    pub key_count: usize,
}

#[repr(C)]
pub struct GufoCliProvider {
    pub id: GufoCliBytes,
    pub extension: GufoCliBytes,
    pub capability: GufoCliCapability,
    pub available: bool,
    pub unavailable_reason: GufoCliBytes,
    pub accepts_unsized_tensors: bool,
    pub keys: *const GufoCliBytes,
    pub key_count: usize,
}

#[repr(C)]
pub struct GufoCliExtensionListing {
    pub api_version: GufoCliBytes,
    pub selection_mode: GufoCliBytes,
    pub built: *const GufoCliExtension,
    pub built_count: usize,
    pub excluded: *const GufoCliExtension,
    pub excluded_count: usize,
    pub providers: *const GufoCliProvider,
    pub provider_count: usize,
}

pub type GufoCliExtensionListingFn =
    Option<unsafe extern "C" fn(*mut c_void, *const GufoCliExtensionListing)>;

pub type GufoCliListExtensionsFn =
    Option<unsafe extern "C" fn(*mut c_void, GufoCliExtensionListingFn)>;
