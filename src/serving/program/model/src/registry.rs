use std::ffi::c_void;

use crate::GufoCliBytes;

pub type GufoCliStderrIsTerminalFn = Option<unsafe extern "C" fn() -> bool>;

pub type GufoCliPrintFn = Option<unsafe extern "C" fn()>;

pub type GufoCliExitOnSignalFn = Option<unsafe extern "C" fn(enabled: bool)>;

pub type GufoCliOpenRegistryFn = Option<unsafe extern "C" fn() -> *mut c_void>;

pub type GufoCliCloseRegistryFn = Option<unsafe extern "C" fn(registry: *mut c_void)>;

/// An option a provider declares for a command.
#[repr(C)]
pub struct GufoCliProviderOption {
    pub provider: GufoCliBytes,
    pub capability: GufoCliCapability,
    pub available: bool,
    pub name: GufoCliBytes,
    pub kind: GufoCliOptionType,
    pub help: GufoCliBytes,
}

pub type GufoCliProviderOptionFn =
    Option<unsafe extern "C" fn(context: *mut c_void, option: *const GufoCliProviderOption)>;

pub type GufoCliProviderOptionsFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        command: GufoCliBytes,
        context: *mut c_void,
        add: GufoCliProviderOptionFn,
    ),
>;

/// `GufoCliCapability`, which C++ reports.
pub type GufoCliCapability = u32;

/// `GufoCliOptionType`, the numbers of `gufo::ext::OptionType`.
pub type GufoCliOptionType = u32;

/// `GufoCliRegistry`: opaque, C++ owns it.
pub type GufoCliRegistry = c_void;
