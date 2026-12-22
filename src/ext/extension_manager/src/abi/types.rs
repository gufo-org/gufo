//! The `#[repr(C)]` mirrors of include/gufo/extension_manager.h.

use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoExtensionStatus {
    Ok = 0,
    /// The message sink has the text.
    Rejected = 1,
    NoMemory = 2,
    /// A callback returned `HOST_STOPPED`.
    Stopped = 3,
    /// A null pointer or other caller bug, or a panic.
    Internal = 4,
}

pub const HOST_OK: c_int = 0;
/// A `std::exception`; `message` returns its `what()`.
pub const HOST_FAILED: c_int = 1;
/// The call stopped without a message.
pub const HOST_STOPPED: c_int = 2;
/// `ask`: standard input is not a terminal.
pub const HOST_NO_TERMINAL: c_int = 3;

pub use gufo_ffi::Text as GufoExtensionBytes;

pub type Sink = unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);
pub type GufoExtensionSink = Option<Sink>;
pub type Each = unsafe extern "C" fn(
    context: *mut c_void,
    name: GufoExtensionBytes,
    version: GufoExtensionBytes,
) -> c_int;

#[repr(C)]
pub struct GufoExtensionConfig {
    pub build_id: GufoExtensionBytes,
    pub api_version: GufoExtensionBytes,
    pub os_name: GufoExtensionBytes,
    pub module_suffix: GufoExtensionBytes,
    /// Empty when unknown.
    pub user_data_directory: GufoExtensionBytes,
    pub builtin_models: GufoExtensionBytes,
    /// Empty when unknown.
    pub user_cache_directory: GufoExtensionBytes,
}

type Context = *mut c_void;
type Bytes = GufoExtensionBytes;
/// A callback that answers through a sink.
pub type Query = unsafe extern "C" fn(Context, Bytes, GufoExtensionSink, *mut c_void) -> c_int;
pub type Unary = unsafe extern "C" fn(Context, Bytes) -> c_int;
pub type Binary = unsafe extern "C" fn(Context, Bytes, Bytes) -> c_int;
/// A callback that reports pairs to `each`.
pub type Pairs = unsafe extern "C" fn(Context, Option<Each>, *mut c_void) -> c_int;

#[repr(C)]
pub struct GufoExtensionHost {
    pub context: Context,
    pub message: Option<unsafe extern "C" fn(Context, GufoExtensionSink, *mut c_void)>,
    pub write: Option<unsafe extern "C" fn(Context, c_int, Bytes) -> c_int>,
    pub ask: Option<Query>,
    pub set_env: Option<Binary>,
    pub canonical: Option<Query>,
    pub copy_source: Option<Binary>,
    pub lock_store: Option<Unary>,
    pub unlock_stores: Option<unsafe extern "C" fn(Context) -> c_int>,
    pub find_executable: Option<Query>,
    pub run: Option<
        unsafe extern "C" fn(
            Context,
            Bytes,
            *const Bytes,
            usize,
            *mut i32,
            GufoExtensionSink,
            *mut c_void,
        ) -> c_int,
    >,
    pub module_build_id: Option<Query>,
    pub builtin_extensions: Option<Pairs>,
    pub check_conflicts_builtin: Option<Binary>,
    pub check_conflicts_installed: Option<Binary>,
    pub check_dependencies:
        Option<unsafe extern "C" fn(Context, Bytes, *const Bytes, usize, Bytes) -> c_int>,
    pub verify_module: Option<Unary>,
    pub clone_file: Option<unsafe extern "C" fn(Context, Bytes, Bytes, *mut u8) -> c_int>,
    pub model_sources: Option<Pairs>,
    pub resolve_model_source: Option<Query>,
    pub available_space: Option<unsafe extern "C" fn(Context, Bytes, *mut u64) -> c_int>,
}

#[repr(C)]
pub struct GufoModelItem {
    pub repo: GufoExtensionBytes,
    pub revision: GufoExtensionBytes,
    pub path: GufoExtensionBytes,
    pub sha256: GufoExtensionBytes,
    pub size: u64,
}

#[repr(C)]
pub struct GufoExtensionInstalled {
    pub name: GufoExtensionBytes,
    pub version: GufoExtensionBytes,
    pub kind: GufoExtensionBytes,
    pub location: GufoExtensionBytes,
    pub revision: GufoExtensionBytes,
    pub digest: GufoExtensionBytes,
    pub replace_builtin: u8,
}
