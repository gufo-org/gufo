//! `include/gufo/serve_host.h` as a [`LaunchHost`].

use crate::launch::LaunchHost;
use std::ffi::c_void;

pub use gufo_ffi::Text as GufoServeBytes;

pub type GufoServeWriteFn = unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoServeHost {
    pub context: *mut c_void,
    pub parse_provider_options: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
    pub prepare_server:
        Option<unsafe extern "C" fn(context: *mut c_void, subcommand: GufoServeBytes) -> bool>,
    pub check_only: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
    pub print_error: Option<unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes)>,
    pub load_started: Option<
        unsafe extern "C" fn(context: *mut c_void, kind: GufoServeBytes, artifact: GufoServeBytes),
    >,
    pub load_completed: Option<unsafe extern "C" fn(context: *mut c_void, details: GufoServeBytes)>,
}

type AskFn = unsafe extern "C" fn(*mut c_void) -> bool;
type TellFn = unsafe extern "C" fn(*mut c_void, GufoServeBytes);

/// A `GufoServeHost` with every callback present, for one launch.
pub struct HostRef {
    context: *mut c_void,
    parse_provider_options: AskFn,
    prepare_server: unsafe extern "C" fn(*mut c_void, GufoServeBytes) -> bool,
    check_only: AskFn,
    print_error: TellFn,
    load_started: unsafe extern "C" fn(*mut c_void, GufoServeBytes, GufoServeBytes),
    load_completed: TellFn,
}

impl HostRef {
    /// `None` when `host` is null or lacks a callback.
    ///
    /// # Safety
    /// `host` is null or readable, and its callbacks accept its context for
    /// as long as the returned value lives.
    #[allow(unsafe_code)]
    pub unsafe fn from_ptr(host: *const GufoServeHost) -> Option<Self> {
        // SAFETY: as the caller guarantees; `as_ref` rejects null.
        let host = unsafe { host.as_ref() }?;
        Some(Self {
            context: host.context,
            parse_provider_options: host.parse_provider_options?,
            prepare_server: host.prepare_server?,
            check_only: host.check_only?,
            print_error: host.print_error?,
            load_started: host.load_started?,
            load_completed: host.load_completed?,
        })
    }
}

#[allow(unsafe_code)]
impl LaunchHost for HostRef {
    fn parse_provider_options(&self) -> bool {
        // SAFETY: `from_ptr`'s caller keeps the callback and context valid.
        unsafe { (self.parse_provider_options)(self.context) }
    }

    fn prepare_server(&self, subcommand: &str) -> bool {
        // SAFETY: as above, with a range that outlives the call.
        unsafe { (self.prepare_server)(self.context, GufoServeBytes::new(subcommand.as_bytes())) }
    }

    fn check_only(&self) -> bool {
        // SAFETY: as above.
        unsafe { (self.check_only)(self.context) }
    }

    fn print_error(&self, line: &[u8]) {
        // SAFETY: as above, with a range that outlives the call.
        unsafe { (self.print_error)(self.context, GufoServeBytes::new(line)) }
    }

    fn load_started(&self, kind: &str, artifact: &[u8]) {
        // SAFETY: as above, with ranges that outlive the call.
        unsafe {
            (self.load_started)(
                self.context,
                GufoServeBytes::new(kind.as_bytes()),
                GufoServeBytes::new(artifact),
            );
        }
    }

    fn load_completed(&self, details: &[u8]) {
        // SAFETY: as above, with a range that outlives the call.
        unsafe { (self.load_completed)(self.context, GufoServeBytes::new(details)) }
    }
}
