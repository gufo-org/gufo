//! `include/gufo/serve_host.h` as a [`LaunchHost`].

use crate::launch::{LaunchHost, OpenFailure};
use crate::names::ServedNames;
use crate::server::{LogLevel, ServerOptions};
use gufo_ffi::{guard_or, input};
use std::ffi::c_void;

pub use gufo_ffi::Text as GufoServeBytes;

pub type GufoServeWriteFn = unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize);

/// As a raw integer: the C++ side writes it.
pub type GufoServeOpen = u32;

const OPENED: u32 = 0;
const THREW: u32 = 2;

type OpenFn = unsafe extern "C" fn(
    context: *mut c_void,
    model: GufoServeBytes,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
) -> GufoServeOpen;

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
    pub open_runner: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            model: GufoServeBytes,
            write: GufoServeWriteFn,
            write_ctx: *mut c_void,
        ) -> GufoServeOpen,
    >,
    pub load_completed: Option<
        unsafe extern "C" fn(context: *mut c_void, details: GufoServeBytes, gpu_loaded: bool),
    >,
    /// What only this modality's launch needs, or null.
    pub modality: *const c_void,
}

/// The shared server options of a command line. `log_level` is -1 without
/// `--log-level`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoServeServerOptions {
    pub host: GufoServeBytes,
    pub port: i32,
    pub log_level: i32,
    pub session_count: u64,
    pub max_connections: u64,
    pub max_request_bytes: u64,
    pub verbose: bool,
}

const OPTIONS_INVALID: i32 = -1;
const OPTIONS_INTERNAL: i32 = -2;

/// # Safety
/// `options` is null or valid, with a readable host; `write` takes
/// `write_ctx` and bytes that are valid during the call only.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_serve_check_options(
    options: *const GufoServeServerOptions,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> i32 {
    guard_or(OPTIONS_INTERNAL, || {
        // SAFETY: the caller passes null or valid options.
        let raw = unsafe { options.as_ref() }?;
        let write = write?;
        let options = ServerOptions {
            // SAFETY: the caller's host is readable for its length.
            host: unsafe { input(raw.host.data, raw.host.len) }?,
            port: raw.port,
            session_count: raw.session_count,
            max_connections: raw.max_connections,
            max_request_bytes: raw.max_request_bytes,
            verbose: raw.verbose,
            log_level: match raw.log_level {
                -1 => None,
                level => Some(LogLevel::from_raw(level)?),
            },
        };
        let (text, result) = match options.check() {
            Ok(level) => (options.line(level), level as i32),
            Err(error) => (error.to_owned(), OPTIONS_INVALID),
        };
        // SAFETY: `write` takes the caller's context and these bytes.
        unsafe { write(write_ctx, text.as_ptr(), text.len()) };
        Some(result)
    })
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
    open_runner: OpenFn,
    load_completed: unsafe extern "C" fn(*mut c_void, GufoServeBytes, bool),
    modality: *const c_void,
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
            open_runner: host.open_runner?,
            load_completed: host.load_completed?,
            modality: host.modality,
        })
    }

    /// What only this modality's launch needs, or null.
    pub fn modality(&self) -> *const c_void {
        self.modality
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
        gufo_peers::start(artifact);
        // SAFETY: as above, with ranges that outlive the call.
        unsafe {
            (self.load_started)(
                self.context,
                GufoServeBytes::new(kind.as_bytes()),
                GufoServeBytes::new(artifact),
            );
        }
    }

    fn open_runner(&self, model: &[u8]) -> Result<Vec<u8>, OpenFailure> {
        // SAFETY: as above, with a range that outlives the call.
        let (opened, text) = written(|write, write_ctx| unsafe {
            (self.open_runner)(self.context, GufoServeBytes::new(model), write, write_ctx)
        });
        match opened {
            OPENED => Ok(text),
            THREW => Err(OpenFailure::Threw(text)),
            // GUFO_SERVE_REFUSED, or a value outside the enum.
            _ => Err(OpenFailure::Refused(text)),
        }
    }

    fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
        // SAFETY: as above, with a range that outlives the call.
        unsafe { (self.load_completed)(self.context, GufoServeBytes::new(details), gpu_loaded) }
    }
}

/// What C++ calls an allocation failure.
pub const NO_MEMORY: &[u8] = b"std::bad_alloc";

/// A copy of what a callback passed, or [`NO_MEMORY`].
pub fn copy(bytes: &[u8]) -> Result<Vec<u8>, Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len()).map_err(|_| NO_MEMORY.to_vec())?;
    out.extend_from_slice(bytes);
    Ok(out)
}

/// Keeps what a callback writes at once in the `Vec<u8>` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn keep(context: *mut c_void, data: *const u8, len: usize) {
    gufo_ffi::guard((), || {
        // SAFETY: `written` passes this context, and the callback `len`
        // readable bytes.
        let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
        if let (Some(out), Some(bytes)) = (out, bytes) {
            *out = copy(bytes).unwrap_or_else(|no_memory| no_memory);
        }
    });
}

/// Runs `call` with a writer and returns what was written as well.
pub fn written<T>(call: impl FnOnce(GufoServeWriteFn, *mut c_void) -> T) -> (T, Vec<u8>) {
    let mut text = Vec::new();
    let result = call(keep, (&raw mut text).cast());
    (result, text)
}

/// The served names in a C array, the primary one first; `None` for an
/// invalid range.
///
/// # Safety
/// `names` holds `count` ranges, each as `gufo_ffi::input` requires.
#[allow(unsafe_code)]
pub unsafe fn served_names(names: *const GufoServeBytes, count: usize) -> Option<ServedNames> {
    // SAFETY: as the caller guarantees.
    let names = unsafe { input(names, count) }?;
    // SAFETY: as the caller guarantees, for each range.
    let names = names.iter().map(|name| unsafe { name.get() }.map(<[u8]>::to_vec));
    names.collect::<Option<Vec<_>>>().map(ServedNames::new)
}
