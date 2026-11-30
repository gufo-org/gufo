//! `Host` over the C callbacks of `GufoExtensionHost`. A missing callback is
//! a caller bug and ends the call with `INTERNAL`.
#![allow(unsafe_code)]

use super::types::*;
use crate::error::{Error, Result};
use crate::fs;
use crate::host::{Host, Stream};
use std::ffi::{c_int, c_void};
use std::path::Path;

/// What a sink collected: the bytes, or why they could not be kept.
type Collect = Result<Vec<u8>>;

/// Borrowed views of `items` for one call.
fn views<'a>(items: impl ExactSizeIterator<Item = &'a [u8]>) -> Result<Vec<GufoExtensionBytes>> {
    let mut views = Vec::new();
    views.try_reserve_exact(items.len())?;
    views.extend(items.map(GufoExtensionBytes::of));
    Ok(views)
}

/// Appends the bytes C++ sends to the `Collect` at `context`.
pub unsafe extern "C" fn collect(context: *mut c_void, data: *const u8, len: usize) {
    gufo_ffi::guard((), || {
        // SAFETY: `context` is the `Collect` passed with this sink, alive and
        // not otherwise borrowed for the callback that calls it.
        let out = unsafe { &mut *context.cast::<Collect>() };
        let Ok(text) = out else {
            return;
        };
        // SAFETY: the caller passes `len` readable bytes, or null and 0.
        *out = match unsafe { gufo_ffi::input(data, len) } {
            Some(bytes) if text.try_reserve(bytes.len()).is_ok() => {
                text.extend_from_slice(bytes);
                return;
            }
            Some(_) => Err(Error::NoMemory),
            None => Err(Error::Internal),
        };
    })
}

fn context(collect: &mut Collect) -> *mut c_void {
    (collect as *mut Collect).cast()
}

pub struct Callbacks<'a> {
    table: &'a GufoExtensionHost,
}

impl<'a> Callbacks<'a> {
    pub fn new(table: &'a GufoExtensionHost) -> Self {
        Self { table }
    }

    /// The text of the last `HOST_FAILED`.
    fn message(&self) -> Error {
        let Some(message) = self.table.message else {
            return Error::Internal;
        };
        let mut out: Collect = Ok(Vec::new());
        // SAFETY: the caller of the export allows calling its callbacks with
        // `context` until it returns; the sink and `out` outlive the call.
        unsafe { message(self.table.context, Some(collect), context(&mut out)) };
        out.map_or_else(|error| error, Error::Message)
    }

    fn status(&self, code: c_int) -> Result<()> {
        match code {
            HOST_OK => Ok(()),
            HOST_FAILED => Err(self.message()),
            HOST_STOPPED => Err(Error::Stopped),
            _ => Err(Error::Internal),
        }
    }

    /// Calls a callback that answers through a sink: its code and answer.
    fn query(&self, call: Option<Query>, argument: &[u8]) -> Result<(c_int, Collect)> {
        let call = call.ok_or(Error::Internal)?;
        let mut out: Collect = Ok(Vec::new());
        // SAFETY: as in `message`; `argument` outlives the call.
        let code = unsafe {
            call(
                self.table.context,
                GufoExtensionBytes::of(argument),
                Some(collect),
                context(&mut out),
            )
        };
        Ok((code, out))
    }

    fn bytes(&self, call: Option<Query>, argument: &[u8]) -> Result<Vec<u8>> {
        let (code, out) = self.query(call, argument)?;
        self.status(code)?;
        out
    }

    fn two(&self, call: Option<Binary>, first: &[u8], second: &[u8]) -> Result<()> {
        let call = call.ok_or(Error::Internal)?;
        // SAFETY: as in `message`; both arguments outlive the call.
        let code = unsafe {
            call(
                self.table.context,
                GufoExtensionBytes::of(first),
                GufoExtensionBytes::of(second),
            )
        };
        self.status(code)
    }

    fn one(&self, call: Option<Unary>, argument: &[u8]) -> Result<()> {
        let call = call.ok_or(Error::Internal)?;
        // SAFETY: as in `message`; `argument` outlives the call.
        let code = unsafe { call(self.table.context, GufoExtensionBytes::of(argument)) };
        self.status(code)
    }
}

/// Collects the built-in extensions `builtin_extensions` reports.
unsafe extern "C" fn each_builtin(
    context: *mut c_void,
    name: GufoExtensionBytes,
    version: GufoExtensionBytes,
) -> c_int {
    gufo_ffi::guard(1, || {
        // SAFETY: `context` is the list `builtin_extensions` passed with this
        // function, alive for the call.
        let out = unsafe { &mut *context.cast::<Result<Vec<(String, String)>>>() };
        // SAFETY: the caller passes readable byte ranges for the call.
        let (Some(name), Some(version)) =
            (unsafe { gufo_ffi::input(name.data, name.len) }, unsafe {
                gufo_ffi::input(version.data, version.len)
            })
        else {
            *out = Err(Error::Internal);
            return 1;
        };
        let Ok(list) = out else {
            return 1;
        };
        if list.try_reserve(1).is_err() {
            *out = Err(Error::NoMemory);
            return 1;
        }
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        list.push((text(name), text(version)));
        0
    })
}

impl Host for Callbacks<'_> {
    fn write(&mut self, stream: Stream, text: &[u8]) -> Result<()> {
        let call = self.table.write.ok_or(Error::Internal)?;
        // SAFETY: as in `message`; `text` outlives the call.
        let code = unsafe {
            call(
                self.table.context,
                stream as c_int,
                GufoExtensionBytes::of(text),
            )
        };
        self.status(code)
    }

    fn ask(&mut self, prompt: &[u8]) -> Result<Option<Vec<u8>>> {
        let (code, out) = self.query(self.table.ask, prompt)?;
        if code == HOST_NO_TERMINAL {
            return Ok(None);
        }
        self.status(code)?;
        out.map(Some)
    }

    fn set_env_default(&mut self, name: &[u8], value: &[u8]) -> Result<()> {
        self.two(self.table.set_env, name, value)
    }

    fn canonical(&mut self, path: &Path) -> Result<Vec<u8>> {
        self.bytes(self.table.canonical, fs::bytes(path))
    }

    fn copy_source(&mut self, from: &Path, to: &Path) -> Result<()> {
        self.two(self.table.copy_source, fs::bytes(from), fs::bytes(to))
    }

    fn lock_store(&mut self, directory: &Path) -> Result<()> {
        self.one(self.table.lock_store, fs::bytes(directory))
    }

    fn find_executable(&mut self, name: &[u8]) -> Result<Vec<u8>> {
        self.bytes(self.table.find_executable, name)
    }

    fn run(&mut self, program: &[u8], arguments: &[&[u8]]) -> Result<Option<Vec<u8>>> {
        let call = self.table.run.ok_or(Error::Internal)?;
        let views = views(arguments.iter().copied())?;
        let mut status = 0i32;
        let mut error: Collect = Ok(Vec::new());
        // SAFETY: as in `bytes`; `views`, the bytes they borrow and `status`
        // outlive the call.
        let code = unsafe {
            call(
                self.table.context,
                GufoExtensionBytes::of(program),
                views.as_ptr(),
                views.len(),
                &mut status,
                Some(collect),
                context(&mut error),
            )
        };
        self.status(code)?;
        let error = error?;
        Ok((status != 0).then_some(error))
    }

    fn http_get(&mut self, url: &[u8]) -> Result<Vec<u8>> {
        self.bytes(self.table.http_get, url)
    }

    fn sha256_begin(&mut self) -> Result<u64> {
        let call = self.table.sha256_begin.ok_or(Error::Internal)?;
        let mut hasher = 0u64;
        // SAFETY: as in `message`; `hasher` outlives the call.
        let code = unsafe { call(self.table.context, &mut hasher) };
        self.status(code)?;
        Ok(hasher)
    }

    fn sha256_update(&mut self, hasher: u64, data: &[u8]) -> Result<()> {
        let call = self.table.sha256_update.ok_or(Error::Internal)?;
        // SAFETY: as in `message`; `data` outlives the call.
        let code = unsafe { call(self.table.context, hasher, GufoExtensionBytes::of(data)) };
        self.status(code)
    }

    fn sha256_finish(&mut self, hasher: u64) -> Result<Vec<u8>> {
        let call = self.table.sha256_finish.ok_or(Error::Internal)?;
        let mut out: Collect = Ok(Vec::new());
        // SAFETY: as in `bytes`.
        let code = unsafe { call(self.table.context, hasher, Some(collect), context(&mut out)) };
        self.status(code)?;
        out
    }

    fn module_build_id(&mut self, manifest: &[u8]) -> Result<Vec<u8>> {
        self.bytes(self.table.module_build_id, manifest)
    }

    fn builtin_extensions(&mut self) -> Result<Vec<(String, String)>> {
        let call = self.table.builtin_extensions.ok_or(Error::Internal)?;
        let mut out: Result<Vec<(String, String)>> = Ok(Vec::new());
        // SAFETY: as in `message`; `out` outlives the call.
        let code = unsafe {
            call(
                self.table.context,
                Some(each_builtin),
                (&raw mut out).cast(),
            )
        };
        self.status(code)?;
        out
    }

    fn check_conflicts_builtin(&mut self, manifest: &[u8], ignore: &[u8]) -> Result<()> {
        self.two(self.table.check_conflicts_builtin, manifest, ignore)
    }

    fn check_conflicts_installed(&mut self, manifest: &[u8], other: &[u8]) -> Result<()> {
        self.two(self.table.check_conflicts_installed, manifest, other)
    }

    fn check_dependencies(
        &mut self,
        manifest: &[u8],
        available: &[String],
        unavailable: &[u8],
    ) -> Result<()> {
        let call = self.table.check_dependencies.ok_or(Error::Internal)?;
        let names = views(available.iter().map(String::as_bytes))?;
        // SAFETY: as in `message`; the arguments and `names` outlive the call.
        let code = unsafe {
            call(
                self.table.context,
                GufoExtensionBytes::of(manifest),
                names.as_ptr(),
                names.len(),
                GufoExtensionBytes::of(unavailable),
            )
        };
        self.status(code)
    }

    fn verify_module(&mut self, path: &Path) -> Result<()> {
        self.one(self.table.verify_module, fs::bytes(path))
    }
}
