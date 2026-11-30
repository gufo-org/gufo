//! `Host` over the C callbacks of `GufoExtensionHost`. A missing callback is
//! a caller bug and ends the call with `INTERNAL`.
#![allow(unsafe_code)]

use super::types::*;
use crate::error::{Error, Result};
use crate::fs;
use crate::host::{Host, Item, Metadata, Stream};
use crate::index::Release;
use std::ffi::{c_int, c_void};
use std::path::Path;

/// What a sink collected: the bytes, or why they could not be kept.
type Collect = Result<Vec<u8>>;

/// Borrowed views of `items` for one call.
fn views<'a>(items: impl ExactSizeIterator<Item = &'a [u8]>) -> Result<Vec<GufoExtensionBytes>> {
    let mut views = Vec::new();
    views.try_reserve_exact(items.len())?;
    views.extend(items.map(GufoExtensionBytes::new));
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

    /// Calls `call` with a sink and its context: the answer, after the status.
    fn answer(
        &self,
        call: impl FnOnce(*mut c_void, GufoExtensionSink, *mut c_void) -> c_int,
    ) -> Collect {
        let mut out: Collect = Ok(Vec::new());
        self.status(call(self.table.context, Some(collect), context(&mut out)))?;
        out
    }

    /// Calls a callback that answers through a sink: its code and answer.
    fn query(&self, call: Option<Query>, argument: &[u8]) -> Result<(c_int, Collect)> {
        let call = call.ok_or(Error::Internal)?;
        let mut out: Collect = Ok(Vec::new());
        // SAFETY: as in `message`; `argument` outlives the call.
        let code = unsafe {
            call(
                self.table.context,
                GufoExtensionBytes::new(argument),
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
                GufoExtensionBytes::new(first),
                GufoExtensionBytes::new(second),
            )
        };
        self.status(code)
    }

    /// The pairs a callback reports to `each_pair`.
    fn pairs(&self, call: Option<Pairs>) -> Result<Vec<(String, String)>> {
        let call = call.ok_or(Error::Internal)?;
        let mut out: Result<Vec<(String, String)>> = Ok(Vec::new());
        // SAFETY: as in `message`; `out` outlives the call.
        self.status(unsafe { call(self.table.context, Some(each_pair), (&raw mut out).cast()) })?;
        out
    }

    fn one(&self, call: Option<Unary>, argument: &[u8]) -> Result<()> {
        let call = call.ok_or(Error::Internal)?;
        // SAFETY: as in `message`; `argument` outlives the call.
        let code = unsafe { call(self.table.context, GufoExtensionBytes::new(argument)) };
        self.status(code)
    }
}

/// Collects the metadata `registry_metadata` reports, in index order.
unsafe extern "C" fn each_metadata(
    context: *mut c_void,
    index: usize,
    failed: c_int,
    manifest: GufoExtensionBytes,
    lock: GufoExtensionBytes,
) -> c_int {
    gufo_ffi::guard(1, || {
        // SAFETY: `context` is the list `registry_metadata` passed with this
        // function, alive for the call.
        let out = unsafe { &mut *context.cast::<Result<Vec<Metadata>>>() };
        // SAFETY: the caller passes readable byte ranges for the call.
        let read = |bytes: GufoExtensionBytes| unsafe { gufo_ffi::input(bytes.data, bytes.len) };
        match (out.as_mut(), read(manifest), read(lock)) {
            (Ok(list), Some(manifest), Some(lock)) if index == list.len() => {
                list.push(if failed == 0 {
                    Ok((manifest.to_vec(), lock.to_vec()))
                } else {
                    Err(lock.to_vec())
                });
                0
            }
            _ => {
                if out.is_ok() {
                    *out = Err(Error::Internal);
                }
                1
            }
        }
    })
}

/// Collects the pairs `builtin_extensions` and `model_sources` report.
unsafe extern "C" fn each_pair(
    context: *mut c_void,
    name: GufoExtensionBytes,
    version: GufoExtensionBytes,
) -> c_int {
    gufo_ffi::guard(1, || {
        // SAFETY: `context` is the list `pairs` passed with this function,
        // alive for the call.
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
                GufoExtensionBytes::new(text),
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
                GufoExtensionBytes::new(program),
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
        let code = unsafe { call(self.table.context, hasher, GufoExtensionBytes::new(data)) };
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
        self.pairs(self.table.builtin_extensions)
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
                GufoExtensionBytes::new(manifest),
                names.as_ptr(),
                names.len(),
                GufoExtensionBytes::new(unavailable),
            )
        };
        self.status(code)
    }

    fn verify_module(&mut self, path: &Path) -> Result<()> {
        self.one(self.table.verify_module, fs::bytes(path))
    }

    fn hub_api(&mut self, path: &[u8], limit: u64) -> Result<Vec<u8>> {
        let call = self.table.hub_api.ok_or(Error::Internal)?;
        let path = GufoExtensionBytes::new(path);
        // SAFETY: as in `message`; `path` outlives the call.
        self.answer(|host, sink, out| unsafe { call(host, path, limit, sink, out) })
    }

    fn hub_file(&mut self, repo: &str, revision: &str, path: &str, limit: u64) -> Result<Vec<u8>> {
        let call = self.table.hub_file.ok_or(Error::Internal)?;
        let [repo, revision, path] =
            [repo, revision, path].map(|t| GufoExtensionBytes::new(t.as_bytes()));
        // SAFETY: as in `message`; the arguments outlive the call.
        self.answer(|host, sink, out| unsafe { call(host, repo, revision, path, limit, sink, out) })
    }

    fn fetch_models(&mut self, items: &[Item], store: &Path, connections: u32) -> Result<()> {
        let call = self.table.fetch_models.ok_or(Error::Internal)?;
        let view = |item: &Item| GufoModelItem {
            repo: GufoExtensionBytes::new(item.repo.as_bytes()),
            revision: GufoExtensionBytes::new(item.revision.as_bytes()),
            path: GufoExtensionBytes::new(item.path.as_bytes()),
            sha256: GufoExtensionBytes::new(item.sha256.as_bytes()),
            size: item.size,
        };
        let views: Vec<GufoModelItem> = items.iter().map(view).collect();
        let store = GufoExtensionBytes::new(fs::bytes(store));
        let context = self.table.context;
        // SAFETY: as in `message`; `views` and what they borrow outlive it.
        self.status(unsafe { call(context, views.as_ptr(), views.len(), store, connections) })
    }

    fn clone_file(&mut self, from: &Path, to: &Path) -> Result<bool> {
        let call = self.table.clone_file.ok_or(Error::Internal)?;
        let [from, to] = [from, to].map(|path| GufoExtensionBytes::new(fs::bytes(path)));
        let mut cloned = 0u8;
        // SAFETY: as in `message`; the paths and `cloned` outlive the call.
        self.status(unsafe { call(self.table.context, from, to, &mut cloned) })?;
        Ok(cloned != 0)
    }

    fn model_sources(&mut self) -> Result<Vec<(String, String)>> {
        self.pairs(self.table.model_sources)
    }

    fn resolve_model_source(&mut self, reference: &[u8]) -> Result<Vec<u8>> {
        self.bytes(self.table.resolve_model_source, reference)
    }

    fn registry_metadata(&mut self, releases: &[Release], cache: &Path) -> Result<Vec<Metadata>> {
        let call = self.table.registry_metadata.ok_or(Error::Internal)?;
        let view = |release: &Release| GufoExtensionRelease {
            name: GufoExtensionBytes::new(release.name.as_bytes()),
            version: GufoExtensionBytes::new(release.version.as_bytes()),
            source: GufoExtensionBytes::new(release.source.as_bytes()),
            revision: GufoExtensionBytes::new(release.revision.as_bytes()),
            digest: GufoExtensionBytes::new(release.digest.as_bytes()),
        };
        let views: Vec<GufoExtensionRelease> = releases.iter().map(view).collect();
        let cache = GufoExtensionBytes::new(fs::bytes(cache));
        let (context, each) = (self.table.context, Some(each_metadata as EachMetadata));
        let mut out: Result<Vec<Metadata>> = Ok(Vec::new());
        // SAFETY: as in `message`; `views`, what they borrow and `out` outlive
        // the call.
        let code = unsafe {
            call(
                context,
                views.as_ptr(),
                views.len(),
                cache,
                each,
                (&raw mut out).cast(),
            )
        };
        self.status(code)?;
        match out? {
            out if out.len() == releases.len() => Ok(out),
            _ => Err(Error::Internal),
        }
    }
}
