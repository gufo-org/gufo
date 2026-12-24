//! The C interface, `include/gufo/embed.h`: a service behind an opaque
//! handle, its launch and its texts.

use crate::capability::Capability;
use crate::launch::{LaunchConfig, launch, rerank_name};
use crate::prompts::Prompts;
use crate::service::Service;
use gufo_ffi::{guard_or, input, try_box};
use gufo_serve_host::{
    Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, served_names,
};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;

/// The service handle.
pub struct GufoEmbedService {
    service: Service,
}

impl From<Service> for GufoEmbedService {
    fn from(service: Service) -> Self {
        Self { service }
    }
}

impl GufoEmbedService {
    pub fn service(&self) -> &Service {
        &self.service
    }
}

/// A C enum the caller passes, as a raw integer: a value outside the enum
/// must not become a Rust enum.
pub type GufoEmbedCapability = u32;
pub type GufoEmbedText = u32;

const TEXT_MODEL_ID: u32 = 0;
const TEXT_ERROR: u32 = 1;
const TEXT_METRICS: u32 = 2;

fn capability(value: GufoEmbedCapability) -> Option<Capability> {
    match value {
        0 => Some(Capability::Embedding),
        1 => Some(Capability::Rerank),
        _ => None,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedPrompt {
    pub name: GufoServeBytes,
    pub prefix: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedServiceOptions {
    pub capability: GufoEmbedCapability,
    pub names: *const GufoServeBytes,
    pub name_count: usize,
    pub runner_name: GufoServeBytes,
    pub model: GufoServeBytes,
    pub prompts: *const GufoEmbedPrompt,
    pub prompt_count: usize,
    pub default_prompt_name: GufoServeBytes,
    pub error: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoEmbedLaunch {
    pub capability: GufoEmbedCapability,
    pub model: GufoServeBytes,
    pub served_model_names: *const GufoServeBytes,
    pub served_model_name_count: usize,
    pub default_prompt_name: GufoServeBytes,
}

/// Creates a service; null after an internal failure.
///
/// # Safety
/// `options` and its ranges are valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_new(
    options: *const GufoEmbedServiceOptions,
) -> *mut GufoEmbedService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let options = unsafe { options.as_ref() }?;
        let capability = capability(options.capability)?;
        // SAFETY: as the caller guarantees, for every range below.
        let (mut names, prompts, default_name, error) = unsafe {
            let mut prompts = BTreeMap::new();
            for prompt in input(options.prompts, options.prompt_count)? {
                prompts.insert(prompt.name.get()?.to_vec(), prompt.prefix.get()?.to_vec());
            }
            (
                served_names(options.names, options.name_count)?,
                prompts,
                options.default_prompt_name.get()?.to_vec(),
                options.error.get()?.to_vec(),
            )
        };
        let runner = if error.is_empty() { Ok(()) } else { Err(error) };
        if capability == Capability::Rerank && runner.is_ok() {
            // SAFETY: as above.
            let (runner_name, model) =
                unsafe { (options.runner_name.get()?.to_vec(), options.model.get()?) };
            names.primary = rerank_name(names.primary, runner_name, model);
        }
        let prompts = Prompts { by_name: prompts, default_name };
        let service = Service::new(capability, names, prompts, runner);
        Some(try_box(GufoEmbedService { service }))
    })
}

gufo_ffi::export_free! {
    /// Frees a service from `gufo_embed_service_new` or `gufo_embed_launch`.
    /// No request is running.
    gufo_embed_service_free(GufoEmbedService)
}

/// `call` with the service behind `service`, or `fallback`.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
unsafe fn with<T: Copy>(
    service: *const GufoEmbedService,
    fallback: T,
    call: impl FnOnce(&Service) -> Option<T>,
) -> T {
    // SAFETY: as the caller guarantees.
    guard_or(fallback, || call(&unsafe { service.as_ref() }?.service))
}

/// Whether requests can run.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_ready(service: *const GufoEmbedService) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.ready().is_ok())) }
}

/// Whether a request reported its device lost.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_device_lost(service: *const GufoEmbedService) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.device_lost())) }
}

/// Writes one of the service's texts in one call.
///
/// # Safety
/// `service` is null or live; `write` is null or valid with `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_text(
    service: *const GufoEmbedService,
    text: GufoEmbedText,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        let text: Cow<'_, [u8]> = match text {
            TEXT_MODEL_ID => Cow::Borrowed(&service.names().primary),
            TEXT_ERROR => Cow::Borrowed(service.ready().err().unwrap_or_default()),
            TEXT_METRICS => Cow::Owned(service.render_metrics().into_bytes()),
            _ => return None,
        };
        // SAFETY: the caller's callback and context, with a live range.
        unsafe { write?(write_ctx, gufo_ffi::pointer(&text), text.len()) };
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
}

/// Writes each alias in one call.
///
/// # Safety
/// As `gufo_embed_service_text`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_service_aliases(
    service: *const GufoEmbedService,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &Service| {
        let write = write?;
        for alias in &service.names().aliases {
            // SAFETY: the caller's callback and context, with a live range.
            unsafe { write(write_ctx, gufo_ffi::pointer(alias), alias.len()) };
        }
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
}

/// The path C++ names with `bytes`.
#[cfg(unix)]
fn path(bytes: &[u8]) -> Cow<'_, Path> {
    use std::os::unix::ffi::OsStrExt;
    Cow::Borrowed(Path::new(std::ffi::OsStr::from_bytes(bytes)))
}

/// The path C++ names with `bytes`.
#[cfg(not(unix))]
fn path(bytes: &[u8]) -> Cow<'_, Path> {
    Cow::Owned(String::from_utf8_lossy(bytes).into_owned().into())
}

/// Runs a launch; sets `service` when the server should start.
///
/// # Safety
/// `host` and `launch` are null or valid for the call with their ranges and
/// callbacks; `service` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_embed_launch(
    host: *const GufoServeHost,
    launch: *const GufoEmbedLaunch,
    service: *mut *mut GufoEmbedService,
) -> i32 {
    guard_or(Exit::RETHROW.0, || {
        // SAFETY: as the caller guarantees, here and for the ranges below.
        let (host, options, service) =
            unsafe { (HostRef::from_ptr(host)?, launch.as_ref()?, service.as_mut()?) };
        *service = std::ptr::null_mut();
        // SAFETY: as above.
        let (model, names, default_prompt_name) = unsafe {
            (
                options.model.get()?,
                served_names(options.served_model_names, options.served_model_name_count)?,
                options.default_prompt_name.get()?,
            )
        };
        let config = LaunchConfig {
            model,
            model_path: &path(model),
            served_model_names: names,
            default_prompt_name,
        };
        match self::launch(capability(options.capability)?, &host, config) {
            Ok(loaded) => {
                *service = try_box(GufoEmbedService { service: loaded });
                (!service.is_null()).then_some(0)
            }
            Err(exit) => Some(exit.0),
        }
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    unsafe extern "C" fn append(out: *mut c_void, data: *const u8, len: usize) {
        // SAFETY: `read` passes a `Vec<u8>`, and the service a live range.
        unsafe { (*out.cast::<Vec<u8>>()).extend_from_slice(input(data, len).unwrap()) }
    }

    fn new(options: &GufoEmbedServiceOptions) -> *mut GufoEmbedService {
        // SAFETY: the options live through the call.
        unsafe { gufo_embed_service_new(options) }
    }

    fn options(names: &[GufoServeBytes]) -> GufoEmbedServiceOptions {
        GufoEmbedServiceOptions {
            capability: 0,
            names: names.as_ptr(),
            name_count: names.len(),
            runner_name: GufoServeBytes::EMPTY,
            model: GufoServeBytes::EMPTY,
            prompts: null(),
            prompt_count: 0,
            default_prompt_name: GufoServeBytes::EMPTY,
            error: GufoServeBytes::EMPTY,
        }
    }

    fn read(service: *const GufoEmbedService, which: u32) -> Option<Vec<u8>> {
        let mut out = Vec::<u8>::new();
        // SAFETY: `append` takes a `Vec<u8>` that outlives the call.
        let ok =
            unsafe { gufo_embed_service_text(service, which, Some(append), (&raw mut out).cast()) };
        ok.then_some(out)
    }

    #[test]
    fn a_handle_answers_with_its_texts() {
        let names = [GufoServeBytes::new(b"m\xff"), GufoServeBytes::new(b"alias")];
        let service = new(&options(&names));
        assert_eq!(read(service, TEXT_MODEL_ID).as_deref(), Some(&b"m\xff"[..]));
        assert_eq!(read(service, TEXT_ERROR).as_deref(), Some(&b""[..]));
        assert!(read(service, TEXT_METRICS).is_some_and(|text| text.starts_with(b"# HELP ")));
        assert_eq!(read(service, 9), None, "an unknown text");
        assert_eq!(read(null(), TEXT_MODEL_ID), None);
        // SAFETY: the handle is live until it is freed here, once.
        unsafe {
            assert!(gufo_embed_service_ready(service));
            assert!(!gufo_embed_service_aliases(service, None, null_mut()));
            gufo_embed_service_free(service);
            gufo_embed_service_free(null_mut());
        }
    }

    #[test]
    fn broken_options_give_no_service() {
        assert!(new(&GufoEmbedServiceOptions { capability: 2, ..options(&[]) }).is_null());
        assert!(
            new(&GufoEmbedServiceOptions { name_count: 1, names: null(), ..options(&[]) })
                .is_null()
        );
        // SAFETY: null is accepted.
        assert!(unsafe { gufo_embed_service_new(null()) }.is_null());
    }
}
