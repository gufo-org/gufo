//! `include/gufo/image_service.h`: its types, and the constructors for tests.

use crate::Failure;
use crate::adapters::{Adapter, Adapters, Schedule};
use crate::launch::{LaunchConfig, serve};
use crate::model::GufoImageService;
use crate::pixels::write_mask;
use crate::request::Lora;
use gufo_ffi::{export_free, guard_or, input, output, try_box};
use gufo_serve_host::{
    Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, served_names,
};
use std::ffi::{c_int, c_void};

pub const GUFO_IMAGE_OK: c_int = 0;
pub const GUFO_IMAGE_INVALID: c_int = 1;
pub const GUFO_IMAGE_NO_GPU_MEMORY: c_int = 2;
pub const GUFO_IMAGE_FAILED: c_int = 3;
pub const GUFO_IMAGE_NOT_BASE64: c_int = 4;
pub const GUFO_IMAGE_DEVICE_LOST: c_int = 5;
pub const GUFO_IMAGE_UNKNOWN: c_int = 6;
pub const GUFO_IMAGE_CANCELLED: c_int = 7;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageLora {
    pub name: GufoServeBytes,
    pub scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageAdapterInfo {
    pub format: GufoServeBytes,
    pub targets: usize,
    pub min_rank: i32,
    pub max_rank: i32,
}

pub type GufoImageLoraFn = unsafe extern "C" fn(out: *mut c_void, lora: *const GufoImageLora);

#[repr(C)]
pub struct GufoImage {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImagePixels {
    pub width: i32,
    pub height: i32,
    pub data: *mut u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageOptions {
    pub prompt: GufoServeBytes,
    pub negative_prompt: GufoServeBytes,
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub background: u32,
    pub strength: f64,
    pub has_guidance: bool,
    pub guidance_scale: f32,
    pub start_from_upload: bool,
    pub loras: *const GufoImageLora,
    pub loras_len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoImageMetrics {
    pub prompt_ms: f64,
    pub denoise_ms: f64,
    pub vae_ms: f64,
    pub total_ms: f64,
    pub lora_ms: f64,
    pub resident_weight_bytes: usize,
    pub steps: i32,
    pub has_guidance: bool,
    pub guidance_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageCancel {
    pub context: *const c_void,
    pub cancelled: Option<extern "C" fn(context: *const c_void) -> c_int>,
    pub retain: Option<extern "C" fn(context: *const c_void) -> *const c_void>,
    pub release: Option<extern "C" fn(context: *const c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoImageModel {
    pub context: *mut c_void,
    pub declared: bool,
    pub edits: bool,
    pub transparent_background: bool,
    pub guidance: bool,
    pub image_to_image: bool,
    pub inpainting: bool,
    pub add_adapter: unsafe extern "C" fn(
        context: *mut c_void,
        adapter: *const GufoImageAdapter,
        info: *mut GufoImageAdapterInfo,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
    pub active_loras: unsafe extern "C" fn(
        context: *mut c_void,
        lora: GufoImageLoraFn,
        out: *mut c_void,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
    pub lost: unsafe extern "C" fn(context: *mut c_void) -> bool,
    pub image_new: unsafe extern "C" fn() -> *mut GufoImage,
    pub image_free: unsafe extern "C" fn(image: *mut GufoImage),
    pub load: unsafe extern "C" fn(
        image: *mut GufoImage,
        source: i32,
        bytes: GufoServeBytes,
        pixels: *mut GufoImagePixels,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
    pub prepare: unsafe extern "C" fn(
        context: *mut c_void,
        image: *mut GufoImage,
        options: *const GufoImageOptions,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
    pub run: unsafe extern "C" fn(
        context: *mut c_void,
        image: *mut GufoImage,
        seed: u64,
        prompt: GufoServeBytes,
        cancel: GufoImageCancel,
        pixels: *mut GufoImagePixels,
        metrics: *mut GufoImageMetrics,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
}

pub type LogFn = unsafe extern "C" fn(line: GufoServeBytes);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoImageHost {
    pub context: *mut c_void,
    pub select_provider: unsafe extern "C" fn(
        context: *mut c_void,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
    pub open_model: unsafe extern "C" fn(
        context: *mut c_void,
        model: *mut GufoImageModel,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> c_int,
    pub log: LogFn,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageAdapter {
    pub name: GufoServeBytes,
    pub path: GufoServeBytes,
    pub sigmas: *const f32,
    pub sigmas_len: usize,
    pub shift: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceOptions {
    pub names: *const GufoServeBytes,
    pub names_len: usize,
    pub adapters: *const GufoImageAdapter,
    pub adapters_len: usize,
    pub defaults: *const GufoImageLora,
    pub defaults_len: usize,
    pub steps_default: i32,
}

impl GufoImageServiceOptions {
    /// # Safety
    /// Every range is valid for the lifetime the caller picks.
    #[allow(unsafe_code)]
    unsafe fn config<'a>(&self, model: &'a [u8]) -> Option<LaunchConfig<'a>> {
        // SAFETY: as the caller guarantees, for every range.
        unsafe {
            let file = |adapter: &GufoImageAdapter| {
                Some(Adapter::new(adapter.name.get()?, adapter.path.get()?))
            };
            let lora =
                |lora: &GufoImageLora| Some(Lora { name: lora.name.get()?, scale: lora.scale });
            let schedule = |adapter: &GufoImageAdapter| {
                let sigmas = input(adapter.sigmas, adapter.sigmas_len)?.to_vec();
                Some((adapter.name.get()?.to_vec(), Schedule { sigmas, shift: adapter.shift }))
            };
            let adapters = input(self.adapters, self.adapters_len)?;
            let files = adapters.iter().map(file);
            let schedules = adapters.iter().filter(|adapter| adapter.sigmas_len != 0).map(schedule);
            let defaults = input(self.defaults, self.defaults_len)?.iter().map(lora);
            Some(LaunchConfig {
                model,
                names: served_names(self.names, self.names_len)?,
                adapters: Adapters {
                    files: files.collect::<Option<_>>()?,
                    defaults: defaults.collect::<Option<_>>()?,
                    schedules: schedules.collect::<Option<_>>()?,
                },
                steps_default: self.steps_default,
            })
        }
    }
}

/// Fills a mask from an RGBA image; false on a caller error.
///
/// # Safety
/// `rgba` is valid for the call, and `mask` points to `mask_len` writable
/// bytes outside it.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_write_mask(
    rgba: GufoServeBytes,
    alpha: bool,
    mask: *mut u8,
    mask_len: usize,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let (rgba, mask) = unsafe { (rgba.get()?, output(mask, mask_len)?) };
        if rgba.len() / 4 != mask.len() {
            return None;
        }
        write_mask(rgba, alpha, mask);
        Some(true)
    })
}

/// Starts a service without a launch, for tests.
///
/// # Safety
/// `host` and `options` are null or valid with their ranges for the call, the
/// callbacks of the model until the service is freed; `status` is writable,
/// and `write` accepts `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_new(
    host: *const GufoImageHost,
    options: *const GufoImageServiceOptions,
    status: *mut i32,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> *mut GufoImageService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let (host, options, status, write) =
            unsafe { (host.as_ref()?, options.as_ref()?, status.as_mut()?, write?) };
        *status = GUFO_IMAGE_UNKNOWN;
        // SAFETY: as above.
        let opened = unsafe { GufoImageService::open(host, options.config(b"")?) };
        let (code, reason) = match opened {
            Ok(service) => {
                *status = GUFO_IMAGE_OK;
                return Some(try_box(service));
            }
            Err(Failure::Invalid(reason)) => (GUFO_IMAGE_INVALID, reason),
            Err(Failure::NoGpuMemory(reason)) => (GUFO_IMAGE_NO_GPU_MEMORY, reason),
            Err(Failure::Failed(reason)) => (GUFO_IMAGE_FAILED, reason),
            Err(Failure::DeviceLost) => (GUFO_IMAGE_DEVICE_LOST, Vec::new()),
            Err(Failure::Cancelled | Failure::Unknown) => return None,
        };
        *status = code;
        // SAFETY: as above.
        unsafe { write(write_ctx, reason.as_ptr(), reason.len()) };
        None
    })
}

/// Runs the launch of the serve command.
///
/// # Safety
/// As for `serve`; `model` and `options` are valid for the call, and `service`
/// is writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_launch(
    host: *const GufoServeHost,
    model: GufoServeBytes,
    options: *const GufoImageServiceOptions,
    service: *mut *mut GufoImageService,
) -> i32 {
    guard_or(Exit::RETHROW.0, || {
        // SAFETY: as the caller guarantees.
        let (host, options, service) =
            unsafe { (HostRef::from_ptr(host)?, options.as_ref()?, service.as_mut()?) };
        // SAFETY: as above.
        let started = unsafe { serve(&host, options.config(model.get()?)?) };
        Some(match started {
            Ok(started) => {
                *service = try_box(started);
                0
            }
            Err(exit) => exit.0,
        })
    })
}

export_free! {
    /// Drops a service of the functions above. No request is running.
    gufo_image_service_free(GufoImageService)
}
