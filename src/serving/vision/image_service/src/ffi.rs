//! The C interface, `include/gufo/image_service.h`: a service behind an
//! opaque handle, and the caller's callbacks behind [`Model`] and [`Job`].

use crate::Failure;
use crate::adapters::{Adapter, Adapters};
use crate::generate::{Job, Label, Metrics, Raised, Rendered};
use crate::launch::{LaunchConfig, SelectFailure, launch as run_launch};
use crate::pixels::{Pixels, encode_png, write_mask};
use crate::request::{Background, Lora, Request, check};
use crate::service::{AdapterInfo, Capabilities, Model, Service};
use gufo_ffi::{guard_or, input, output, pointer, try_box};
use gufo_serve_host::{
    Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, served_names,
};
use std::ffi::{c_int, c_void};

/// The service handle.
pub struct GufoImageService {
    service: Service,
}

impl From<Service> for GufoImageService {
    fn from(service: Service) -> Self {
        Self { service }
    }
}

impl GufoImageService {
    pub fn service(&self) -> &Service {
        &self.service
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoImageServiceStatus {
    Ok = 0,
    Invalid = 1,
    Failed = 2,
    Raised = 3,
    Internal = 4,
}

/// As a raw integer: the C++ side writes it.
pub type GufoImageServiceBackground = u32;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServicePixels {
    pub width: i32,
    pub height: i32,
    pub bytes: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceLora {
    pub name: GufoServeBytes,
    pub scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceRequest {
    pub prompt: GufoServeBytes,
    pub negative_prompt: GufoServeBytes,
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub seed: u64,
    pub background: GufoImageServiceBackground,
    pub strength: f64,
    pub has_guidance_scale: bool,
    pub guidance_scale: f32,
    pub images: *const GufoImageServicePixels,
    pub image_count: usize,
    pub init_image: *const GufoImageServicePixels,
    pub mask: *const GufoImageServicePixels,
    pub loras: *const GufoImageServiceLora,
    pub lora_count: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceAdapter {
    pub name: GufoServeBytes,
    pub file: GufoServeBytes,
    pub path: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceAdapters {
    pub files: *const GufoImageServiceAdapter,
    pub file_count: usize,
    pub defaults: *const GufoImageServiceLora,
    pub default_count: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoImageServiceCapabilities {
    pub declared: bool,
    pub edits: bool,
    pub transparent_background: bool,
    pub guidance: bool,
    pub image_to_image: bool,
    pub inpainting: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceAdapterInfo {
    pub format: GufoServeBytes,
    pub targets: usize,
    pub min_rank: i32,
    pub max_rank: i32,
}

type LogFn = unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceModel {
    pub context: *mut c_void,
    pub capabilities: Option<
        unsafe extern "C" fn(context: *mut c_void, out: *mut GufoImageServiceCapabilities) -> bool,
    >,
    pub add_adapter: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            index: usize,
            out: *mut GufoImageServiceAdapterInfo,
        ) -> bool,
    >,
    pub log: Option<unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoImageServiceMetrics {
    pub prompt_ms: f64,
    pub denoise_ms: f64,
    pub vae_ms: f64,
    pub total_ms: f64,
    pub lora_ms: f64,
    pub resident_weight_bytes: usize,
    pub steps: i32,
    pub has_guidance_scale: bool,
    pub guidance_scale: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceRendered {
    pub width: i32,
    pub height: i32,
    pub rgba: *mut u8,
    pub rgba_len: usize,
    pub metrics: GufoImageServiceMetrics,
}

type RunFn = unsafe extern "C" fn(
    context: *mut c_void,
    seed: u64,
    prompt: GufoServeBytes,
    out: *mut GufoImageServiceRendered,
) -> bool;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceJob {
    pub context: *mut c_void,
    pub cancelled: Option<unsafe extern "C" fn(context: *mut c_void) -> c_int>,
    pub run: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            seed: u64,
            prompt: GufoServeBytes,
            out: *mut GufoImageServiceRendered,
        ) -> bool,
    >,
    pub image:
        Option<unsafe extern "C" fn(context: *mut c_void, seed: u64, png: GufoServeBytes) -> bool>,
    pub log: Option<unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceLaunch {
    pub model: GufoServeBytes,
    pub adapters: GufoImageServiceAdapters,
    pub select_context: *mut c_void,
    /// Returns a `GufoImageServiceStatus`.
    pub select_provider: Option<
        unsafe extern "C" fn(
            select_context: *mut c_void,
            write: GufoServeWriteFn,
            write_ctx: *mut c_void,
        ) -> c_int,
    >,
}

// ---- Borrowed inputs ----

/// Collects as many items as a client sent; `None` also when memory runs out.
fn collect<T>(items: impl ExactSizeIterator<Item = Option<T>>) -> Option<Vec<T>> {
    let mut all = Vec::new();
    all.try_reserve_exact(items.len()).ok()?;
    for item in items {
        all.push(item?);
    }
    Some(all)
}

/// # Safety
/// `pixels` and its range are valid for the lifetime the caller picks.
#[allow(unsafe_code)]
unsafe fn pixels<'a>(pixels: &GufoImageServicePixels) -> Option<Pixels<&'a [u8]>> {
    // SAFETY: as the caller guarantees.
    let bytes = unsafe { pixels.bytes.get() }?;
    Some(Pixels { width: pixels.width, height: pixels.height, bytes })
}

/// # Safety
/// `data` holds `count` adapters whose names are valid for the lifetime the
/// caller picks.
#[allow(unsafe_code)]
unsafe fn loras<'a>(data: *const GufoImageServiceLora, count: usize) -> Option<Vec<Lora<'a>>> {
    // SAFETY: as the caller guarantees, for the array and each name.
    unsafe {
        let read =
            |lora: &GufoImageServiceLora| Some(Lora { name: lora.name.get()?, scale: lora.scale });
        collect(input(data, count)?.iter().map(read))
    }
}

impl GufoImageServiceRequest {
    /// # Safety
    /// Every range is valid for the lifetime the caller picks.
    #[allow(unsafe_code)]
    unsafe fn read<'a>(&self) -> Option<Request<'a>> {
        let background = match self.background {
            0 => Background::Auto,
            1 => Background::Opaque,
            2 => Background::Transparent,
            _ => return None,
        };
        // SAFETY: as the caller guarantees, for every range; `as_ref`
        // rejects null.
        unsafe {
            let optional = |image: *const GufoImageServicePixels| match image.as_ref() {
                None => Some(None),
                Some(image) => pixels(image).map(Some),
            };
            let images = input(self.images, self.image_count)?;
            Some(Request {
                prompt: self.prompt.get()?,
                negative_prompt: self.negative_prompt.get()?,
                width: self.width,
                height: self.height,
                steps: self.steps,
                seed: self.seed,
                background,
                strength: self.strength,
                guidance_scale: self.has_guidance_scale.then_some(self.guidance_scale),
                images: collect(images.iter().map(|image| pixels(image)))?,
                init_image: optional(self.init_image)?,
                mask: optional(self.mask)?,
                loras: loras(self.loras, self.lora_count)?,
            })
        }
    }
}

impl GufoImageServiceAdapters {
    /// # Safety
    /// Every range is valid for the lifetime the caller picks.
    #[allow(unsafe_code)]
    unsafe fn read<'a>(&self) -> Option<Adapters<'a>> {
        // SAFETY: as the caller guarantees, for every range.
        unsafe {
            let copy = |adapter: &GufoImageServiceAdapter| {
                Some(Adapter {
                    name: adapter.name.get()?.to_vec(),
                    file: adapter.file.get()?.to_vec(),
                    path: adapter.path.get()?.to_vec(),
                })
            };
            Some(Adapters {
                files: input(self.files, self.file_count)?
                    .iter()
                    .map(copy)
                    .collect::<Option<_>>()?,
                defaults: loras(self.defaults, self.default_count)?,
            })
        }
    }
}

// ---- Callbacks ----

/// Where a call writes its reason or its answer.
#[derive(Clone, Copy)]
struct Writer {
    write: GufoServeWriteFn,
    context: *mut c_void,
}

impl Writer {
    #[allow(unsafe_code)]
    fn put(self, bytes: &[u8]) {
        // SAFETY: the exported function's caller passed a callback that
        // accepts its context, and the range outlives the call.
        unsafe { (self.write)(self.context, pointer(bytes), bytes.len()) };
    }

    fn status(self, result: Result<(), Failure>) -> GufoImageServiceStatus {
        match result {
            Ok(()) => GufoImageServiceStatus::Ok,
            Err(Failure::Invalid(reason)) => {
                self.put(&reason);
                GufoImageServiceStatus::Invalid
            }
            Err(Failure::Failed(reason)) => {
                self.put(reason.as_bytes());
                GufoImageServiceStatus::Failed
            }
            Err(Failure::Raised) => GufoImageServiceStatus::Raised,
        }
    }
}

/// Appends to the `Vec<u8>` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn append(context: *mut c_void, data: *const u8, len: usize) {
    gufo_ffi::guard((), || {
        // SAFETY: `gufo_image_service_launch` passes this context, and the
        // C++ side `len` readable bytes.
        let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
        if let (Some(out), Some(bytes)) = (out, bytes) {
            out.extend_from_slice(bytes);
        }
    });
}

/// A caller's model with every callback present, for one call.
struct ModelRef {
    context: *mut c_void,
    capabilities: unsafe extern "C" fn(*mut c_void, *mut GufoImageServiceCapabilities) -> bool,
    add_adapter: unsafe extern "C" fn(*mut c_void, usize, *mut GufoImageServiceAdapterInfo) -> bool,
    log: LogFn,
}

impl ModelRef {
    fn new(model: &GufoImageServiceModel) -> Option<Self> {
        Some(Self {
            context: model.context,
            capabilities: model.capabilities?,
            add_adapter: model.add_adapter?,
            log: model.log?,
        })
    }
}

#[allow(unsafe_code)]
impl Model for ModelRef {
    fn capabilities(&self) -> Result<Option<Capabilities>, Raised> {
        let mut out = GufoImageServiceCapabilities::default();
        // SAFETY: the caller's callback and context, valid during the call,
        // as `out` is.
        if !unsafe { (self.capabilities)(self.context, &raw mut out) } {
            return Err(Raised);
        }
        Ok(out.declared.then_some(Capabilities {
            edits: out.edits,
            transparent_background: out.transparent_background,
            guidance: out.guidance,
            image_to_image: out.image_to_image,
            inpainting: out.inpainting,
        }))
    }

    fn add_adapter(&self, index: usize) -> Result<AdapterInfo, Raised> {
        let mut out = GufoImageServiceAdapterInfo {
            format: GufoServeBytes::EMPTY,
            targets: 0,
            min_rank: 0,
            max_rank: 0,
        };
        // SAFETY: as above.
        if !unsafe { (self.add_adapter)(self.context, index, &raw mut out) } {
            return Err(Raised);
        }
        // SAFETY: the caller keeps the format until the next callback.
        let format = unsafe { out.format.get() }.unwrap_or_default().to_vec();
        let GufoImageServiceAdapterInfo { targets, min_rank, max_rank, .. } = out;
        Ok(AdapterInfo { format, targets, min_rank, max_rank })
    }

    fn log(&self, line: &[u8]) {
        // SAFETY: as above, with a range that outlives the call.
        unsafe { (self.log)(self.context, GufoServeBytes::new(line)) }
    }
}

/// A caller's job with every callback present, for one call.
struct JobRef {
    context: *mut c_void,
    cancelled: unsafe extern "C" fn(*mut c_void) -> c_int,
    run: RunFn,
    image: unsafe extern "C" fn(*mut c_void, u64, GufoServeBytes) -> bool,
    log: LogFn,
}

impl JobRef {
    fn new(job: &GufoImageServiceJob) -> Option<Self> {
        Some(Self {
            context: job.context,
            cancelled: job.cancelled?,
            run: job.run?,
            image: job.image?,
            log: job.log?,
        })
    }
}

#[allow(unsafe_code)]
impl Job for JobRef {
    fn cancelled(&self) -> Result<bool, Raised> {
        // SAFETY: the caller's callback and context, valid during the call.
        match unsafe { (self.cancelled)(self.context) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Raised),
        }
    }

    fn run(&self, seed: u64, prompt: Option<&[u8]>) -> Result<Rendered<'_>, Raised> {
        let mut out = GufoImageServiceRendered {
            width: 0,
            height: 0,
            rgba: std::ptr::null_mut(),
            rgba_len: 0,
            metrics: GufoImageServiceMetrics::default(),
        };
        let prompt = prompt.map_or(GufoServeBytes::EMPTY, GufoServeBytes::new);
        // SAFETY: as above, with `prompt` and `out` valid for the call.
        if !unsafe { (self.run)(self.context, seed, prompt, &raw mut out) } {
            return Err(Raised);
        }
        // SAFETY: the caller keeps the pixels, which nothing else touches,
        // until `image` takes their PNG or the call ends. The service reads
        // them no more once it has encoded them.
        let bytes = unsafe { output(out.rgba, out.rgba_len) }.unwrap_or_default();
        let metrics = Metrics {
            prompt_ms: out.metrics.prompt_ms,
            denoise_ms: out.metrics.denoise_ms,
            vae_ms: out.metrics.vae_ms,
            total_ms: out.metrics.total_ms,
            lora_ms: out.metrics.lora_ms,
            resident_weight_bytes: out.metrics.resident_weight_bytes,
            steps: out.metrics.steps,
            guidance_scale: out.metrics.has_guidance_scale.then_some(out.metrics.guidance_scale),
        };
        Ok(Rendered { image: Pixels { width: out.width, height: out.height, bytes }, metrics })
    }

    fn image(&self, seed: u64, png: &[u8]) -> Result<(), Raised> {
        // SAFETY: as above, with a range that outlives the call.
        if unsafe { (self.image)(self.context, seed, GufoServeBytes::new(png)) } {
            Ok(())
        } else {
            Err(Raised)
        }
    }

    fn log(&self, line: &[u8]) {
        // SAFETY: as above, with a range that outlives the call.
        unsafe { (self.log)(self.context, GufoServeBytes::new(line)) }
    }
}

// ---- Exports ----

/// Checks adapter names and defaults.
///
/// # Safety
/// `adapters` is null or valid with its ranges for the call; `write` is null
/// or accepts `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_check_adapters(
    adapters: *const GufoImageServiceAdapters,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> GufoImageServiceStatus {
    guard_or(GufoImageServiceStatus::Internal, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        let adapters = unsafe { adapters.as_ref()?.read() }?;
        Some(writer.status(adapters.check()))
    })
}

/// Applies the bounds of every image API to a request.
///
/// # Safety
/// As `gufo_image_service_check_adapters`, for `request`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_check_request(
    request: *const GufoImageServiceRequest,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> GufoImageServiceStatus {
    guard_or(GufoImageServiceStatus::Internal, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        let request = unsafe { request.as_ref()?.read() }?;
        Some(writer.status(check(&request)))
    })
}

/// Encodes an RGBA image as a PNG.
///
/// # Safety
/// As `gufo_image_service_check_adapters`, for `image`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_encode_png(
    image: *const GufoImageServicePixels,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> GufoImageServiceStatus {
    guard_or(GufoImageServiceStatus::Internal, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        let image = unsafe { pixels(image.as_ref()?) }?;
        Some(writer.status(encode_png(&image).map(|png| writer.put(&png))))
    })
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

/// Starts a service into `service`.
///
/// # Safety
/// `names` holds `name_count` ranges; `adapters` and `model` are null or
/// valid for the call; `service` is null or writable; `write` is null or
/// accepts `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_new(
    names: *const GufoServeBytes,
    name_count: usize,
    adapters: *const GufoImageServiceAdapters,
    model: *const GufoImageServiceModel,
    service: *mut *mut GufoImageService,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> GufoImageServiceStatus {
    guard_or(GufoImageServiceStatus::Internal, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        let (names, adapters, model, out) = unsafe {
            (
                served_names(names, name_count)?,
                adapters.as_ref()?.read()?,
                ModelRef::new(model.as_ref()?)?,
                service.as_mut()?,
            )
        };
        *out = std::ptr::null_mut();
        match Service::new(names, adapters, &model) {
            Ok(service) => {
                *out = try_box(GufoImageService { service });
                (!out.is_null()).then_some(GufoImageServiceStatus::Ok)
            }
            Err(failure) => Some(writer.status(Err(failure))),
        }
    })
}

gufo_ffi::export_free! {
    /// Frees a service from `gufo_image_service_new`. No request is running.
    gufo_image_service_free(GufoImageService)
}

/// Whether a request may ask for the model `name`.
///
/// # Safety
/// `service` is null or live, and `name` valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_serves(
    service: *const GufoImageService,
    name: GufoServeBytes,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let (service, name) = unsafe { (service.as_ref()?, name.get()?) };
        Some(service.service.names().serves(name))
    })
}

/// Requests that wait for the model or hold it.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_pending(service: *const GufoImageService) -> usize {
    // SAFETY: as the caller guarantees.
    guard_or(0, || Some(unsafe { service.as_ref() }?.service.pending()))
}

/// Writes the path and the display path of each adapter, one per call.
///
/// # Safety
/// `service` is null or live; `write` is null or accepts `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_listings(
    service: *const GufoImageService,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    guard_or(false, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        for listing in unsafe { service.as_ref() }?.service.listings() {
            writer.put(&listing.path);
            writer.put(&listing.display_path);
        }
        Some(true)
    })
}

/// Whether the model can do what `request` asks.
///
/// # Safety
/// `service` is null or live; the rest as
/// `gufo_image_service_check_request`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_check_capabilities(
    service: *const GufoImageService,
    request: *const GufoImageServiceRequest,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> GufoImageServiceStatus {
    guard_or(GufoImageServiceStatus::Internal, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        let (service, request) = unsafe { (service.as_ref()?, request.as_ref()?.read()?) };
        Some(writer.status(service.service.check(&request)))
    })
}

/// Waits for the model and runs `job` once.
///
/// # Safety
/// As `gufo_image_service_generate`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_run(
    service: *const GufoImageService,
    request: *const GufoImageServiceRequest,
    job: *const GufoImageServiceJob,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> GufoImageServiceStatus {
    guard_or(GufoImageServiceStatus::Internal, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        let (service, request, job) =
            unsafe { (service.as_ref()?, request.as_ref()?.read()?, JobRef::new(job.as_ref()?)?) };
        Some(writer.status(service.service.run(&request, request.seed, &job).map(drop)))
    })
}

/// Generates the images of a request.
///
/// # Safety
/// `service` is null or live. `request`, `request_id`, `mode` and `job` are
/// null or valid for the call, and the job's callbacks accept its context.
/// `write` is null or accepts `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_generate(
    service: *const GufoImageService,
    request: *const GufoImageServiceRequest,
    count: usize,
    request_id: GufoServeBytes,
    mode: GufoServeBytes,
    job: *const GufoImageServiceJob,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> GufoImageServiceStatus {
    guard_or(GufoImageServiceStatus::Internal, || {
        let writer = Writer { write: write?, context: write_ctx };
        // SAFETY: as the caller guarantees.
        let (service, request, job, label) = unsafe {
            (
                service.as_ref()?,
                request.as_ref()?.read()?,
                JobRef::new(job.as_ref()?)?,
                Label { request_id: request_id.get()?, mode: mode.get()? },
            )
        };
        Some(writer.status(service.service.generate(&request, count, label, &job)))
    })
}

/// Runs the launch of `gufo serve image`; true when it serves, else
/// `exit_code` holds the status.
///
/// # Safety
/// `host` and `launch` are null or valid with their ranges, callbacks and
/// contexts for the call; `exit_code` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_image_service_launch(
    host: *const GufoServeHost,
    launch: *const GufoImageServiceLaunch,
    exit_code: *mut i32,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let exit_code = unsafe { exit_code.as_mut() }?;
        *exit_code = Exit::RETHROW.0;
        // SAFETY: as above.
        let (host, options) = unsafe { (HostRef::from_ptr(host)?, launch.as_ref()?) };
        // SAFETY: as above.
        let config = unsafe {
            LaunchConfig { model: options.model.get()?, adapters: options.adapters.read()? }
        };
        let select_provider = options.select_provider?;
        let select = || {
            let mut text = Vec::new();
            let write_ctx = (&raw mut text).cast();
            // SAFETY: as above, with `text` valid for the call.
            match unsafe { select_provider(options.select_context, append, write_ctx) } {
                0 => Ok(text),
                1 => Err(SelectFailure::Invalid(text)),
                2 => Err(SelectFailure::Failed(text)),
                _ => Err(SelectFailure::Raised),
            }
        };
        match run_launch(&host, select, &config) {
            Ok(()) => Some(true),
            Err(exit) => {
                *exit_code = exit.0;
                None
            }
        }
    })
}
