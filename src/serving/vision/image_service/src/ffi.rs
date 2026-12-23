//! The C interface, `include/gufo/image_service.h`: a service behind an
//! opaque handle, and the caller's callbacks behind [`Model`].

use crate::Failure;
use crate::adapters::{Adapter, Adapters};
use crate::generate::Raised;
use crate::launch::{LaunchConfig, SelectFailure, launch as run_launch};
use crate::pixels::write_mask;
use crate::request::Lora;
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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoImageServiceLora {
    pub name: GufoServeBytes,
    pub scale: f32,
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
