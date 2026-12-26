//! The model that C++ loaded and the images it holds for a request: the only
//! place that calls a `GufoImageModel`.

use crate::adapters::{Adapter, Schedule};
use crate::ffi::{
    GUFO_IMAGE_CANCELLED, GUFO_IMAGE_DEVICE_LOST, GUFO_IMAGE_INVALID, GUFO_IMAGE_NO_GPU_MEMORY,
    GUFO_IMAGE_NOT_BASE64, GUFO_IMAGE_OK, GUFO_IMAGE_UNKNOWN, GufoImage, GufoImageAdapter,
    GufoImageAdapterInfo, GufoImageCancel, GufoImageHost, GufoImageLora, GufoImageMetrics,
    GufoImageModel, GufoImageOptions, GufoImagePixels, LogFn,
};
use crate::generate::{Metrics, Rendered};
use crate::launch::{ImageHost, LaunchConfig, start};
use crate::pixels::Pixels;
use crate::request::{Background, Request};
use crate::service::{AdapterInfo, Capabilities, Model, Service};
use crate::{Failure, failed};
use gufo_ffi::{guard, input};
use gufo_image_request::Source;
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn, written};
use std::ffi::{c_int, c_void};
use std::mem::MaybeUninit;

const NO_PIXELS: GufoImagePixels =
    GufoImagePixels { width: 0, height: 0, data: std::ptr::null_mut(), len: 0 };

/// Runs a callback that returns a `GufoImageStatus`; false for text that is
/// not base64.
fn called(call: impl FnOnce(GufoServeWriteFn, *mut c_void) -> c_int) -> Result<bool, Failure> {
    let (status, reason) = written(call);
    outcome(status, reason)
}

fn outcome(status: c_int, reason: Vec<u8>) -> Result<bool, Failure> {
    match status {
        GUFO_IMAGE_OK => Ok(true),
        GUFO_IMAGE_NOT_BASE64 => Ok(false),
        GUFO_IMAGE_INVALID => Err(Failure::Invalid(reason)),
        GUFO_IMAGE_NO_GPU_MEMORY => Err(Failure::NoGpuMemory(reason)),
        GUFO_IMAGE_DEVICE_LOST => Err(Failure::DeviceLost),
        GUFO_IMAGE_UNKNOWN => Err(Failure::Unknown),
        GUFO_IMAGE_CANCELLED => Err(Failure::Cancelled),
        _ => Err(Failure::Failed(reason)),
    }
}

/// A model with callbacks that are valid while this lives, on any thread.
pub(crate) struct ImageModel {
    model: GufoImageModel,
    log: LogFn,
}

// SAFETY: `GufoImageHost::open` requires callbacks usable from any thread.
#[allow(unsafe_code)]
unsafe impl Send for ImageModel {}
// SAFETY: as above; only `run` must not overlap, which the service's gate
// ensures.
#[allow(unsafe_code)]
unsafe impl Sync for ImageModel {}

#[allow(unsafe_code)]
impl ImageModel {
    fn lost(&self) -> bool {
        // SAFETY: the callbacks and their context are valid; so for every
        // call in this module.
        unsafe { (self.model.lost)(self.model.context) }
    }
}

#[allow(unsafe_code)]
impl Model for ImageModel {
    fn capabilities(&self) -> Option<Capabilities> {
        let model = &self.model;
        model.declared.then_some(Capabilities {
            edits: model.edits,
            transparent_background: model.transparent_background,
            guidance: model.guidance,
            image_to_image: model.image_to_image,
            inpainting: model.inpainting,
        })
    }

    fn add_adapter(
        &self,
        adapter: &Adapter,
        schedule: Option<&Schedule>,
    ) -> Result<AdapterInfo, Failure> {
        let mut info = GufoImageAdapterInfo {
            format: GufoServeBytes::EMPTY,
            targets: 0,
            min_rank: 0,
            max_rank: 0,
        };
        let sigmas = schedule.map_or(&[][..], |schedule| &schedule.sigmas);
        let adapter = GufoImageAdapter {
            name: GufoServeBytes::new(&adapter.name),
            path: GufoServeBytes::new(&adapter.path),
            sigmas: sigmas.as_ptr(),
            sigmas_len: sigmas.len(),
            shift: schedule.is_some_and(|schedule| schedule.shift),
        };
        // SAFETY: as above, with ranges and an `info` valid for the call.
        called(|write, out| unsafe {
            (self.model.add_adapter)(
                self.model.context,
                &raw const adapter,
                &raw mut info,
                write,
                out,
            )
        })?;
        // SAFETY: the format is valid until the next callback.
        let format = unsafe { info.format.get() }.unwrap_or_default().to_vec();
        let GufoImageAdapterInfo { targets, min_rank, max_rank, .. } = info;
        Ok(AdapterInfo { format, targets, min_rank, max_rank })
    }

    fn log(&self, line: &[u8]) {
        // SAFETY: as above, with a range that outlives the call.
        unsafe { (self.log)(GufoServeBytes::new(line)) }
    }
}

/// The C++ side of a launch, valid during it.
#[allow(unsafe_code)]
impl ImageHost for &GufoImageHost {
    type Model = ImageModel;

    fn select_provider(&self) -> Result<Vec<u8>, Failure> {
        // SAFETY: who holds the host vouches for its callbacks.
        let (status, text) =
            written(|write, out| unsafe { (self.select_provider)(self.context, write, out) });
        if status == GUFO_IMAGE_OK { Ok(text) } else { outcome(status, text).map(|_| Vec::new()) }
    }

    fn open_model(&self) -> Result<ImageModel, Failure> {
        let mut model = MaybeUninit::uninit();
        // SAFETY: as above; the callback fills `model` when it succeeds.
        called(|write, out| unsafe {
            (self.open_model)(self.context, model.as_mut_ptr(), write, out)
        })?;
        // SAFETY: as above.
        Ok(ImageModel { model: unsafe { model.assume_init() }, log: self.log })
    }
}

/// The service and the model behind it, which C++ unloads later.
pub struct GufoImageService {
    service: Service,
    model: ImageModel,
    steps_default: i32,
}

impl GufoImageService {
    pub(crate) fn new(service: Service, model: ImageModel, steps_default: i32) -> Self {
        Self { service, model, steps_default }
    }

    /// Opens the model and starts the service without a launch.
    ///
    /// # Safety
    /// The callbacks of `host` are valid for the call, those of its model
    /// until the service is dropped, on any thread.
    #[allow(unsafe_code)]
    pub unsafe fn open(host: &GufoImageHost, config: LaunchConfig<'_>) -> Result<Self, Failure> {
        let steps_default = config.steps_default;
        let (service, model) = start(&host, config.names, config.adapters)?;
        Ok(Self::new(service, model, steps_default))
    }

    pub fn service(&self) -> &Service {
        &self.service
    }

    /// The steps of a request that names none; 0 leaves them to the model.
    pub fn steps_default(&self) -> i32 {
        self.steps_default
    }

    pub fn device_lost(&self) -> bool {
        self.model.lost()
    }

    /// The adapters of the last image, with their scales.
    #[allow(unsafe_code)]
    pub fn active_adapters(&self) -> Result<Vec<(Vec<u8>, f32)>, Failure> {
        unsafe extern "C" fn push(out: *mut c_void, lora: *const GufoImageLora) {
            guard((), || {
                // SAFETY: `out` is the vector below, and the adapter and its
                // name are valid for the call.
                unsafe {
                    let (Some(out), Some(lora)) =
                        (out.cast::<Vec<(Vec<u8>, f32)>>().as_mut(), lora.as_ref())
                    else {
                        return;
                    };
                    out.push((lora.name.get().unwrap_or_default().to_vec(), lora.scale));
                }
            });
        }
        let mut active = Vec::new();
        let model = &self.model.model;
        // SAFETY: `push` matches `active`, which outlives the call.
        called(|write, out| unsafe {
            (model.active_loras)(model.context, push, (&raw mut active).cast(), write, out)
        })?;
        Ok(active)
    }

    /// The images of a new request.
    #[allow(unsafe_code)]
    pub fn canvas(&self) -> Result<Canvas<'_>, Failure> {
        // SAFETY: as for `ImageModel::lost`.
        let handle = unsafe { (self.model.model.image_new)() };
        if handle.is_null() {
            return failed("std::bad_alloc");
        }
        Ok(Canvas {
            model: &self.model,
            handle,
            references: Vec::new(),
            init_image: None,
            mask: None,
            start_from_upload: false,
        })
    }
}

/// The images of a request; C++ holds their pixels until this is dropped.
pub struct Canvas<'a> {
    model: &'a ImageModel,
    /// From `image_new`, freed once by `drop`.
    handle: *mut GufoImage,
    references: Vec<GufoImagePixels>,
    init_image: Option<GufoImagePixels>,
    mask: Option<GufoImagePixels>,
    /// `init_image` was the first upload; C++ learns of it from `prepare`.
    start_from_upload: bool,
}

#[allow(unsafe_code)]
impl Drop for Canvas<'_> {
    fn drop(&mut self) {
        // SAFETY: nothing uses the handle after this.
        unsafe { (self.model.model.image_free)(self.handle) };
    }
}

#[allow(unsafe_code)]
impl Canvas<'_> {
    /// Decodes and keeps an image; its size, or `None` for inline text that is
    /// not base64.
    pub fn load(&mut self, source: Source, bytes: &[u8]) -> Result<Option<(i32, i32)>, Failure> {
        let mut pixels = NO_PIXELS;
        let bytes = GufoServeBytes::new(bytes);
        // SAFETY: the range and `pixels` are valid for the call.
        let loaded = called(|write, out| unsafe {
            (self.model.model.load)(self.handle, source as i32, bytes, &raw mut pixels, write, out)
        })?;
        if !loaded {
            return Ok(None);
        }
        match source {
            Source::Upload => {
                if self.references.try_reserve(1).is_err() {
                    return failed("std::bad_alloc");
                }
                self.references.push(pixels);
            }
            Source::Inline => self.init_image = Some(pixels),
            Source::MaskUpload | Source::MaskInline => self.mask = Some(pixels),
        }
        Ok(Some((pixels.width, pixels.height)))
    }

    /// Repaints what the mask kept, and keeps what it repainted.
    pub fn invert_mask(&mut self) {
        if let Some(mask) = self.mask.filter(|mask| !mask.data.is_null()) {
            // SAFETY: the mask belongs to this canvas, borrowed mutably here.
            let values = unsafe { std::slice::from_raw_parts_mut(mask.data, mask.len) };
            values.iter_mut().for_each(|value| *value = 255 - *value);
        }
    }

    /// Makes the first upload the start image; the others stay references.
    pub fn start_from_upload(&mut self) -> Result<(), Failure> {
        if self.references.is_empty() {
            return failed("image decoder chose a missing upload");
        }
        self.init_image = Some(self.references.remove(0));
        self.start_from_upload = true;
        Ok(())
    }

    fn view(&self, pixels: &GufoImagePixels) -> Pixels<&[u8]> {
        // SAFETY: C++ keeps the bytes with the canvas, and only `invert_mask`,
        // which borrows it mutably, changes them.
        let bytes = unsafe { input(pixels.data.cast_const(), pixels.len) };
        Pixels { width: pixels.width, height: pixels.height, bytes: bytes.unwrap_or_default() }
    }

    pub fn references(&self) -> Vec<Pixels<&[u8]>> {
        self.references.iter().map(|pixels| self.view(pixels)).collect()
    }

    pub fn init_image(&self) -> Option<Pixels<&[u8]>> {
        self.init_image.as_ref().map(|pixels| self.view(pixels))
    }

    pub fn mask(&self) -> Option<Pixels<&[u8]>> {
        self.mask.as_ref().map(|pixels| self.view(pixels))
    }

    /// Hands the values of `request`, whose images are this canvas, to the
    /// runner, which may refuse them. Called once.
    pub fn prepare(&self, request: &Request<'_>) -> Result<(), Failure> {
        let mut loras = Vec::new();
        if loras.try_reserve_exact(request.loras.len()).is_err() {
            return failed("std::bad_alloc");
        }
        loras.extend(
            request.loras.iter().map(|lora| GufoImageLora {
                name: GufoServeBytes::new(lora.name),
                scale: lora.scale,
            }),
        );
        let options = GufoImageOptions {
            prompt: GufoServeBytes::new(request.prompt),
            negative_prompt: GufoServeBytes::new(request.negative_prompt),
            width: request.width,
            height: request.height,
            steps: request.steps,
            background: match request.background {
                Background::Auto => 0,
                Background::Opaque => 1,
                Background::Transparent => 2,
            },
            strength: request.strength,
            has_guidance: request.guidance_scale.is_some(),
            guidance_scale: request.guidance_scale.unwrap_or_default(),
            start_from_upload: self.start_from_upload,
            loras: loras.as_ptr(),
            loras_len: loras.len(),
        };
        let model = &self.model.model;
        // SAFETY: `options` and what it points to are valid for the call.
        called(|write, out| unsafe {
            (model.prepare)(model.context, self.handle, &raw const options, write, out)
        })?;
        Ok(())
    }

    /// Whether the client left; an error once the device is lost.
    pub fn cancelled(&self, cancel: GufoImageCancel) -> Result<bool, Failure> {
        // Before the client's check: the loss stops the server, and a request
        // that saw the stop is no longer answered.
        if self.model.lost() {
            return Err(Failure::DeviceLost);
        }
        Ok(cancel.cancelled.is_some_and(|ask| ask(cancel.context) != 0))
    }

    /// Makes one image, with `prompt` in place of the request's when given.
    /// The caller drops the last image before it asks for another.
    pub fn run(
        &self,
        seed: u64,
        prompt: Option<&[u8]>,
        cancel: GufoImageCancel,
    ) -> Result<Rendered<'_>, Failure> {
        let mut pixels = NO_PIXELS;
        let mut made = GufoImageMetrics::default();
        let model = &self.model.model;
        let prompt = GufoServeBytes::new(prompt.unwrap_or_default());
        // SAFETY: the range and the results are valid for the call.
        called(|write, out| unsafe {
            (model.run)(
                model.context,
                self.handle,
                seed,
                prompt,
                cancel,
                &raw mut pixels,
                &raw mut made,
                write,
                out,
            )
        })?;
        let bytes: &mut [u8] = if pixels.data.is_null() {
            &mut []
        } else {
            // SAFETY: the pixels stay until the next image runs, and nothing
            // else refers to them.
            unsafe { std::slice::from_raw_parts_mut(pixels.data, pixels.len) }
        };
        let metrics = Metrics {
            prompt_ms: made.prompt_ms,
            denoise_ms: made.denoise_ms,
            vae_ms: made.vae_ms,
            total_ms: made.total_ms,
            lora_ms: made.lora_ms,
            resident_weight_bytes: made.resident_weight_bytes,
            steps: made.steps,
            guidance_scale: made.has_guidance.then_some(made.guidance_scale),
        };
        Ok(Rendered {
            image: Pixels { width: pixels.width, height: pixels.height, bytes },
            metrics,
        })
    }
}
