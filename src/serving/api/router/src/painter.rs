//! The image model: its Rust service, and the C++ runner that holds the pixels
//! of a request.

use crate::app::Call;
use crate::ffi::{
    GUFO_API_IMAGE_DEVICE_LOST, GUFO_API_IMAGE_FAILED, GUFO_API_IMAGE_INVALID,
    GUFO_API_IMAGE_NO_GPU_MEMORY, GUFO_API_IMAGE_NOT_BASE64, GUFO_API_IMAGE_OK,
    GUFO_API_IMAGE_UNKNOWN, GUFO_API_LOG_INFO, GufoApiCancel, GufoApiImage, GufoApiImageAdapter,
    GufoApiImageLora, GufoApiImageMetrics, GufoApiImageOptions, GufoApiImageRunner, GufoApiPixels,
};
use crate::host::{Host, ask, view, visit_value};
use crate::memory::copy;
use gufo_http_server::{GufoHttpBytesSink, GufoHttpSliceView};
use gufo_image_request::{Api, Failure, GufoImageLora, GufoImageOptions, Loras, Outcome, Source};
use gufo_image_service::{
    Background, Job, Label, Lora, Metrics, Pixels, Raised, Rendered, Request, Service, check,
};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::hash::{BuildHasher, RandomState};

/// Seeds are exact in a JSON double.
const MAX_SEED: u64 = (1 << 53) - 1;

/// Why a request has no images, with the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    /// The decoder's refusal and its status, 400 or 404.
    Rejected(u16, Vec<u8>),
    Invalid(Vec<u8>),
    NoGpuMemory(Vec<u8>),
    /// To the request that ran into the loss and to every later one.
    DeviceLost,
    Failed(Vec<u8>),
    /// The runner raised something without a message.
    Unknown,
}

/// Answered like an exception that leaves a route.
pub fn unknown() -> crate::host::Raised {
    crate::host::Raised(b"unknown server error".to_vec())
}

fn no_memory() -> Fault {
    failed("std::bad_alloc")
}

fn failed(message: &str) -> Fault {
    Fault::Failed(message.as_bytes().to_vec())
}

impl From<gufo_image_service::Failure> for Fault {
    fn from(failure: gufo_image_service::Failure) -> Self {
        match failure {
            gufo_image_service::Failure::Invalid(message) => Self::Invalid(message),
            gufo_image_service::Failure::Failed(message) => failed(message),
            // The runner's own fault replaces this one.
            gufo_image_service::Failure::Raised => failed("unknown server error"),
        }
    }
}

/// Runs an image call; `Ok(false)` for inline text that is not base64.
fn call(run: impl FnOnce(GufoHttpBytesSink, *mut c_void) -> u32) -> Result<bool, Fault> {
    let mut status = GUFO_API_IMAGE_FAILED;
    let answer = ask(&mut |_: &GufoHttpSliceView| {}, |error, out| {
        status = run(error, out);
        match status {
            GUFO_API_IMAGE_OK => 1,
            GUFO_API_IMAGE_NOT_BASE64 => 0,
            _ => -1,
        }
    });
    answer.map_err(|crate::host::Raised(message)| match status {
        GUFO_API_IMAGE_INVALID => Fault::Invalid(message),
        GUFO_API_IMAGE_NO_GPU_MEMORY => Fault::NoGpuMemory(message),
        GUFO_API_IMAGE_DEVICE_LOST => Fault::DeviceLost,
        GUFO_API_IMAGE_UNKNOWN => Fault::Unknown,
        _ => Fault::Failed(message),
    })
}

/// The image model of the server.
#[derive(Clone, Copy)]
pub struct Painter<'a> {
    runner: &'a GufoApiImageRunner,
    pub service: &'a Service,
}

/// The images of a request; C++ holds their pixels.
struct Canvas<'a> {
    runner: &'a GufoApiImageRunner,
    handle: *mut GufoApiImage,
    references: Vec<GufoApiPixels>,
    init_image: Option<GufoApiPixels>,
    mask: Option<GufoApiPixels>,
}

// SAFETY (every call below): `Host::new` requires a valid table, and `handle`
// came from `image_new` and is freed once, by `drop`.
#[allow(unsafe_code)]
impl Drop for Canvas<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.runner.image_free {
            // SAFETY: see above.
            unsafe { free(self.handle) };
        }
    }
}

/// # Safety
/// `pixels` must come from the runner and stay unchanged for `'a`.
#[allow(unsafe_code)]
unsafe fn borrow<'a>(pixels: &GufoApiPixels) -> Pixels<&'a [u8]> {
    // SAFETY: api.h keeps the bytes with the image; the caller bounds `'a`.
    let bytes = unsafe { gufo_ffi::input(pixels.data.cast_const(), pixels.len) };
    Pixels { width: pixels.width, height: pixels.height, bytes: bytes.unwrap_or_default() }
}

/// A finished image.
pub struct Image {
    pub png: Vec<u8>,
    pub seed: u64,
    pub metrics: Metrics,
}

/// The values of a request that its reply repeats.
pub struct Asked {
    pub prompt: Vec<u8>,
    pub negative_prompt: Vec<u8>,
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub strength: f64,
    pub guidance_scale: Option<f32>,
    pub loras: Vec<(Vec<u8>, f32)>,
}

/// What the decoder asks and reports, kept with the first fault of a call.
struct Decoder<'a> {
    service: &'a Service,
    canvas: Canvas<'a>,
    prompt: Vec<u8>,
    negative_prompt: Vec<u8>,
    loras: Vec<GufoImageLora>,
    fault: Option<Fault>,
}

impl gufo_image_request::Host for Decoder<'_> {
    fn serves_model(&mut self, name: &[u8]) -> Outcome<bool> {
        Ok(self.service.names().serves(name))
    }

    #[allow(unsafe_code)]
    fn load_image(&mut self, source: Source, bytes: &[u8]) -> Outcome<Option<(i32, i32)>> {
        let mut pixels = GufoApiPixels { width: 0, height: 0, data: std::ptr::null_mut(), len: 0 };
        let canvas = &mut self.canvas;
        let loaded = call(|error, out| {
            canvas.runner.load.map_or(GUFO_API_IMAGE_FAILED, |load| {
                // SAFETY: the view and `pixels` are valid for the call.
                unsafe {
                    load(canvas.handle, source as i32, view(bytes), &raw mut pixels, error, out)
                }
            })
        });
        match loaded {
            Ok(false) => return Ok(None),
            Ok(true) => {}
            Err(fault) => {
                self.fault = Some(fault);
                return Err(Failure::Stopped);
            }
        }
        match source {
            Source::Upload => {
                canvas.references.try_reserve(1).map_err(|_| Failure::NoMemory)?;
                canvas.references.push(pixels);
            }
            Source::Inline => canvas.init_image = Some(pixels),
            Source::MaskUpload | Source::MaskInline => canvas.mask = Some(pixels),
        }
        Ok(Some((pixels.width, pixels.height)))
    }

    fn accept(&mut self, prompt: &[u8], negative: &[u8], loras: &[GufoImageLora]) -> Outcome<()> {
        self.prompt = copy(prompt).map_err(|_| Failure::NoMemory)?;
        self.negative_prompt = copy(negative).map_err(|_| Failure::NoMemory)?;
        self.loras.try_reserve_exact(loras.len()).map_err(|_| Failure::NoMemory)?;
        self.loras.extend_from_slice(loras);
        Ok(())
    }
}

/// The runner and the results of one request.
struct Work<'a> {
    host: &'a Host,
    canvas: &'a Canvas<'a>,
    cancel: GufoApiCancel,
    fault: RefCell<Option<Fault>>,
    metrics: Cell<Metrics>,
    images: RefCell<Vec<Image>>,
}

#[allow(unsafe_code)]
impl Job for Work<'_> {
    fn cancelled(&self) -> Result<bool, Raised> {
        // Before the client's check: the loss stops the server, and a request
        // that saw the stop is no longer answered.
        let runner = self.canvas.runner;
        // SAFETY: the table's context is valid for the call.
        if runner.lost.is_some_and(|lost| unsafe { lost(runner.context) }) {
            *self.fault.borrow_mut() = Some(Fault::DeviceLost);
            return Err(Raised);
        }
        Ok(self.cancel.cancelled.is_some_and(|ask| ask(self.cancel.context) != 0))
    }

    fn run(&self, seed: u64, prompt: Option<&[u8]>) -> Result<Rendered<'_>, Raised> {
        let runner = self.canvas.runner;
        let mut pixels = GufoApiPixels { width: 0, height: 0, data: std::ptr::null_mut(), len: 0 };
        let mut made = GufoApiImageMetrics::default();
        let ran = call(|error, out| {
            runner.run.map_or(GUFO_API_IMAGE_FAILED, |run| {
                // SAFETY: the views and the results are valid for the call.
                unsafe {
                    run(
                        runner.context,
                        self.canvas.handle,
                        seed,
                        view(prompt.unwrap_or_default()),
                        self.cancel,
                        &raw mut pixels,
                        &raw mut made,
                        error,
                        out,
                    )
                }
            })
        });
        if let Err(fault) = ran {
            *self.fault.borrow_mut() = Some(fault);
            return Err(Raised);
        }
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
        self.metrics.set(metrics);
        let bytes: &mut [u8] = if pixels.data.is_null() {
            &mut []
        } else {
            // SAFETY: api.h keeps the pixels until the next image runs. The
            // service drops this borrow before it asks for that one, and
            // nothing else refers to them.
            unsafe { std::slice::from_raw_parts_mut(pixels.data, pixels.len) }
        };
        Ok(Rendered {
            image: Pixels { width: pixels.width, height: pixels.height, bytes },
            metrics,
        })
    }

    fn image(&self, seed: u64, png: &[u8]) -> Result<(), Raised> {
        let metrics = self.metrics.get();
        let mut images = self.images.borrow_mut();
        let Ok(png) = copy(png) else {
            *self.fault.borrow_mut() = Some(no_memory());
            return Err(Raised);
        };
        images.push(Image { png, seed, metrics });
        Ok(())
    }

    fn log(&self, line: &[u8]) {
        self.host.log(GUFO_API_LOG_INFO, "image", line);
    }
}

#[allow(unsafe_code)]
impl<'a> Painter<'a> {
    /// `None` without an image model.
    ///
    /// # Safety
    /// The table's pointers and callbacks must be valid for `'a`.
    pub unsafe fn new(runner: &'a GufoApiImageRunner) -> Option<Self> {
        // SAFETY: the caller guarantees the service.
        let service = unsafe { runner.service.as_ref() }?.service();
        Some(Self { runner, service })
    }

    fn canvas(self) -> Result<Canvas<'a>, Fault> {
        // SAFETY: see `Canvas`.
        match self.runner.image_new.map(|new| unsafe { new() }) {
            Some(handle) if !handle.is_null() => Ok(Canvas {
                runner: self.runner,
                handle,
                references: Vec::new(),
                init_image: None,
                mask: None,
            }),
            _ => Err(no_memory()),
        }
    }

    /// Reads, checks and generates the images of a request. The memory of its
    /// own images is free again when this returns.
    pub fn paint(
        self,
        host: &Host,
        api: Api,
        mode: &str,
        request: &Call<'_>,
    ) -> Result<(Asked, Vec<Image>), Fault> {
        let mut decoder = Decoder {
            service: self.service,
            canvas: self.canvas()?,
            prompt: Vec::new(),
            negative_prompt: Vec::new(),
            loras: Vec::new(),
            fault: None,
        };
        let options = self.decode(api, request, &mut decoder)?;
        let Decoder { mut canvas, prompt, negative_prompt, loras, .. } = decoder;
        if options.mask_invert != 0
            && let Some(mask) = &canvas.mask
            && !mask.data.is_null()
        {
            // SAFETY: the mask belongs to `canvas`, which nothing else reads.
            let values = unsafe { std::slice::from_raw_parts_mut(mask.data, mask.len) };
            values.iter_mut().for_each(|value| *value = 255 - *value);
        }
        if options.init_from_upload != 0 {
            // Below full strength or with a mask, the first upload is the
            // start image; any further images stay references.
            // SAFETY: see `Canvas`.
            let moved = canvas
                .runner
                .start_from_upload
                .is_some_and(|start| unsafe { start(canvas.handle) });
            if !moved || canvas.references.is_empty() {
                return Err(failed("image decoder chose a missing upload"));
            }
            canvas.init_image = Some(canvas.references.remove(0));
        }
        let asked = Asked {
            prompt,
            negative_prompt,
            width: options.width,
            height: options.height,
            steps: if options.steps == 0 { self.runner.steps_default } else { options.steps },
            strength: options.strength,
            #[allow(clippy::cast_possible_truncation)]
            guidance_scale: (options.has_guidance != 0).then_some(options.guidance_scale as f32),
            loras: self.adapters(options.default_loras != 0, &loras)?,
        };
        let images = self.generate(host, mode, request, &canvas, &asked, &options)?;
        Ok((asked, images))
    }

    fn decode(
        self,
        api: Api,
        request: &Call<'_>,
        decoder: &mut Decoder<'_>,
    ) -> Result<GufoImageOptions, Fault> {
        let files = self.service.adapters();
        let names: Vec<&[u8]> = files.iter().map(|adapter| &adapter.name[..]).collect();
        // sdapi selects adapters by listing path, OpenAI by name.
        let listings = match api {
            Api::Txt2img | Api::Img2img => self.service.listings(),
            Api::Generation | Api::Edit => Vec::new(),
        };
        let paths: Vec<&[u8]> = listings.iter().map(|listing| &listing.path[..]).collect();
        // The defaults of `ext::ImageRequest`.
        let mut options =
            GufoImageOptions { width: 1024, height: 1024, strength: 1.0, ..Default::default() };
        let loras = Loras { names: &names, paths: &paths };
        let decoded = gufo_image_request::decode(
            api,
            request.content_type(),
            request.body,
            &loras,
            &mut options,
            decoder,
        );
        match decoded {
            Ok(()) => Ok(options),
            Err(Failure::Rejected(status, message)) => {
                Err(Fault::Rejected(if status == 404 { 404 } else { 400 }, message.into_owned()))
            }
            Err(Failure::NoMemory) => Err(no_memory()),
            Err(Failure::MultipartInternal) => {
                Err(failed("Rust multipart parser failed internally"))
            }
            Err(Failure::Stopped | Failure::Internal) => {
                Err(decoder.fault.take().unwrap_or_else(|| failed("image request decoder failed")))
            }
        }
    }

    /// Passes each registered adapter, in order, with its scale among the
    /// defaults and among those the model has applied.
    pub fn adapters_in_use(
        self,
        mut each: impl FnMut(&GufoApiImageAdapter, Option<f32>, Option<f32>),
    ) -> Result<(), crate::host::Raised> {
        let Some(adapters) = self.runner.adapters else { return Ok(()) };
        // SAFETY: api.h keeps the scales valid while the callback runs.
        let scale = |scale: *const f32| unsafe { scale.as_ref() }.copied();
        let mut visit = |adapter: &GufoApiImageAdapter| {
            each(adapter, scale(adapter.default_scale), scale(adapter.active_scale));
        };
        let sink = visit_value(&visit);
        // SAFETY: see `Canvas`; `sink` belongs to `visit`.
        ask(&mut visit, |error, out| unsafe { adapters(self.runner.context, sink, error, out) })?;
        Ok(())
    }

    /// The defaults, then what the request names.
    fn adapters(
        self,
        defaults: bool,
        named: &[GufoImageLora],
    ) -> Result<Vec<(Vec<u8>, f32)>, Fault> {
        let mut out = if defaults { self.service.default_adapters().to_vec() } else { Vec::new() };
        out.try_reserve_exact(named.len()).map_err(|_| no_memory())?;
        let files = self.service.adapters();
        #[allow(clippy::cast_possible_truncation)]
        out.extend(named.iter().filter_map(|lora| {
            files.get(lora.index).map(|adapter| (adapter.name.clone(), lora.scale as f32))
        }));
        Ok(out)
    }

    fn generate(
        self,
        host: &Host,
        mode: &str,
        call_: &Call<'_>,
        canvas: &Canvas<'_>,
        asked: &Asked,
        options: &GufoImageOptions,
    ) -> Result<Vec<Image>, Fault> {
        let mut loras = Vec::new();
        loras.try_reserve_exact(asked.loras.len()).map_err(|_| no_memory())?;
        loras.extend(
            asked
                .loras
                .iter()
                .map(|(name, scale)| GufoApiImageLora { name: view(name), scale: *scale }),
        );
        let values = GufoApiImageOptions {
            prompt: view(&asked.prompt),
            negative_prompt: view(&asked.negative_prompt),
            width: asked.width,
            height: asked.height,
            steps: asked.steps,
            background: u32::from(options.background),
            strength: asked.strength,
            has_guidance: asked.guidance_scale.is_some(),
            guidance_scale: asked.guidance_scale.unwrap_or_default(),
            loras: loras.as_ptr(),
            loras_len: loras.len(),
        };
        let runner = self.runner;
        call(|error, out| {
            // SAFETY: `values` and what it points to are valid for the call.
            runner.set.map_or(GUFO_API_IMAGE_FAILED, |set| unsafe {
                set(canvas.handle, &raw const values, error, out)
            })
        })?;
        let seed = if options.random_seed == 0 {
            options.seed
        } else {
            // Keyed by the operating system, and different for each value.
            RandomState::new().hash_one(0) & MAX_SEED
        };
        // SAFETY: C++ keeps the pixels with `canvas` and does not change them.
        let borrow = |pixels: &GufoApiPixels| unsafe { borrow(pixels) };
        let request = Request {
            prompt: &asked.prompt,
            negative_prompt: &asked.negative_prompt,
            width: asked.width,
            height: asked.height,
            steps: asked.steps,
            seed,
            background: match options.background {
                1 => Background::Opaque,
                2 => Background::Transparent,
                _ => Background::Auto,
            },
            strength: asked.strength,
            guidance_scale: asked.guidance_scale,
            images: canvas.references.iter().map(borrow).collect(),
            init_image: canvas.init_image.as_ref().map(borrow),
            mask: canvas.mask.as_ref().map(borrow),
            loras: asked.loras.iter().map(|(name, scale)| Lora { name, scale: *scale }).collect(),
        };
        check(&request)?;
        self.service.check(&request)?;
        call(|error, out| {
            // SAFETY: the image is valid, and only read.
            runner.validate.map_or(GUFO_API_IMAGE_FAILED, |validate| unsafe {
                validate(runner.context, canvas.handle, error, out)
            })
        })?;
        let work = Work {
            host,
            canvas,
            cancel: call_.cancel,
            fault: RefCell::new(None),
            metrics: Cell::new(Metrics::default()),
            images: RefCell::new(Vec::new()),
        };
        let label = Label { request_id: call_.id.as_bytes(), mode: mode.as_bytes() };
        let outcome = self.service.generate(&request, options.count, label, &work);
        match (outcome, work.fault.into_inner()) {
            (Ok(()), _) => Ok(work.images.into_inner()),
            (Err(_), Some(fault)) => Err(fault),
            (Err(failure), None) => Err(failure.into()),
        }
    }
}
