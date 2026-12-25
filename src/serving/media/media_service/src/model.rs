//! The loaded model, which C++ keeps, and the requests it checked.

use crate::audio::{AudioResult, AudioRunner};
use crate::ffi::{
    GUFO_MEDIA_AUDIO_GENERATION, GUFO_MEDIA_BOOLEAN, GUFO_MEDIA_FRAME_POSTPROCESS,
    GUFO_MEDIA_INTEGER, GUFO_MEDIA_NUMBER, GUFO_MEDIA_OBJECT_GENERATION, GUFO_MEDIA_PATH,
    GUFO_MEDIA_REQUIRED, GUFO_MEDIA_STRING, GUFO_MEDIA_UNSUPPORTED, GufoMediaAudio,
    GufoMediaAudioRequest, GufoMediaAudioResult, GufoMediaControl, GufoMediaFacts, GufoMediaFrame,
    GufoMediaImage, GufoMediaModel, GufoMediaObjectRequest, GufoMediaObjectResult, GufoMediaOption,
    GufoMediaRefuseFn, GufoMediaSamples, GufoMediaWork, checked,
};
use crate::frames::{Frame, FrameRunner, Scheduled};
use crate::jobs::Running;
use crate::object::{ObjectResult, ObjectRunner};
use crate::wav::Samples;
use crate::work::{Stop, frame_bytes};
use gufo_ffi::{guard, guard_or, input};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn, NO_MEMORY, copy, written};
use std::borrow::Cow;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

/// What a media model does; a server has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Capability {
    AudioGeneration,
    FramePostprocess,
    ObjectGeneration,
}

impl Capability {
    /// Of a `GufoMediaCapability`.
    pub(crate) fn of(value: u32) -> Option<Self> {
        match value {
            GUFO_MEDIA_AUDIO_GENERATION => Some(Self::AudioGeneration),
            GUFO_MEDIA_FRAME_POSTPROCESS => Some(Self::FramePostprocess),
            GUFO_MEDIA_OBJECT_GENERATION => Some(Self::ObjectGeneration),
            _ => None,
        }
    }

    /// As metadata and the log spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::AudioGeneration => "audio_generation",
            Self::FramePostprocess => "frame_postprocess",
            Self::ObjectGeneration => "object_generation",
        }
    }
}

impl Capability {
    /// Of `gufo serve`.
    pub fn subcommand(self) -> &'static str {
        match self {
            Self::AudioGeneration => "audio-generation",
            Self::FramePostprocess => "frame-postprocess",
            Self::ObjectGeneration => "object-generation",
        }
    }
}

/// Whether a model takes a field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Support {
    Unsupported,
    Optional,
    Required,
}

impl Support {
    fn of(value: u32) -> Self {
        match value {
            GUFO_MEDIA_UNSUPPORTED => Self::Unsupported,
            GUFO_MEDIA_REQUIRED => Self::Required,
            _ => Self::Optional,
        }
    }
}

/// The type of a request option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionKind {
    Boolean,
    Integer,
    Number,
    String,
    /// No model may declare it.
    Path,
}

/// The value of a request option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OptionValue<'a> {
    Boolean(bool),
    Integer(i64),
    Number(f64),
    String(&'a str),
}

/// What the model is and accepts; `media_service.h` describes the fields.
#[derive(Debug)]
pub struct Facts {
    pub capability: Capability,
    pub(crate) model_id: Vec<u8>,
    /// The `gufo` object of `/v1/models`.
    pub description: Vec<u8>,
    pub prompt: Support,
    pub image: Support,
    pub video: Support,
    pub reference_audio: Support,
    pub seed: bool,
    pub steps: bool,
    pub guidance: bool,
    pub formats: Vec<Vec<u8>>,
    pub options: Vec<(Vec<u8>, OptionKind)>,
    pub interpolate: bool,
    pub factors: Vec<i32>,
    pub max_width: i32,
    pub max_height: i32,
    pub(crate) max_times: i32,
    pub(crate) sample_rate: u32,
    pub(crate) channels: u32,
    pub(crate) plan_only: bool,
    pub(crate) score_output: bool,
    pub(crate) exact_duration: bool,
    pub(crate) video_fps: f64,
    pub(crate) video_size: (i32, i32),
}

impl Facts {
    /// `None` for facts outside the contract.
    ///
    /// # Safety
    /// The ranges of `facts` are as `gufo_ffi::input` requires.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn read(facts: &GufoMediaFacts) -> Option<Self> {
        // SAFETY: as the caller guarantees; so for every range below.
        let text = |text: &GufoServeBytes| unsafe { text.get() }.map(<[u8]>::to_vec);
        let option = |option: &GufoMediaOption| {
            let kind = match option.kind {
                GUFO_MEDIA_BOOLEAN => OptionKind::Boolean,
                GUFO_MEDIA_INTEGER => OptionKind::Integer,
                GUFO_MEDIA_NUMBER => OptionKind::Number,
                GUFO_MEDIA_STRING => OptionKind::String,
                GUFO_MEDIA_PATH => OptionKind::Path,
                _ => return None,
            };
            Some((text(&option.name)?, kind))
        };
        // SAFETY: as above.
        let (formats, options, factors) = unsafe {
            (
                input(facts.formats, facts.formats_len)?,
                input(facts.options, facts.options_len)?,
                input(facts.factors, facts.factors_len)?,
            )
        };
        Some(Self {
            capability: Capability::of(facts.capability)?,
            model_id: text(&facts.model_id)?,
            description: text(&facts.description)?,
            prompt: Support::of(facts.prompt),
            image: Support::of(facts.image),
            video: Support::of(facts.video),
            reference_audio: Support::of(facts.reference_audio),
            seed: facts.seed,
            steps: facts.steps,
            guidance: facts.guidance,
            formats: formats.iter().map(text).collect::<Option<_>>()?,
            options: options.iter().map(option).collect::<Option<_>>()?,
            interpolate: facts.interpolate,
            factors: factors.to_vec(),
            max_width: facts.max_width,
            max_height: facts.max_height,
            max_times: facts.max_times,
            sample_rate: facts.sample_rate,
            channels: facts.channels,
            plan_only: facts.plan_only,
            score_output: facts.score_output,
            exact_duration: facts.exact_duration,
            video_fps: facts.video_fps,
            video_size: (facts.video_max_width, facts.video_max_height),
        })
    }
}

/// An answer to a request before it became a job.
#[derive(Debug, PartialEq, Eq)]
pub struct Refused {
    pub status: u16,
    /// The offending field, or empty.
    pub param: Vec<u8>,
    pub message: Vec<u8>,
    pub code: Cow<'static, str>,
}

impl Refused {
    pub(crate) fn new(status: u16, message: impl Into<Vec<u8>>, code: &'static str) -> Self {
        Self { status, param: Vec::new(), message: message.into(), code: code.into() }
    }

    pub(crate) fn internal(message: impl Into<Vec<u8>>) -> Self {
        Self::new(500, message, "media_failed")
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn refuse(
    out: *mut c_void,
    status: c_int,
    param: GufoServeBytes,
    message: GufoServeBytes,
    code: GufoServeBytes,
) {
    guard((), || {
        // SAFETY: `Model::work` pairs this function with an option, and the
        // callback passes readable texts.
        let (out, param, message, code) = unsafe {
            (
                &mut *out.cast::<Option<Refused>>(),
                param.get().unwrap_or_default(),
                message.get().unwrap_or_default(),
                code.str_lossy().unwrap_or_default(),
            )
        };
        let refused = || -> Result<Refused, Vec<u8>> {
            Ok(Refused {
                status: u16::try_from(status).unwrap_or(500),
                param: copy(param)?,
                message: copy(message)?,
                code: Cow::Owned(code.into_owned()),
            })
        };
        *out = Some(refused().unwrap_or_else(Refused::internal));
    });
}

/// Set by the owner of a call: whether to stop, and where progress goes.
pub struct Control<'a> {
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
    pub job: Option<&'a Running<'a>>,
}

#[allow(unsafe_code)]
unsafe extern "C" fn cancelled(control: *const c_void) -> bool {
    // A broken signal stops the job.
    guard_or(true, || {
        // SAFETY: the pointer is `Control::view`'s, which outlives its use.
        let control = unsafe { control.cast::<Control<'_>>().as_ref() }?;
        Some((control.cancelled)())
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn progress(
    control: *const c_void,
    phase: GufoServeBytes,
    completed: u64,
    total: u64,
) -> bool {
    guard_or(false, || {
        // SAFETY: as in `cancelled`, with a readable phase.
        let (control, phase) = unsafe { (control.cast::<Control<'_>>().as_ref()?, phase.get()?) };
        Some(control.job?.progress(phase, completed, total))
    })
}

impl Control<'_> {
    pub fn view(&self) -> GufoMediaControl {
        GufoMediaControl { job: (&raw const *self).cast(), cancelled, progress }
    }
}

/// The model's callbacks. What they made keeps them alive.
pub struct Model(GufoMediaModel);

// SAFETY: media_service.h makes the callbacks callable from any thread.
#[allow(unsafe_code)]
unsafe impl Send for Model {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Model {}

/// A decoded image.
pub struct Image {
    pub width: i32,
    pub height: i32,
    raw: *mut GufoMediaImage,
    model: Arc<Model>,
}

impl Drop for Image {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `decode_image` made it, and it is freed once.
        unsafe { (self.model.0.image_free)(self.raw) }
    }
}

/// Decoded audio.
pub struct Audio {
    raw: *mut GufoMediaAudio,
    model: Arc<Model>,
}

impl Drop for Audio {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: `decode_audio` made it, and it is freed once.
        unsafe { (self.model.0.audio_free)(self.raw) }
    }
}

/// A request for audio, without its video.
#[derive(Default)]
pub struct AudioRequest<'a> {
    /// Else sound effects.
    pub music: bool,
    pub prompt: &'a [u8],
    pub negative_prompt: &'a [u8],
    pub lyrics: &'a [u8],
    pub language: Option<&'a [u8]>,
    pub bpm: Option<f64>,
    pub key: Option<&'a [u8]>,
    pub beats_per_bar: Option<i32>,
    pub duration: Option<f64>,
    pub score: &'a [u8],
    pub score_format: &'a [u8],
    pub plan_only: bool,
    pub guidance: Option<f32>,
    pub steps: Option<i32>,
    pub seed: Option<u64>,
    pub image: Option<Image>,
    pub reference_audio: Option<Audio>,
    pub options: &'a [(&'a str, OptionValue<'a>)],
}

/// A request for a 3D object.
#[derive(Default)]
pub struct ObjectRequest<'a> {
    pub prompt: &'a [u8],
    pub image: Option<Image>,
    pub seed: Option<u64>,
    pub steps: Option<i32>,
    pub guidance: Option<f32>,
    pub format: &'a [u8],
    pub options: &'a [(&'a str, OptionValue<'a>)],
}

fn pointer<T>(value: Option<&T>) -> *const T {
    value.map_or(std::ptr::null(), std::ptr::from_ref)
}

fn views(options: &[(&str, OptionValue<'_>)]) -> Result<Vec<GufoMediaOption>, Refused> {
    let mut views = Vec::new();
    views.try_reserve_exact(options.len()).map_err(|_| Refused::internal(NO_MEMORY))?;
    views.extend(options.iter().map(|(name, value)| {
        let mut option = GufoMediaOption {
            name: GufoServeBytes::new(name.as_bytes()),
            kind: GUFO_MEDIA_BOOLEAN,
            boolean: false,
            integer: 0,
            number: 0.0,
            text: GufoServeBytes::EMPTY,
        };
        match value {
            OptionValue::Boolean(value) => option.boolean = *value,
            OptionValue::Integer(value) => {
                (option.kind, option.integer) = (GUFO_MEDIA_INTEGER, *value);
            }
            OptionValue::Number(value) => {
                (option.kind, option.number) = (GUFO_MEDIA_NUMBER, *value);
            }
            OptionValue::String(value) => {
                option.kind = GUFO_MEDIA_STRING;
                option.text = GufoServeBytes::new(value.as_bytes());
            }
        }
        option
    }));
    Ok(views)
}

#[allow(unsafe_code)]
impl Model {
    /// # Safety
    /// The callbacks of `table` stay valid while this value or anything it
    /// made lives.
    pub unsafe fn new(table: GufoMediaModel) -> Self {
        Self(table)
    }

    pub fn device_lost(&self) -> bool {
        // SAFETY: `new`'s caller keeps the callbacks valid; so for every call
        // below.
        unsafe { (self.0.device_lost)(self.0.context) }
    }

    /// Decodes an image, or says why it cannot.
    pub fn decode_image(self: &Arc<Self>, bytes: &[u8]) -> Result<Image, Vec<u8>> {
        let (mut width, mut height) = (0, 0);
        // SAFETY: as above, with a readable range and writable sizes.
        let (raw, reason) = written(|write, context| unsafe {
            let bytes = GufoServeBytes::new(bytes);
            (self.0.decode_image)(bytes, &raw mut width, &raw mut height, write, context)
        });
        if raw.is_null() {
            return Err(reason);
        }
        Ok(Image { width, height, raw, model: Arc::clone(self) })
    }

    /// Decodes audio, or says why it cannot.
    pub fn decode_audio(self: &Arc<Self>, bytes: &[u8]) -> Result<Audio, Vec<u8>> {
        // SAFETY: as above, with a readable range.
        let (raw, reason) = written(|write, context| unsafe {
            (self.0.decode_audio)(GufoServeBytes::new(bytes), write, context)
        });
        if raw.is_null() {
            return Err(reason);
        }
        Ok(Audio { raw, model: Arc::clone(self) })
    }

    fn work<'c>(
        self: &Arc<Self>,
        make: impl FnOnce(GufoMediaRefuseFn, *mut c_void) -> *mut GufoMediaWork,
    ) -> Result<Work<'c>, Refused> {
        let mut refused: Option<Refused> = None;
        let raw = make(refuse, (&raw mut refused).cast());
        if raw.is_null() {
            return Err(refused.unwrap_or_else(|| Refused::internal("the media model failed")));
        }
        Ok(Work { raw, model: Arc::clone(self), control: None })
    }

    /// Checks a request; `has_video` when the job decodes one.
    pub fn audio(
        self: &Arc<Self>,
        request: &AudioRequest<'_>,
        has_video: bool,
    ) -> Result<AudioWork<'static>, Refused> {
        let options = views(request.options)?;
        let language = request.language.map(GufoServeBytes::new);
        let key = request.key.map(GufoServeBytes::new);
        let view = GufoMediaAudioRequest {
            music: request.music,
            prompt: GufoServeBytes::new(request.prompt),
            negative_prompt: GufoServeBytes::new(request.negative_prompt),
            lyrics: GufoServeBytes::new(request.lyrics),
            language: pointer(language.as_ref()),
            bpm: pointer(request.bpm.as_ref()),
            key: pointer(key.as_ref()),
            beats_per_bar: pointer(request.beats_per_bar.as_ref()),
            duration: pointer(request.duration.as_ref()),
            score: GufoServeBytes::new(request.score),
            score_format: GufoServeBytes::new(request.score_format),
            plan_only: request.plan_only,
            guidance: pointer(request.guidance.as_ref()),
            steps: pointer(request.steps.as_ref()),
            seed: pointer(request.seed.as_ref()),
            video: has_video,
            image: request.image.as_ref().map_or(std::ptr::null_mut(), |image| image.raw),
            reference_audio: request
                .reference_audio
                .as_ref()
                .map_or(std::ptr::null_mut(), |audio| audio.raw),
            options: options.as_ptr(),
            options_len: options.len(),
        };
        // SAFETY: as above; `view` and what it points to outlive the call.
        self.work(|refuse, out| unsafe {
            (self.0.audio_new)(self.0.context, &raw const view, refuse, out)
        })
        .map(AudioWork)
    }

    /// Work on the frames of a video, or on `image`.
    pub fn frames<'i>(
        self: &Arc<Self>,
        image: Option<&'i Image>,
        options: &[(&str, OptionValue<'_>)],
    ) -> Result<FramesWork<'i>, Refused> {
        let options = views(options)?;
        let image = image.map_or(std::ptr::null(), |image| image.raw.cast_const());
        // SAFETY: as above; `'i` keeps the image until the work is freed.
        self.work(|refuse, out| unsafe {
            let context = self.0.context;
            (self.0.frames_new)(context, image, options.as_ptr(), options.len(), refuse, out)
        })
        .map(FramesWork)
    }

    /// Checks a request.
    pub fn object(
        self: &Arc<Self>,
        request: &ObjectRequest<'_>,
    ) -> Result<ObjectWork<'static>, Refused> {
        let options = views(request.options)?;
        let view = GufoMediaObjectRequest {
            prompt: GufoServeBytes::new(request.prompt),
            image: request.image.as_ref().map_or(std::ptr::null_mut(), |image| image.raw),
            seed: pointer(request.seed.as_ref()),
            steps: pointer(request.steps.as_ref()),
            guidance: pointer(request.guidance.as_ref()),
            format: GufoServeBytes::new(request.format),
            options: options.as_ptr(),
            options_len: options.len(),
        };
        // SAFETY: as above; `view` and what it points to outlive the call.
        self.work(|refuse, out| unsafe {
            (self.0.object_new)(self.0.context, &raw const view, refuse, out)
        })
        .map(ObjectWork)
    }
}

/// A checked request in C++, with what `'c` keeps for it.
struct Work<'c> {
    raw: *mut GufoMediaWork,
    model: Arc<Model>,
    /// Set for its calls.
    control: Option<GufoMediaControlRef<'c>>,
}

/// A control's C view, whose job `'c` keeps.
struct GufoMediaControlRef<'c> {
    view: GufoMediaControl,
    _control: &'c Control<'c>,
}

// SAFETY: a work belongs to one thread at a time, which may be any.
#[allow(unsafe_code)]
unsafe impl Send for Work<'static> {}

impl Drop for Work<'_> {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: the model made it, and it is freed once.
        unsafe { (self.model.0.work_free)(self.raw) }
    }
}

const NO_CONTROL: Stop = Stop::Failed(Vec::new());

#[allow(unsafe_code)]
impl<'c> Work<'c> {
    fn controlled(mut self, control: &'c Control<'c>) -> Self {
        self.control = Some(GufoMediaControlRef { view: control.view(), _control: control });
        self
    }

    fn control(&self) -> Result<*const GufoMediaControl, Stop> {
        self.control.as_ref().map(|control| &raw const control.view).ok_or(NO_CONTROL)
    }

    fn frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        let no_memory = || Stop::Raised { reason: NO_MEMORY.to_vec(), is_invalid: false };
        let bytes = frame_bytes(width, height).ok_or_else(no_memory)?;
        // SAFETY: the model's callbacks are valid, and the frame it returns
        // has that size until the next call; so for every call below.
        unsafe {
            let data = (self.model.0.frame)(self.raw, width, height);
            if data.is_null() {
                Err(no_memory())
            } else {
                Ok(std::slice::from_raw_parts_mut(data, bytes))
            }
        }
    }
}

/// The bytes a callback lent.
///
/// # Safety
/// As `gufo_ffi::input` for `'a`.
#[allow(unsafe_code)]
unsafe fn lent<'a>(bytes: GufoServeBytes) -> &'a [u8] {
    // SAFETY: as the caller guarantees.
    unsafe { bytes.get() }.unwrap_or_default()
}

/// Runs a call that fills a result.
#[allow(unsafe_code)]
fn filled<T>(call: impl FnOnce(*mut T, GufoServeWriteFn, *mut c_void) -> c_int) -> Result<T, Stop> {
    let mut result = std::mem::MaybeUninit::<T>::zeroed();
    checked(|write, context| call(result.as_mut_ptr(), write, context))?;
    // SAFETY: the results are plain C values, for which zeros are valid.
    Ok(unsafe { result.assume_init() })
}

pub struct AudioWork<'c>(Work<'c>);

impl<'c> AudioWork<'c> {
    pub fn controlled(self, control: &'c Control<'c>) -> Self {
        Self(self.0.controlled(control))
    }
}

#[allow(unsafe_code)]
impl AudioRunner for AudioWork<'_> {
    fn add_frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        self.0.frame(width, height)
    }

    fn end_video(&mut self, fps: f64, frames: usize) -> Result<(), Stop> {
        let Work { raw, model, .. } = &self.0;
        // SAFETY: as in `Work::frame`.
        checked(|write, context| unsafe { (model.0.end_video)(*raw, fps, frames, write, context) })
    }

    fn set_duration(&mut self, seconds: f64) -> Result<(), Stop> {
        let Work { raw, model, .. } = &self.0;
        // SAFETY: as in `Work::frame`.
        checked(|write, context| unsafe { (model.0.set_duration)(*raw, seconds, write, context) })
    }

    fn generate(&mut self) -> Result<AudioResult<'_>, Stop> {
        let control = self.0.control()?;
        let Work { raw, model, .. } = &self.0;
        // SAFETY: as in `Work::frame`; the work keeps the control and, until
        // the next call, what the result points to.
        unsafe {
            let made: GufoMediaAudioResult = filled(|result, write, context| {
                (model.0.generate_audio)(*raw, control, result, write, context)
            })?;
            let GufoMediaSamples { data, count, sample_rate, channels } = made.samples;
            let data = input(data, count).unwrap_or_default();
            Ok(AudioResult {
                samples: Samples { data, sample_rate, channels },
                score: lent(made.score),
                score_format: lent(made.score_format),
                truncated: made.truncated,
                seed: made.has_seed.then_some(made.seed),
                telemetry: lent(made.telemetry),
            })
        }
    }
}

pub struct FramesWork<'c>(Work<'c>);

impl<'c> FramesWork<'c> {
    pub fn controlled(self, control: &'c Control<'c>) -> Self {
        Self(self.0.controlled(control))
    }
}

/// # Safety
/// As `lent`.
#[allow(unsafe_code)]
unsafe fn frame<'a>(made: &GufoMediaFrame) -> Frame<'a> {
    // SAFETY: as the caller guarantees.
    Frame { width: made.width, height: made.height, rgba: unsafe { lent(made.rgba) } }
}

#[allow(unsafe_code)]
impl FrameRunner for FramesWork<'_> {
    fn frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        self.0.frame(width, height)
    }

    fn advance(&mut self) {
        // SAFETY: as in `Work::frame`.
        unsafe { (self.0.model.0.advance)(self.0.raw) }
    }

    fn prepare(&mut self, width: i32, height: i32) -> Result<(), Stop> {
        let Work { raw, model, .. } = &self.0;
        // SAFETY: as in `Work::frame`.
        checked(|write, context| unsafe { (model.0.prepare)(*raw, width, height, write, context) })
    }

    fn upscale(&mut self, factor: i32) -> Result<Frame<'_>, Stop> {
        let control = self.0.control()?;
        let Work { raw, model, .. } = &self.0;
        // SAFETY: as in `AudioWork::generate`.
        unsafe {
            filled(|output, write, context| {
                (model.0.upscale)(*raw, factor, control, output, write, context)
            })
            .map(|made| frame(&made))
        }
    }

    fn interpolate(&mut self, times: &[f32]) -> Result<Vec<Frame<'_>>, Stop> {
        let control = self.0.control()?;
        let Work { raw, model, .. } = &self.0;
        let (mut made, mut count) = (std::ptr::null(), 0);
        // SAFETY: as in `AudioWork::generate`, with readable times.
        unsafe {
            checked(|write, context| {
                let (outputs, output_count) = (&raw mut made, &raw mut count);
                let (times, len) = (times.as_ptr(), times.len());
                (model.0.interpolate)(
                    *raw,
                    times,
                    len,
                    control,
                    outputs,
                    output_count,
                    write,
                    context,
                )
            })?;
            Ok(input(made, count).unwrap_or_default().iter().map(|made| frame(made)).collect())
        }
    }

    fn schedule(&mut self, frames: u64, source: f64, target: f64) -> Result<Vec<Scheduled>, Stop> {
        let Work { raw, model, .. } = &self.0;
        let (mut entries, mut count) = (std::ptr::null(), 0);
        // SAFETY: as in `AudioWork::generate`.
        unsafe {
            checked(|write, context| {
                let (entries, count) = (&raw mut entries, &raw mut count);
                (model.0.schedule)(*raw, frames, source, target, entries, count, write, context)
            })?;
            let entries = input(entries, count).unwrap_or_default().iter();
            Ok(entries.map(|entry| Scheduled { index: entry.index, time: entry.time }).collect())
        }
    }
}

pub struct ObjectWork<'c>(Work<'c>);

impl<'c> ObjectWork<'c> {
    pub fn controlled(self, control: &'c Control<'c>) -> Self {
        Self(self.0.controlled(control))
    }
}

#[allow(unsafe_code)]
impl ObjectRunner for ObjectWork<'_> {
    fn generate(&mut self) -> Result<ObjectResult<'_>, Stop> {
        let control = self.0.control()?;
        let Work { raw, model, .. } = &self.0;
        // SAFETY: as in `AudioWork::generate`.
        unsafe {
            let made: GufoMediaObjectResult = filled(|result, write, context| {
                (model.0.generate_object)(*raw, control, result, write, context)
            })?;
            Ok(ObjectResult {
                data: lent(made.data),
                seed: made.has_seed.then_some(made.seed),
                telemetry: lent(made.telemetry),
            })
        }
    }
}
