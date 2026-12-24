//! The media model behind the C++ callbacks.

use crate::ffi::{
    GUFO_API_AUDIO_GENERATION, GUFO_API_FRAME_POSTPROCESS, GUFO_API_MEDIA_REQUIRED,
    GUFO_API_MEDIA_UNSUPPORTED, GUFO_API_OBJECT_GENERATION, GUFO_API_OPTION_BOOLEAN,
    GUFO_API_OPTION_INTEGER, GUFO_API_OPTION_NUMBER, GUFO_API_OPTION_STRING, GufoApiAudioJob,
    GufoApiCancel, GufoApiMediaAudio, GufoApiMediaCreatedFn, GufoApiMediaFacts, GufoApiMediaImage,
    GufoApiMediaJobRequest, GufoApiMediaOption, GufoApiMediaRefuseFn, GufoApiMediaRunner,
    GufoApiObjectJob,
};
use crate::form::{Checked, OptionType, OptionValue, Refusal, concat, reject};
use crate::host::{Raised, bytes, view};
use crate::memory;
use gufo_ffi::guard;
use gufo_http_server::GufoHttpSliceView;
use gufo_media_service::GufoMediaJobs;
use std::borrow::Cow;
use std::ffi::{c_int, c_void};

/// What a media model does; a server has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Capability {
    AudioGeneration,
    FramePostprocess,
    ObjectGeneration,
}

impl Capability {
    fn of(value: u32) -> Option<Self> {
        Some(match value {
            GUFO_API_AUDIO_GENERATION => Self::AudioGeneration,
            GUFO_API_FRAME_POSTPROCESS => Self::FramePostprocess,
            GUFO_API_OBJECT_GENERATION => Self::ObjectGeneration,
            _ => return None,
        })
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
            GUFO_API_MEDIA_UNSUPPORTED => Self::Unsupported,
            GUFO_API_MEDIA_REQUIRED => Self::Required,
            _ => Self::Optional,
        }
    }

    pub fn check(self, present: bool, name: &str) -> Checked<()> {
        let (problem, code) = match (self, present) {
            (Self::Unsupported, true) => ("does not accept", "unsupported_parameter"),
            (Self::Required, false) => ("requires", "missing_parameter"),
            _ => return Ok(()),
        };
        let name = name.as_bytes();
        reject(name, &[b"this model ", problem.as_bytes(), b" '", name, b"'"], code)
    }
}

/// What the model accepts.
#[derive(Debug)]
pub struct Facts {
    pub model: Vec<u8>,
    pub prompt: Support,
    pub image: Support,
    pub video: Support,
    pub reference_audio: Support,
    pub seed: bool,
    pub steps: bool,
    pub guidance: bool,
    pub interpolate: bool,
    pub formats: Vec<Vec<u8>>,
    pub factors: Vec<i32>,
    /// 0 without a limit.
    pub max_width: i32,
    pub max_height: i32,
    options: Vec<(Vec<u8>, OptionType)>,
}

impl Facts {
    pub fn option(&self, name: &str) -> Option<OptionType> {
        self.options.iter().find(|(known, _)| known == name.as_bytes()).map(|(_, kind)| *kind)
    }

    #[allow(unsafe_code)]
    fn read(facts: &GufoApiMediaFacts) -> Option<Self> {
        // SAFETY: api.h keeps the arrays valid for the callback that runs this.
        let (formats, factors, options) = unsafe {
            (
                gufo_ffi::input(facts.formats, facts.formats_len)?,
                gufo_ffi::input(facts.factors, facts.factors_len)?,
                gufo_ffi::input(facts.options, facts.options_len)?,
            )
        };
        let kind = |option: &GufoApiMediaOption| {
            let kind = match option.kind {
                GUFO_API_OPTION_BOOLEAN => OptionType::Boolean,
                GUFO_API_OPTION_INTEGER => OptionType::Integer,
                GUFO_API_OPTION_NUMBER => OptionType::Number,
                GUFO_API_OPTION_STRING => OptionType::String,
                _ => return None,
            };
            Some((bytes(&option.name).to_vec(), kind))
        };
        Some(Self {
            model: bytes(&facts.model).to_vec(),
            prompt: Support::of(facts.prompt),
            image: Support::of(facts.image),
            video: Support::of(facts.video),
            reference_audio: Support::of(facts.reference_audio),
            seed: facts.seed,
            steps: facts.steps,
            guidance: facts.guidance,
            interpolate: facts.interpolate,
            formats: formats.iter().map(|format| bytes(format).to_vec()).collect(),
            factors: factors.to_vec(),
            max_width: facts.max_width,
            max_height: facts.max_height,
            options: options.iter().map(kind).collect::<Option<_>>()?,
        })
    }
}

/// `options` as the callbacks take them.
pub fn option_views(
    options: &[(&str, OptionValue<'_>)],
) -> Result<Vec<GufoApiMediaOption>, Raised> {
    let mut views = Vec::new();
    views.try_reserve_exact(options.len()).map_err(|_| memory::no_memory())?;
    for (name, value) in options {
        let mut option = GufoApiMediaOption {
            name: view(name.as_bytes()),
            kind: GUFO_API_OPTION_BOOLEAN,
            boolean: false,
            integer: 0,
            number: 0.0,
            text: view(b""),
        };
        match value {
            OptionValue::Boolean(value) => option.boolean = *value,
            OptionValue::Integer(value) => {
                (option.kind, option.integer) = (GUFO_API_OPTION_INTEGER, *value);
            }
            OptionValue::Number(value) => {
                (option.kind, option.number) = (GUFO_API_OPTION_NUMBER, *value);
            }
            OptionValue::String(value) => {
                (option.kind, option.text) = (GUFO_API_OPTION_STRING, view(value.as_bytes()));
            }
        }
        views.push(option);
    }
    Ok(views)
}

/// What a call passes back: its result or a refusal.
struct Outcome<T, F> {
    /// Turns what the callback passed into the result.
    read: F,
    result: Option<Checked<T>>,
}

extern "C" fn refuse<T, F>(
    out: *mut c_void,
    status: c_int,
    param: GufoHttpSliceView,
    message: GufoHttpSliceView,
    code: GufoHttpSliceView,
) {
    guard((), || {
        // SAFETY: `answer` pairs this function with an `Outcome<T, F>`.
        #[allow(unsafe_code)]
        let out = unsafe { &mut *out.cast::<Outcome<T, F>>() };
        let request = || -> Result<Refusal, Raised> {
            Ok(Refusal::Request {
                status: u16::try_from(status).unwrap_or(500),
                param: memory::copy(bytes(&param))?,
                message: memory::copy(bytes(&message))?,
                code: Cow::Owned(String::from_utf8_lossy(bytes(&code)).into_owned()),
            })
        };
        out.result = Some(Err(request().unwrap_or_else(Refusal::Raised)));
    });
}

/// Runs a call that passes to `refuse`, or to a function that finds `read`.
fn answer<T, F>(
    read: F,
    call: impl FnOnce(GufoApiMediaRefuseFn, *mut c_void),
) -> Option<Checked<T>> {
    let mut out = Outcome { read, result: None };
    call(refuse::<T, F>, (&raw mut out).cast());
    out.result
}

/// Hands what a callback passed to its `Outcome`.
///
/// # Safety
/// `out` must be the `Outcome<T, F>` of the running call.
#[allow(unsafe_code)]
unsafe fn pass<T, F>(out: *mut c_void, read: impl FnOnce(&mut F) -> Checked<T>) {
    guard((), || {
        // SAFETY: as the caller guarantees.
        let out = unsafe { &mut *out.cast::<Outcome<T, F>>() };
        out.result = Some(read(&mut out.read));
    });
}

extern "C" fn facts_passed(out: *mut c_void, facts: *const GufoApiMediaFacts) {
    // SAFETY: `Media::facts` pairs this function with its outcome, and api.h
    // passes valid facts.
    #[allow(unsafe_code)]
    unsafe {
        pass::<Facts, ()>(out, |()| {
            facts.as_ref().and_then(Facts::read).ok_or_else(|| missing().into())
        });
    }
}

/// A job that was queued.
pub struct Created {
    pub id: Vec<u8>,
    pub created_at: i64,
    pub metadata: Vec<u8>,
}

extern "C" fn job_created(
    out: *mut c_void,
    id: GufoHttpSliceView,
    created_at: i64,
    metadata: GufoHttpSliceView,
) {
    // SAFETY: `Media::create` pairs this function with its outcome.
    #[allow(unsafe_code)]
    unsafe {
        pass::<Created, ()>(out, |()| {
            let (id, metadata) = (memory::copy(bytes(&id))?, memory::copy(bytes(&metadata))?);
            Ok(Created { id, created_at, metadata })
        });
    }
}

extern "C" fn png_passed<T, F: FnMut(i32, i32, &[u8]) -> Result<T, Raised>>(
    out: *mut c_void,
    width: i32,
    height: i32,
    png: GufoHttpSliceView,
) {
    // SAFETY: `Media::upscale` pairs this function with its outcome.
    #[allow(unsafe_code)]
    unsafe {
        pass::<T, F>(out, |read| Ok(read(width, height, bytes(&png))?));
    }
}

/// A callback that passed neither a result nor a refusal.
fn missing() -> Raised {
    Raised(b"the media model gave no answer".to_vec())
}

/// A decoded image.
pub struct Image<'a> {
    pub width: i32,
    pub height: i32,
    handle: *mut GufoApiMediaImage,
    table: &'a GufoApiMediaRunner,
}

impl Image<'_> {
    pub fn handle(&self) -> *mut GufoApiMediaImage {
        self.handle
    }
}

impl Drop for Image<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.table.image_free {
            // SAFETY: the handle is `decode_image`'s, freed once.
            #[allow(unsafe_code)]
            unsafe {
                free(self.handle);
            }
        }
    }
}

/// Decoded audio.
pub struct Audio<'a> {
    handle: *mut GufoApiMediaAudio,
    table: &'a GufoApiMediaRunner,
}

impl Audio<'_> {
    pub fn handle(&self) -> *mut GufoApiMediaAudio {
        self.handle
    }
}

impl Drop for Audio<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.table.audio_free {
            // SAFETY: the handle is `decode_audio`'s, freed once.
            #[allow(unsafe_code)]
            unsafe {
                free(self.handle);
            }
        }
    }
}

/// What a job is made of beyond `GufoApiMediaJobRequest`.
pub enum Work<'a> {
    Audio(&'a GufoApiAudioJob),
    Upscale(i32),
    Interpolate { fps: Option<f64>, multiplier: Option<f64> },
    Object(&'a GufoApiObjectJob),
}

pub fn pointer<T>(value: Option<&T>) -> *const T {
    value.map_or(std::ptr::null(), std::ptr::from_ref)
}

/// The media model of a server.
pub struct Media<'a> {
    table: &'a GufoApiMediaRunner,
    pub capability: Capability,
}

/// The decoder's message as a refusal of `name`.
fn undecodable(name: &str, code: &'static str, refusal: Refusal) -> Refusal {
    let Refusal::Request { message, .. } = refusal else { return refusal };
    match concat(&[name.as_bytes(), b": ", &message]) {
        Ok(message) => Refusal::Request {
            status: 400,
            param: name.as_bytes().to_vec(),
            message,
            code: code.into(),
        },
        Err(raised) => Refusal::Raised(raised),
    }
}

#[allow(unsafe_code)]
impl<'a> Media<'a> {
    /// # Safety
    /// The callbacks and the store must be valid for the table's life and
    /// usable from any thread.
    pub unsafe fn new(table: &'a GufoApiMediaRunner) -> Option<Self> {
        if table.context.is_null() {
            return None;
        }
        Some(Self { table, capability: Capability::of(table.capability)? })
    }

    /// The job store, if it could start.
    pub fn jobs(&self) -> Option<&'a GufoMediaJobs> {
        // SAFETY: `new` requires a valid store; so for every call below.
        unsafe { self.table.jobs.as_ref() }
    }

    pub fn facts(&self) -> Checked<Facts> {
        let facts = self.table.facts.ok_or_else(missing)?;
        // SAFETY: as above.
        answer::<Facts, ()>((), |refuse, out| unsafe {
            facts(self.table.context, facts_passed, refuse, out);
        })
        .unwrap_or_else(|| Err(missing().into()))
    }

    pub fn serves(&self, model: &[u8]) -> bool {
        // SAFETY: as above.
        self.table.serves.is_some_and(|serves| unsafe { serves(self.table.context, view(model)) })
    }

    pub fn decode_image(&self, name: &str, data: &[u8]) -> Checked<Image<'a>> {
        let decode = self.table.decode_image.ok_or_else(missing)?;
        let (mut width, mut height) = (0, 0);
        let mut handle = std::ptr::null_mut();
        let refused = answer::<(), ()>((), |refuse, out| {
            // SAFETY: as above; the sizes are valid for the call.
            handle = unsafe { decode(view(data), &raw mut width, &raw mut height, refuse, out) };
        });
        if handle.is_null() {
            let refusal = refused.and_then(Result::err).unwrap_or_else(|| missing().into());
            return Err(undecodable(name, "invalid_image", refusal));
        }
        Ok(Image { width, height, handle, table: self.table })
    }

    pub fn decode_audio(&self, name: &str, data: &[u8]) -> Checked<Audio<'a>> {
        let decode = self.table.decode_audio.ok_or_else(missing)?;
        let mut handle = std::ptr::null_mut();
        let refused = answer::<(), ()>((), |refuse, out| {
            // SAFETY: as above.
            handle = unsafe { decode(view(data), refuse, out) };
        });
        if handle.is_null() {
            let refusal = refused.and_then(Result::err).unwrap_or_else(|| missing().into());
            return Err(undecodable(name, "invalid_audio", refusal));
        }
        Ok(Audio { handle, table: self.table })
    }

    /// Checks the request with the model and queues the job; `None` after a
    /// request that is only to be checked.
    pub fn create(
        &self,
        request: &GufoApiMediaJobRequest,
        work: &Work<'_>,
    ) -> Checked<Option<Created>> {
        let (table, context) = (self.table, self.table.context);
        let created: GufoApiMediaCreatedFn = job_created;
        let mut known = true;
        let outcome = answer::<Created, ()>((), |refuse, out| {
            // SAFETY: as above; the request and all it points to are valid
            // for the call.
            unsafe {
                match *work {
                    Work::Audio(job) => table
                        .create_audio
                        .map(|create| create(context, request, job, created, refuse, out)),
                    Work::Upscale(factor) => table
                        .create_upscale
                        .map(|create| create(context, request, factor, created, refuse, out)),
                    Work::Interpolate { fps, multiplier } => {
                        table.create_interpolate.map(|create| {
                            let (fps, multiplier) =
                                (pointer(fps.as_ref()), pointer(multiplier.as_ref()));
                            create(context, request, fps, multiplier, created, refuse, out);
                        })
                    }
                    Work::Object(job) => table
                        .create_object
                        .map(|create| create(context, request, job, created, refuse, out)),
                }
            }
            .unwrap_or_else(|| known = false);
        });
        match outcome {
            None if known && request.check_only => Ok(None),
            None => Err(missing().into()),
            Some(outcome) => outcome.map(Some),
        }
    }

    /// Upscales an image; `read` gets the size and the PNG of the result.
    pub fn upscale<T, F: FnMut(i32, i32, &[u8]) -> Result<T, Raised>>(
        &self,
        image: &Image<'_>,
        factor: i32,
        options: &[GufoApiMediaOption],
        cancel: GufoApiCancel,
        read: F,
    ) -> Checked<T> {
        let upscale = self.table.upscale.ok_or_else(missing)?;
        // SAFETY: as above.
        answer::<T, F>(read, |refuse, out| unsafe {
            upscale(
                self.table.context,
                image.handle,
                factor,
                options.as_ptr(),
                options.len(),
                cancel,
                png_passed::<T, F>,
                refuse,
                out,
            );
        })
        .unwrap_or_else(|| Err(missing().into()))
    }
}
