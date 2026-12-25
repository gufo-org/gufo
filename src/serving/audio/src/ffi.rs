//! The C interface, `include/gufo/audio.h`: a service behind an opaque
//! handle, and the caller's callbacks behind [`Request`] and [`Launch`].

use crate::core::Core;
use crate::launch::{Launch, LaunchConfig, Started, launch};
use crate::metrics::{Session, SessionKind};
use crate::request::{Outcome, Raised, Report, Request};
use crate::resample::{resample_into, resampled_len};
use crate::synthesis::{Conditioning, Mode, Synthesis, SynthesisRunner, Variant};
use crate::transcription::{Limits, Transcription, TranscriptionRunner};
use crate::voices::{Named, Voice, VoiceSpecs};
use gufo_ffi::{guard, guard_or, input, try_box};
use gufo_serve_host::{
    Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, LaunchHost, OpenFailure,
    served_names,
};
use std::borrow::Cow;
use std::ffi::{c_int, c_void};

/// The service handle.
pub struct GufoAudioService {
    service: Started,
}

impl GufoAudioService {
    pub fn new(service: Started) -> Self {
        Self { service }
    }

    fn core(&self) -> &Core {
        match &self.service {
            Started::Transcription(service) => &service.core,
            Started::Synthesis(service) => &service.core,
        }
    }

    pub(crate) fn transcription(&self) -> Option<&Transcription> {
        match &self.service {
            Started::Transcription(service) => Some(service),
            Started::Synthesis(_) => None,
        }
    }

    pub(crate) fn synthesis(&self) -> Option<&Synthesis> {
        match &self.service {
            Started::Synthesis(service) => Some(service),
            Started::Transcription(_) => None,
        }
    }
}

/// The session handle.
pub struct GufoAudioSession {
    session: Session,
}

/// C enums the caller passes, as raw integers: a value outside the enum must
/// not become a Rust enum.
pub type GufoAudioText = u32;
pub type GufoAudioSessionKind = u32;
pub type GufoTtsVariant = u32;
pub type GufoTtsMode = u32;

const TEXT_MODEL_ID: u32 = 0;
const TEXT_ERROR: u32 = 1;
const TEXT_METRICS: u32 = 2;

fn variant(value: GufoTtsVariant) -> Option<Variant> {
    match value {
        0 => Some(Variant::Base),
        1 => Some(Variant::VoiceDesign),
        2 => Some(Variant::CustomVoice),
        3 => Some(Variant::Unsupported),
        _ => None,
    }
}

fn mode(value: GufoTtsMode) -> Option<Mode> {
    match value {
        0 => Some(Mode::Unsupported),
        1 => Some(Mode::Optional),
        2 => Some(Mode::Required),
        _ => None,
    }
}

fn session_kind(value: GufoAudioSessionKind) -> Option<SessionKind> {
    match value {
        0 => Some(SessionKind::Live),
        1 => Some(SessionKind::Voice),
        _ => None,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoAudioOutcome {
    Ok = 0,
    Failed = 1,
    NotReady = 2,
    Refused = 3,
    InvalidResult = 4,
    Raised = 5,
    Internal = 6,
}

impl From<Outcome> for GufoAudioOutcome {
    fn from(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Ok => Self::Ok,
            Outcome::Failed => Self::Failed,
            Outcome::NotReady => Self::NotReady,
            Outcome::Refused => Self::Refused,
            Outcome::InvalidResult => Self::InvalidResult,
            Outcome::Raised => Self::Raised,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioReport {
    pub ok: bool,
    pub invalid: bool,
    pub has_result: bool,
    pub queue_ms: f64,
    pub total_ms: f64,
    pub audio_samples: u64,
    pub sample_rate: u32,
}

impl Default for GufoAudioReport {
    fn default() -> Self {
        Self {
            ok: false,
            invalid: false,
            has_result: false,
            queue_ms: -1.0,
            total_ms: 0.0,
            audio_samples: 0,
            sample_rate: 0,
        }
    }
}

impl From<GufoAudioReport> for Report {
    fn from(report: GufoAudioReport) -> Self {
        let GufoAudioReport {
            ok,
            invalid,
            has_result,
            queue_ms,
            total_ms,
            audio_samples,
            sample_rate,
        } = report;
        Self { ok, invalid, has_result, queue_ms, total_ms, audio_samples, sample_rate }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioRequest {
    pub context: *mut c_void,
    pub cancelled: Option<unsafe extern "C" fn(context: *mut c_void) -> c_int>,
    pub run:
        Option<unsafe extern "C" fn(context: *mut c_void, report: *mut GufoAudioReport) -> bool>,
    pub set_error: Option<unsafe extern "C" fn(context: *mut c_void, message: GufoServeBytes)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAsrRunner {
    pub name: GufoServeBytes,
    pub native: bool,
    pub maximum_audio_seconds: u64,
    pub default_new_tokens: usize,
    pub maximum_new_tokens: usize,
    pub input_sample_rate: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTtsRunner {
    pub name: GufoServeBytes,
    pub sample_rate: u32,
    pub variant: GufoTtsVariant,
    pub unconditioned: bool,
    pub reference_presets: bool,
    pub reference_audio: GufoTtsMode,
    pub instructions: GufoTtsMode,
    pub default_voice: GufoServeBytes,
    pub voices: *const GufoServeBytes,
    pub voice_count: usize,
    pub presets: *const GufoServeBytes,
    pub preset_count: usize,
    pub concurrent: bool,
    pub text_streaming: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioServiceOptions {
    pub names: *const GufoServeBytes,
    pub name_count: usize,
    pub error: *const GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioNamed {
    pub name: GufoServeBytes,
    pub value: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioVoice {
    pub name: GufoServeBytes,
    pub wav: GufoServeBytes,
    pub text: GufoServeBytes,
    pub language: GufoServeBytes,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioLaunch {
    pub speech: bool,
    pub model: GufoServeBytes,
    pub served_model_names: *const GufoServeBytes,
    pub served_model_name_count: usize,
    pub context_tokens: usize,
    pub voices: *const GufoAudioNamed,
    pub voice_count: usize,
    pub voice_texts: *const GufoAudioNamed,
    pub voice_text_count: usize,
    pub voice_languages: *const GufoAudioNamed,
    pub voice_language_count: usize,
    pub context: *mut c_void,
    pub add_voice: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            voice: *const GufoAudioVoice,
            write: GufoServeWriteFn,
            write_ctx: *mut c_void,
        ) -> bool,
    >,
    pub asr_runner:
        Option<unsafe extern "C" fn(context: *mut c_void, runner: *mut GufoAsrRunner) -> bool>,
    pub tts_runner:
        Option<unsafe extern "C" fn(context: *mut c_void, runner: *mut GufoTtsRunner) -> bool>,
}

/// A caller's request with every callback present, for one call.
struct RequestRef {
    context: *mut c_void,
    cancelled: unsafe extern "C" fn(*mut c_void) -> c_int,
    run: unsafe extern "C" fn(*mut c_void, *mut GufoAudioReport) -> bool,
    set_error: unsafe extern "C" fn(*mut c_void, GufoServeBytes),
}

impl RequestRef {
    fn new(request: &GufoAudioRequest) -> Option<Self> {
        let GufoAudioRequest { context, cancelled, run, set_error } = *request;
        Some(Self { context, cancelled: cancelled?, run: run?, set_error: set_error? })
    }
}

#[allow(unsafe_code)]
impl Request for RequestRef {
    fn cancelled(&self) -> Result<bool, Raised> {
        // SAFETY: the caller's callback and context, valid during the call.
        match unsafe { (self.cancelled)(self.context) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Raised),
        }
    }

    fn run(&self) -> Result<Report, Raised> {
        let mut report = GufoAudioReport::default();
        // SAFETY: as for `cancelled`, with `report` valid for the call.
        if !unsafe { (self.run)(self.context, &raw mut report) } {
            return Err(Raised);
        }
        Ok(report.into())
    }

    fn set_error(&self, message: &[u8]) {
        // SAFETY: as for `cancelled`, with a range that outlives the call.
        unsafe { (self.set_error)(self.context, GufoServeBytes::new(message)) }
    }
}

/// # Safety
/// The runner's ranges are valid for the call.
#[allow(unsafe_code)]
unsafe fn transcription_runner(runner: &GufoAsrRunner) -> Option<TranscriptionRunner> {
    let limits = runner.native.then_some(Limits {
        maximum_audio_seconds: runner.maximum_audio_seconds,
        default_new_tokens: runner.default_new_tokens,
        maximum_new_tokens: runner.maximum_new_tokens,
        input_sample_rate: runner.input_sample_rate,
    });
    // SAFETY: as the caller guarantees.
    Some(TranscriptionRunner { name: unsafe { runner.name.get() }?.to_vec(), limits })
}

/// # Safety
/// The runner's ranges are valid for the call.
#[allow(unsafe_code)]
unsafe fn synthesis_runner(runner: &GufoTtsRunner) -> Option<SynthesisRunner> {
    // SAFETY: as the caller guarantees, for every range.
    let (name, default_voice, voices, presets) = unsafe {
        (
            runner.name.get()?.to_vec(),
            runner.default_voice.get()?.to_vec(),
            list(runner.voices, runner.voice_count)?,
            list(runner.presets, runner.preset_count)?,
        )
    };
    Some(SynthesisRunner {
        name,
        sample_rate: runner.sample_rate,
        variant: variant(runner.variant)?,
        conditioning: Conditioning {
            unconditioned: runner.unconditioned,
            default_voice,
            reference_audio: mode(runner.reference_audio)?,
            reference_presets: runner.reference_presets,
            instructions: mode(runner.instructions)?,
        },
        voices,
        presets,
        concurrent: runner.concurrent,
        text_streaming: runner.text_streaming,
    })
}

/// # Safety
/// `items` holds `count` ranges, each as `gufo_ffi::input` requires.
#[allow(unsafe_code)]
unsafe fn list(items: *const GufoServeBytes, count: usize) -> Option<Vec<Vec<u8>>> {
    // SAFETY: as the caller guarantees.
    let items = unsafe { input(items, count) }?.iter();
    // SAFETY: as above.
    items.map(|item| unsafe { item.get() }.map(<[u8]>::to_vec)).collect()
}

/// # Safety
/// As `list`, for as long as the options are used.
#[allow(unsafe_code)]
unsafe fn named<'a>(items: *const GufoAudioNamed, count: usize) -> Option<Vec<Named<'a>>> {
    // SAFETY: as the caller guarantees, here and for each range.
    let items = unsafe { input(items, count) }?.iter();
    items
        // SAFETY: as above.
        .map(|item| unsafe { Some(Named { name: item.name.get()?, value: item.value.get()? }) })
        .collect()
}

/// Names and why there is no runner, from `options`.
///
/// # Safety
/// `options` is null or valid for the call with its ranges.
#[allow(unsafe_code)]
unsafe fn service_options(
    options: *const GufoAudioServiceOptions,
) -> Option<(gufo_serve_host::ServedNames, Result<(), Vec<u8>>)> {
    // SAFETY: as the caller guarantees, here and for the ranges.
    unsafe {
        let options = options.as_ref()?;
        let opened = match options.error.as_ref() {
            Some(error) => Err(error.get()?.to_vec()),
            None => Ok(()),
        };
        Some((served_names(options.names, options.name_count)?, opened))
    }
}

/// Creates a transcription service; null after an internal failure.
///
/// # Safety
/// `options` and `runner` are null or valid for the call with their ranges.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_asr_new(
    options: *const GufoAudioServiceOptions,
    runner: *const GufoAsrRunner,
) -> *mut GufoAudioService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let ((names, opened), runner) =
            unsafe { (service_options(options)?, transcription_runner(runner.as_ref()?)?) };
        let service = Started::Transcription(Transcription::new(names, runner, opened));
        Some(try_box(GufoAudioService { service }))
    })
}

/// Creates a speech service; null after an internal failure.
///
/// # Safety
/// As `gufo_audio_asr_new`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_tts_new(
    options: *const GufoAudioServiceOptions,
    runner: *const GufoTtsRunner,
) -> *mut GufoAudioService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let ((names, opened), runner) =
            unsafe { (service_options(options)?, synthesis_runner(runner.as_ref()?)?) };
        let service = Started::Synthesis(Synthesis::new(names, runner, opened));
        Some(try_box(GufoAudioService { service }))
    })
}

gufo_ffi::export_free! {
    /// Frees a service from `gufo_audio_asr_new`, `gufo_audio_tts_new` or
    /// `gufo_audio_launch`. No request is running.
    gufo_audio_service_free(GufoAudioService)
}

/// `call` with the service behind `service`, or `fallback`.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
unsafe fn with<T: Copy>(
    service: *const GufoAudioService,
    fallback: T,
    call: impl FnOnce(&GufoAudioService) -> Option<T>,
) -> T {
    // SAFETY: as the caller guarantees.
    guard_or(fallback, || call(unsafe { service.as_ref() }?))
}

/// Whether requests can run.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_ready(service: *const GufoAudioService) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.core().ready().is_ok())) }
}

/// Whether a request may ask for the model `name`.
///
/// # Safety
/// `service` is null or live, and `name` valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_serves(
    service: *const GufoAudioService,
    name: GufoServeBytes,
) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.core().serves(name.get()?))) }
}

/// Whether a speech request's text may arrive while its speech plays.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_text_streaming(
    service: *const GufoAudioService,
) -> bool {
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, |service| Some(service.synthesis()?.text_streaming())) }
}

/// Writes one of the service's texts in one call.
///
/// # Safety
/// `service` is null or live; `write` is null or valid with `write_ctx`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_text(
    service: *const GufoAudioService,
    text: GufoAudioText,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &GufoAudioService| {
        let core = service.core();
        let text: Cow<'_, [u8]> = match text {
            TEXT_MODEL_ID => Cow::Borrowed(&core.names.primary),
            TEXT_ERROR => Cow::Borrowed(core.ready().err().unwrap_or_default()),
            TEXT_METRICS => Cow::Owned(service.transcription()?.render_metrics().into_bytes()),
            _ => return None,
        };
        // SAFETY: the caller's callback and context, with a live range.
        unsafe { write?(write_ctx, gufo_ffi::pointer(&text), text.len()) };
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
}

/// Writes each voice of a speech service in one call.
///
/// # Safety
/// As `gufo_audio_service_text`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_voices(
    service: *const GufoAudioService,
    write: Option<GufoServeWriteFn>,
    write_ctx: *mut c_void,
) -> bool {
    let call = |service: &GufoAudioService| {
        let write = write?;
        for voice in service.synthesis()?.voices() {
            // SAFETY: the caller's callback and context, with a live range.
            unsafe { write(write_ctx, gufo_ffi::pointer(voice), voice.len()) };
        }
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
}

/// Runs one request on the calling thread and counts it.
///
/// # Safety
/// `service` is null or live. `request` is null or valid for the call, with
/// its callbacks as audio.h requires.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_run(
    service: *const GufoAudioService,
    request: *const GufoAudioRequest,
) -> GufoAudioOutcome {
    let call = |service: &GufoAudioService| {
        // SAFETY: as the caller guarantees.
        let request = RequestRef::new(unsafe { request.as_ref() }?)?;
        let outcome = match &service.service {
            Started::Transcription(service) => service.run(&request),
            Started::Synthesis(service) => service.run(&request),
        };
        Some(outcome.into())
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, GufoAudioOutcome::Internal, call) }
}

/// Counts a session of a transcription service until it is freed; null after
/// an internal failure.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_session_open(
    service: *const GufoAudioService,
    kind: GufoAudioSessionKind,
) -> *mut GufoAudioSession {
    let call = |service: &GufoAudioService| {
        let session = service.transcription()?.open_session(session_kind(kind)?);
        Some(try_box(GufoAudioSession { session }))
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, std::ptr::null_mut(), call) }
}

/// Counts audio a live transcription took.
///
/// # Safety
/// `session` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_session_heard(
    session: *const GufoAudioSession,
    samples: usize,
    rate: u32,
) {
    guard((), || {
        // SAFETY: as the caller guarantees.
        if let Some(session) = unsafe { session.as_ref() } {
            session.session.heard(samples, rate);
        }
    });
}

gufo_ffi::export_free! {
    /// Frees a session from `gufo_audio_session_open`, also after its service.
    gufo_audio_session_free(GufoAudioSession)
}

/// Resamples one channel of transcription audio into `output`.
///
/// # Safety
/// `samples` and `output` hold `len` and `output_len` floats and do not
/// overlap.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_transcription_resample(
    samples: *const f32,
    len: usize,
    from: u32,
    to: u32,
    output: *mut f32,
    output_len: usize,
) -> bool {
    guard(false, || {
        // SAFETY: as the caller guarantees.
        let ranges = unsafe { (input(samples, len), gufo_ffi::output(output, output_len)) };
        let (Some(samples), Some(output)) = ranges else {
            return false;
        };
        if from == 0 || to == 0 || output.len() != resampled_len(samples.len(), from, to) {
            return false;
        }
        resample_into(samples, from, to, output);
        true
    })
}

/// The launch callbacks, all present, for one launch.
struct LaunchRef {
    host: HostRef,
    context: *mut c_void,
    add_voice: unsafe extern "C" fn(
        *mut c_void,
        *const GufoAudioVoice,
        GufoServeWriteFn,
        *mut c_void,
    ) -> bool,
    asr_runner: unsafe extern "C" fn(*mut c_void, *mut GufoAsrRunner) -> bool,
    tts_runner: unsafe extern "C" fn(*mut c_void, *mut GufoTtsRunner) -> bool,
}

impl LaunchHost for LaunchRef {
    fn parse_provider_options(&self) -> bool {
        self.host.parse_provider_options()
    }
    fn prepare_server(&self, subcommand: &str) -> bool {
        self.host.prepare_server(subcommand)
    }
    fn check_only(&self) -> bool {
        self.host.check_only()
    }
    fn print_error(&self, line: &[u8]) {
        self.host.print_error(line);
    }
    fn load_started(&self, kind: &str, artifact: &[u8]) {
        self.host.load_started(kind, artifact);
    }
    fn open_runner(&self, model: &[u8]) -> Result<Vec<u8>, OpenFailure> {
        self.host.open_runner(model)
    }
    fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
        self.host.load_completed(details, gpu_loaded);
    }
}

#[allow(unsafe_code)]
impl Launch for LaunchRef {
    fn add_voice(&self, voice: &Voice<'_>) -> Result<(), Vec<u8>> {
        let mut reason = Vec::new();
        let voice = GufoAudioVoice {
            name: GufoServeBytes::new(voice.name),
            wav: GufoServeBytes::new(&voice.wav),
            text: GufoServeBytes::new(&voice.text),
            language: GufoServeBytes::new(voice.language),
        };
        // SAFETY: the caller's callback and context, with ranges and a
        // reason that outlive the call.
        let added =
            unsafe { (self.add_voice)(self.context, &voice, append, (&raw mut reason).cast()) };
        if added { Ok(()) } else { Err(reason) }
    }

    fn transcription_runner(&self) -> Option<TranscriptionRunner> {
        let mut runner = GufoAsrRunner {
            name: GufoServeBytes::EMPTY,
            native: false,
            maximum_audio_seconds: 0,
            default_new_tokens: 0,
            maximum_new_tokens: 0,
            input_sample_rate: 0,
        };
        // SAFETY: the caller's callback and context; it keeps the ranges it
        // reports until the launch returns.
        unsafe {
            (self.asr_runner)(self.context, &raw mut runner)
                .then(|| transcription_runner(&runner))
                .flatten()
        }
    }

    fn synthesis_runner(&self) -> Option<SynthesisRunner> {
        let mut runner = GufoTtsRunner {
            name: GufoServeBytes::EMPTY,
            sample_rate: 0,
            variant: 0,
            unconditioned: false,
            reference_presets: false,
            reference_audio: 0,
            instructions: 0,
            default_voice: GufoServeBytes::EMPTY,
            voices: std::ptr::null(),
            voice_count: 0,
            presets: std::ptr::null(),
            preset_count: 0,
            concurrent: false,
            text_streaming: false,
        };
        // SAFETY: as for `transcription_runner`.
        unsafe {
            (self.tts_runner)(self.context, &raw mut runner)
                .then(|| synthesis_runner(&runner))
                .flatten()
        }
    }
}

/// Appends to the `Vec<u8>` behind `context`.
#[allow(unsafe_code)]
unsafe extern "C" fn append(context: *mut c_void, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: `add_voice` passes this context, and the C++ side `len`
        // readable bytes.
        let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
        if let (Some(out), Some(bytes)) = (out, bytes) {
            out.extend_from_slice(bytes);
        }
    });
}

/// Runs a launch; sets `service` when the server should start.
///
/// # Safety
/// `host` and `launch` are null or valid for the call with their ranges and
/// callbacks; `service` is null or writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_launch(
    host: *const GufoServeHost,
    launch: *const GufoAudioLaunch,
    service: *mut *mut GufoAudioService,
) -> i32 {
    guard_or(Exit::RETHROW.0, || {
        // SAFETY: as the caller guarantees, here and for the ranges below.
        let (host, options, service) =
            unsafe { (HostRef::from_ptr(host)?, launch.as_ref()?, service.as_mut()?) };
        *service = std::ptr::null_mut();
        // SAFETY: as above.
        let config = unsafe {
            LaunchConfig {
                speech: options.speech,
                model: options.model.get()?,
                served_model_names: served_names(
                    options.served_model_names,
                    options.served_model_name_count,
                )?,
                context_tokens: options.context_tokens,
                voices: VoiceSpecs {
                    voices: named(options.voices, options.voice_count)?,
                    texts: named(options.voice_texts, options.voice_text_count)?,
                    languages: named(options.voice_languages, options.voice_language_count)?,
                },
            }
        };
        let host = LaunchRef {
            host,
            context: options.context,
            add_voice: options.add_voice?,
            asr_runner: options.asr_runner?,
            tts_runner: options.tts_runner?,
        };
        match self::launch(&host, config) {
            Ok(started) => {
                *service = try_box(GufoAudioService { service: started });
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

    unsafe extern "C" fn never(_: *mut c_void) -> c_int {
        0
    }
    unsafe extern "C" fn garbled(_: *mut c_void) -> c_int {
        7
    }
    unsafe extern "C" fn answers(context: *mut c_void, report: *mut GufoAudioReport) -> bool {
        // SAFETY: the tests pass a report as the context.
        unsafe { *report = *context.cast::<GufoAudioReport>() };
        true
    }
    unsafe extern "C" fn raises(_: *mut c_void, _: *mut GufoAudioReport) -> bool {
        false
    }
    unsafe extern "C" fn ignore(_: *mut c_void, _: GufoServeBytes) {}

    const ASR: GufoAsrRunner = GufoAsrRunner {
        name: GufoServeBytes::EMPTY,
        native: false,
        maximum_audio_seconds: 0,
        default_new_tokens: 0,
        maximum_new_tokens: 0,
        input_sample_rate: 0,
    };
    const TTS: GufoTtsRunner = GufoTtsRunner {
        name: GufoServeBytes::EMPTY,
        sample_rate: 24_000,
        variant: 2,
        unconditioned: true,
        reference_presets: false,
        reference_audio: 0,
        instructions: 0,
        default_voice: GufoServeBytes::EMPTY,
        voices: null(),
        voice_count: 0,
        presets: null(),
        preset_count: 0,
        concurrent: true,
        text_streaming: true,
    };
    const OPTIONS: GufoAudioServiceOptions =
        GufoAudioServiceOptions { names: null(), name_count: 0, error: null() };

    fn asr(options: &GufoAudioServiceOptions, runner: &GufoAsrRunner) -> *mut GufoAudioService {
        // SAFETY: both live through the call.
        unsafe { gufo_audio_asr_new(options, runner) }
    }
    fn tts(runner: &GufoTtsRunner) -> *mut GufoAudioService {
        // SAFETY: as above.
        unsafe { gufo_audio_tts_new(&OPTIONS, runner) }
    }
    fn read(service: *const GufoAudioService, which: u32) -> Option<Vec<u8>> {
        let mut out = Vec::<u8>::new();
        // SAFETY: `append` takes a `Vec<u8>` that outlives the call.
        let ok =
            unsafe { gufo_audio_service_text(service, which, Some(append), (&raw mut out).cast()) };
        ok.then_some(out)
    }

    #[test]
    fn a_handle_answers_for_its_kind() {
        let (hears, speaks) = (asr(&OPTIONS, &ASR), tts(&TTS));
        assert_eq!(read(hears, TEXT_MODEL_ID).as_deref(), Some(&b"qwen3-asr-1.7b"[..]));
        assert!(read(hears, TEXT_METRICS).is_some_and(|text| text.starts_with(b"# HELP ")));
        assert_eq!(read(speaks, TEXT_METRICS), None, "speech has no metrics");
        assert_eq!(read(hears, 9), None, "an unknown text");
        assert_eq!(read(null(), TEXT_MODEL_ID), None);
        // SAFETY: the handles are live until they are freed here, once.
        unsafe {
            assert!(gufo_audio_service_ready(hears) && gufo_audio_service_ready(speaks));
            assert!(gufo_audio_service_text_streaming(speaks));
            assert!(!gufo_audio_service_text_streaming(hears));
            assert!(!gufo_audio_service_voices(hears, Some(append), null_mut()));
            assert!(!gufo_audio_service_voices(speaks, None, null_mut()));
            assert!(!gufo_audio_service_serves(speaks, GufoServeBytes { data: null(), len: 3 }));
            assert!(gufo_audio_session_open(speaks, 0).is_null());
            assert!(gufo_audio_session_open(hears, 2).is_null());
            let session = gufo_audio_session_open(hears, 0);
            assert!(!session.is_null());
            gufo_audio_service_free(hears);
            gufo_audio_service_free(speaks);
            gufo_audio_service_free(null_mut());
            gufo_audio_session_heard(session, 1, 1);
            gufo_audio_session_heard(null(), 1, 1);
            gufo_audio_session_free(session);
        }
    }

    #[test]
    fn a_resample_needs_its_exact_length() {
        let input = [0.5f32; 3];
        let mut output = [0f32; 3];
        let mut run = |len, from, to, output_len| {
            // SAFETY: both ranges are at least as long as the lengths given.
            unsafe {
                gufo_audio_transcription_resample(
                    input.as_ptr(),
                    len,
                    from,
                    to,
                    output.as_mut_ptr(),
                    output_len,
                )
            }
        };
        assert!(run(3, 24_000, 16_000, 2));
        assert!(run(0, 24_000, 16_000, 0));
        assert!(!run(3, 24_000, 16_000, 3));
        assert!(!run(3, 0, 16_000, 2) && !run(3, 24_000, 0, 0));
    }

    #[test]
    fn broken_options_give_no_service() {
        assert!(asr(&GufoAudioServiceOptions { name_count: 1, ..OPTIONS }, &ASR).is_null());
        for wrong in [
            GufoTtsRunner { variant: 4, ..TTS },
            GufoTtsRunner { reference_audio: 3, ..TTS },
            GufoTtsRunner { instructions: 3, ..TTS },
            GufoTtsRunner { voice_count: 1, ..TTS },
            GufoTtsRunner { preset_count: 1, ..TTS },
        ] {
            assert!(tts(&wrong).is_null());
        }
        // SAFETY: null is accepted.
        unsafe {
            assert!(gufo_audio_asr_new(null(), &ASR).is_null());
            assert!(gufo_audio_asr_new(&OPTIONS, null()).is_null());
            assert!(gufo_audio_tts_new(&OPTIONS, null()).is_null());
        }
    }

    #[test]
    fn an_empty_reason_is_still_a_failure() {
        let reason = GufoServeBytes::EMPTY;
        let service = asr(&GufoAudioServiceOptions { error: &reason, ..OPTIONS }, &ASR);
        // SAFETY: freed once, after its last use.
        unsafe {
            assert!(!gufo_audio_service_ready(service));
            gufo_audio_service_free(service);
        }
    }

    #[test]
    fn a_failed_callback_raises_and_a_missing_one_is_internal() {
        let service = asr(&OPTIONS, &ASR);
        let mut report = GufoAudioReport {
            ok: true,
            invalid: false,
            has_result: true,
            queue_ms: -1.0,
            total_ms: 0.0,
            audio_samples: 0,
            sample_rate: 0,
        };
        let request = GufoAudioRequest {
            context: (&raw mut report).cast(),
            cancelled: Some(never),
            run: Some(answers),
            set_error: Some(ignore),
        };
        // SAFETY: the callbacks here read the report or ignore their context.
        let run = |request: &GufoAudioRequest| unsafe { gufo_audio_service_run(service, request) };
        assert_eq!(run(&request), GufoAudioOutcome::Ok);
        for raised in [
            GufoAudioRequest { cancelled: Some(garbled), ..request },
            GufoAudioRequest { run: Some(raises), ..request },
        ] {
            assert_eq!(run(&raised), GufoAudioOutcome::Raised);
        }
        for missing in [
            GufoAudioRequest { cancelled: None, ..request },
            GufoAudioRequest { run: None, ..request },
            GufoAudioRequest { set_error: None, ..request },
        ] {
            assert_eq!(run(&missing), GufoAudioOutcome::Internal);
        }
        // SAFETY: null is accepted; the service is freed once.
        unsafe {
            assert_eq!(gufo_audio_service_run(null(), &request), GufoAudioOutcome::Internal);
            assert_eq!(gufo_audio_service_run(service, null()), GufoAudioOutcome::Internal);
            let mut started = null_mut();
            assert_eq!(gufo_audio_launch(null(), null(), &mut started), -1);
            assert!(started.is_null());
            gufo_audio_service_free(service);
        }
    }
}
