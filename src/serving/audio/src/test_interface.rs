//! Test only, `include/gufo/audio_test.h`: services without a launch, and
//! single requests without a route.

use crate::audio_file::Audio;
use crate::ffi::{GufoAudioService, synthesis_runner, with};
use crate::launch::Started;
use crate::metrics::{Session, SessionKind};
use crate::request::{Outcome, Raised, Report, Request};
use crate::synthesis::Synthesis;
use crate::transcription::{Transcription, TranscriptionRunner};
use crate::voices::{Preset, Presets};
use gufo_audio_model::{AsrModel, GufoAsrModel, GufoTtsModel, TtsModel};
use gufo_ffi::{guard, guard_or, input, try_box};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn, served_names};
use std::ffi::{c_int, c_void};
use std::sync::Arc;

/// The session handle.
pub struct GufoAudioSession {
    session: Session,
}

/// A C enum the caller passes, as a raw integer.
pub type GufoAudioSessionKind = u32;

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
pub struct GufoAudioServiceOptions {
    pub names: *const GufoServeBytes,
    pub name_count: usize,
    pub error: *const GufoServeBytes,
}

/// A registered voice with its recording.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioPreset {
    pub name: GufoServeBytes,
    pub samples: *const f32,
    pub sample_count: usize,
    pub sample_rate: u32,
    pub channels: u32,
    pub text: GufoServeBytes,
    pub language: GufoServeBytes,
    pub speaker_embedding_only: bool,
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

/// # Safety
/// `presets` holds `count` presets, valid for the call with their ranges.
#[allow(unsafe_code)]
unsafe fn read_presets(presets: *const GufoAudioPreset, count: usize) -> Option<Presets> {
    // SAFETY: as the caller guarantees, here and for the ranges.
    let presets = unsafe { input(presets, count) }?.iter();
    presets
        .map(|preset| {
            // SAFETY: as above.
            let (name, samples, text, language) = unsafe {
                (
                    preset.name.get()?,
                    input(preset.samples, preset.sample_count)?,
                    preset.text.get()?,
                    preset.language.get()?,
                )
            };
            let audio = Audio {
                sample_rate: preset.sample_rate,
                channels: preset.channels,
                samples: samples.to_vec(),
            };
            let kept = Preset {
                audio,
                text: text.to_vec(),
                language: language.to_vec(),
                speaker_embedding_only: preset.speaker_embedding_only,
            };
            Some((name.to_vec(), Arc::new(kept)))
        })
        .collect()
}

/// Creates a transcription service; null after an internal failure.
///
/// # Safety
/// `options` is null or valid for the call with its ranges. `model` is null or
/// as audio_model.h says, and its reference goes to this call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_asr_new(
    options: *const GufoAudioServiceOptions,
    model: *const GufoAsrModel,
) -> *mut GufoAudioService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let (model, options) =
            unsafe { (AsrModel::new(*model.as_ref()?), service_options(options)) };
        let (names, opened) = options?;
        let runner = TranscriptionRunner::new(model)?;
        let service = Started::Transcription(Transcription::new(names, runner, opened));
        Some(try_box(GufoAudioService::new(service)))
    })
}

/// Creates a speech service; null after an internal failure.
///
/// # Safety
/// As `gufo_audio_asr_new`, and `presets` holds `preset_count` presets.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_tts_new(
    options: *const GufoAudioServiceOptions,
    model: *const GufoTtsModel,
    presets: *const GufoAudioPreset,
    preset_count: usize,
) -> *mut GufoAudioService {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: as the caller guarantees.
        let (model, options, presets) = unsafe {
            (
                TtsModel::new(*model.as_ref()?),
                service_options(options),
                read_presets(presets, preset_count),
            )
        };
        let (names, opened) = options?;
        let runner = synthesis_runner(model, presets?)?;
        let service = Started::Synthesis(Synthesis::new(names, runner, opened));
        Some(try_box(GufoAudioService::new(service)))
    })
}

/// The model of a transcription service, which keeps it.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_asr_model(
    service: *const GufoAudioService,
) -> *const GufoAsrModel {
    let call =
        |service: &GufoAudioService| Some(std::ptr::from_ref(service.transcription()?.model()?));
    // SAFETY: as the caller guarantees.
    unsafe { with(service, std::ptr::null(), call) }
}

/// The model of a speech service, which keeps it.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_tts_model(
    service: *const GufoAudioService,
) -> *const GufoTtsModel {
    let call = |service: &GufoAudioService| {
        let table: &GufoTtsModel = service.synthesis()?.model()?;
        Some(std::ptr::from_ref(table))
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, std::ptr::null(), call) }
}

/// The registered voice `name`, whose ranges the service keeps.
///
/// # Safety
/// `service` is null or live, `name` valid for the call and `preset` null or
/// writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_service_preset(
    service: *const GufoAudioService,
    name: GufoServeBytes,
    preset: *mut GufoAudioPreset,
) -> bool {
    let call = |service: &GufoAudioService| {
        // SAFETY: as the caller guarantees.
        let (name, preset) = unsafe { (name.get()?, preset.as_mut()?) };
        let (name, kept) = service.synthesis()?.presets().get_key_value(name)?;
        *preset = GufoAudioPreset {
            name: GufoServeBytes::new(name),
            samples: kept.audio.samples.as_ptr(),
            sample_count: kept.audio.samples.len(),
            sample_rate: kept.audio.sample_rate,
            channels: kept.audio.channels,
            text: GufoServeBytes::new(&kept.text),
            language: GufoServeBytes::new(&kept.language),
            speaker_embedding_only: kept.speaker_embedding_only,
        };
        Some(true)
    };
    // SAFETY: as the caller guarantees.
    unsafe { with(service, false, call) }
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
        let outcome = match service.started() {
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

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use crate::ffi::gufo_audio_service_text;
    use crate::ffi::{gufo_audio_launch, gufo_audio_service_free, gufo_audio_service_ready};
    use gufo_ffi::guard;
    use std::ptr::{null, null_mut};

    const TEXT_MODEL_ID: u32 = 0;
    const TEXT_METRICS: u32 = 2;

    /// Appends to the `Vec<u8>` behind `context`.
    unsafe extern "C" fn append(context: *mut c_void, data: *const u8, len: usize) {
        guard((), || {
            // SAFETY: the tests pass this context, and the service `len`
            // readable bytes.
            let (out, bytes) = unsafe { (context.cast::<Vec<u8>>().as_mut(), input(data, len)) };
            if let (Some(out), Some(bytes)) = (out, bytes) {
                out.extend_from_slice(bytes);
            }
        });
    }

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

    const ASR: GufoAsrModel = GufoAsrModel::EMPTY;
    const TTS: GufoTtsModel = GufoTtsModel {
        sample_rate: 24_000,
        variant: 2,
        unconditioned: true,
        concurrent: true,
        text_streaming: true,
        ..GufoTtsModel::EMPTY
    };
    const OPTIONS: GufoAudioServiceOptions =
        GufoAudioServiceOptions { names: null(), name_count: 0, error: null() };

    fn asr(options: &GufoAudioServiceOptions, runner: &GufoAsrModel) -> *mut GufoAudioService {
        // SAFETY: both live through the call.
        unsafe { gufo_audio_asr_new(options, runner) }
    }
    fn tts(runner: &GufoTtsModel) -> *mut GufoAudioService {
        // SAFETY: as above.
        unsafe { gufo_audio_tts_new(&OPTIONS, runner, null(), 0) }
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
        assert!(
            read(hears, TEXT_METRICS).is_some_and(|text| text.starts_with(b"# HELP gufo_asr_"))
        );
        assert!(
            read(speaks, TEXT_METRICS).is_some_and(|text| text.starts_with(b"# HELP gufo_tts_"))
        );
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
    fn broken_options_give_no_service() {
        assert!(asr(&GufoAudioServiceOptions { name_count: 1, ..OPTIONS }, &ASR).is_null());
        for wrong in [
            GufoTtsModel { variant: 4, ..TTS },
            GufoTtsModel { reference_audio: 3, ..TTS },
            GufoTtsModel { instructions: 3, ..TTS },
            GufoTtsModel { voice_count: 1, ..TTS },
        ] {
            assert!(tts(&wrong).is_null());
        }
        // SAFETY: null is accepted.
        unsafe {
            assert!(gufo_audio_asr_new(null(), &ASR).is_null());
            assert!(gufo_audio_asr_new(&OPTIONS, null()).is_null());
            assert!(gufo_audio_tts_new(&OPTIONS, null(), null(), 0).is_null());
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
