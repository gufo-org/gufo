//! The C interface, `include/gufo/audio.h`: a service behind an opaque
//! handle, and the caller's callbacks behind [`Launch`].

mod audio_file;

pub use audio_file::{GufoAudioFileSink, GufoAudioFileStatus, GufoAudioSamples};

use crate::core::Core;
use crate::launch::{Launch, LaunchConfig, Started, launch};
use crate::synthesis::{Conditioning, Mode, Synthesis, SynthesisRunner, Variant};
use crate::transcription::{Transcription, TranscriptionRunner};
use crate::voices::{Named, Presets, VoiceSpecs};
use gufo_audio_model::{
    AsrModel, GufoAsrModel, GufoTtsMode, GufoTtsModel, GufoTtsVariant, TtsModel,
};
use gufo_ffi::{guard_or, input, try_box};
use gufo_serve_host::{
    Exit, GufoServeBytes, GufoServeHost, GufoServeWriteFn, HostRef, LaunchHost, OpenFailure,
    served_names,
};
use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::Arc;

/// The service handle.
pub struct GufoAudioService {
    service: Started,
}

impl GufoAudioService {
    pub fn new(service: Started) -> Self {
        Self { service }
    }

    #[cfg(any(test, feature = "test-interface"))]
    pub(crate) fn started(&self) -> &Started {
        &self.service
    }

    pub(crate) fn core(&self) -> &Core {
        match &self.service {
            Started::Transcription(service) => &service.core,
            Started::Synthesis(service) => &service.core,
        }
    }

    pub(crate) fn render_metrics(&self) -> String {
        match &self.service {
            Started::Transcription(service) => service.render_metrics(),
            Started::Synthesis(service) => service.render_metrics(),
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

/// A C enum the caller passes, as a raw integer: a value outside the enum must
/// not become a Rust enum.
pub type GufoAudioText = u32;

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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioNamed {
    pub name: GufoServeBytes,
    pub value: GufoServeBytes,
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
    pub asr_model:
        Option<unsafe extern "C" fn(context: *mut c_void, model: *mut GufoAsrModel) -> bool>,
    pub tts_model:
        Option<unsafe extern "C" fn(context: *mut c_void, model: *mut GufoTtsModel) -> bool>,
}

/// What `model` says of itself; `None` when it breaks its contract.
#[allow(unsafe_code)]
pub(crate) fn synthesis_runner(model: TtsModel, presets: Presets) -> Option<SynthesisRunner> {
    // SAFETY: the ranges are valid as long as the model.
    let (name, default_voice, voices) = unsafe {
        (
            model.name.get()?.to_vec(),
            model.default_voice.get()?.to_vec(),
            list(model.voices, model.voice_count)?,
        )
    };
    Some(SynthesisRunner {
        name,
        sample_rate: model.sample_rate,
        variant: variant(model.variant)?,
        conditioning: Conditioning {
            unconditioned: model.unconditioned,
            require_voice: model.require_voice,
            default_voice,
            reference_audio: mode(model.reference_audio)?,
            reference_presets: model.reference_presets,
            instructions: mode(model.instructions)?,
        },
        voices,
        presets,
        concurrent: model.concurrent,
        text_streaming: model.text_streaming,
        model: Some(Arc::new(model)),
    })
}

/// # Safety
/// `items` holds `count` ranges, each as `gufo_ffi::input` requires.
#[allow(unsafe_code)]
pub(crate) unsafe fn list(items: *const GufoServeBytes, count: usize) -> Option<Vec<Vec<u8>>> {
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

gufo_ffi::export_free! {
    /// Frees a service and gives its model back. No request is running.
    gufo_audio_service_free(GufoAudioService)
}

/// `call` with the service behind `service`, or `fallback`.
///
/// # Safety
/// `service` is null or live.
#[allow(unsafe_code)]
pub(crate) unsafe fn with<T: Copy>(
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

/// The launch callbacks, all present, for one launch.
struct LaunchRef {
    host: HostRef,
    context: *mut c_void,
    asr_model: unsafe extern "C" fn(*mut c_void, *mut GufoAsrModel) -> bool,
    tts_model: unsafe extern "C" fn(*mut c_void, *mut GufoTtsModel) -> bool,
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
    fn transcription_runner(&self) -> Option<TranscriptionRunner> {
        let mut table = GufoAsrModel::EMPTY;
        // SAFETY: the caller's callback and context; the reference it gives
        // goes to the owner made here.
        let model = unsafe {
            (self.asr_model)(self.context, &raw mut table).then(|| AsrModel::new(table))?
        };
        TranscriptionRunner::new(model)
    }

    fn synthesis_runner(&self, presets: Presets) -> Option<SynthesisRunner> {
        let mut table = GufoTtsModel::EMPTY;
        // SAFETY: as for `transcription_runner`.
        let model = unsafe {
            (self.tts_model)(self.context, &raw mut table).then(|| TtsModel::new(table))?
        };
        synthesis_runner(model, presets)
    }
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
            asr_model: options.asr_model?,
            tts_model: options.tts_model?,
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
