//! One transcription of the audio API. The caller's runner holds the request
//! with its audio and its result.

use crate::callback::{self, Failure, GufoAudioCall, GufoAudioSink};
use crate::ffi::{GufoAudioReport, GufoAudioService};
use crate::request::{Outcome, Raised, Report, Request};
use crate::transcription::Transcription;
use gufo_ffi::guard_or;
use gufo_serve_host::GufoServeBytes;
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::NonNull;

/// What to transcribe, beside the audio.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTranscriptionOptions {
    pub prompt: GufoServeBytes,
    pub language: GufoServeBytes,
    pub maximum_new_tokens: usize,
}

/// What a running call asks and reports.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTranscriptionEvents {
    pub call: *mut c_void,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
    /// Absent when only the whole text is wanted.
    pub on_text: Option<unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes) -> i32>,
}

/// The result of a request, valid until it runs again or is freed.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTranscript {
    pub text: GufoServeBytes,
    pub language: GufoServeBytes,
    pub invalid_audio: bool,
    pub invalid_request: bool,
    pub chunks: usize,
    pub audio_tokens: usize,
    pub generated_tokens: usize,
    pub audio_samples: usize,
    pub sample_rate: u32,
    pub decode_audio_ms: f64,
    pub feature_extraction_ms: f64,
    pub audio_encoder_ms: f64,
    pub text_decoder_ms: f64,
}

/// The speech recognition model behind the audio API.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoTranscriptionRunner {
    pub context: *mut c_void,
    pub backend: GufoServeBytes,
    pub default_new_tokens: usize,
    pub maximum_new_tokens: usize,
    pub request_new: Option<unsafe extern "C" fn() -> *mut c_void>,
    pub request_free: Option<unsafe extern "C" fn(request: *mut c_void)>,
    pub audio: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *mut c_void,
            file: GufoServeBytes,
            events: *const GufoTranscriptionEvents,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub run: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *mut c_void,
            options: *const GufoTranscriptionOptions,
            events: *const GufoTranscriptionEvents,
            report: *mut GufoAudioReport,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub transcript:
        Option<unsafe extern "C" fn(request: *mut c_void, transcript: *mut GufoTranscript)>,
    pub timestamps: Option<
        unsafe extern "C" fn(
            request: *mut c_void,
            segments: bool,
            words: bool,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
}

impl GufoTranscriptionRunner {
    /// A runner that hears nobody.
    pub const NONE: Self = Self {
        context: std::ptr::null_mut(),
        backend: GufoServeBytes::new(&[]),
        default_new_tokens: 0,
        maximum_new_tokens: 0,
        request_new: None,
        request_free: None,
        audio: None,
        run: None,
        transcript: None,
        timestamps: None,
    };
}

/// What the client of a stream makes of the text so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    GoOn,
    Stop,
    /// It does not extend the text that was sent, which ends the request with
    /// an exception of the runner.
    Changed,
}

/// Who waits for one transcription. The calls may come from any thread.
pub trait Listener: Sync {
    fn cancelled(&self) -> bool;
    /// Whether text is wanted while it is made.
    fn streams(&self) -> bool {
        false
    }
    /// Takes all text so far.
    fn on_text(&self, _text: &[u8]) -> Verdict {
        Verdict::GoOn
    }
}

/// A transcription service with the runner that hears for it.
#[derive(Clone, Copy)]
pub struct Transcriber<'a> {
    service: &'a Transcription,
    runner: &'a GufoTranscriptionRunner,
}

// SAFETY (every call below): `Transcriber::new` requires a valid runner whose
// callbacks may run on any thread, and every range and pointer passed outlives
// the call it is passed to.
#[allow(unsafe_code)]
impl<'a> Transcriber<'a> {
    /// `None` for a service that does not transcribe.
    ///
    /// # Safety
    /// `runner`, its callbacks and its context are valid during `'a`, from any
    /// thread.
    pub unsafe fn new(
        service: &'a GufoAudioService,
        runner: &'a GufoTranscriptionRunner,
    ) -> Option<Self> {
        Some(Self { service: service.transcription()?, runner })
    }

    pub fn model_id(self) -> &'a [u8] {
        &self.service.core.names.primary
    }

    pub fn serves(self, model: &[u8]) -> bool {
        self.service.core.serves(model)
    }

    pub fn backend(self) -> &'a [u8] {
        // SAFETY: see above.
        unsafe { self.runner.backend.get() }.unwrap_or_default()
    }

    pub fn default_new_tokens(self) -> usize {
        self.runner.default_new_tokens
    }

    pub fn maximum_new_tokens(self) -> usize {
        self.runner.maximum_new_tokens
    }

    /// Decodes an audio file; fails with the reason it is invalid.
    pub fn read(self, file: &[u8], listener: &dyn Listener) -> Result<Clip<'a>, Failure> {
        let new = self.runner.request_new.ok_or(Failure::Raised)?;
        let free = self.runner.request_free.ok_or(Failure::Raised)?;
        let audio = self.runner.audio.ok_or(Failure::Raised)?;
        // SAFETY: see above.
        let request = NonNull::new(unsafe { new() })
            .ok_or_else(|| Failure::Threw("std::bad_alloc".into()))?;
        let clip = Clip { transcriber: self, request, free };
        let events = events(&listener);
        // SAFETY: see above.
        callback::run(&mut |_| false, |sink| unsafe {
            audio(
                self.runner.context,
                clip.request.as_ptr(),
                GufoServeBytes::new(file),
                &raw const events,
                sink,
            )
        })?;
        Ok(clip)
    }
}

/// Audio to transcribe, then its transcript.
pub struct Clip<'a> {
    transcriber: Transcriber<'a>,
    request: NonNull<c_void>,
    free: unsafe extern "C" fn(*mut c_void),
}

#[allow(unsafe_code)]
impl Drop for Clip<'_> {
    fn drop(&mut self) {
        // SAFETY: `request_new` gave the request to this value alone.
        unsafe { (self.free)(self.request.as_ptr()) }
    }
}

/// A result as the runner left it.
#[derive(Debug, Clone, Copy)]
pub struct Transcript<'c> {
    pub text: &'c [u8],
    pub language: &'c [u8],
    pub facts: GufoTranscript,
}

/// Why a clip has no transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unheard {
    pub failure: Failure,
    /// The code of an error the client made.
    pub invalid: Option<&'static str>,
}

#[allow(unsafe_code)]
impl Clip<'_> {
    /// Transcribes in the service's turn.
    pub fn run(
        &mut self,
        prompt: &[u8],
        language: &[u8],
        maximum_new_tokens: usize,
        listener: &dyn Listener,
    ) -> Result<(), Unheard> {
        let options = GufoTranscriptionOptions {
            prompt: GufoServeBytes::new(prompt),
            language: GufoServeBytes::new(language),
            maximum_new_tokens,
        };
        let call = Running { clip: self, options, listener, failure: Cell::new(None) };
        let outcome = self.transcriber.service.run(&call);
        if outcome == Outcome::Ok {
            return Ok(());
        }
        let failure = call.failure.take().unwrap_or(Failure::Raised);
        // A request that got no turn has no result.
        let facts = (outcome == Outcome::Failed).then(|| self.transcript().facts);
        let invalid = facts.and_then(|facts| match facts {
            GufoTranscript { invalid_audio: true, .. } => Some("invalid_audio_input"),
            GufoTranscript { invalid_request: true, .. } => Some("invalid_transcription_request"),
            _ => None,
        });
        Err(Unheard { failure, invalid })
    }

    pub fn transcript(&self) -> Transcript<'_> {
        let mut facts = GufoTranscript {
            text: GufoServeBytes::new(&[]),
            language: GufoServeBytes::new(&[]),
            invalid_audio: false,
            invalid_request: false,
            chunks: 0,
            audio_tokens: 0,
            generated_tokens: 0,
            audio_samples: 0,
            sample_rate: 0,
            decode_audio_ms: 0.0,
            feature_extraction_ms: 0.0,
            audio_encoder_ms: 0.0,
            text_decoder_ms: 0.0,
        };
        if let Some(transcript) = self.transcriber.runner.transcript {
            // SAFETY: see `Transcriber`.
            unsafe { transcript(self.request.as_ptr(), &raw mut facts) };
        }
        // SAFETY: the request keeps both until it runs again, which needs it
        // mutably.
        let (text, language) = unsafe { (facts.text.get(), facts.language.get()) };
        Transcript { text: text.unwrap_or_default(), language: language.unwrap_or_default(), facts }
    }

    /// The times and further facts of the transcript as a JSON object; fails
    /// with the reason they are invalid.
    pub fn timestamps(&self, segments: bool, words: bool) -> Result<String, Failure> {
        let timestamps = self.transcriber.runner.timestamps.ok_or(Failure::Raised)?;
        // SAFETY: see `Transcriber`.
        callback::run(&mut |_| false, |sink| unsafe {
            timestamps(self.request.as_ptr(), segments, words, sink)
        })
    }
}

/// One running call of a clip.
struct Running<'c, 'a> {
    clip: &'c Clip<'a>,
    options: GufoTranscriptionOptions,
    listener: &'c dyn Listener,
    failure: Cell<Option<Failure>>,
}

impl Request for Running<'_, '_> {
    fn cancelled(&self) -> Result<bool, Raised> {
        Ok(self.listener.cancelled())
    }

    #[allow(unsafe_code)]
    fn run(&self) -> Result<Report, Raised> {
        let runner = self.clip.transcriber.runner;
        let transcribe = runner.run.ok_or(Raised)?;
        let mut report = GufoAudioReport::default();
        let events = events(&self.listener);
        // SAFETY: as for `Transcriber`; `events` and `report` outlive the call.
        let ended = callback::run(&mut |_| false, |sink| unsafe {
            transcribe(
                runner.context,
                self.clip.request.as_ptr(),
                &raw const self.options,
                &raw const events,
                &raw mut report,
                sink,
            )
        });
        if let Err(failure) = ended {
            let failed = matches!(failure, Failure::Failed(_));
            self.failure.set(Some(failure));
            if !failed {
                return Err(Raised);
            }
            report.ok = false;
        }
        Ok(report.into())
    }

    fn set_error(&self, message: &[u8]) {
        let message = String::from_utf8_lossy(message).into_owned();
        self.failure.set(Some(Failure::Failed(message)));
    }
}

fn events(listener: &&dyn Listener) -> GufoTranscriptionEvents {
    GufoTranscriptionEvents {
        call: (&raw const *listener).cast_mut().cast(),
        cancelled,
        on_text: listener.streams().then_some(on_text),
    }
}

// SAFETY (both callbacks): `call` is the listener of the running call, and the
// runner lends the text.
#[allow(unsafe_code)]
unsafe extern "C" fn cancelled(call: *mut c_void) -> bool {
    // SAFETY: see above.
    guard_or(true, || Some(unsafe { call.cast::<&dyn Listener>().as_ref()? }.cancelled()))
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_text(call: *mut c_void, text: GufoServeBytes) -> i32 {
    guard_or(0, || {
        // SAFETY: see above.
        let (listener, text) = unsafe { (call.cast::<&dyn Listener>().as_ref()?, text.get()?) };
        Some(match listener.on_text(text) {
            Verdict::GoOn => 1,
            Verdict::Stop => 0,
            Verdict::Changed => -1,
        })
    })
}
