//! One speech request of the audio API, for the HTTP route and the WebSocket.
//! The caller's runner holds the request with its reference audio.

use crate::callback::{Failure, GufoAudioCall, GufoAudioSink, run};
use crate::ffi::{GufoAudioReport, GufoAudioService};
use crate::pcm::{self, Refused};
use crate::request::{Outcome, Raised, Report, Request};
use crate::speech_socket::GufoAudioInput;
use crate::synthesis::{Mode, Synthesis};
use crate::text_queue::Input;
use gufo_ffi::{guard_or, input};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use gufo_speech_request::{
    self as speech_request, Conditioning, GufoSpeechConditioning, GufoSpeechOptions,
    GufoSpeechStrings, GufoSpeechText, Rejection, Voices,
};
use gufo_speech_stream::Service;
use std::borrow::Cow;
use std::cell::{Cell, OnceCell, RefCell};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

const WRONG_RATE: &str = "TTS provider returned an invalid synthesis result";
/// As a C++ exception calls it.
const NO_MEMORY: &str = "std::bad_alloc";
const INVALID_AUDIO: &str = "Qwen3-TTS produced invalid audio";

/// Audio of one `run`, valid during the callback.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSpeechAudio {
    pub samples: *const f32,
    pub sample_count: usize,
    pub sample_rate: u32,
    pub codec_steps: usize,
}

/// What one `run` asks and reports.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSpeechEvents {
    pub call: *mut c_void,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
    /// Absent when only the whole audio is wanted.
    pub on_audio: Option<
        unsafe extern "C" fn(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool,
    >,
    /// Absent when the request has its whole text.
    pub next_text: Option<NextTextFn>,
    pub on_result: unsafe extern "C" fn(call: *mut c_void, audio: *const GufoSpeechAudio),
}

type NextTextFn = unsafe extern "C" fn(
    call: *mut c_void,
    wait_ms: u64,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
) -> GufoAudioInput;

type AskFn = unsafe extern "C" fn(
    context: *mut c_void,
    request: *mut c_void,
    text: GufoServeBytes,
    sink: *const GufoAudioSink,
) -> GufoAudioCall;

/// The speech model behind the audio API.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoSpeechRunner {
    pub context: *mut c_void,
    pub backend: GufoServeBytes,
    /// Without voices, which the service has.
    pub conditioning: GufoSpeechConditioning,
    pub defaults: GufoSpeechOptions,
    pub request_new: Option<unsafe extern "C" fn() -> *mut c_void>,
    pub request_free: Option<unsafe extern "C" fn(request: *mut c_void)>,
    /// Takes the reference of a registered voice; fails for any other name.
    pub preset: Option<AskFn>,
    /// Takes a reference WAV as base64.
    pub reference: Option<AskFn>,
    pub accept: Option<
        unsafe extern "C" fn(
            request: *mut c_void,
            strings: *const GufoSpeechStrings,
            options: *const GufoSpeechOptions,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub run: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *mut c_void,
            events: *const GufoSpeechEvents,
            report: *mut GufoAudioReport,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
}

impl GufoSpeechRunner {
    /// A runner that speaks for nobody.
    pub const NONE: Self = Self {
        context: std::ptr::null_mut(),
        backend: GufoServeBytes::new(&[]),
        conditioning: GufoSpeechConditioning {
            voices: std::ptr::null(),
            voice_count: 0,
            default_voice: GufoSpeechText::new(&[]),
            unconditioned: 0,
            require_voice: 0,
            reference_presets: 0,
            reference_audio: 0,
            instructions: 0,
        },
        defaults: GufoSpeechOptions {
            pcm: 0,
            sse: 0,
            speaker_embedding_only: 0,
            sample: 0,
            predictor_sample: 0,
            seed: 0,
            max_new_tokens: 0,
            top_k: 0,
            predictor_top_k: 0,
            temperature: 0.0,
            top_p: 0.0,
            predictor_temperature: 0.0,
            predictor_top_p: 0.0,
            repetition_penalty: 0.0,
        },
        request_new: None,
        request_free: None,
        preset: None,
        reference: None,
        accept: None,
        run: None,
    };
}

/// Why a request has no speech.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    /// The request is refused with an HTTP status.
    Rejected {
        status: u16,
        code: &'static str,
        message: Vec<u8>,
    },
    Cancelled,
    Failed {
        code: &'static str,
        message: String,
    },
    /// An exception with its message.
    Threw(String),
    /// Any other exception, which the runner's context keeps.
    Raised,
}

/// A fault as the API answers it.
pub struct Reply<'f> {
    pub status: u16,
    pub code: &'static str,
    pub message: Cow<'f, [u8]>,
}

impl Fault {
    /// The error reply, or the message of an exception.
    pub fn reply(&self) -> Result<Reply<'_>, &str> {
        let (status, code, message) = match self {
            Self::Rejected { status, code, message } => (*status, *code, message.as_slice()),
            Self::Cancelled => (499, "cancelled", b"audio generation cancelled".as_slice()),
            Self::Failed { code, message } => (500, *code, message.as_bytes()),
            Self::Threw(message) => return Err(message),
            Self::Raised => return Err("unknown server error"),
        };
        Ok(Reply { status, code, message: message.into() })
    }
}

impl From<Failure> for Fault {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Failed(message) => Self::Failed { code: "generation_failed", message },
            Failure::Threw(message) => Self::Threw(message),
            Failure::Raised => Self::Raised,
        }
    }
}

/// How a request wants its audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Wav,
    Pcm,
    /// PCM in server-sent events.
    Events,
}

/// Takes a piece of streamed audio; false once the client has left.
pub type Write<'w> = dyn FnMut(&[u8]) -> bool + Send + 'w;

/// Finished speech as a WAV file.
#[derive(Debug)]
pub struct Spoken {
    pub wav: Vec<u8>,
    pub codec_steps: usize,
    pub audio_ms: u64,
    pub synthesis_ms: u128,
}

/// How streamed speech ended.
#[derive(Debug, Default)]
pub struct Streamed {
    pub audio_ms: u64,
    pub synthesis_ms: u128,
    pub error: Option<&'static str>,
    /// The stream itself named the error.
    pub told: bool,
}

/// A speech service with the runner that speaks for it.
#[derive(Clone, Copy)]
pub struct Speaker<'a> {
    service: &'a Synthesis,
    runner: &'a GufoSpeechRunner,
}

// SAFETY (every call below): `Speaker::new` requires a valid runner whose
// callbacks may run on any thread, and every range and pointer passed outlives
// the call it is passed to.
#[allow(unsafe_code)]
impl<'a> Speaker<'a> {
    /// `None` for a service that does not speak.
    ///
    /// # Safety
    /// `runner`, its callbacks and its context are valid during `'a`, from any
    /// thread.
    pub unsafe fn new(service: &'a GufoAudioService, runner: &'a GufoSpeechRunner) -> Option<Self> {
        Some(Self { service: service.synthesis()?, runner })
    }

    pub fn model_id(self) -> &'a [u8] {
        &self.service.core.names.primary
    }

    pub fn voices(self) -> &'a [Vec<u8>] {
        self.service.voices()
    }

    pub fn backend(self) -> &'a [u8] {
        // SAFETY: see above.
        unsafe { self.runner.backend.get() }.unwrap_or_default()
    }

    /// What a speech socket tells its client and checks.
    pub(crate) fn facts(self) -> Service {
        let given = &self.runner.conditioning;
        let describes = given.instructions == Mode::Required as u8;
        Service {
            model_id: String::from_utf8_lossy(self.model_id()).into_owned(),
            sample_rate: self.service.sample_rate(),
            task_base: given.reference_audio != Mode::Unsupported as u8
                || given.reference_presets != 0,
            task_voice_design: describes,
            task_custom_voice: given.unconditioned != 0 && !describes,
            supports_text_streaming: self.service.text_streaming(),
        }
    }

    /// Reads the JSON `body` of a request.
    pub fn read(self, body: &[u8]) -> Result<Speech<'a>, Fault> {
        let (speech, strings) = self.decode(body)?;
        speech.accept(&strings)?;
        Ok(speech)
    }

    /// Whether `read` would take `body`.
    pub(crate) fn check(self, body: &[u8]) -> Result<(), Fault> {
        self.decode(body).map(drop)
    }

    /// Reads a request whose text is still to come; that of `body` stands in.
    pub(crate) fn read_live(self, body: &[u8]) -> Result<Speech<'a>, Fault> {
        let (speech, mut strings) = self.decode(body)?;
        strings[0].clear();
        speech.accept(&strings)?;
        Ok(speech)
    }

    fn decode(self, body: &[u8]) -> Result<(Speech<'a>, Strings), Fault> {
        let internal = || Fault::Threw("speech decoder failed".into());
        let given = &self.runner.conditioning;
        // SAFETY: see above.
        let default_voice = unsafe { given.default_voice.get() }.ok_or_else(internal)?;
        let names: Vec<_> = self.voices().iter().map(|name| GufoSpeechText::new(name)).collect();
        // SAFETY: the service keeps its voices.
        let voices = unsafe { Voices::new(&names) }.ok_or_else(internal)?;
        let conditioning = Conditioning {
            voices,
            default_voice,
            unconditioned: given.unconditioned != 0,
            require_voice: given.require_voice != 0,
            reference_presets: given.reference_presets != 0,
            reference_audio: given.reference_audio,
            instructions: given.instructions,
        };
        let mut speech = Speech {
            speaker: self,
            request: Handle::new(self.runner).ok_or_else(|| Fault::Threw(NO_MEMORY.into()))?,
            options: self.runner.defaults,
        };
        let (failed, refusal) = (Cell::new(None), OnceCell::new());
        let strings = RefCell::new(None);
        let mut host =
            Reader { speech: &speech, failed: &failed, refusal: &refusal, strings: &strings };
        let decoded = speech_request::decode(body, &conditioning, speech.options, &mut host);
        match decoded {
            Ok(options) => speech.options = options,
            Err(speech_request::Failure::Rejected(Rejection { status, code, message })) => {
                let status = u16::try_from(status).map_err(|_| internal())?;
                let mut owned = Vec::new();
                if owned.try_reserve_exact(message.len()).is_err() {
                    return Err(Fault::Threw(NO_MEMORY.into()));
                }
                owned.extend_from_slice(&message);
                return Err(Fault::Rejected { status, code, message: owned });
            }
            Err(speech_request::Failure::Stopped) => {
                return Err(failed.take().map_or_else(internal, Fault::from));
            }
            Err(speech_request::Failure::Internal) => return Err(internal()),
        }
        let strings = strings.take().ok_or_else(internal)?;
        Ok((speech, strings))
    }
}

// SAFETY: `Speaker::new` requires a runner whose callbacks and context may be
// used from any thread; the service is shared between threads as it is.
#[allow(unsafe_code)]
unsafe impl Send for Speaker<'_> {}

/// The caller's request object.
struct Handle {
    request: NonNull<c_void>,
    free: unsafe extern "C" fn(*mut c_void),
}

// SAFETY: the C contract lets another thread run and free the request, and one
// thread at a time has it.
#[allow(unsafe_code)]
unsafe impl Send for Handle {}

#[allow(unsafe_code)]
impl Handle {
    fn new(runner: &GufoSpeechRunner) -> Option<Self> {
        let (new, free) = (runner.request_new?, runner.request_free?);
        // SAFETY: as for `Speaker`.
        Some(Self { request: NonNull::new(unsafe { new() })?, free })
    }
}

#[allow(unsafe_code)]
impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: `request_new` gave the request to this value alone.
        unsafe { (self.free)(self.request.as_ptr()) }
    }
}

/// The strings of a request: text, speaker, language, instructions and the
/// words of the reference.
type Strings = [Vec<u8>; 5];

/// Answers what the decoder asks.
struct Reader<'h, 'a> {
    speech: &'h Speech<'a>,
    failed: &'h Cell<Option<Failure>>,
    refusal: &'h OnceCell<String>,
    strings: &'h RefCell<Option<Strings>>,
}

impl<'h> Reader<'h, '_> {
    /// Whether the runner took `text`, with its reason when it did not.
    #[allow(unsafe_code)]
    fn ask(
        &self,
        ask: Option<AskFn>,
        text: &[u8],
    ) -> speech_request::Outcome<'h, Result<(), String>> {
        let Some(ask) = ask else { return Err(speech_request::Failure::Internal) };
        let (context, request) =
            (self.speech.speaker.runner.context, self.speech.request.request.as_ptr());
        // SAFETY: as for `Speaker`.
        match run(&mut |_| false, |sink| unsafe {
            ask(context, request, GufoServeBytes::new(text), sink)
        }) {
            Ok(_) => Ok(Ok(())),
            Err(Failure::Failed(reason)) => Ok(Err(reason)),
            Err(failure) => {
                self.failed.set(Some(failure));
                Err(speech_request::Failure::Stopped)
            }
        }
    }
}

impl<'h> speech_request::Host<'h> for Reader<'h, '_> {
    fn serves_model(&mut self, name: &str) -> speech_request::Outcome<'h, bool> {
        Ok(self.speech.speaker.service.core.serves(name.as_bytes()))
    }

    fn preset(&mut self, voice: &[u8]) -> speech_request::Outcome<'h, bool> {
        Ok(self.ask(self.speech.speaker.runner.preset, voice)?.is_ok())
    }

    fn reference_audio(
        &mut self,
        base64: &str,
    ) -> speech_request::Outcome<'h, Result<(), &'h [u8]>> {
        let taken = self.ask(self.speech.speaker.runner.reference, base64.as_bytes())?;
        Ok(taken.map_err(|reason| self.refusal.get_or_init(|| reason).as_bytes()))
    }

    #[allow(unsafe_code)]
    fn accept(&mut self, strings: &GufoSpeechStrings) -> speech_request::Outcome<'h, ()> {
        let GufoSpeechStrings { text, speaker, language, instruct, reference_text } = strings;
        // SAFETY: the decoder lends the strings for this call.
        let text_of = |text: &GufoSpeechText| unsafe { text.get() }.unwrap_or_default();
        let mut strings = Strings::default();
        for (copy, text) in
            strings.iter_mut().zip([text, speaker, language, instruct, reference_text])
        {
            let text = text_of(text);
            if copy.try_reserve_exact(text.len()).is_err() {
                self.failed.set(Some(Failure::Threw(NO_MEMORY.into())));
                return Err(speech_request::Failure::Stopped);
            }
            copy.extend_from_slice(text);
        }
        self.strings.replace(Some(strings));
        Ok(())
    }
}

/// A request that was read and may speak.
pub struct Speech<'a> {
    speaker: Speaker<'a>,
    request: Handle,
    options: GufoSpeechOptions,
}

impl Speech<'_> {
    #[allow(unsafe_code)]
    fn accept(&self, strings: &Strings) -> Result<(), Fault> {
        let accept = self.speaker.runner.accept.ok_or(Fault::Raised)?;
        let [text, speaker, language, instruct, reference_text] =
            strings.each_ref().map(|text| GufoSpeechText::new(text));
        let strings = GufoSpeechStrings { text, speaker, language, instruct, reference_text };
        // SAFETY: as for `Speaker`.
        run(&mut |_| false, |sink| unsafe {
            accept(self.request.request.as_ptr(), &raw const strings, &raw const self.options, sink)
        })?;
        Ok(())
    }

    pub fn format(&self) -> Format {
        match (self.options.pcm != 0, self.options.sse != 0) {
            (false, _) => Format::Wav,
            (true, false) => Format::Pcm,
            (true, true) => Format::Events,
        }
    }

    /// Runs the model in its turn. `on_audio` gets samples as they are made,
    /// `on_result` all of them.
    pub(crate) fn run(&self, listener: &dyn Listener, streamed: bool) -> Result<(), Fault> {
        self.run_with(listener, streamed, false)
    }

    /// As `run`, streamed, with the text that `listener` hands over.
    pub(crate) fn run_live(&self, listener: &dyn Listener) -> Result<(), Fault> {
        self.run_with(listener, true, true)
    }

    fn run_with(&self, listener: &dyn Listener, streamed: bool, live: bool) -> Result<(), Fault> {
        let call = Running { speech: self, listener, streamed, live, failure: Cell::new(None) };
        let failure = |code: &'static str| match call.failure.take() {
            Some(Failure::Failed(message)) => Fault::Failed { code, message },
            Some(failure) => failure.into(),
            None => Fault::Raised,
        };
        match self.speaker.service.run(&call) {
            Outcome::Ok => Ok(()),
            Outcome::InvalidResult => {
                Err(Fault::Failed { code: "invalid_audio", message: WRONG_RATE.into() })
            }
            _ => Err(failure("generation_failed")),
        }
    }

    /// Speaks to the end, then gives the audio as a WAV file.
    pub fn whole(&self, cancelled: &(dyn Fn() -> bool + Sync)) -> Result<Spoken, Fault> {
        let started = Instant::now();
        let whole = Whole { cancelled, made: Mutex::default() };
        match self.run(&whole, false) {
            Ok(()) => {}
            Err(Fault::Failed { .. }) if cancelled() => return Err(Fault::Cancelled),
            Err(fault) => return Err(fault),
        }
        let made = whole.made.into_inner().unwrap_or_else(PoisonError::into_inner);
        let Some(Made { wav, audio_ms, codec_steps }) = made else { return Err(Fault::Raised) };
        let wav = wav.map_err(|refused| match refused {
            Refused::NoMemory => Fault::Threw(NO_MEMORY.into()),
            Refused::Invalid => {
                Fault::Failed { code: "invalid_audio", message: INVALID_AUDIO.into() }
            }
        })?;
        Ok(Spoken { wav, codec_steps, audio_ms, synthesis_ms: started.elapsed().as_millis() })
    }

    /// Speaks into `write`, which returns false once the client has left.
    pub fn stream(
        &self,
        cancelled: &(dyn Fn() -> bool + Sync),
        write: &mut Write<'_>,
    ) -> Result<Streamed, Fault> {
        let started = Instant::now();
        let events = self.format() == Format::Events;
        let stream = Stream {
            events,
            cancelled,
            write: Mutex::new(write),
            samples: AtomicUsize::new(0),
            disconnected: AtomicBool::new(false),
            refused: Mutex::default(),
        };
        let mut end = Streamed::default();
        let ended = self.run(&stream, true);
        let refused = *stream.refused.lock().unwrap_or_else(PoisonError::into_inner);
        if refused == Some(Refused::NoMemory) {
            return Err(Fault::Threw(NO_MEMORY.into()));
        }
        match ended {
            Ok(()) if events => {
                stream
                    .write(b"event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\"}\n\n");
            }
            Ok(()) => {}
            Err(Fault::Failed { code, message }) => {
                let invalid = refused == Some(Refused::Invalid);
                end.error = Some(match () {
                    () if invalid => "invalid_audio",
                    () if code == "invalid_audio" => code,
                    () if stream.cancelled() => "cancelled",
                    () => code,
                });
                if events && !stream.cancelled() {
                    let message = if invalid { INVALID_AUDIO } else { &message };
                    let event = gufo_speech_stream::error_event(message);
                    end.told = stream.write(format!("event: error\ndata: {event}\n\n").as_bytes());
                }
            }
            Err(fault) => return Err(fault),
        }
        end.audio_ms =
            duration_ms(stream.samples.load(Ordering::Acquire), self.speaker.service.sample_rate());
        end.synthesis_ms = started.elapsed().as_millis();
        Ok(end)
    }
}

fn duration_ms(samples: usize, rate: u32) -> u64 {
    let (samples, rate) = (samples as u64, u64::from(rate));
    samples.checked_div(rate).map_or(0, |seconds| seconds * 1000 + samples % rate * 1000 / rate)
}

/// Mono PCM16 in a WAV file, unless a sample is not finite or the file would
/// be too large.
fn wav(samples: &[f32], rate: u32) -> Result<Vec<u8>, Refused> {
    let data = u32::try_from(samples.len()).ok().and_then(|count| count.checked_mul(2));
    let data = data.filter(|_| rate != 0).ok_or(Refused::Invalid)?;
    let mut out = Vec::new();
    out.try_reserve_exact(44 + samples.len() * 2).map_err(|_| Refused::NoMemory)?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&data.wrapping_add(36).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&rate.wrapping_mul(2).to_le_bytes());
    out.extend_from_slice(b"\x02\0\x10\0data");
    out.extend_from_slice(&data.to_le_bytes());
    pcm::append(samples, &mut out)?;
    Ok(out)
}

/// Who hears one request. The calls may come from any thread.
pub(crate) trait Listener: Sync {
    fn cancelled(&self) -> bool;
    fn on_audio(&self, _samples: &[f32]) -> bool {
        true
    }
    /// Waits for the next text of a live request.
    fn next_text(&self, _wait: Duration) -> Input {
        Input::End
    }
    fn on_result(&self, _samples: &[f32], _rate: u32, _codec_steps: usize) {}
}

struct Made {
    wav: Result<Vec<u8>, Refused>,
    audio_ms: u64,
    codec_steps: usize,
}

struct Whole<'c> {
    cancelled: &'c (dyn Fn() -> bool + Sync),
    made: Mutex<Option<Made>>,
}

impl Listener for Whole<'_> {
    fn cancelled(&self) -> bool {
        (self.cancelled)()
    }

    fn on_result(&self, samples: &[f32], rate: u32, codec_steps: usize) {
        let audio_ms = duration_ms(samples.len(), rate);
        let made = Made { wav: wav(samples, rate), audio_ms, codec_steps };
        *self.made.lock().unwrap_or_else(PoisonError::into_inner) = Some(made);
    }
}

/// The event that carries PCM; `None` when memory is refused.
fn delta(audio: &[u8]) -> Option<Vec<u8>> {
    const HEAD: &[u8] =
        b"event: speech.audio.delta\ndata: {\"type\":\"speech.audio.delta\",\"audio\":\"";
    const TAIL: &[u8] = b"\",\"response_format\":\"pcm\"}\n\n";
    let len = gufo_base64::encoded_len(audio.len())?;
    let mut event = Vec::new();
    event.try_reserve_exact(HEAD.len().checked_add(len)?.checked_add(TAIL.len())?).ok()?;
    event.extend_from_slice(HEAD);
    event.resize(HEAD.len() + len, 0);
    gufo_base64::encode(audio, &mut event[HEAD.len()..]);
    event.extend_from_slice(TAIL);
    Some(event)
}

struct Stream<'c, 'w> {
    events: bool,
    cancelled: &'c (dyn Fn() -> bool + Sync),
    write: Mutex<&'w mut Write<'w>>,
    samples: AtomicUsize,
    disconnected: AtomicBool,
    /// Why the last samples have no encoding.
    refused: Mutex<Option<Refused>>,
}

impl Stream<'_, '_> {
    fn write(&self, bytes: &[u8]) -> bool {
        (self.write.lock().unwrap_or_else(PoisonError::into_inner))(bytes)
    }
}

impl Listener for Stream<'_, '_> {
    fn cancelled(&self) -> bool {
        self.disconnected.load(Ordering::Acquire) || (self.cancelled)()
    }

    fn on_audio(&self, samples: &[f32]) -> bool {
        if (self.cancelled)() {
            return false;
        }
        let encoded = pcm::encode(samples).and_then(|audio| {
            if self.events { delta(&audio).ok_or(Refused::NoMemory) } else { Ok(audio) }
        });
        let bytes = match encoded {
            Ok(bytes) => bytes,
            Err(refused) => {
                *self.refused.lock().unwrap_or_else(PoisonError::into_inner) = Some(refused);
                return false;
            }
        };
        let sent = self.write(&bytes);
        self.disconnected.store(!sent, Ordering::Release);
        self.samples.fetch_add(samples.len(), Ordering::AcqRel);
        sent
    }
}

/// One running call of a request.
struct Running<'c, 'a> {
    speech: &'c Speech<'a>,
    listener: &'c dyn Listener,
    streamed: bool,
    live: bool,
    failure: Cell<Option<Failure>>,
}

impl Request for Running<'_, '_> {
    fn cancelled(&self) -> Result<bool, Raised> {
        Ok(self.listener.cancelled())
    }

    #[allow(unsafe_code)]
    fn run(&self) -> Result<Report, Raised> {
        let runner = self.speech.speaker.runner;
        let speak = runner.run.ok_or(Raised)?;
        let mut report = GufoAudioReport::default();
        let events = GufoSpeechEvents {
            call: (&raw const self.listener).cast_mut().cast(),
            cancelled,
            on_audio: self.streamed.then_some(on_audio),
            next_text: self.live.then_some(next_text),
            on_result,
        };
        // SAFETY: as for `Speaker`; `events` and `report` outlive the call.
        let ended = run(&mut |_| false, |sink| unsafe {
            speak(
                runner.context,
                self.speech.request.request.as_ptr(),
                &raw const events,
                &raw mut report,
                sink,
            )
        });
        match ended {
            Ok(_) => {}
            Err(failure @ Failure::Failed(_)) => {
                self.failure.set(Some(failure));
                report.ok = false;
            }
            Err(failure) => {
                self.failure.set(Some(failure));
                return Err(Raised);
            }
        }
        Ok(report.into())
    }

    fn set_error(&self, message: &[u8]) {
        let message = String::from_utf8_lossy(message).into_owned();
        self.failure.set(Some(Failure::Failed(message)));
    }
}

// SAFETY (the four callbacks): `call` is the listener of the running call, and
// the runner lends the audio.
#[allow(unsafe_code)]
unsafe extern "C" fn cancelled(call: *mut c_void) -> bool {
    // SAFETY: see above.
    guard_or(true, || Some(unsafe { call.cast::<&dyn Listener>().as_ref()? }.cancelled()))
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_audio(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool {
    guard_or(false, || {
        // SAFETY: see above.
        let (listener, samples) =
            unsafe { (call.cast::<&dyn Listener>().as_ref()?, input(samples, sample_count)?) };
        Some(listener.on_audio(samples))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn next_text(
    call: *mut c_void,
    wait_ms: u64,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
) -> GufoAudioInput {
    guard_or(GufoAudioInput::Cancelled, || {
        // SAFETY: see above.
        let listener = unsafe { call.cast::<&dyn Listener>().as_ref()? };
        Some(match listener.next_text(Duration::from_millis(wait_ms)) {
            Input::Text(text) => {
                // SAFETY: the runner's callback, valid with its context during
                // the call; the range outlives it.
                unsafe { write(write_ctx, text.as_ptr(), text.len()) };
                GufoAudioInput::Text
            }
            Input::Waiting => GufoAudioInput::Waiting,
            Input::End => GufoAudioInput::End,
            Input::Cancelled => GufoAudioInput::Cancelled,
        })
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_result(call: *mut c_void, audio: *const GufoSpeechAudio) {
    guard_or((), || {
        // SAFETY: see above.
        let (listener, audio) =
            unsafe { (call.cast::<&dyn Listener>().as_ref()?, audio.as_ref()?) };
        // SAFETY: see above.
        let samples = unsafe { input(audio.samples, audio.sample_count) }?;
        listener.on_result(samples, audio.sample_rate, audio.codec_steps);
        Some(())
    });
}
