//! One speech request of the audio API, for the HTTP route and the WebSocket.

use crate::audio_file::{Audio, Unread, decode_base64_wav};
use crate::ffi::GufoAudioService;
use crate::pcm::{self, Refused};
use crate::request::{Outcome, Raised, Report, Request};
pub use crate::speech_metrics::Flight;
use crate::speech_metrics::{Ran, Spoke, Timing};
use crate::synthesis::{Mode, Synthesis};
use crate::text_queue::Input;
use crate::voices::Preset;
use gufo_audio_model::{
    Failure, GufoAudioInput, GufoSpeechAudio, GufoSpeechEvents, GufoTtsInput, GufoTtsSampling,
    TtsModel, run, set,
};
use gufo_ffi::{guard_or, input};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use gufo_speech_request::{self as speech_request, Conditioning, Options, Rejection};
use gufo_speech_stream::Service;
use std::borrow::Cow;
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

const WRONG_RATE: &str = "TTS provider returned an invalid synthesis result";
/// As a C++ exception calls it.
const NO_MEMORY: &str = "std::bad_alloc";
const INVALID_AUDIO: &str = "Qwen3-TTS produced invalid audio";
/// The language of a request and a preset that name none.
const LANGUAGE: &[u8] = b"english";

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
    /// Any other exception.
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

/// A speech service with the model that speaks for it.
#[derive(Clone, Copy)]
pub struct Speaker<'a> {
    service: &'a Synthesis,
    model: &'a TtsModel,
}

impl<'a> Speaker<'a> {
    /// `None` for a service that does not speak or has no model.
    pub fn new(service: &'a GufoAudioService) -> Option<Self> {
        Self::of(service.synthesis()?)
    }

    fn of(service: &'a Synthesis) -> Option<Self> {
        Some(Self { service, model: service.model()? })
    }

    pub fn model_id(self) -> &'a [u8] {
        &self.service.core.names.primary
    }

    pub fn voices(self) -> &'a [Vec<u8>] {
        self.service.voices()
    }

    #[allow(unsafe_code)]
    pub fn backend(self) -> &'a [u8] {
        // SAFETY: the texts of a model's table live as long as the model.
        unsafe { self.model.backend.get() }.unwrap_or_default()
    }

    /// What a speech socket tells its client and checks.
    pub(crate) fn facts(self) -> Service {
        let given = self.service.conditioning();
        let describes = given.instructions == Mode::Required;
        Service {
            model_id: String::from_utf8_lossy(self.model_id()).into_owned(),
            sample_rate: self.service.sample_rate(),
            task_base: given.reference_audio != Mode::Unsupported || given.reference_presets,
            task_voice_design: describes,
            task_custom_voice: given.unconditioned && !describes,
            supports_text_streaming: self.service.text_streaming(),
        }
    }

    /// Reads the JSON `body` of a request.
    pub fn read(self, body: &[u8]) -> Result<Speech<'a>, Fault> {
        let given = self.service.conditioning();
        let conditioning = Conditioning {
            voices: self.voices(),
            default_voice: &given.default_voice,
            unconditioned: given.unconditioned,
            require_voice: given.require_voice,
            reference_presets: given.reference_presets,
            reference_audio: given.reference_audio,
            instructions: given.instructions,
        };
        let mut reader = Reader {
            service: self.service,
            reference: Reference::None,
            strings: Strings::default(),
        };
        let defaults = options(&self.model.defaults);
        match speech_request::decode(body, &conditioning, defaults, &mut reader) {
            Ok(options) => {
                let Reader { reference, strings, .. } = reader;
                Ok(Speech { speaker: self, options, strings, reference })
            }
            Err(speech_request::Failure::Rejected(Rejection { status, code, message })) => {
                let message = match message {
                    Cow::Owned(message) => message,
                    Cow::Borrowed(message) => {
                        copy(message).ok_or_else(|| Fault::Threw(NO_MEMORY.into()))?
                    }
                };
                Err(Fault::Rejected { status, code, message })
            }
            // The reader stops for nothing else.
            Err(speech_request::Failure::Stopped) => Err(Fault::Threw(NO_MEMORY.into())),
        }
    }

    /// Whether `read` would take `body`.
    pub(crate) fn check(self, body: &[u8]) -> Result<(), Fault> {
        self.read(body).map(drop)
    }

    /// Reads a request whose text is still to come; that of `body` stands in.
    pub(crate) fn read_live(self, body: &[u8]) -> Result<Speech<'a>, Fault> {
        let mut speech = self.read(body)?;
        speech.strings.text.clear();
        Ok(speech)
    }
}

/// What a request starts from.
fn options(defaults: &GufoTtsSampling) -> Options {
    Options {
        pcm: false,
        sse: false,
        speaker_embedding_only: false,
        sample: defaults.sample,
        predictor_sample: defaults.predictor_sample,
        seed: defaults.seed,
        max_new_tokens: defaults.max_new_tokens,
        top_k: defaults.top_k,
        predictor_top_k: defaults.predictor_top_k,
        temperature: defaults.temperature,
        top_p: defaults.top_p,
        predictor_temperature: defaults.predictor_temperature,
        predictor_top_p: defaults.predictor_top_p,
        repetition_penalty: defaults.repetition_penalty,
    }
}

fn sampling(options: &Options) -> GufoTtsSampling {
    GufoTtsSampling {
        max_new_tokens: options.max_new_tokens,
        sample: options.sample,
        predictor_sample: options.predictor_sample,
        seed: options.seed,
        top_k: options.top_k,
        predictor_top_k: options.predictor_top_k,
        temperature: options.temperature,
        top_p: options.top_p,
        predictor_temperature: options.predictor_temperature,
        predictor_top_p: options.predictor_top_p,
        repetition_penalty: options.repetition_penalty,
    }
}

/// `None` without memory.
fn copy(text: &[u8]) -> Option<Vec<u8>> {
    let mut copy = Vec::new();
    copy.try_reserve_exact(text.len()).ok()?;
    copy.extend_from_slice(text);
    Some(copy)
}

/// The strings of a request, as its body has them.
#[derive(Default)]
struct Strings {
    text: Vec<u8>,
    speaker: Vec<u8>,
    language: Vec<u8>,
    instruct: Vec<u8>,
    reference_text: Vec<u8>,
}

/// The recording whose voice a request takes.
enum Reference<'a> {
    None,
    /// That of a registered voice, which has its own text.
    Preset(&'a Preset),
    /// The body's.
    Body(Audio),
}

/// Answers what the decoder asks.
struct Reader<'a> {
    service: &'a Synthesis,
    reference: Reference<'a>,
    strings: Strings,
}

impl speech_request::Host for Reader<'_> {
    fn serves_model(&mut self, name: &str) -> speech_request::Outcome<bool> {
        Ok(self.service.core.serves(name.as_bytes()))
    }

    fn preset(&mut self, voice: &[u8]) -> speech_request::Outcome<bool> {
        let Some(preset) = self.service.presets().get(voice) else { return Ok(false) };
        self.reference = Reference::Preset(preset);
        Ok(true)
    }

    fn reference_audio(&mut self, base64: &str) -> speech_request::Outcome<Result<(), Vec<u8>>> {
        match decode_base64_wav(base64.as_bytes()) {
            Ok(audio) => {
                self.reference = Reference::Body(audio);
                Ok(Ok(()))
            }
            Err(Unread::Invalid(reason)) => Ok(Err(reason.into_bytes())),
            Err(Unread::NoMemory) => Err(speech_request::Failure::Stopped),
        }
    }

    fn accept(&mut self, strings: &speech_request::Strings<'_>) -> speech_request::Outcome<()> {
        let copy = |text| copy(text).ok_or(speech_request::Failure::Stopped);
        self.strings = Strings {
            text: copy(strings.text)?,
            speaker: copy(strings.speaker)?,
            language: copy(strings.language)?,
            instruct: copy(strings.instruct)?,
            reference_text: copy(strings.reference_text)?,
        };
        Ok(())
    }
}

/// A request that was read and may speak.
pub struct Speech<'a> {
    speaker: Speaker<'a>,
    options: Options,
    strings: Strings,
    reference: Reference<'a>,
}

impl Speech<'_> {
    /// The request as the model takes it, which borrows from this one.
    fn input(&self) -> GufoTtsInput {
        let Strings { text, speaker, language, instruct, reference_text } = &self.strings;
        // A preset carries its reference; otherwise it is the body's.
        let (audio, preset) = match &self.reference {
            Reference::None => (None, None),
            Reference::Preset(preset) => (Some(&preset.audio), Some(*preset)),
            Reference::Body(audio) => (Some(audio), None),
        };
        let (reference_text, speaker_embedding_only) = preset
            .map_or((reference_text, self.options.speaker_embedding_only), |preset| {
                (&preset.text, preset.speaker_embedding_only)
            });
        // A registered voice may declare the language it speaks, which spares
        // callers from repeating it: an Italian voice named without a language
        // would otherwise speak English. The request's own language still
        // wins, so one voice can speak another language on purpose.
        let language = [Some(language), preset.map(|preset| &preset.language)]
            .into_iter()
            .flatten()
            .find(|language| !language.is_empty())
            .map_or(LANGUAGE, Vec::as_slice);
        let samples = audio.map_or(&[][..], |audio| &audio.samples);
        GufoTtsInput {
            text: GufoServeBytes::new(text),
            speaker: GufoServeBytes::new(speaker),
            language: GufoServeBytes::new(language),
            instruct: GufoServeBytes::new(instruct),
            reference_samples: samples.as_ptr(),
            reference_sample_count: samples.len(),
            reference_sample_rate: audio.map_or(0, |audio| audio.sample_rate),
            reference_channels: audio.map_or(0, |audio| audio.channels),
            reference_text: GufoServeBytes::new(reference_text),
            speaker_embedding_only,
            sampling: sampling(&self.options),
        }
    }

    pub fn format(&self) -> Format {
        match (self.options.pcm, self.options.sse) {
            (false, _) => Format::Wav,
            (true, false) => Format::Pcm,
            (true, true) => Format::Events,
        }
    }

    pub fn admit(&self) -> Flight {
        self.speaker.service.metrics().admit()
    }

    /// Runs the model in its turn. `on_audio` gets samples as they are made,
    /// `on_result` all of them.
    pub(crate) fn run(
        &self,
        flight: &Flight,
        listener: &dyn Listener,
        streamed: bool,
    ) -> Result<(), Fault> {
        self.run_with(flight, listener, streamed, false)
    }

    /// As `run`, streamed, with the text that `listener` hands over.
    pub(crate) fn run_live(&self, flight: &Flight, listener: &dyn Listener) -> Result<(), Fault> {
        self.run_with(flight, listener, true, true)
    }

    fn run_with(
        &self,
        flight: &Flight,
        listener: &dyn Listener,
        streamed: bool,
        live: bool,
    ) -> Result<(), Fault> {
        let service = self.speaker.service;
        let call = Running {
            speech: self,
            listener,
            streamed,
            live,
            failure: Cell::new(None),
            tally: Tally::default(),
        };
        let failure = |code: &'static str| match call.failure.take() {
            Some(Failure::Failed(message)) => Fault::Failed { code, message },
            Some(failure) => failure.into(),
            None => Fault::Raised,
        };
        let outcome = service.run(&call);
        let tally = &call.tally;
        let queue_ended = tally.ran.get().copied().filter(|_| service.has_queue());
        let timing = Timing { queue_ended, first_audio: tally.first_audio.get().copied() };
        let ran = match (outcome, tally.audio.get()) {
            (Outcome::Ok, Some(&(rate, samples))) => Ran::Spoke(Spoke {
                audio_seconds: samples.max(tally.streamed.load(Ordering::Acquire)) as f64
                    / f64::from(rate),
                characters: tally.characters.load(Ordering::Acquire),
                live,
            }),
            _ if listener.cancelled() => Ran::Cancelled,
            _ => Ran::Failed,
        };
        flight.ran(ran, timing);
        match outcome {
            Outcome::Ok => Ok(()),
            Outcome::InvalidResult => {
                Err(Fault::Failed { code: "invalid_audio", message: WRONG_RATE.into() })
            }
            _ => Err(failure("generation_failed")),
        }
    }

    /// Speaks to the end, then gives the audio as a WAV file.
    pub fn whole(
        &self,
        flight: &Flight,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Spoken, Fault> {
        let started = Instant::now();
        let whole = Whole { cancelled, made: Mutex::default() };
        match self.run(flight, &whole, false) {
            Ok(()) => {}
            Err(Fault::Failed { .. }) if cancelled() => return Err(Fault::Cancelled),
            Err(fault) => return Err(fault),
        }
        let made = whole.made.into_inner().unwrap_or_else(PoisonError::into_inner);
        let Some(Made { wav, audio_ms, codec_steps }) = made else { return Err(Fault::Raised) };
        let wav = wav.map_err(|refused| {
            flight.failed();
            match refused {
                Refused::NoMemory => Fault::Threw(NO_MEMORY.into()),
                Refused::Invalid => {
                    Fault::Failed { code: "invalid_audio", message: INVALID_AUDIO.into() }
                }
            }
        })?;
        Ok(Spoken { wav, codec_steps, audio_ms, synthesis_ms: started.elapsed().as_millis() })
    }

    /// Speaks into `write`, which returns false once the client has left.
    pub fn stream(
        &self,
        flight: &Flight,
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
        let ended = self.run(flight, &stream, true);
        let refused = *stream.refused.lock().unwrap_or_else(PoisonError::into_inner);
        if refused == Some(Refused::NoMemory) {
            flight.failed();
            return Err(Fault::Threw(NO_MEMORY.into()));
        }
        if refused.is_some() {
            flight.failed();
        }
        match ended {
            Ok(()) if events => {
                let done = b"event: speech.audio.done\ndata: {\"type\":\"speech.audio.done\"}\n\n";
                let sent = stream.write(done);
                stream.disconnected.fetch_or(!sent, Ordering::AcqRel);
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
        if stream.disconnected.load(Ordering::Acquire) {
            flight.left();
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

#[derive(Default)]
struct Tally {
    /// When the model started, which ends the wait for its turn.
    ran: OnceLock<Instant>,
    first_audio: OnceLock<Instant>,
    audio: OnceLock<(u32, usize)>,
    /// Samples handed over as they were made. A runner that streams leaves its
    /// final result without samples.
    streamed: AtomicUsize,
    characters: AtomicU64,
}

impl Tally {
    fn add_characters(&self, text: &[u8]) {
        let count = std::str::from_utf8(text).map_or(text.len(), |text| text.chars().count());
        self.characters.fetch_add(count as u64, Ordering::AcqRel);
    }
}

/// One running call of a request.
struct Running<'c, 'a> {
    speech: &'c Speech<'a>,
    listener: &'c dyn Listener,
    streamed: bool,
    live: bool,
    failure: Cell<Option<Failure>>,
    tally: Tally,
}

impl Request for Running<'_, '_> {
    fn cancelled(&self) -> Result<bool, Raised> {
        Ok(self.listener.cancelled())
    }

    #[allow(unsafe_code)]
    fn run(&self) -> Result<Report, Raised> {
        let Speech { speaker: Speaker { model, .. }, strings, .. } = self.speech;
        self.tally.ran.get_or_init(Instant::now);
        self.tally.add_characters(&strings.text);
        let hearing = Hearing { listener: self.listener, tally: &self.tally };
        let events = GufoSpeechEvents {
            call: (&raw const hearing).cast_mut().cast(),
            cancelled,
            on_audio: self.streamed.then_some(on_audio),
            next_text: self.live.then_some(next_text),
            on_result,
        };
        let input = self.speech.input();
        let ended = set(model.speak).and_then(|speak| {
            // SAFETY: the table's own context, which any thread may use; the
            // input, what it borrows, and the events outlive the call.
            run(&mut |_| false, |out| unsafe {
                speak(model.context, &raw const input, &raw const events, out)
            })
        });
        let ok = ended.is_ok();
        if let Err(failure) = ended {
            let failed = matches!(failure, Failure::Failed(_));
            self.failure.set(Some(failure));
            if !failed {
                return Err(Raised);
            }
        }
        let rate = self.tally.audio.get().map(|&(rate, _)| rate);
        Ok(Report {
            ok,
            invalid: false,
            has_result: rate.is_some(),
            queue_ms: -1.0,
            total_ms: 0.0,
            audio_samples: 0,
            sample_rate: rate.unwrap_or_default(),
        })
    }

    fn set_error(&self, message: &[u8]) {
        let message = String::from_utf8_lossy(message).into_owned();
        self.failure.set(Some(Failure::Failed(message)));
    }
}

/// What the callbacks of a running call reach.
struct Hearing<'c> {
    listener: &'c dyn Listener,
    tally: &'c Tally,
}

// SAFETY (the four callbacks): `call` is the `Hearing` of the running call,
// which any thread may use, and the model lends the audio.
#[allow(unsafe_code)]
unsafe extern "C" fn cancelled(call: *mut c_void) -> bool {
    // SAFETY: see above.
    guard_or(true, || Some(unsafe { call.cast::<Hearing>().as_ref()? }.listener.cancelled()))
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_audio(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool {
    guard_or(false, || {
        // SAFETY: see above.
        let (hearing, samples) =
            unsafe { (call.cast::<Hearing>().as_ref()?, input(samples, sample_count)?) };
        hearing.tally.first_audio.get_or_init(Instant::now);
        hearing.tally.streamed.fetch_add(samples.len(), Ordering::AcqRel);
        Some(hearing.listener.on_audio(samples))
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
        let hearing = unsafe { call.cast::<Hearing>().as_ref()? };
        Some(match hearing.listener.next_text(Duration::from_millis(wait_ms)) {
            Input::Text(text) => {
                hearing.tally.add_characters(text.as_bytes());
                // SAFETY: the model's callback, valid with its context during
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
        let (hearing, audio) = unsafe { (call.cast::<Hearing>().as_ref()?, audio.as_ref()?) };
        let _ = hearing.tally.audio.set((audio.sample_rate, audio.sample_count));
        // SAFETY: see above.
        let samples = unsafe { input(audio.samples, audio.sample_count) }?;
        hearing.listener.on_result(samples, audio.sample_rate, audio.codec_steps);
        Some(())
    });
}

#[cfg(test)]
mod tests;
