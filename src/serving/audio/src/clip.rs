//! One transcription: the audio as the model takes it, the call in the
//! service's turn, and the result the model keeps.

use crate::audio_file::{self, ModelAudio, Unread};
use crate::ffi::GufoAudioService;
use crate::request::{Outcome, Raised, Report, Request};
use crate::transcription::Transcription;
use gufo_audio_model::{self as callback, Failure};
use gufo_audio_model::{GufoAsrInput, GufoAsrModel, GufoTranscript, GufoTranscriptionEvents, set};
use gufo_ffi::guard_or;
use gufo_serve_host::GufoServeBytes;
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::NonNull;

/// What the client of a stream makes of the text so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    GoOn,
    Stop,
    /// It does not extend the text that was sent, which ends the request with
    /// an exception of the model's side.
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

/// What the model shall make of its audio.
#[derive(Clone, Copy)]
pub(crate) struct Wanted<'a> {
    pub prompt: &'a [u8],
    /// Empty: the model detects it.
    pub language: &'a [u8],
    pub maximum_new_tokens: usize,
}

/// A result of the model, until dropped.
pub(crate) struct Heard<'a> {
    model: &'a GufoAsrModel,
    result: NonNull<c_void>,
}

// SAFETY (every call of a table below): the owner of the model promised that
// its functions are valid from any thread, a result goes back to the model it
// is from, and every range and pointer passed outlives the call.
#[allow(unsafe_code)]
impl Heard<'_> {
    fn facts(&self) -> GufoTranscript {
        let mut facts = GufoTranscript::NONE;
        if let Some(read) = self.model.result_read {
            // SAFETY: see above.
            unsafe { read(self.result.as_ptr(), &raw mut facts) };
        }
        facts
    }

    pub(crate) fn transcript(&self) -> Transcript<'_> {
        let facts = self.facts();
        // SAFETY: the result keeps both until it is freed.
        let (text, language) = unsafe { (facts.text.get(), facts.language.get()) };
        Transcript { text: text.unwrap_or_default(), language: language.unwrap_or_default(), facts }
    }

    fn timestamps(&self, segments: bool, words: bool) -> Result<String, Failure> {
        let timestamps = set(self.model.result_timestamps)?;
        // SAFETY: see above.
        callback::run(&mut |_| false, |out| unsafe {
            timestamps(self.result.as_ptr(), segments, words, out)
        })
    }
}

#[allow(unsafe_code)]
impl Drop for Heard<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.model.result_free {
            // SAFETY: `transcribe` gave the result to this value alone.
            unsafe { free(self.result.as_ptr()) }
        }
    }
}

/// One running call.
struct Running<'c, 'a> {
    model: Option<&'a GufoAsrModel>,
    audio: &'c ModelAudio,
    wanted: Wanted<'c>,
    listener: &'c dyn Listener,
    failure: Cell<Option<Failure>>,
    heard: Cell<Option<Heard<'a>>>,
}

impl Running<'_, '_> {
    #[allow(unsafe_code)]
    fn call(&self) -> Result<(), Failure> {
        let model = self.model.ok_or(Failure::Raised)?;
        let transcribe = set(model.transcribe)?;
        let (wav, pcm16k) = match self.audio {
            ModelAudio::Pcm16k(samples) => (&[][..], &samples[..]),
            ModelAudio::Wav { file, .. } => (&file[..], &[][..]),
        };
        let input = GufoAsrInput {
            wav: GufoServeBytes::new(wav),
            pcm16k: pcm16k.as_ptr(),
            pcm16k_count: pcm16k.len(),
            prompt: GufoServeBytes::new(self.wanted.prompt),
            language: GufoServeBytes::new(self.wanted.language),
            maximum_new_tokens: self.wanted.maximum_new_tokens,
        };
        let events = events(&self.listener);
        let mut result = std::ptr::null_mut();
        // SAFETY: see `Heard`.
        let ended = callback::run(&mut |_| false, |out| unsafe {
            transcribe(model.context, &raw const input, &raw const events, &raw mut result, out)
        });
        self.heard.set(NonNull::new(result).map(|result| Heard { model, result }));
        ended.map(drop)
    }
}

impl Request for Running<'_, '_> {
    fn cancelled(&self) -> Result<bool, Raised> {
        Ok(self.listener.cancelled())
    }

    fn run(&self) -> Result<Report, Raised> {
        let ended = self.call();
        let ok = ended.is_ok();
        if let Err(failure) = ended {
            let refused = matches!(failure, Failure::Failed(_));
            self.failure.set(Some(failure));
            if !refused {
                return Err(Raised);
            }
        }
        let heard = self.heard.take();
        let facts = heard.as_ref().map(Heard::facts);
        self.heard.set(heard);
        let GufoTranscript {
            invalid_audio,
            invalid_request,
            queue_ms,
            total_ms,
            audio_samples,
            sample_rate,
            ..
        } = facts.unwrap_or(GufoTranscript::NONE);
        Ok(Report {
            ok,
            invalid: invalid_audio || invalid_request,
            has_result: facts.is_some(),
            queue_ms,
            total_ms,
            audio_samples: audio_samples as u64,
            sample_rate,
        })
    }

    fn set_error(&self, message: &[u8]) {
        let message = String::from_utf8_lossy(message).into_owned();
        self.failure.set(Some(Failure::Failed(message)));
    }
}

/// Transcribes `audio` in the service's turn. A model that refused leaves a
/// result as well.
pub(crate) fn transcribe<'a>(
    service: &'a Transcription,
    audio: &ModelAudio,
    wanted: Wanted<'_>,
    listener: &dyn Listener,
) -> (Result<(), Failure>, Option<Heard<'a>>) {
    let call = Running {
        model: service.model(),
        audio,
        wanted,
        listener,
        failure: Cell::new(None),
        heard: Cell::new(None),
    };
    let ended = match service.run(&call) {
        Outcome::Ok => Ok(()),
        _ => Err(call.failure.take().unwrap_or(Failure::Raised)),
    };
    (ended, call.heard.take())
}

/// A transcription service, for the audio API.
#[derive(Clone, Copy)]
pub struct Transcriber<'a> {
    pub(crate) service: &'a Transcription,
}

impl<'a> Transcriber<'a> {
    /// `None` for a service that does not transcribe.
    pub fn new(service: &'a GufoAudioService) -> Option<Self> {
        Some(Self { service: service.transcription()? })
    }

    pub fn model_id(self) -> &'a [u8] {
        &self.service.core.names.primary
    }

    pub fn serves(self, model: &[u8]) -> bool {
        self.service.core.serves(model)
    }

    pub fn backend(self) -> &'a [u8] {
        self.service.backend()
    }

    pub fn default_new_tokens(self) -> usize {
        self.service.limits().default_new_tokens
    }

    pub fn maximum_new_tokens(self) -> usize {
        self.service.limits().maximum_new_tokens
    }

    /// Whether the model holds spoken conversations.
    pub fn converses(self) -> bool {
        self.service.supports_voice()
    }

    /// Decodes an audio file; fails with the reason it is invalid.
    ///
    /// Every model gets mono audio at its declared rate, whatever the client
    /// uploaded: Open WebUI sends MP3, browsers record WebM/Opus (#1418),
    /// Signal and iPhone voice notes are M4A/AAC (#1959). The upload is
    /// resampled once, straight to that rate.
    pub fn read(self, file: &[u8], listener: &dyn Listener) -> Result<Clip<'a>, Failure> {
        let limits = self.service.limits();
        let stop = || listener.cancelled();
        let audio = audio_file::decode_transcription(file, limits.maximum_audio_seconds, &stop)
            // Out-of-range float samples can resample past the float range.
            .and_then(|audio| audio_file::for_model(&audio, limits.input_sample_rate))
            .map_err(|unread| match unread {
                Unread::Invalid(reason) => Failure::Failed(reason),
                Unread::NoMemory => Failure::no_memory(),
            })?;
        Ok(Clip { transcriber: self, audio, heard: None })
    }
}

/// Audio to transcribe, then its transcript.
pub struct Clip<'a> {
    transcriber: Transcriber<'a>,
    audio: ModelAudio,
    heard: Option<Heard<'a>>,
}

/// A result as the model left it.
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

impl Clip<'_> {
    /// Transcribes in the service's turn.
    pub fn run(
        &mut self,
        prompt: &[u8],
        language: &[u8],
        maximum_new_tokens: usize,
        listener: &dyn Listener,
    ) -> Result<(), Unheard> {
        let wanted = Wanted { prompt, language, maximum_new_tokens };
        let service = self.transcriber.service;
        let (ended, heard) = transcribe(service, &self.audio, wanted, listener);
        self.heard = heard;
        ended.map_err(|failure| {
            let invalid = match self.transcript().facts {
                GufoTranscript { invalid_audio: true, .. } => Some("invalid_audio_input"),
                GufoTranscript { invalid_request: true, .. } => {
                    Some("invalid_transcription_request")
                }
                _ => None,
            };
            Unheard { failure, invalid }
        })
    }

    /// An empty one before the model answered.
    pub fn transcript(&self) -> Transcript<'_> {
        let none = Transcript { text: &[], language: &[], facts: GufoTranscript::NONE };
        self.heard.as_ref().map_or(none, Heard::transcript)
    }

    /// The times and further facts of the transcript as a JSON object; fails
    /// with the reason they are invalid.
    pub fn timestamps(&self, segments: bool, words: bool) -> Result<String, Failure> {
        self.heard.as_ref().ok_or(Failure::Raised)?.timestamps(segments, words)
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
// model lends the text.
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
