//! The C interface of [`crate::audio_file`].

use crate::audio_file::{
    Audio, ModelAudio, Unread, decode_base64_wav, decode_transcription, decode_wav,
    encode_mono_float_wav, mix, model_audio,
};
use gufo_ffi::{guard_or, input};
use gufo_serve_host::GufoServeBytes;
use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoAudioFileStatus {
    Ok = 0,
    Invalid = 1,
    NoMemory = 2,
    Internal = 3,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioSamples {
    pub sample_rate: u32,
    pub channels: u32,
    pub samples: *const f32,
    pub sample_count: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioFileSink {
    pub context: *mut c_void,
    pub on_samples:
        Option<unsafe extern "C" fn(context: *mut c_void, audio: *const GufoAudioSamples)>,
    pub on_file:
        Option<unsafe extern "C" fn(context: *mut c_void, file: GufoServeBytes, samples: usize)>,
    pub on_error: Option<unsafe extern "C" fn(context: *mut c_void, message: GufoServeBytes)>,
}

/// A caller's sink with every callback present, for one call.
struct Sink {
    context: *mut c_void,
    on_samples: unsafe extern "C" fn(*mut c_void, *const GufoAudioSamples),
    on_file: unsafe extern "C" fn(*mut c_void, GufoServeBytes, usize),
    on_error: unsafe extern "C" fn(*mut c_void, GufoServeBytes),
}

#[allow(unsafe_code)]
impl Sink {
    /// # Safety
    /// `sink` is null or valid, and its callbacks may be called with its
    /// context for as long as the result lives.
    unsafe fn from_ptr(sink: *const GufoAudioFileSink) -> Option<Self> {
        // SAFETY: as the caller guarantees.
        let GufoAudioFileSink { context, on_samples, on_file, on_error } =
            *unsafe { sink.as_ref() }?;
        Some(Self { context, on_samples: on_samples?, on_file: on_file?, on_error: on_error? })
    }

    fn samples(&self, sample_rate: u32, channels: u32, samples: &[f32]) {
        let audio = GufoAudioSamples {
            sample_rate,
            channels,
            samples: samples.as_ptr(),
            sample_count: samples.len(),
        };
        // SAFETY: the caller's callback and context, with a range that
        // outlives the call.
        unsafe { (self.on_samples)(self.context, &raw const audio) }
    }

    fn file(&self, file: &[u8], samples: usize) {
        // SAFETY: as in `samples`.
        unsafe { (self.on_file)(self.context, GufoServeBytes::new(file), samples) }
    }

    /// Hands over what `result` holds, through `take` if it is a value.
    fn finish<T>(&self, result: Result<T, Unread>, take: impl FnOnce(T)) -> GufoAudioFileStatus {
        match result {
            Ok(value) => {
                take(value);
                GufoAudioFileStatus::Ok
            }
            Err(Unread::Invalid(message)) => {
                // SAFETY: as in `samples`.
                unsafe { (self.on_error)(self.context, GufoServeBytes::new(message.as_bytes())) };
                GufoAudioFileStatus::Invalid
            }
            Err(Unread::NoMemory) => GufoAudioFileStatus::NoMemory,
        }
    }

    fn audio(&self, result: Result<Audio, Unread>) -> GufoAudioFileStatus {
        self.finish(result, |audio| {
            self.samples(audio.sample_rate, audio.channels, &audio.samples);
        })
    }
}

/// Mixes a caller's audio down to one channel at `rate` Hz; `None` for a null
/// pointer.
///
/// # Safety
/// `audio` is null or valid with its samples.
#[allow(unsafe_code)]
unsafe fn mono(audio: *const GufoAudioSamples, rate: u32) -> Option<Result<Vec<f32>, Unread>> {
    // SAFETY: as the caller guarantees.
    let audio = unsafe { audio.as_ref() }?;
    // SAFETY: as above.
    let samples = unsafe { input(audio.samples, audio.sample_count) }?;
    Some(mix(audio.sample_rate, audio.channels, samples, rate))
}

/// Reads a reference WAV, or its base64 text.
///
/// # Safety
/// `bytes` is readable; `sink` is null or valid, with callbacks that may be
/// called during the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_file_read_wav(
    bytes: GufoServeBytes,
    base64: bool,
    sink: *const GufoAudioFileSink,
) -> GufoAudioFileStatus {
    guard_or(GufoAudioFileStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let (bytes, sink) = unsafe { (bytes.get()?, Sink::from_ptr(sink)?) };
        Some(sink.audio(if base64 { decode_base64_wav(bytes) } else { decode_wav(bytes) }))
    })
}

/// Reads a file to transcribe.
///
/// # Safety
/// As for `gufo_audio_file_read_wav`; `should_stop` is null or may be called
/// with the sink's context during the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_file_read_transcription(
    bytes: GufoServeBytes,
    maximum_seconds: u64,
    should_stop: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
    sink: *const GufoAudioFileSink,
) -> GufoAudioFileStatus {
    guard_or(GufoAudioFileStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let (bytes, sink) = unsafe { (bytes.get()?, Sink::from_ptr(sink)?) };
        // SAFETY: as the caller guarantees.
        let stop = || should_stop.is_some_and(|stop| unsafe { stop(sink.context) });
        Some(sink.audio(decode_transcription(bytes, maximum_seconds, &stop)))
    })
}

/// Mixes audio down to one channel at `rate` Hz.
///
/// # Safety
/// `audio` is null or valid with its samples; `sink` as for
/// `gufo_audio_file_read_wav`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_file_mono(
    audio: *const GufoAudioSamples,
    rate: u32,
    sink: *const GufoAudioFileSink,
) -> GufoAudioFileStatus {
    guard_or(GufoAudioFileStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let (sink, mono) = unsafe { (Sink::from_ptr(sink)?, mono(audio, rate)?) };
        Some(sink.finish(mono, |samples| sink.samples(rate, 1, &samples)))
    })
}

/// Writes mono samples as a float32 WAV file.
///
/// # Safety
/// `samples` points to `sample_count` readable floats, or `sample_count` is 0;
/// `sink` as for `gufo_audio_file_read_wav`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_file_encode(
    samples: *const f32,
    sample_count: usize,
    rate: u32,
    sink: *const GufoAudioFileSink,
) -> GufoAudioFileStatus {
    guard_or(GufoAudioFileStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let (sink, samples) = unsafe { (Sink::from_ptr(sink)?, input(samples, sample_count)?) };
        let file = encode_mono_float_wav(samples, rate);
        Some(sink.finish(file, |file| sink.file(&file, samples.len())))
    })
}

/// Audio at a model's input rate: samples at 16 kHz, a file at another rate.
///
/// # Safety
/// As for `gufo_audio_file_mono`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_file_for_model(
    audio: *const GufoAudioSamples,
    rate: u32,
    sink: *const GufoAudioFileSink,
) -> GufoAudioFileStatus {
    guard_or(GufoAudioFileStatus::Internal, || {
        // SAFETY: as the caller guarantees.
        let (sink, mono) = unsafe { (Sink::from_ptr(sink)?, mono(audio, rate)?) };
        let audio = mono.and_then(|samples| model_audio(samples, rate));
        Some(sink.finish(audio, |audio| match audio {
            ModelAudio::Pcm16k(samples) => sink.samples(rate, 1, &samples),
            ModelAudio::Wav { file, samples } => sink.file(&file, samples),
        }))
    })
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::ptr::null;

    unsafe extern "C" fn on_samples(context: *mut c_void, audio: *const GufoAudioSamples) {
        // SAFETY: the tests pass a `String`, and the call lends its audio.
        let (seen, audio) = unsafe { (&mut *context.cast::<String>(), *audio) };
        // SAFETY: as above.
        let samples = unsafe { input(audio.samples, audio.sample_count) };
        seen.push_str(&format!("{} Hz x{} {samples:?}", audio.sample_rate, audio.channels));
    }
    unsafe extern "C" fn on_file(context: *mut c_void, file: GufoServeBytes, samples: usize) {
        // SAFETY: as in `on_samples`.
        let (seen, file) = unsafe { (&mut *context.cast::<String>(), file.get()) };
        seen.push_str(&format!("{:?} bytes of {samples}", file.map(<[u8]>::len)));
    }
    unsafe extern "C" fn on_error(context: *mut c_void, message: GufoServeBytes) {
        // SAFETY: as in `on_samples`.
        let (seen, message) = unsafe { (&mut *context.cast::<String>(), message.str_lossy()) };
        seen.push_str(&message.unwrap_or_default());
    }
    unsafe extern "C" fn stops(_: *mut c_void) -> bool {
        true
    }

    type Status = GufoAudioFileStatus;

    fn run(call: impl FnOnce(&GufoAudioFileSink) -> Status) -> (Status, String) {
        let mut seen = String::new();
        let sink = GufoAudioFileSink {
            context: (&raw mut seen).cast(),
            on_samples: Some(on_samples),
            on_file: Some(on_file),
            on_error: Some(on_error),
        };
        let status = call(&sink);
        (status, seen)
    }

    const STEREO: [f32; 4] = [0.5, 0.0, -1.0, 0.5];

    fn stereo() -> GufoAudioSamples {
        GufoAudioSamples {
            sample_rate: 16_000,
            channels: 2,
            samples: STEREO.as_ptr(),
            sample_count: STEREO.len(),
        }
    }

    #[test]
    fn each_call_hands_over_its_result() {
        let audio = stereo();
        // SAFETY: every range and callback here is valid during its call.
        unsafe {
            assert_eq!(
                run(|sink| gufo_audio_file_mono(&audio, 16_000, sink)),
                (Status::Ok, "16000 Hz x1 Some([0.25, -0.25])".into())
            );
            assert_eq!(
                run(|sink| gufo_audio_file_for_model(&audio, 16_000, sink)),
                (Status::Ok, "16000 Hz x1 Some([0.25, -0.25])".into())
            );
            assert_eq!(
                run(|sink| gufo_audio_file_for_model(&audio, 24_000, sink)),
                (Status::Ok, "Some(56) bytes of 3".into())
            );
            assert_eq!(
                run(|sink| gufo_audio_file_encode(STEREO.as_ptr(), 4, 8_000, sink)),
                (Status::Ok, "Some(60) bytes of 4".into())
            );
            let file = encode_mono_float_wav(&STEREO, 8_000).unwrap();
            assert_eq!(
                run(|sink| gufo_audio_file_read_wav(GufoServeBytes::new(&file), false, sink)),
                (Status::Ok, "8000 Hz x1 Some([0.5, 0.0, -1.0, 0.5])".into())
            );
            assert_eq!(
                run(|sink| gufo_audio_file_read_wav(GufoServeBytes::new(&file), true, sink)),
                (Status::Invalid, "reference audio base64 is invalid".into())
            );
            let transcription = |stop| {
                run(|sink| {
                    let file = GufoServeBytes::new(&file);
                    gufo_audio_file_read_transcription(file, 1, stop, sink)
                })
            };
            assert_eq!(
                transcription(None),
                (Status::Ok, "8000 Hz x1 Some([0.5, 0.0, -1.0, 0.5])".into())
            );
            assert_eq!(
                transcription(Some(stops)),
                (Status::Invalid, "audio decoding was cancelled".into())
            );
        }
    }

    #[test]
    fn a_broken_call_is_internal() {
        let audio = stereo();
        let broken = GufoAudioSamples { samples: null(), ..audio };
        let bytes = GufoServeBytes { data: null(), len: 3 };
        let internal = (Status::Internal, String::new());
        // SAFETY: null pointers are accepted, and the rest is valid.
        unsafe {
            assert_eq!(run(|sink| gufo_audio_file_mono(null(), 1, sink)), internal);
            assert_eq!(run(|sink| gufo_audio_file_mono(&broken, 1, sink)), internal);
            assert_eq!(run(|sink| gufo_audio_file_for_model(&broken, 1, sink)), internal);
            assert_eq!(run(|sink| gufo_audio_file_encode(null(), 1, 8_000, sink)), internal);
            assert_eq!(run(|sink| gufo_audio_file_read_wav(bytes, false, sink)), internal);
            assert_eq!(gufo_audio_file_mono(&audio, 16_000, null()), Status::Internal);
            assert_eq!(
                run(|sink| {
                    let sink = GufoAudioFileSink { on_error: None, ..*sink };
                    gufo_audio_file_mono(&audio, 16_000, &sink)
                }),
                internal
            );
        }
    }
}
