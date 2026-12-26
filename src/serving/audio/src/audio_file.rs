//! Audio files in and out of the services: a reference recording, a file to
//! transcribe, and what a model gets of either.

use gufo_audio_decode::{Error, Formats, Info, Limits, decode};
use std::collections::TryReserveError;

use crate::resample::try_resample;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: u32,
    /// Interleaved.
    pub samples: Vec<f32>,
}

/// Why there is no audio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unread {
    /// The input is at fault, for this reason.
    Invalid(String),
    NoMemory,
}

impl From<TryReserveError> for Unread {
    fn from(_: TryReserveError) -> Self {
        Self::NoMemory
    }
}

fn invalid(reason: &str) -> Unread {
    Unread::Invalid(reason.into())
}

/// The most base64 text a reference recording may take.
const MAXIMUM_ENCODED_BYTES: usize = 12 << 20;

const REFERENCE: Limits = Limits {
    formats: Formats::PcmWav,
    max_channels: 8,
    min_sample_rate: 1,
    max_sample_rate: 192_000,
    max_seconds: 30,
    max_pcm_bits: 16,
};

/// The strict reader Qwen3-ASR has always used for PCM and float WAV, so the
/// samples of those files, and therefore their transcripts, do not change.
const TRANSCRIPTION_WAV: Limits =
    Limits { max_seconds: DEFAULT_TRANSCRIPTION_SECONDS, max_pcm_bits: 32, ..REFERENCE };

/// Everything else the shared decoder reads.
const TRANSCRIPTION_ENCODED: Limits = Limits { formats: Formats::All, ..TRANSCRIPTION_WAV };

/// The limit whose message counts minutes.
const DEFAULT_TRANSCRIPTION_SECONDS: u64 = 30 * 60;

enum Undecoded {
    Rejected(Error),
    NoMemory,
}

/// The samples of a stream as they are decoded.
struct Collected {
    audio: Audio,
    /// Keep the mean of each frame's channels only.
    mono: bool,
}

impl Collected {
    /// Adds whole frames.
    fn add(&mut self, info: &Info, samples: &[f32]) -> Result<(), TryReserveError> {
        let Audio { sample_rate, channels, samples: kept } = &mut self.audio;
        if kept.is_empty() {
            *sample_rate = info.sample_rate;
            *channels = if self.mono { 1 } else { info.channels };
            // The declared length, within the limits: a forged header reserves
            // address space that stays untouched.
            let declared = info.frames.saturating_mul(u64::from(*channels));
            kept.try_reserve_exact(usize::try_from(declared).unwrap_or(usize::MAX))?;
        }
        if self.mono {
            let frames = samples.chunks_exact(info.channels as usize);
            kept.try_reserve(frames.len())?;
            // The sum starts at +0, so silence is never -0.
            kept.extend(frames.map(|frame| {
                frame.iter().fold(0.0, |sum, sample| sum + sample) / info.channels as f32
            }));
        } else {
            kept.try_reserve(samples.len())?;
            kept.extend_from_slice(samples);
        }
        Ok(())
    }
}

fn read(
    bytes: &[u8],
    limits: &Limits,
    mono: bool,
    should_stop: &dyn Fn() -> bool,
) -> Result<Audio, Undecoded> {
    let audio = Audio { sample_rate: 0, channels: 0, samples: Vec::new() };
    let mut collected = Collected { audio, mono };
    let mut memory = Ok(());
    let decoded = decode(bytes, limits, &mut || should_stop(), &mut |info, samples| {
        memory = collected.add(info, samples);
        memory.is_ok()
    });
    memory.map_err(|_| Undecoded::NoMemory)?;
    decoded.map_err(Undecoded::Rejected)?;
    Ok(collected.audio)
}

fn reference_message(error: Error) -> &'static str {
    match error {
        Error::Unrecognized => "reference audio must be a RIFF WAV",
        Error::MalformedHeader => "reference WAV fmt is invalid",
        Error::UnsupportedCodec | Error::OutOfBounds | Error::NoAudio => {
            "reference WAV format is unsupported"
        }
        Error::UnsupportedLayout => "supports PCM16 or float32 interleaved WAV",
        Error::TooLong => "reference WAV must be at most 30 seconds",
        Error::Truncated => "reference WAV is truncated",
        Error::NonFinite => "reference WAV contains non-finite samples",
        Error::Stopped => "reference WAV could not be decoded",
    }
}

/// Reads a reference recording: PCM16 or float32 WAV of at most 30 seconds.
pub fn decode_wav(bytes: &[u8]) -> Result<Audio, Unread> {
    read(bytes, &REFERENCE, false, &|| false).map_err(|error| match error {
        Undecoded::Rejected(error) => invalid(reference_message(error)),
        Undecoded::NoMemory => Unread::NoMemory,
    })
}

/// [`decode_wav`] of base64 text, with or without a data URL's prefix.
pub fn decode_base64_wav(encoded: &[u8]) -> Result<Audio, Unread> {
    use gufo_base64::Error as Base64;
    let text = encoded.strip_prefix(b"data:audio/wav;base64,").unwrap_or(encoded);
    if text.is_empty() || text.len() > MAXIMUM_ENCODED_BYTES || !text.len().is_multiple_of(4) {
        return Err(invalid("reference audio base64 is invalid"));
    }
    let mut bytes = Vec::new();
    let capacity = gufo_base64::decoded_capacity(text.len());
    bytes.try_reserve_exact(capacity)?;
    bytes.resize(capacity, 0);
    // Nonzero bits under the padding are accepted here.
    match gufo_base64::decode(text, false, usize::MAX, &mut bytes) {
        Ok(len) => decode_wav(&bytes[..len]),
        Err(Base64::Padding | Base64::AfterPadding) => {
            Err(invalid("reference audio base64 padding is invalid"))
        }
        Err(Base64::Length | Base64::Character | Base64::NonCanonical | Base64::TooLong) => {
            Err(invalid("reference audio base64 is invalid"))
        }
    }
}

fn transcription_message(error: Error, maximum_seconds: u64) -> String {
    match error {
        Error::Unrecognized | Error::UnsupportedCodec | Error::UnsupportedLayout => {
            "audio must be WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus, WebM or M4A"
        }
        Error::MalformedHeader => "audio header is invalid",
        Error::OutOfBounds => "audio must have 1 to 8 channels and at most 192 kHz",
        Error::NoAudio => "audio contains no samples",
        Error::TooLong if maximum_seconds != DEFAULT_TRANSCRIPTION_SECONDS => {
            return format!("audio must be at most {maximum_seconds} seconds");
        }
        Error::TooLong => "audio must be at most 30 minutes",
        Error::Truncated => "audio is truncated",
        Error::NonFinite => "audio contains non-finite samples",
        Error::Stopped => "audio decoding was cancelled",
    }
    .into()
}

/// Reads a file to transcribe. Integer PCM and float32 WAV keep every channel;
/// other inputs are mixed down to mono while decoding. `should_stop` is asked
/// between packets.
pub fn decode_transcription(
    bytes: &[u8],
    maximum_seconds: u64,
    should_stop: &dyn Fn() -> bool,
) -> Result<Audio, Unread> {
    if maximum_seconds == 0 {
        return Err(invalid("maximum transcription duration must be positive"));
    }
    let strict = Limits { max_seconds: maximum_seconds, ..TRANSCRIPTION_WAV };
    let encoded = Limits { max_seconds: maximum_seconds, ..TRANSCRIPTION_ENCODED };
    // Only a container, codec or sample width the strict reader does not take
    // goes on to the shared decoder; a WAV it rejected for any other reason,
    // such as its length, would be rejected there too.
    match read(bytes, &strict, false, should_stop) {
        Err(Undecoded::Rejected(
            Error::Unrecognized | Error::UnsupportedCodec | Error::UnsupportedLayout,
        )) => read(bytes, &encoded, true, should_stop),
        read => read,
    }
    .map_err(|error| match error {
        Undecoded::Rejected(error) => {
            Unread::Invalid(transcription_message(error, maximum_seconds))
        }
        Undecoded::NoMemory => Unread::NoMemory,
    })
}

/// The mean of each frame's channels, at `rate` Hz.
pub fn mono(audio: &Audio, rate: u32) -> Result<Vec<f32>, Unread> {
    mix(audio.sample_rate, audio.channels, &audio.samples, rate)
}

/// [`mono`] of borrowed samples.
pub(crate) fn mix(
    sample_rate: u32,
    channels: u32,
    samples: &[f32],
    rate: u32,
) -> Result<Vec<f32>, Unread> {
    let width = channels as usize;
    if sample_rate == 0
        || width == 0
        || samples.is_empty()
        || !samples.len().is_multiple_of(width)
        || rate == 0
    {
        return Err(invalid("audio buffer is invalid"));
    }
    let mut mono = Vec::new();
    mono.try_reserve_exact(samples.len() / width)?;
    mono.extend(samples.chunks_exact(width).map(|frame| {
        let sum = frame.iter().fold(0.0, |sum, &sample| sum + f64::from(sample));
        (sum / f64::from(channels)) as f32
    }));
    Ok(try_resample(mono, sample_rate, rate)?)
}

/// The bytes before the samples of a WAV file.
const HEADER_BYTES: usize = 44;

/// A mono float32 WAV file that stores every sample bit for bit.
pub fn encode_mono_float_wav(samples: &[f32], rate: u32) -> Result<Vec<u8>, Unread> {
    let payload = u32::try_from(samples.len()).ok().and_then(|len| len.checked_mul(4));
    let riff = payload.and_then(|payload| payload.checked_add(36));
    let (Some(payload), Some(riff), 8_000..=192_000, false) =
        (payload, riff, rate, samples.is_empty())
    else {
        return Err(invalid("invalid mono float WAV dimensions"));
    };
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(HEADER_BYTES + size_of_val(samples))?;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&3u16.to_le_bytes()); // WAVE_FORMAT_IEEE_FLOAT
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * 4).to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&32u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&payload.to_le_bytes());
    for sample in samples {
        if !sample.is_finite() {
            return Err(invalid("mono float WAV sample is not finite"));
        }
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    Ok(bytes)
}

/// Audio at a model's input rate.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelAudio {
    /// Mono samples at 16 kHz.
    Pcm16k(Vec<f32>),
    /// A mono float32 WAV file at any other rate, of so many samples.
    Wav { file: Vec<u8>, samples: usize },
}

/// Mixes and resamples audio once, from its own rate to the model's.
pub fn for_model(audio: &Audio, rate: u32) -> Result<ModelAudio, Unread> {
    model_audio(mono(audio, rate)?, rate)
}

/// Mono samples at `rate` Hz in the form a model of that rate takes.
pub(crate) fn model_audio(samples: Vec<f32>, rate: u32) -> Result<ModelAudio, Unread> {
    if rate == 16_000 {
        return Ok(ModelAudio::Pcm16k(samples));
    }
    let file = encode_mono_float_wav(&samples, rate)?;
    Ok(ModelAudio::Wav { file, samples: samples.len() })
}
