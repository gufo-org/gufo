//! The transcription and speech services of `gufo serve`: readiness, the
//! names a server answers to, one request at a time where the runner needs
//! it, the result checks, metrics, voice presets and the launch.
//!
//! The model runner stays in C++, and so do a request's audio, text and
//! results: the service asks a [`Request`] to run, on the thread it was asked
//! on, and reads the [`Report`]. Audio and text a runner streams go from the
//! runner to its caller without passing here, and no lock is held while a
//! request runs. `include/gufo/audio.h` is the C interface and `cpp/` the C++
//! side.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod audio_file;
mod callback;
pub mod clip;
mod core;
mod ffi;
mod gate;
mod launch;
mod metrics;
pub mod pcm;
mod request;
pub mod resample;
pub mod speech;
mod speech_socket;
mod synthesis;
mod text_queue;
mod transcription;
mod transcription_socket;
pub mod voice_activity;
mod voice_socket;
mod voices;

pub use callback::{Failure, GufoAudioCall, GufoAudioSink};
pub use ffi::{
    GufoAudioFileSink, GufoAudioFileStatus, GufoAudioReport, GufoAudioSamples, GufoAudioService,
};
pub use gate::{Gate, Refusal, Turn};
pub use launch::{Launch, LaunchConfig, Started, launch};
pub use metrics::{Session, SessionKind};
pub use request::{Outcome, Raised, Report, Request};
pub use speech_socket::{SocketEnd, serve_speech};
pub use synthesis::{Conditioning, Mode, Synthesis, SynthesisRunner, Variant};
pub use transcription::{Limits, Transcription, TranscriptionRunner};
pub use transcription_socket::{GufoAudioTranscriber, serve_transcription};
pub use voice_socket::{GufoAudioConversation, VOICE_PAGE, serve_conversation};
pub use voices::{Named, Voice, VoiceSpecs};

#[cfg(test)]
mod tests;

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: gufo_ffi::testing::OneRefusal = gufo_ffi::testing::OneRefusal;

/// MSVC leaves libopus, which `gufo-audio-decode` calls, to CMake; Cargo's test
/// binary of this crate has to name it.
#[cfg(all(test, target_env = "msvc"))]
#[allow(unsafe_code)]
#[link(name = "opus")]
unsafe extern "C" {}
