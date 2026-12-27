//! The transcription and speech services of `gufo serve`: readiness, the
//! names a server answers to, one request at a time where the model needs it,
//! audio files, results, metrics, voice presets, the socket sessions and the
//! launch.
//!
//! Only the models are in C++, behind the one table of `model/`
//! (`gufo/audio_model.h`): the service calls it on the thread of the request
//! and holds no lock meanwhile. `include/gufo/audio.h` is what C++ sees of the
//! services.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod audio_file;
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
mod speech_metrics;
mod speech_socket;
mod synthesis;
#[cfg(any(test, feature = "test-interface"))]
mod test_interface;
mod text_queue;
mod transcription;
mod transcription_socket;
pub mod voice_activity;
mod voice_socket;
mod voices;

pub use ffi::{GufoAudioFileSink, GufoAudioFileStatus, GufoAudioSamples, GufoAudioService};
pub use gate::{Gate, Refusal, Turn};
pub use gufo_audio_model::{AsrModel, Failure, GufoTranscript, TtsModel};
pub use launch::{Launch, LaunchConfig, Started, launch};
pub use metrics::{Session, SessionKind};
pub use request::{Outcome, Raised, Report, Request};
pub use speech_socket::{SocketEnd, serve_speech};
pub use synthesis::{Conditioning, Mode, Synthesis, SynthesisRunner, Variant};
pub use transcription::{Limits, Transcription, TranscriptionRunner};
pub use transcription_socket::serve_transcription;
pub use voice_socket::{VOICE_PAGE, serve_conversation};
pub use voices::{Named, Preset, Presets, Voice, VoiceSpecs};

/// A thread that runs the model. It gets the stack of a C++ thread, which is
/// four times the default of a Rust one.
fn model_thread() -> std::thread::Builder {
    std::thread::Builder::new().stack_size(8 << 20)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: gufo_ffi::testing::OneRefusal = gufo_ffi::testing::OneRefusal;

// MSVC leaves libopus, which `gufo-audio-decode` calls, to CMake; Cargo's test
// binary of this crate has to name it.
#[cfg(all(test, target_env = "msvc"))]
#[allow(unsafe_code)]
#[link(name = "opus")]
unsafe extern "C" {}
