//! The service behind `gufo serve audio-generation`, `frame-postprocess` and
//! `object-generation`: the job store, the steps around the model runner
//! (decoding, the frame order, encoding, WAV files), the FFmpeg calls, and
//! the launch.
//!
//! The model stays in C++, reached through callbacks: it keeps what a request
//! holds and what it made, and frames are read into and written from its
//! buffers. C++ also starts the programs. `include/gufo/media_service.h` is
//! the C interface and `cpp/` the C++ side. The serve command owns the service
//! it starts.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod audio;
mod check;
pub mod ffi;
mod ffmpeg;
mod frames;
mod jobs;
mod launch;
mod model;
mod number;
mod object;
mod os;
mod service;
mod wav;
mod work;

pub use ffi::{
    GufoMediaHost, GufoMediaServiceOptions, gufo_media_service_free, gufo_media_service_launch,
    gufo_media_service_new,
};
pub use jobs::{Files, Record, Refusal, Status};
pub use model::{
    Audio, AudioRequest, Capability, Facts, Image, ObjectRequest, OptionKind, OptionValue, Refused,
    Support,
};
pub use service::{Created, GufoMediaService, Job, Prepared, ServeConfig, Upscaled, Video, serve};

#[cfg(test)]
mod tests;
