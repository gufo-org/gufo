//! The service behind `gufo serve audio-generation`, `frame-postprocess` and
//! `object-generation`: the job store, the steps around the model runner
//! (decoding, the frame order, encoding, WAV files), the FFmpeg calls, and
//! the launch.
//!
//! The runner, its inputs and results, and the processes stay in C++, reached
//! through callbacks. Frames are read into and written from the buffers the
//! C++ side keeps. `include/gufo/media_service.h` is the C interface and
//! `cpp/` the C++ side.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod audio;
mod check;
mod ffi;
mod ffmpeg;
mod frames;
mod jobs;
mod launch;
mod number;
mod object;
mod os;
mod wav;
mod work;

#[cfg(test)]
mod tests;
