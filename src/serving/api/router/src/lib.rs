//! The HTTP routes of `gufo serve`. An axum router picks the route; a route
//! not ported yet runs its C++ handler. Connections, bodies, limits and
//! timeouts are the transport's, `gufo-http-server`.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod app;
mod cache_events;
mod chat;
mod completions;
mod decision;
mod embeddings;
mod ffi;
mod form;
mod generation;
mod health;
mod host;
mod images;
mod json;
mod llama;
mod logprobs;
mod media;
mod media_request;
mod memory;
mod models;
mod painter;
mod reply;
mod rerank;
mod rerank_request;
mod sdapi;
mod serve;
mod service;
mod socket;
mod speech;
mod stod;
mod text;
mod transcription;
mod unavailable;
mod utf8;
mod video;
mod wire;

pub use decision::{DecideError, Decided, decide_body};
pub use ffi::*;
pub use serve::*;

#[cfg(test)]
mod connection_tests;
#[cfg(test)]
mod generation_tests;
#[cfg(test)]
mod media_tests;
#[cfg(test)]
mod serve_tests;
#[cfg(test)]
mod speech_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod text_fake;
#[cfg(test)]
mod text_tests;
#[cfg(test)]
mod transcription_tests;
#[cfg(test)]
mod transport_tests;
#[cfg(test)]
mod video_tests;

/// MSVC leaves libopus, which `gufo-audio-decode` calls, to CMake; Cargo's test
/// binary of this crate has to name it.
#[cfg(all(test, target_env = "msvc"))]
#[allow(unsafe_code)]
#[link(name = "opus")]
unsafe extern "C" {}
