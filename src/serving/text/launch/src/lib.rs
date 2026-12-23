//! The launch of `gufo serve llm`: which options are refused, in what order
//! and words, and the steps from the command line to a server. The model, the
//! port while it loads and the TP=2 pair stay in C++ ([`launch::TextHost`]);
//! `include/gufo/text_launch.h` is the C side.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod launch;
mod options;
#[cfg(test)]
mod tests;
mod tp;

pub use ffi::{GufoTextHost, GufoTextLaunch, GufoTextLoaded, GufoTextReasoning, gufo_text_launch};
