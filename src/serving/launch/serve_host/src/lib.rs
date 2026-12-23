//! What the Rust services and launchers of `gufo serve` share: the C++
//! server around a launch ([`LaunchHost`]) and the names a server answers to
//! ([`ServedNames`]). `include/gufo/serve_host.h` is the C side of a launch;
//! `cpp/serve_host.hpp` fills it from `ServeLaunchContext`.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod launch;
mod names;

pub use ffi::{
    GufoServeBytes, GufoServeHost, GufoServeOpen, GufoServeWriteFn, HostRef, served_names,
};
pub use launch::{Exit, LaunchHost, OpenFailure, prepare, require_model};
pub use names::ServedNames;
