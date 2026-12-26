//! What the Rust services and launchers of `gufo serve` share: the C++
//! server around a launch ([`LaunchHost`]), the launch whose caller owns its
//! service ([`with_launch`]) and the names a server answers to
//! ([`ServedNames`]). `include/gufo/serve_host.h` is the C side of a launch;
//! `cpp/serve_host.hpp` fills it from `ServeLaunchContext`.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod launch;
mod names;
mod owned;
mod server;

pub use ffi::{
    GufoServeBytes, GufoServeHost, GufoServeOpen, GufoServeServerOptions, GufoServeWriteFn,
    HostRef, NO_MEMORY, copy, gufo_serve_check_options, served_names, written,
};
pub use launch::{Exit, LaunchHost, OpenFailure, prepare, require_model};
pub use names::ServedNames;
pub use owned::{GufoServeLaunch, with_launch};
pub use server::{LogLevel, ServerOptions};
