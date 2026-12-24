//! The image service of `gufo serve image`: the names a server answers to,
//! the bounds of a request, what the model can do, the adapters, one
//! generation at a time, and the images, seeds and log lines of a request.
//! Also the launch.
//!
//! The model runner stays in C++, and so do a request's images and the
//! pixels a runner returns: the service reads and composites them in place.
//! `include/gufo/image_service.h` is the C interface and `cpp/` the C++ side.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod adapters;
mod ffi;
mod gate;
mod generate;
mod launch;
mod numbers;
mod pixels;
mod request;
mod service;

pub use adapters::{Adapter, Adapters, Listing};
pub use ffi::GufoImageService;
pub use generate::{Job, Label, Metrics, Raised, Rendered};
pub use launch::{LaunchConfig, SelectFailure, launch};
pub use numbers::shortest;
pub use pixels::{Pixels, encode_png, write_mask};
pub use request::{Background, Lora, Request, check};
pub use service::{AdapterInfo, Capabilities, Model, Service};

/// Why a call has no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The client's or the command line's mistake.
    Invalid(Vec<u8>),
    Failed(&'static str),
    /// The C++ side raised an exception, which it rethrows after the call.
    Raised,
}

impl From<Raised> for Failure {
    fn from(Raised: Raised) -> Self {
        Self::Raised
    }
}

pub(crate) fn invalid<T>(message: impl Into<Vec<u8>>) -> Result<T, Failure> {
    Err(Failure::Invalid(message.into()))
}

#[cfg(test)]
mod recorded;
#[cfg(test)]
mod tests;
