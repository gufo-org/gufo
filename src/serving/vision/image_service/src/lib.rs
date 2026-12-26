//! The image service of `gufo serve image`: the names a server answers to,
//! the bounds of a request, what the model can do, the adapters, one
//! generation at a time, and the images, seeds and log lines of a request.
//! Also the launch.
//!
//! The model runner stays in C++, and so do a request's images and the
//! pixels a runner returns: the service reads and composites them in place.
//! `include/gufo/image_service.h` is the C interface; [`model`] calls it.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod adapters;
mod ffi;
mod gate;
mod generate;
mod launch;
mod model;
mod numbers;
mod pixels;
mod request;
mod service;

pub use adapters::{Adapter, Adapters, Listing, Schedule};
pub use ffi::{
    GufoImage, GufoImageAdapter, GufoImageAdapterInfo, GufoImageCancel, GufoImageHost,
    GufoImageLoraFn, GufoImageMetrics, GufoImageModel, GufoImageOptions, GufoImagePixels,
};
pub use generate::{Job, Label, Metrics, Rendered};
pub use launch::{LaunchConfig, serve};
pub use model::{Canvas, GufoImageService};
pub use numbers::shortest;
pub use pixels::{Pixels, encode_png};
pub use request::{Background, Lora, Request, check};
pub use service::{AdapterInfo, Capabilities, Model, Service};

/// Why a call has no result, with the message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The client's or the command line's mistake.
    Invalid(Vec<u8>),
    NoGpuMemory(Vec<u8>),
    /// To the request that ran into the loss and to every later one.
    DeviceLost,
    /// The client left before its images were finished.
    Cancelled,
    Failed(Vec<u8>),
    /// The model raised something without a message.
    Unknown,
}

pub(crate) fn invalid<T>(message: impl Into<Vec<u8>>) -> Result<T, Failure> {
    Err(Failure::Invalid(message.into()))
}

pub(crate) fn failed<T>(message: impl Into<Vec<u8>>) -> Result<T, Failure> {
    Err(Failure::Failed(message.into()))
}

#[cfg(test)]
mod recorded;
#[cfg(test)]
mod tests;
