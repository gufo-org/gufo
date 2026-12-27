//! The record of the served text model: its names, path, version, context
//! size, image and LoRA support, token limit, and the reasoning and sampling
//! defaults of requests that leave them out.
//!
//! A [`ModelRecord`] is one version and never changes. C++ still opens the
//! model and merges the sampling settings; it makes a new version when a
//! setting changes and shares it by reference count, so that a reader always
//! has a whole version. See `include/gufo/model_record.h`.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod record;

pub use ffi::{
    GufoModelBytes, GufoModelFacts, GufoModelRecord, GufoModelSettings, gufo_model_record_name,
    gufo_model_record_new, gufo_model_record_release, gufo_model_record_retain,
    gufo_model_record_serves, gufo_model_record_settings, take,
};
pub use record::ModelRecord;

#[cfg(test)]
mod tests;
