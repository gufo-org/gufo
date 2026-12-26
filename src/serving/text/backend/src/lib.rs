//! The requests of one text model: from a decoded body or a raw prompt to the
//! generated text and its numbers.
//!
//! The scheduler (`gufo-text-scheduler`) decides what runs next; everything
//! that needs the model is C++ behind `gufo/text_model.h`.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod calls;
mod error;
mod ffi;
mod model;
mod request;
mod result;
mod scheduled;
#[cfg(test)]
mod scheduled_tests;
#[cfg(feature = "test-interface")]
mod testing;

pub use calls::{
    Adapter, Caller, Chat, ChatApi, Completion, Model, Output, OwnSampling, Parser, Prepared,
    Sampling,
};
pub use error::{Code, DEVICE_LOST_MESSAGE, Refusal, Stop};
pub use model::{
    GufoTextModel, GufoTextModelAdapter, GufoTextModelCaller, GufoTextModelCancel,
    GufoTextModelChat, GufoTextModelChatFacts, GufoTextModelCompletion, GufoTextModelFailure,
    GufoTextModelLane, GufoTextModelLaneEnd, GufoTextModelLora, GufoTextModelNamespace,
    GufoTextModelOut, GufoTextModelSharedState,
};
pub use request::{Backend, Budget, Listener, Run, Source, Start};
pub use result::{ComponentCache, Generated, Logprob};
pub use scheduled::{Limits, OnScheduler, Owner, Requests, Scheduled, Submit};
