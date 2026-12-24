//! The `/v1/audio/speech/stream` WebSocket protocol. The session owns all
//! protocol state; its host owns the socket and the speech service.
#![forbid(unsafe_code)]

mod config;
mod segments;
mod session;
#[cfg(test)]
mod tests;

pub use config::Service;
pub use session::{
    Audio, Call, END, FAILED, Host, KEEP_READING, Session, error_event, json_string,
};
