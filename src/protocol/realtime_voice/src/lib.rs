//! The Realtime protocol of `/v1/realtime`: spoken conversations and, in
//! [`transcription`], transcription sessions. Sessions own all protocol state;
//! their hosts own the socket, the audio and the model.
#![forbid(unsafe_code)]

pub mod session;
pub mod transcription;
