//! The TP=2 wire protocol between two Gufo ranks: the token handshake, framed
//! and authenticated messages, and the codecs of what they carry (commands,
//! responses, each rank's configuration, bulk frames and RDMA link
//! descriptions). The connections are src/serving/text/tp_pair and, for the
//! control channel, src/serving/text/tp_control.cpp; see include/gufo/tp_wire.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod abi;
pub mod bulk;
pub mod command;
pub mod config;
pub mod error;
mod ffi;
pub mod frame;
pub mod handshake;
pub mod link;
pub mod response;
pub mod transport;
pub mod wire;

pub use ffi::*;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod transport_tests;
