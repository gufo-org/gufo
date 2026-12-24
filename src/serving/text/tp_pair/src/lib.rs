//! The connections between the two ranks of a TP=2 pair: how they find and
//! prove each other, the byte stream their frames travel on, the control
//! channel with rank 0's response broker, and the bulk connection.
//! `gufo-tp-wire` owns the frames; sockets come from src/platform/os/net.hpp
//! through a callback table, and the RDMA link stays in C++. See
//! include/gufo/tp_pair.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

pub mod broker;
pub mod bulk;
pub mod control;
pub mod decision;
mod ffi;
pub mod frame;
pub mod link;
mod mismatch;
pub mod net;
pub mod pairing;
mod proof;
pub mod ranks;
pub mod turn;
mod watch;

pub use ffi::*;

/// A failure in the words the operator reads.
pub type Result<T> = std::result::Result<T, String>;

#[cfg(test)]
mod ranks_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
#[global_allocator]
static ALLOCATOR: gufo_ffi::testing::OneRefusal = gufo_ffi::testing::OneRefusal;
