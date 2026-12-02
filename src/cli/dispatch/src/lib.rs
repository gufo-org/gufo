//! The `gufo` command dispatcher: the top-level help and version, the
//! commands written in Rust (`eval`) and the routing to the C++ commands,
//! with the checks, order and messages of the C++ `main` it replaces
//! (src/cli/main.cpp at gufo-org/gufo@37a2d122d). `--model` resolution, the
//! startup banner, the extension lines of `--version` and the C++ commands
//! run through the host; see include/gufo/cli.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod args;
mod dispatch;
mod help;

pub use abi::{GufoCliBytes, GufoCliHost, gufo_cli_main};
