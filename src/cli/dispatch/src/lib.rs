//! The `gufo` command dispatcher: `--model` resolution, the top-level help
//! and version, the commands written in Rust (`eval`, `extension`, `model`)
//! and the routing to the C++ commands, with the checks, order and messages
//! of the C++ `main` it replaces (src/cli/main.cpp at gufo-org/gufo@37a2d122d,
//! and src/cli/{extension,model} at gufo-org/gufo#1580). The startup banner,
//! the extension lines of `--version`, the extension host and the C++
//! commands come from the host; see include/gufo/cli.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod args;
mod dispatch;
mod help;

pub use abi::{GufoCliBytes, GufoCliHost, gufo_cli_main};
