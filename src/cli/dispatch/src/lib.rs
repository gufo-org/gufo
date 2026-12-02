//! The `gufo` command dispatcher: `--model` resolution, the top-level help
//! and version, the commands written in Rust (`eval`, `extension`, `model`),
//! the command lines of `decide`, `transcribe`, `speak`, `video`, `serve`,
//! `prompt`, `chat`, `bench` and `probe`, and the routing to `diagnose`, with
//! the checks, order and messages of the C++ code it replaces
//! (src/cli/main.cpp at gufo-org/gufo@37a2d122d, src/cli/{extension,model} at
//! gufo-org/gufo#1580, the four commands' `ArgParser` setup at
//! gufo-org/gufo#1583, src/cli/serve at gufo-org/gufo#1587 and the text
//! commands' `ArgParser` setup after it). The startup banner, the extension
//! lines of `--version`, the extension host, the registry and what the
//! commands run after parsing come from the host; see include/gufo/cli.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod args;
mod bench;
mod decide;
mod dispatch;
mod draft;
mod help;
mod parse_abi;
mod parser;
mod probe;
mod prompt;
mod provider;
mod sampling;
mod serve;
mod speak;
mod transcribe;
mod values;
mod video;

pub use abi::{GufoCliBytes, GufoCliHost, gufo_cli_main};
pub use parse_abi::gufo_cli_parse_command;
