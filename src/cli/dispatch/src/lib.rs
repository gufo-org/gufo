//! The `gufo` command dispatcher: `--model` resolution, the top-level help
//! and version, the commands written in Rust (`eval`, `extension`, `model`)
//! and the command lines of every other command, all parsed with clap. The
//! startup banner, the extension lines of `--version`, the extension host,
//! the registry and what the commands run after parsing come from the host;
//! see include/gufo/cli.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod args;
mod bench;
mod decide;
mod diagnose;
mod dispatch;
mod draft;
mod help;
mod lora;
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
