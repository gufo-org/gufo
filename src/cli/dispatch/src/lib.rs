//! The `gufo` command dispatcher: `--model` resolution, the top-level help
//! and version, the startup banner, the commands written in Rust (`eval`,
//! `extension`, `model`, `decide` and `speak`) and the command lines of every
//! other command, all parsed with clap. The extension host, registry and
//! remaining engine-backed commands come from the host; see include/gufo/cli.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod args;
mod banner;
mod bench;
mod decide;
mod diagnose;
mod dispatch;
mod draft;
mod extensions;
mod help;
mod lora;
mod machine;
mod parse_abi;
mod parser;
mod probe;
mod program;
mod prompt;
mod provider;
mod report_file;
mod sampling;
mod serve;
mod speak;
mod transcribe;
mod values;
mod video;
mod video_host;

pub use abi::{GufoCliBytes, GufoCliHost};
pub use parse_abi::gufo_cli_parse_command;
pub use program::{GufoCliArgumentFn, GufoCliRunFn, Program, run_program};
