//! The `gufo` command dispatcher: `--model` resolution, the top-level help
//! and version, the startup banner, the commands written in Rust (`eval`,
//! `extension`, `model`, `diagnose`, `decide`, `speak`, `transcribe`,
//! `video`, `prompt`, `chat` and `bench`) and the command line of `serve`,
//! all parsed with clap. The extension host, registry, models and remaining engine-backed
//! commands come from the host; see gufo/cli.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod args;
mod banner;
mod bench;
mod capability;
mod clock;
mod completions;
mod decide;
mod diagnose;
mod dispatch;
mod help;
mod host;
mod options;
mod program;
mod serve;
mod speak;
mod text;
mod transcribe;
mod video;

pub use completions::command_tree;
pub use gufo_program_model::{GufoCliBytes, GufoCliHost};
pub use host::parse_abi::{gufo_cli_parse_command, gufo_cli_run_text_command};
pub use program::{GufoCliArgumentFn, GufoCliRunFn, Program, run_program};

// MSVC leaves libopus, which `gufo-audio-decode` calls, to CMake; Cargo's test
// binary of this crate has to name it.
#[cfg(all(test, target_env = "msvc"))]
#[allow(unsafe_code)]
#[link(name = "opus")]
unsafe extern "C" {}
