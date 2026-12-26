//! The `gufo` command dispatcher: `--model` resolution, the top-level help
//! and version, the startup banner, the commands written in Rust (`eval`,
//! `extension`, `model`, `diagnose`, `decide`, `speak`, `transcribe`,
//! `video`, `prompt`, `chat` and `bench`) and the command line of `serve`,
//! all parsed with clap. The extension host, registry, models and remaining engine-backed
//! commands come from the host; see gufo/cli.h.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod args;
mod banner;
mod bench;
mod bench_run;
mod benchmark;
mod capability;
mod clock;
mod crt;
mod decide;
mod diagnose;
mod dispatch;
mod draft;
mod extensions;
mod float;
mod help;
mod lora;
mod machine;
#[allow(dead_code)]
mod out;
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
mod text_engine;
mod text_host;
mod text_run;
mod transcribe;
mod transcribe_host;
mod transcription;
mod values;
mod video;
mod video_host;

pub use gufo_program_model::{GufoCliBytes, GufoCliHost};
pub use parse_abi::{gufo_cli_parse_command, gufo_cli_run_text_command};
pub use program::{GufoCliArgumentFn, GufoCliRunFn, Program, run_program};

/// MSVC leaves libopus, which `gufo-audio-decode` calls, to CMake; Cargo's test
/// binary of this crate has to name it.
#[cfg(all(test, target_env = "msvc"))]
#[allow(unsafe_code)]
#[link(name = "opus")]
unsafe extern "C" {}
