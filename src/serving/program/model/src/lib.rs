//! The C ABI of what the commands need from C++ (gufo/program_model.h and gufo/cli.h). The
//! C++ side is in cpp/; the commands that call it are in src/cli/dispatch.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod decide;
mod extensions;
mod host;
mod machine;
mod model;
mod peers;
mod registry;
mod serve;
mod speak;
mod text;
mod transcribe;
mod values;
mod video;

/// `GufoCliBytes`: a byte range borrowed for the call.
pub use gufo_ffi::Text as GufoCliBytes;

pub use decide::*;
pub use extensions::*;
pub use host::*;
pub use machine::*;
pub use model::*;
pub use peers::*;
pub use registry::*;
pub use serve::*;
pub use speak::*;
pub use text::*;
pub use transcribe::*;
pub use values::*;
pub use video::*;

// MSVC leaves libopus, which `gufo-audio-decode` calls, to CMake; Cargo's test
// binary of this crate has to name it.
#[cfg(all(test, target_env = "msvc"))]
#[allow(unsafe_code)]
#[link(name = "opus")]
unsafe extern "C" {}
