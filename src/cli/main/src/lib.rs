//! The `gufo` program's `main`. It is here and not in gufo-cli because C++
//! programs with their own `main` link the Rust library too: this crate holds
//! nothing else, so the linker takes its object for the gufo executable only.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

use std::ffi::{c_char, c_int, c_void};

use gufo_cli::{GufoCliArgumentFn, GufoCliRunFn, Program, run_program};

// tools/ci/check-rust-abi.py compares these with src/serving/program/model/cpp/program_host.hpp.
#[allow(unsafe_code)]
unsafe extern "C" {
    fn GufoCliArgument(argument: *const c_char, context: *mut c_void, add: GufoCliArgumentFn);
    fn GufoCliWithHost(context: *mut c_void, run: GufoCliRunFn) -> i32;
}

/// The C runtime calls this after the C++ static constructors ran, and ends
/// the process with the result.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
extern "C" fn main(argc: c_int, argv: *const *const c_char) -> c_int {
    let program = Program { argument: GufoCliArgument, with_host: GufoCliWithHost };
    // SAFETY: the C runtime passes `argc` strings, and both functions may be
    // called with the arguments `run_program` gives them.
    unsafe { run_program(argc, argv, &program) }
}
