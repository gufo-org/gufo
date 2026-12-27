//! The start of the `gufo` program, below the exported `main` of the bundle
//! crate: reads the arguments, asks C++ for the host and runs the command
//! line with it. Rust's own startup does not run, so signals, SIGPIPE and
//! closed standard streams stay as the C runtime found them.

use gufo_program_model::GufoCliHost;
use std::ffi::{c_char, c_int, c_void};

use crate::host::abi::run_command_line;

/// Receives the bytes of one argument; `context` is the caller's.
pub type GufoCliArgumentFn =
    Option<unsafe extern "C" fn(context: *mut c_void, data: *const u8, len: usize)>;
/// Runs the command line with the host, which is valid for the call.
pub type GufoCliRunFn =
    Option<unsafe extern "C" fn(context: *mut c_void, host: *const GufoCliHost) -> i32>;

/// The C++ side of the program (src/serving/program/model/cpp/program_host.hpp).
pub struct Program {
    /// Reports an argument of the C runtime as UTF-8 on Windows and
    /// unchanged elsewhere.
    pub argument: unsafe extern "C" fn(*const c_char, *mut c_void, GufoCliArgumentFn),
    /// Creates the extension host and calls the function once with the
    /// callback table; returns its result.
    pub with_host: unsafe extern "C" fn(*mut c_void, GufoCliRunFn) -> i32,
}

/// Appends an argument to the `Vec<Vec<u8>>` behind `context`.
///
/// # Safety
/// `context` is the list `arguments` lends; the bytes are readable for the
/// call.
#[allow(unsafe_code)]
unsafe extern "C" fn add_argument(context: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: as the caller guarantees; only an allocation can fail here,
    // which ends the process.
    let (list, bytes) =
        unsafe { (&mut *context.cast::<Vec<Vec<u8>>>(), gufo_ffi::input(data, len)) };
    list.push(bytes.unwrap_or_default().to_vec());
}

/// The arguments of the C runtime.
///
/// # Safety
/// `argv` points to `argc` strings, and `program` may be called.
#[allow(unsafe_code)]
unsafe fn arguments(argc: c_int, argv: *const *const c_char, program: &Program) -> Vec<Vec<u8>> {
    let mut list: Vec<Vec<u8>> = Vec::new();
    // SAFETY: as the caller guarantees.
    let argv = unsafe { gufo_ffi::input(argv, usize::try_from(argc).unwrap_or(0)) };
    for &argument in argv.unwrap_or_default() {
        // SAFETY: as the caller guarantees; `list` outlives the call.
        unsafe { (program.argument)(argument, (&raw mut list).cast(), Some(add_argument)) };
    }
    list
}

/// Runs the command line behind `context` with `host`.
///
/// # Safety
/// `context` is the list `run_program` lends; `host` is valid for the call.
#[allow(unsafe_code)]
unsafe extern "C" fn run(context: *mut c_void, host: *const GufoCliHost) -> i32 {
    // SAFETY: as the caller guarantees.
    let arguments = unsafe { &*context.cast::<Vec<Vec<u8>>>() };
    let arguments: Vec<&[u8]> = arguments.iter().map(Vec::as_slice).collect();
    // SAFETY: as the caller guarantees.
    unsafe { run_command_line(&arguments, host) }
}

/// Runs the program and returns its exit code. The arguments are read before
/// C++ creates the extension host, and the host outlives the command.
///
/// # Safety
/// `argc` and `argv` are those of `main`, and `program` may be called.
#[allow(unsafe_code)]
pub unsafe fn run_program(argc: c_int, argv: *const *const c_char, program: &Program) -> i32 {
    // SAFETY: as the caller guarantees.
    let mut arguments = unsafe { arguments(argc, argv, program) };
    // SAFETY: `arguments` outlives the call.
    unsafe { (program.with_host)((&raw mut arguments).cast(), Some(run)) }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};

    unsafe extern "C" fn argument(
        argument: *const c_char,
        context: *mut c_void,
        add: GufoCliArgumentFn,
    ) {
        // SAFETY: `run_program` passes the strings of the test.
        let bytes = unsafe { CStr::from_ptr(argument) }.to_bytes();
        // SAFETY: the sink and context the call lends.
        unsafe { add.unwrap()(context, bytes.as_ptr(), bytes.len()) }
    }

    /// Adds up the lengths of the arguments instead of running them.
    unsafe extern "C" fn lengths(context: *mut c_void, _: GufoCliRunFn) -> i32 {
        // SAFETY: `run_program` lends its list.
        let list = unsafe { &*context.cast::<Vec<Vec<u8>>>() };
        i32::try_from(list.iter().map(|argument| argument.len() + 100).sum::<usize>()).unwrap()
    }

    /// A host that cannot be created hands out none.
    unsafe extern "C" fn no_host(context: *mut c_void, run: GufoCliRunFn) -> i32 {
        // SAFETY: a null host is refused.
        unsafe { run.unwrap()(context, std::ptr::null()) }
    }

    #[test]
    fn passes_every_argument_and_returns_the_code() {
        let texts = [&b"gufo"[..], b"", b"\xff\xfe"].map(|text| CString::new(text).unwrap());
        let argv = texts.each_ref().map(|text| text.as_ptr());
        // SAFETY: three strings, which outlive the calls.
        unsafe {
            let program = Program { argument, with_host: lengths };
            assert_eq!(run_program(3, argv.as_ptr(), &program), 306);
            assert_eq!(run_program(0, std::ptr::null(), &program), 0);
            let program = Program { argument, with_host: no_host };
            assert_eq!(run_program(3, argv.as_ptr(), &program), 1);
        }
    }
}
