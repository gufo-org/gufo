//! The C ABI: the host table and `gufo_cli_main`; see include/gufo/cli.h.

use std::io::{self, Write};

use crate::dispatch::{Command, Host, dispatch};

/// `GufoCliBytes`: a byte range borrowed for the call.
pub use gufo_ffi::Text as GufoCliBytes;

pub type GufoCliCommandFn =
    Option<unsafe extern "C" fn(args: *const GufoCliBytes, count: usize) -> i32>;
pub type GufoCliBannerFn = Option<unsafe extern "C" fn(options: *const GufoCliBytes, count: usize)>;
pub type GufoCliPrintFn = Option<unsafe extern "C" fn()>;

#[repr(C)]
pub struct GufoCliHost {
    pub release_version: GufoCliBytes,
    pub revision: GufoCliBytes,
    pub eval_source_data: GufoCliBytes,
    pub eval_installed_data: GufoCliBytes,
    pub print_banner: GufoCliBannerFn,
    pub print_extension_diagnostics: GufoCliPrintFn,
    pub serve: GufoCliCommandFn,
    pub prompt: GufoCliCommandFn,
    pub chat: GufoCliCommandFn,
    pub bench: GufoCliCommandFn,
    pub video: GufoCliCommandFn,
    pub transcribe: GufoCliCommandFn,
    pub speak: GufoCliCommandFn,
    pub decide: GufoCliCommandFn,
    pub diagnose: GufoCliCommandFn,
    pub probe: GufoCliCommandFn,
    pub extension: GufoCliCommandFn,
    pub model: GufoCliCommandFn,
}

/// The host after its byte ranges and callbacks were checked.
struct CheckedHost<'a> {
    host: &'a GufoCliHost,
    release_version: &'a [u8],
    revision: &'a [u8],
    eval_source_data: &'a [u8],
    eval_installed_data: &'a [u8],
}

impl CheckedHost<'_> {
    fn command(&self, command: Command) -> GufoCliCommandFn {
        let host = self.host;
        match command {
            Command::Serve => host.serve,
            Command::Prompt => host.prompt,
            Command::Chat => host.chat,
            Command::Bench => host.bench,
            Command::Video => host.video,
            Command::Transcribe => host.transcribe,
            Command::Speak => host.speak,
            Command::Decide => host.decide,
            Command::Diagnose => host.diagnose,
            Command::Probe => host.probe,
            Command::Extension => host.extension,
            Command::Model => host.model,
        }
    }
}

fn texts(args: &[&[u8]]) -> Vec<GufoCliBytes> {
    args.iter().map(|arg| GufoCliBytes::new(arg)).collect()
}

/// Rust's buffered output goes out before C++ writes to the same streams.
fn flush() {
    let _ = io::stdout().flush();
    let _ = io::stderr().flush();
}

#[allow(unsafe_code)]
impl Host for CheckedHost<'_> {
    fn release_version(&self) -> &[u8] {
        self.release_version
    }
    fn revision(&self) -> &[u8] {
        self.revision
    }
    fn eval_source_data(&self) -> &[u8] {
        self.eval_source_data
    }
    fn eval_installed_data(&self) -> &[u8] {
        self.eval_installed_data
    }
    fn print_banner(&self, options: &[&[u8]]) {
        let options = texts(options);
        flush();
        if let Some(print) = self.host.print_banner {
            // SAFETY: the host provides a valid callback; the ranges are
            // borrowed for the call.
            unsafe { print(options.as_ptr(), options.len()) }
        }
    }
    fn print_extension_diagnostics(&self) {
        flush();
        if let Some(print) = self.host.print_extension_diagnostics {
            // SAFETY: the host provides a valid callback.
            unsafe { print() }
        }
    }
    fn run(&self, command: Command, args: &[&[u8]]) -> i32 {
        let Some(run) = self.command(command) else {
            // gufo_cli_main checked every callback.
            unreachable!("missing command callback");
        };
        let args = texts(args);
        flush();
        // SAFETY: the host provides a valid callback; the ranges are borrowed
        // for the call.
        unsafe { run(args.as_ptr(), args.len()) }
    }
}

fn complete(host: &GufoCliHost) -> bool {
    host.print_banner.is_some()
        && host.print_extension_diagnostics.is_some()
        && [
            host.serve,
            host.prompt,
            host.chat,
            host.bench,
            host.video,
            host.transcribe,
            host.speak,
            host.decide,
            host.diagnose,
            host.probe,
            host.extension,
            host.model,
        ]
        .iter()
        .all(Option::is_some)
}

/// # Safety
/// `args` points to `count` values whose byte ranges are readable for the
/// call, or `count` is 0; `host` points to a valid value whose byte ranges are
/// readable and whose callbacks may be called until this returns.
#[allow(unsafe_code)]
unsafe fn main(args: *const GufoCliBytes, count: usize, host: *const GufoCliHost) -> Option<i32> {
    // SAFETY: as the caller guarantees.
    let host = unsafe { host.as_ref() }?;
    if !complete(host) {
        return None;
    }
    // SAFETY: as the caller guarantees.
    let bytes = |text: GufoCliBytes| unsafe { text.get() };
    let checked = CheckedHost {
        host,
        release_version: bytes(host.release_version)?,
        revision: bytes(host.revision)?,
        eval_source_data: bytes(host.eval_source_data)?,
        eval_installed_data: bytes(host.eval_installed_data)?,
    };
    // SAFETY: as the caller guarantees.
    let args = unsafe { gufo_ffi::input(args, count) }?;
    let args = args.iter().map(|&arg| bytes(arg)).collect::<Option<Vec<_>>>()?;
    let code = dispatch(&args, &checked);
    flush();
    Some(code)
}

/// Runs the command line and returns the process exit code; 1 after an
/// error message on a null input, a missing callback or a panic.
///
/// # Safety
/// As `main`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cli_main(
    args: *const GufoCliBytes,
    count: usize,
    host: *const GufoCliHost,
) -> i32 {
    // SAFETY: as the caller guarantees.
    match gufo_ffi::guard(None, || unsafe { main(args, count, host) }) {
        Some(code) => code,
        None => {
            let _ = io::stderr().write_all(b"Error: internal error in gufo\n");
            1
        }
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn command(args: *const GufoCliBytes, count: usize) -> i32 {
        // SAFETY: gufo_cli_main lends `count` readable ranges.
        let args = unsafe { gufo_ffi::input(args, count) }.unwrap();
        CALLS.fetch_add(1, Ordering::SeqCst);
        // SAFETY: as above.
        i32::try_from(args.iter().map(|arg| unsafe { arg.get() }.unwrap().len()).sum::<usize>())
            .unwrap()
    }
    unsafe extern "C" fn banner(_: *const GufoCliBytes, _: usize) {}
    unsafe extern "C" fn print() {}

    fn host() -> GufoCliHost {
        GufoCliHost {
            release_version: GufoCliBytes::new(b"v"),
            revision: GufoCliBytes::new(b"r"),
            eval_source_data: GufoCliBytes::EMPTY,
            eval_installed_data: GufoCliBytes::EMPTY,
            print_banner: Some(banner),
            print_extension_diagnostics: Some(print),
            serve: Some(command),
            prompt: Some(command),
            chat: Some(command),
            bench: Some(command),
            video: Some(command),
            transcribe: Some(command),
            speak: Some(command),
            decide: Some(command),
            diagnose: Some(command),
            probe: Some(command),
            extension: Some(command),
            model: Some(command),
        }
    }

    fn call(args: &[&[u8]], host: &GufoCliHost) -> i32 {
        let args = texts(args);
        // SAFETY: valid ranges and host for the call.
        unsafe { gufo_cli_main(args.as_ptr(), args.len(), host) }
    }

    #[test]
    fn passes_arguments_after_the_command_name() {
        let before = CALLS.load(Ordering::SeqCst);
        assert_eq!(call(&[b"gufo", b"serve", b"abc", b"de"], &host()), 5);
        assert_eq!(CALLS.load(Ordering::SeqCst), before + 1);
    }

    #[test]
    fn rejects_invalid_input() {
        let mut missing = host();
        missing.model = None;
        assert_eq!(call(&[b"gufo", b"serve"], &missing), 1);
        // SAFETY: null pointers are checked before use.
        assert_eq!(unsafe { gufo_cli_main(std::ptr::null(), 0, std::ptr::null()) }, 1);
        let broken = [GufoCliBytes { data: std::ptr::null(), len: 3 }];
        // SAFETY: as above; the null range is rejected.
        assert_eq!(unsafe { gufo_cli_main(broken.as_ptr(), 1, &host()) }, 1);
    }
}
