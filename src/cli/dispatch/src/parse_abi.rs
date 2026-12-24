//! `gufo_cli_parse_command` and `gufo_cli_run_text_command`: `prompt`, `chat`
//! or `bench` read and run as the dispatcher does, for C++ tests that drive
//! those commands from argument lists; see include/gufo/cli.h.

use std::ffi::c_void;

use crate::abi::{
    GufoCliBytes, GufoCliHost, GufoCliParseFloatFn, GufoCliProviderOptionsFn,
    list_provider_options, read_float, run_text_command,
};
use crate::prompt::{CommandLine, TextCommand};
use crate::{bench, prompt};

/// Receives the result: `status` 0 with the request, 1 with the help text,
/// 2 with the parse error.
pub type GufoCliParsedFn = Option<
    unsafe extern "C" fn(
        context: *mut c_void,
        status: i32,
        text: GufoCliBytes,
        request: *const c_void,
    ),
>;

/// # Safety
/// As `gufo_cli_parse_command`.
#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)]
unsafe fn parse(
    command: GufoCliBytes,
    args: *const GufoCliBytes,
    count: usize,
    registry: *mut c_void,
    provider_options: GufoCliProviderOptionsFn,
    parse_float: GufoCliParseFloatFn,
    context: *mut c_void,
    parsed: GufoCliParsedFn,
) -> Option<()> {
    let (list, float, parsed) = (provider_options?, parse_float?, parsed?);
    // SAFETY: as the caller guarantees.
    let command = unsafe { command.get() }?;
    // SAFETY: as the caller guarantees.
    let args = unsafe { gufo_ffi::input(args, count) }?;
    // SAFETY: as the caller guarantees.
    let args = args.iter().map(|arg| unsafe { arg.get() }).collect::<Option<Vec<_>>>()?;
    // SAFETY: as the caller guarantees.
    let declared = unsafe { list_provider_options(list, registry, command) };
    // SAFETY: as the caller guarantees.
    let float = |text: &[u8]| unsafe { read_float(float, text) };
    // SAFETY: `parsed` may be called with `context`; the text and request
    // outlive each call.
    let send = |status: i32, text: &[u8], request: *const c_void| unsafe {
        parsed(context, status, GufoCliBytes::new(text), request)
    };
    match command {
        b"prompt" | b"chat" => {
            let text = if command == b"prompt" { TextCommand::Prompt } else { TextCommand::Chat };
            match prompt::parse(text, &args, &declared, &float) {
                CommandLine::Run(request) => {
                    request.with_ffi(|request| send(0, b"", std::ptr::from_ref(request).cast()));
                }
                CommandLine::Help => send(1, &prompt::help(text, &declared), std::ptr::null()),
                CommandLine::Error(message) => send(2, &message, std::ptr::null()),
            }
        }
        b"bench" => match bench::parse(&args, &declared, &float) {
            CommandLine::Run(request) => {
                request.with_ffi(|request| send(0, b"", std::ptr::from_ref(request).cast()));
            }
            CommandLine::Help => send(1, &bench::help(&declared), std::ptr::null()),
            CommandLine::Error(message) => send(2, &message, std::ptr::null()),
        },
        _ => return None,
    }
    Some(())
}

/// Reads `command`'s arguments and calls `parsed` once; false on invalid
/// input, an unknown command or a panic.
///
/// # Safety
/// `command` and the `count` values at `args` are readable byte ranges, or
/// `count` is 0; `provider_options` and `parse_float` may be called with
/// `registry`, and `parsed` with `context`, until this returns.
#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cli_parse_command(
    command: GufoCliBytes,
    args: *const GufoCliBytes,
    count: usize,
    registry: *mut c_void,
    provider_options: GufoCliProviderOptionsFn,
    parse_float: GufoCliParseFloatFn,
    context: *mut c_void,
    parsed: GufoCliParsedFn,
) -> bool {
    // SAFETY: as the caller guarantees.
    gufo_ffi::guard(None, || unsafe {
        parse(command, args, count, registry, provider_options, parse_float, context, parsed)
    })
    .is_some()
}

/// Runs `command` with `args` and returns its exit code; -1 on invalid
/// input, an unknown command or a panic.
///
/// # Safety
/// `command` and the `count` values at `args` are readable byte ranges, or
/// `count` is 0; `host` is null, or points to a valid value whose callbacks
/// may be called until this returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_cli_run_text_command(
    command: GufoCliBytes,
    args: *const GufoCliBytes,
    count: usize,
    host: *const GufoCliHost,
) -> i32 {
    // SAFETY: as the caller guarantees.
    gufo_ffi::guard(None, || unsafe {
        let args = gufo_ffi::input(args, count)?;
        let args = args.iter().map(|arg| arg.get()).collect::<Option<Vec<_>>>()?;
        run_text_command(command.get()?, &args, host)
    })
    .unwrap_or(-1)
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    use super::*;
    use crate::abi::{GufoCliProviderOption, GufoCliProviderOptionFn};
    use crate::bench::GufoCliBenchRequest;
    use crate::prompt::GufoCliTextRequest;

    unsafe extern "C" fn options(
        _: *mut c_void,
        _: GufoCliBytes,
        context: *mut c_void,
        add: GufoCliProviderOptionFn,
    ) {
        let option = GufoCliProviderOption {
            name: GufoCliBytes::new(b"--level"),
            boolean: false,
            value_hint: GufoCliBytes::new(b"N"),
            description: GufoCliBytes::new(b"(p)"),
        };
        // SAFETY: the sink and context the call lends.
        unsafe { add.unwrap()(context, &option) };
    }
    unsafe extern "C" fn float(_: GufoCliBytes, value: *mut f32) -> bool {
        // SAFETY: the out parameter of the call.
        unsafe { *value = 0.5 };
        true
    }
    unsafe extern "C" fn record(
        context: *mut c_void,
        status: i32,
        text: GufoCliBytes,
        request: *const c_void,
    ) {
        // SAFETY: the `Vec<String>` the test lends.
        let seen = unsafe { &mut *context.cast::<Vec<String>>() };
        // SAFETY: lent for the call.
        let text = String::from_utf8_lossy(unsafe { text.get() }.unwrap()).into_owned();
        let detail = if request.is_null() {
            text.lines().next().unwrap_or_default().to_string()
        } else if seen.first().is_some_and(|command| command == "bench") {
            // SAFETY: a bench request, lent for the call.
            let request = unsafe { &*request.cast::<GufoCliBenchRequest>() };
            format!("gen {}", request.n_gen.count)
        } else {
            // SAFETY: a text request, lent for the call.
            let request = unsafe { &*request.cast::<GufoCliTextRequest>() };
            // SAFETY: as above.
            let prompt = unsafe { request.prompt.get() }.unwrap();
            format!("{} {}", String::from_utf8_lossy(prompt), request.sampling.temperature.value)
        };
        seen.push(format!("{status} {detail}"));
    }

    fn call(command: &str, args: &[&[u8]]) -> Vec<String> {
        let args: Vec<_> = args.iter().map(|arg| GufoCliBytes::new(arg)).collect();
        let mut seen = vec![command.to_string()];
        // SAFETY: valid ranges and callbacks for the call.
        let ok = unsafe {
            gufo_cli_parse_command(
                GufoCliBytes::new(command.as_bytes()),
                args.as_ptr(),
                args.len(),
                std::ptr::null_mut(),
                Some(options),
                Some(float),
                (&raw mut seen).cast(),
                Some(record),
            )
        };
        if !ok {
            seen.push("invalid".into());
        }
        seen.split_off(1)
    }

    #[test]
    fn running_needs_a_host() {
        // SAFETY: valid ranges; a null host.
        let code = unsafe {
            let command = GufoCliBytes::new(b"prompt");
            gufo_cli_run_text_command(command, std::ptr::null(), 0, std::ptr::null())
        };
        assert_eq!(code, -1);
    }

    #[test]
    fn reports_requests_help_and_errors() {
        assert_eq!(call("prompt", &[b"-t", b"x", b"a", b"b"]), ["0 a b 0.5"]);
        assert_eq!(call("chat", &[b"--help"]), ["1 Interactive conversation."]);
        assert_eq!(call("bench", &[b"-n", b"1,2", b"--level=3"]), ["0 gen 2"]);
        assert_eq!(call("bench", &[b"-p", b"x"]), ["2 error: Invalid token counts for -p"]);
        assert_eq!(call("serve", &[]), ["invalid"]);
    }
}
