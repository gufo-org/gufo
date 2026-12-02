//! `gufo probe`: the command line of the C++ command it replaces
//! (`RunProbe` in src/cli/diagnose/diagnose.cpp at gufo-org/gufo#1587),
//! which takes no options; the host prints the probe.

use crate::dispatch::{Host, error, print, usage_error};
use crate::parser::Parser;

/// Runs `gufo probe` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let parser = Parser::new(b"gufo probe", b"Probe GPU availability.");
    match parser.parse(args, &|_| None) {
        // Unlike the other commands, a parse error prints no usage.
        Err(message) if usage_error(&message) => {
            error(&[&message]);
            2
        }
        Err(message) => {
            error(&[b"Error: ", &message, b"\n"]);
            2
        }
        Ok(parsed) if parsed.help => {
            print(&parser.help());
            0
        }
        Ok(_) => host.probe(),
    }
}
