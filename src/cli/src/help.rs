//! The top-level command line of `gufo`, as a clap command: its help and
//! its usage errors. Each command reads the arguments after its name.

use clap::error::ErrorKind;
use clap::{Arg, ArgAction, Command};

use crate::dispatch::print;

/// The commands, in help order: name and description.
pub(crate) const COMMANDS: &[(&str, &str)] = &[
    ("serve", "Start the OpenAI-compatible HTTP server"),
    ("prompt", "Execute one prompt request and exit"),
    ("chat", "Start an interactive terminal conversation"),
    ("bench", "Benchmark prompt processing and token generation"),
    ("eval", "Evaluate an OpenAI-compatible text server"),
    ("video", "Generate MiniMax H3 text-to-video"),
    ("transcribe", "Transcribe WAV audio with a speech recognition model"),
    ("speak", "Synthesize speech or voice-chat with a speech model"),
    ("decide", "Answer typed decision questions with a decision model"),
    ("diagnose", "Inspect system hardware, memory, and drivers"),
    ("extension", "Install, list, rebuild and remove extension modules"),
    ("model", "Download, list, update and remove model weights"),
    ("help", "Print help for a specific command"),
];

pub(crate) fn command(program: &[u8]) -> Command {
    let program = String::from_utf8_lossy(program).into_owned();
    let after = format!(
        "Run '{program} help <COMMAND>' or '{program} <COMMAND> --help' for details on a command"
    );
    let mut command = Command::new("gufo")
        .bin_name(program)
        .about("Fast LLM & DiT video inference engine for AMD RDNA 3/3.5 APUs (gfx1151 Strix Halo, gfx1150 Strix Point, gfx1103 Phoenix/Hawk Point).")
        .after_help(after)
        .no_binary_name(true)
        .disable_help_flag(true)
        .disable_version_flag(true)
        .disable_help_subcommand(true)
        .subcommand_value_name("COMMAND")
        .subcommand_help_heading("Commands")
        .arg(Arg::new("help").short('h').long("help").action(ArgAction::Help).help("Print help"))
        .arg(
            Arg::new("version")
                .short('v')
                .long("version")
                .action(ArgAction::SetTrue)
                .help("Print version"),
        );
    for &(name, about) in COMMANDS {
        command = command.subcommand(Command::new(name).about(about));
    }
    command
}

/// The top-level help for `program`.
pub(crate) fn help(program: &[u8]) -> Vec<u8> {
    command(program).render_help().to_string().into_bytes()
}

/// Writes the top-level help for `program` to standard output.
pub(crate) fn print_help(program: &[u8]) {
    print(&help(program));
}

/// A top-level usage error, as clap writes it.
pub(crate) fn usage_error(program: &[u8], kind: ErrorKind, message: String) -> Vec<u8> {
    command(program).error(kind, message).render().to_string().into_bytes()
}

/// `unrecognized subcommand '<name>'`.
pub(crate) fn unknown_command(program: &[u8], name: &[u8]) -> Vec<u8> {
    let name = String::from_utf8_lossy(name);
    if name.len() > 1 && name.starts_with('-') {
        return usage_error(
            program,
            ErrorKind::UnknownArgument,
            format!("unexpected argument '{name}' found"),
        );
    }
    usage_error(program, ErrorKind::InvalidSubcommand, format!("unrecognized subcommand '{name}'"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_names_the_program() {
        let text = String::from_utf8(help(b"/opt/gufo")).unwrap();
        assert!(text.contains("Usage: /opt/gufo [COMMAND]"), "{text}");
        assert!(text.contains(
            "Run '/opt/gufo help <COMMAND>' or '/opt/gufo <COMMAND> --help' for details"
        ));
        assert!(
            text.contains("  eval        Evaluate an OpenAI-compatible text server\n"),
            "{text}"
        );
        assert!(text.contains("  -v, --version  Print version\n"), "{text}");
    }

    #[test]
    fn unknown_commands_are_usage_errors() {
        let text = String::from_utf8(unknown_command(b"gufo", b"nope")).unwrap();
        assert!(text.starts_with("error: unrecognized subcommand 'nope'\n"), "{text}");
    }
}
