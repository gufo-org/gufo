//! Routes a command line to its command, as the C++ `main` did.

use std::io::{self, Write};
use std::path::PathBuf;

use crate::args::os_string;
use crate::help::print_help;

/// A command that still runs in C++ through the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Command {
    Serve,
    Prompt,
    Chat,
    Bench,
    Video,
    Transcribe,
    Speak,
    Decide,
    Diagnose,
    Probe,
}

/// What the dispatcher needs from the C++ side.
pub(crate) trait Host {
    fn release_version(&self) -> &[u8];
    fn revision(&self) -> &[u8];
    fn eval_source_data(&self) -> &[u8];
    fn eval_installed_data(&self) -> &[u8];
    fn print_banner(&self, options: &[&[u8]]);
    fn print_extension_diagnostics(&self);
    /// Runs `command` with the arguments after its name.
    fn run(&self, command: Command, args: &[&[u8]]) -> i32;
    /// Runs `gufo extension` with the arguments after its name.
    fn extension(&self, args: &[&[u8]]) -> i32;
    /// Runs `gufo model` with the arguments after its name.
    fn model(&self, args: &[&[u8]]) -> i32;
    /// The command line with each `--model <id>` of an installed model
    /// replaced by its path, or the exit code after the error was printed.
    fn resolve_models(&self, args: &[&[u8]]) -> Result<Vec<Vec<u8>>, i32>;
    /// Runs `gufo eval` with the arguments after its name.
    fn eval(&self, args: &[&[u8]]) -> i32 {
        let paths = gufo_eval::EvalPaths {
            source: path(self.eval_source_data()),
            installed: path(self.eval_installed_data()),
        };
        let args: Vec<_> = args.iter().map(|arg| os_string(arg)).collect();
        let revision = String::from_utf8_lossy(self.revision());
        gufo_eval::run_with_revision(&args, &paths, &revision)
    }
}

fn path(bytes: &[u8]) -> Option<PathBuf> {
    (!bytes.is_empty()).then(|| PathBuf::from(os_string(bytes)))
}

/// Topics of `gufo help <TOPIC>` that run a C++ command's `--help`.
const HELP_TOPICS: &[(&[u8], Command)] = &[
    (b"prompt", Command::Prompt),
    (b"bench", Command::Bench),
    (b"video", Command::Video),
    (b"transcribe", Command::Transcribe),
    (b"speak", Command::Speak),
    (b"decide", Command::Decide),
    (b"chat", Command::Chat),
    (b"probe", Command::Probe),
    (b"diagnose", Command::Diagnose),
];

/// Commands that run in C++ with the arguments after their name.
const COMMANDS: &[(&[u8], Command)] = &[
    (b"probe", Command::Probe),
    (b"diagnose", Command::Diagnose),
    (b"bench", Command::Bench),
    (b"prompt", Command::Prompt),
    (b"video", Command::Video),
    (b"transcribe", Command::Transcribe),
    (b"speak", Command::Speak),
    (b"decide", Command::Decide),
    (b"chat", Command::Chat),
    (b"serve", Command::Serve),
];

fn find(table: &[(&[u8], Command)], name: &[u8]) -> Option<Command> {
    table.iter().find(|(key, _)| *key == name).map(|&(_, command)| command)
}

fn error(parts: &[&[u8]]) {
    let mut err = io::stderr().lock();
    for part in parts {
        let _ = err.write_all(part);
    }
    let _ = err.flush();
}

fn print_version(host: &impl Host) {
    let mut out = io::stdout().lock();
    let _ = out.write_all(b"gufo version ");
    let _ = out.write_all(host.release_version());
    let _ = out.write_all(b" (");
    let _ = out.write_all(host.revision());
    let _ = out.write_all(b")\n");
    let _ = out.flush();
    drop(out);
    host.print_extension_diagnostics();
}

/// Runs the command line `args` (program name first) and returns the exit
/// code. `--model` values are resolved first, as the C++ `main` did.
pub(crate) fn dispatch(args: &[&[u8]], host: &impl Host) -> i32 {
    let resolved = match host.resolve_models(args) {
        Ok(resolved) => resolved,
        Err(code) => return code,
    };
    let args: Vec<&[u8]> = resolved.iter().map(Vec::as_slice).collect();
    route(&args, host)
}

fn route(args: &[&[u8]], host: &impl Host) -> i32 {
    let Some((&program, options)) = args.split_first() else {
        error(&[b"Error: missing command or option\n"]);
        print_help(b"gufo");
        return 2;
    };
    let Some((&first, rest)) = options.split_first() else {
        print_help(program);
        return 0;
    };
    match first {
        b"--version" | b"-v" => {
            print_version(host);
            return 0;
        }
        b"--help" | b"-h" => {
            print_help(program);
            return 0;
        }
        b"help" => return help(program, rest, host),
        _ => {}
    }

    host.print_banner(options);

    match first {
        b"eval" => return host.eval(rest),
        b"extension" => return host.extension(rest),
        b"model" => return host.model(rest),
        _ => {}
    }
    if let Some(command) = find(COMMANDS, first) {
        return host.run(command, rest);
    }
    // Invoked as the legacy binary name: every argument goes to serve.
    if program.ends_with(b"gufo-server") {
        return host.run(Command::Serve, options);
    }
    error(&[b"Error: unknown command '", first, b"'\n"]);
    print_help(program);
    2
}

fn help(program: &[u8], topics: &[&[u8]], host: &impl Host) -> i32 {
    let Some((&topic, rest)) = topics.split_first() else {
        print_help(program);
        return 0;
    };
    const HELP: &[u8] = b"--help";
    if topic == b"serve" {
        return match rest.first() {
            // `gufo help serve <SECTION>` prints one section of the help.
            Some(&section) => host.run(Command::Serve, &[section, HELP]),
            None => host.run(Command::Serve, &[HELP]),
        };
    }
    if topic == b"eval" {
        return host.eval(&[HELP]);
    }
    if let Some(command) = find(HELP_TOPICS, topic) {
        return host.run(command, &[HELP]);
    }
    error(&[b"Error: unknown help topic '", topic, b"'\n"]);
    print_help(program);
    2
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Default)]
    struct Recorder {
        calls: RefCell<Vec<String>>,
    }

    fn text(args: &[&[u8]]) -> String {
        args.iter().map(|arg| String::from_utf8_lossy(arg)).collect::<Vec<_>>().join(" ")
    }

    impl Host for Recorder {
        fn release_version(&self) -> &[u8] {
            b"1.2.3"
        }
        fn revision(&self) -> &[u8] {
            b"abc"
        }
        fn eval_source_data(&self) -> &[u8] {
            b""
        }
        fn eval_installed_data(&self) -> &[u8] {
            b""
        }
        fn print_banner(&self, options: &[&[u8]]) {
            self.calls.borrow_mut().push(format!("banner {}", text(options)));
        }
        fn print_extension_diagnostics(&self) {
            self.calls.borrow_mut().push("extensions".into());
        }
        fn run(&self, command: Command, args: &[&[u8]]) -> i32 {
            self.calls.borrow_mut().push(format!("{command:?} {}", text(args)));
            7
        }
        fn eval(&self, args: &[&[u8]]) -> i32 {
            self.calls.borrow_mut().push(format!("eval {}", text(args)));
            5
        }
        fn extension(&self, args: &[&[u8]]) -> i32 {
            self.calls.borrow_mut().push(format!("extension {}", text(args)));
            3
        }
        fn model(&self, args: &[&[u8]]) -> i32 {
            self.calls.borrow_mut().push(format!("model {}", text(args)));
            4
        }
        fn resolve_models(&self, args: &[&[u8]]) -> Result<Vec<Vec<u8>>, i32> {
            if args.contains(&&b"--model=missing"[..]) {
                return Err(1);
            }
            let replace = |arg: &&[u8]| match *arg {
                b"--model=m" => b"--model=/store/m".to_vec(),
                arg => arg.to_vec(),
            };
            Ok(args.iter().map(replace).collect())
        }
    }

    fn run(args: &[&str]) -> (i32, Vec<String>) {
        let host = Recorder::default();
        let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
        let code = dispatch(&args, &host);
        (code, host.calls.into_inner())
    }

    #[test]
    fn routes_commands_after_the_banner() {
        assert_eq!(
            run(&["gufo", "serve", "--port", "1"]),
            (7, vec!["banner serve --port 1".into(), "Serve --port 1".into()])
        );
        assert_eq!(
            run(&["gufo", "eval", "--base-url", "u"]),
            (5, vec!["banner eval --base-url u".into(), "eval --base-url u".into()])
        );
        assert_eq!(
            run(&["gufo", "extension", "list"]),
            (3, vec!["banner extension list".into(), "extension list".into()])
        );
        assert_eq!(run(&["gufo", "model"]), (4, vec!["banner model".into(), "model ".into()]));
        for (name, command) in COMMANDS {
            let name = std::str::from_utf8(name).unwrap();
            let (code, calls) = run(&["gufo", name, "x"]);
            assert_eq!(code, 7);
            assert_eq!(calls, vec![format!("banner {name} x"), format!("{command:?} x")]);
        }
    }

    #[test]
    fn help_and_version_skip_the_banner() {
        assert_eq!(run(&["gufo"]), (0, vec![]));
        assert_eq!(run(&["gufo", "-h"]), (0, vec![]));
        assert_eq!(run(&["gufo", "--help", "serve"]), (0, vec![]));
        assert_eq!(run(&["gufo", "help"]), (0, vec![]));
        assert_eq!(run(&["gufo", "-v"]), (0, vec!["extensions".into()]));
        assert_eq!(run(&["gufo", "--version", "x"]), (0, vec!["extensions".into()]));
        assert_eq!(run(&["gufo", "help", "serve"]), (7, vec!["Serve --help".into()]));
        assert_eq!(
            run(&["gufo", "help", "serve", "cache", "x"]),
            (7, vec!["Serve cache --help".into()])
        );
        assert_eq!(run(&["gufo", "help", "eval"]), (5, vec!["eval --help".into()]));
        assert_eq!(run(&["gufo", "help", "diagnose"]), (7, vec!["Diagnose --help".into()]));
        assert_eq!(run(&["gufo", "help", "chat"]), (7, vec!["Chat --help".into()]));
    }

    #[test]
    fn rejects_unknown_names() {
        assert_eq!(run(&[]), (2, vec![]));
        assert_eq!(run(&["gufo", "help", "extension"]), (2, vec![]));
        assert_eq!(run(&["gufo", "help", "nope"]), (2, vec![]));
        assert_eq!(run(&["gufo", "nope"]), (2, vec!["banner nope".into()]));
        assert_eq!(run(&["gufo", "--port"]), (2, vec!["banner --port".into()]));
    }

    #[test]
    fn model_values_are_resolved_before_anything_else() {
        assert_eq!(
            run(&["gufo", "serve", "--model=m"]),
            (7, vec!["banner serve --model=/store/m".into(), "Serve --model=/store/m".into()])
        );
        assert_eq!(run(&["gufo", "--version", "--model=missing"]), (1, vec![]));
    }

    #[test]
    fn legacy_server_name_runs_serve_with_every_argument() {
        assert_eq!(
            run(&["/usr/bin/gufo-server", "--port", "1"]),
            (7, vec!["banner --port 1".into(), "Serve --port 1".into()])
        );
        assert_eq!(
            run(&["gufo-server", "prompt", "x"]),
            (7, vec!["banner prompt x".into(), "Prompt x".into()])
        );
    }
}
