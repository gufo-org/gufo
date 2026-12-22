//! Routes a command line to its command, as the C++ `main` did.

use std::ffi::c_void;
use std::io::{self, Write};
use std::path::PathBuf;

use crate::args::os_string;
use crate::help::{print_help, unknown_command, usage_error as top_level_error};
use crate::prompt::TextCommand;
use crate::provider::Declared;
use crate::{bench, decide, diagnose, probe, prompt, serve, speak, transcribe, video};

/// A command written in Rust over a typed host call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RustCommand {
    Serve,
    Video,
    Transcribe,
    Speak,
    Decide,
    Prompt,
    Chat,
    Bench,
    Probe,
    Diagnose,
}

/// The host's extension registry (`GufoCliRegistry`), open until
/// `Host::close_registry`.
pub(crate) struct Registry(pub(crate) *mut c_void);

/// What the dispatcher needs from the C++ side.
pub(crate) trait Host {
    fn release_version(&self) -> &[u8];
    fn revision(&self) -> &[u8];
    fn stderr_is_terminal(&self) -> bool {
        false
    }
    fn eval_source_data(&self) -> &[u8];
    fn eval_installed_data(&self) -> &[u8];
    fn print_banner(&self, options: &[&[u8]]);
    fn print_extension_diagnostics(&self);
    /// Runs `gufo diagnose`.
    fn diagnose(&self, request: &diagnose::Request) -> i32;
    /// Runs `gufo extension` with the arguments after its name.
    fn extension(&self, args: &[&[u8]]) -> i32;
    /// Runs `gufo model` with the arguments after its name.
    fn model(&self, args: &[&[u8]]) -> i32;
    /// The command line with each `--model <id>` of an installed model
    /// replaced by its path, or the exit code after the error was printed.
    fn resolve_models(&self, args: &[&[u8]]) -> Result<Vec<Vec<u8>>, i32>;
    /// Builds a registry of the built-in extensions, as each command did.
    fn open_registry(&self) -> Registry;
    fn close_registry(&self, registry: Registry);
    /// The options providers in `registry` declare for `command`.
    fn provider_options(&self, registry: &Registry, command: &[u8]) -> Vec<Declared>;
    /// A `float` as `std::stof` reads the whole text, or `None`.
    fn parse_float(&self, text: &[u8]) -> Option<f32>;
    /// A `float` as `std::from_chars` reads the whole text, or `None`.
    fn parse_float_chars(&self, text: &[u8]) -> Option<f32>;
    /// Parses provider options and creates the opaque decision service.
    fn decide_create(
        &self,
        registry: &Registry,
        request: &decide::Request,
    ) -> Result<decide::DecisionService, decide::DecisionError>;
    /// Answers one JSON request body with the loaded service.
    fn decide(&self, service: &decide::DecisionService, body: &[u8]) -> decide::DecisionResponse;
    fn decide_close(&self, service: decide::DecisionService);
    fn transcribe(&self, registry: &Registry, request: &transcribe::Request) -> i32;
    /// Probes a speech provider after the Rust command validation.
    fn speak_provider(&self, model: &[u8]) -> Option<speak::Provider>;
    /// Runs the selected provider's speech driver.
    fn speak_driver(&self, provider: &speak::Provider, request: &speak::Request) -> i32;
    /// The exit code, and whether the usage follows the error printed.
    fn video(&self, request: &video::Request) -> (i32, bool);
    /// `PrepareServeProcess`, before `gufo serve` reads its command line.
    fn prepare_serve_process(&self);
    /// Runs the server; the exit code, and whether the usage follows the
    /// error printed.
    fn run_server(&self, registry: &Registry, request: &serve::Request) -> (i32, bool);
    /// Checks and runs `gufo prompt` or `gufo chat`; the exit code, and
    /// whether the usage follows.
    fn prompt(
        &self,
        registry: &Registry,
        command: TextCommand,
        request: &prompt::Request,
    ) -> (i32, bool);
    /// Checks and runs `gufo bench`; the exit code, and whether the usage
    /// follows.
    fn bench(&self, registry: &Registry, request: &bench::Request) -> (i32, bool);
    /// Prints `gufo probe`'s report.
    fn probe(&self) -> i32;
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

/// Commands written in Rust, by name.
const RUST_COMMANDS: &[(&[u8], RustCommand)] = &[
    (b"serve", RustCommand::Serve),
    (b"video", RustCommand::Video),
    (b"transcribe", RustCommand::Transcribe),
    (b"speak", RustCommand::Speak),
    (b"decide", RustCommand::Decide),
    (b"prompt", RustCommand::Prompt),
    (b"chat", RustCommand::Chat),
    (b"bench", RustCommand::Bench),
    (b"probe", RustCommand::Probe),
    (b"diagnose", RustCommand::Diagnose),
];

fn run_rust(command: RustCommand, args: &[&[u8]], host: &impl Host) -> i32 {
    match command {
        RustCommand::Serve => serve::run(host, args),
        RustCommand::Video => video::run(host, args),
        RustCommand::Transcribe => transcribe::run(host, args),
        RustCommand::Speak => speak::run(host, args),
        RustCommand::Decide => decide::run(host, args),
        RustCommand::Prompt => prompt::run(host, TextCommand::Prompt, args),
        RustCommand::Chat => prompt::run(host, TextCommand::Chat, args),
        RustCommand::Bench => bench::run(host, args),
        RustCommand::Probe => probe::run(host, args),
        RustCommand::Diagnose => diagnose::run(host, args),
    }
}

fn find<T: Copy>(table: &[(&[u8], T)], name: &[u8]) -> Option<T> {
    table.iter().find(|(key, _)| *key == name).map(|&(_, command)| command)
}

/// Writes `parts` to standard error, as `std::cerr` did.
pub(crate) fn error(parts: &[&[u8]]) {
    let mut err = io::stderr().lock();
    for part in parts {
        let _ = err.write_all(part);
    }
    let _ = err.flush();
}

/// Whether `message` is a clap usage error, printed as it is.
pub(crate) fn usage_error(message: &[u8]) -> bool {
    message.starts_with(b"error: ")
}

/// Writes `text` to standard output and flushes it.
pub(crate) fn print(text: &[u8]) {
    let mut out = io::stdout().lock();
    let _ = out.write_all(text);
    let _ = out.flush();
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
        let message = "a command is required".to_owned();
        error(&[&top_level_error(b"gufo", clap::error::ErrorKind::MissingSubcommand, message)]);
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

    // These commands know their machine-readable mode after parsing.
    let legacy_serve = program.ends_with(b"gufo-server")
        && find(RUST_COMMANDS, first).is_none()
        && !matches!(first, b"eval" | b"extension" | b"model");
    if !matches!(first, b"decide" | b"diagnose" | b"serve") && !legacy_serve {
        host.print_banner(options);
    }

    match first {
        b"eval" => return host.eval(rest),
        b"extension" => return host.extension(rest),
        b"model" => return host.model(rest),
        _ => {}
    }
    if let Some(command) = find(RUST_COMMANDS, first) {
        return run_rust(command, rest, host);
    }
    // Invoked as the legacy binary name: every argument goes to serve.
    if legacy_serve {
        return serve::run(host, options);
    }
    error(&[&unknown_command(program, first)]);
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
            Some(&section) => serve::run(host, &[section, HELP]),
            None => serve::run(host, &[HELP]),
        };
    }
    if topic == b"eval" {
        return host.eval(&[HELP]);
    }
    if let Some(command) = find(RUST_COMMANDS, topic) {
        return run_rust(command, &[HELP], host);
    }
    error(&[&unknown_command(program, topic)]);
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
        fn diagnose(&self, request: &diagnose::Request) -> i32 {
            self.calls
                .borrow_mut()
                .push(format!("Diagnose {}", String::from_utf8_lossy(&request.section)));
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
        fn open_registry(&self) -> Registry {
            self.calls.borrow_mut().push("open".into());
            Registry(std::ptr::null_mut())
        }
        fn close_registry(&self, _: Registry) {
            self.calls.borrow_mut().push("close".into());
        }
        fn provider_options(&self, _: &Registry, command: &[u8]) -> Vec<Declared> {
            vec![Declared {
                name: [&b"--"[..], command, b"-level"].concat(),
                boolean: false,
                hint: b"N".to_vec(),
                description: b"(p)".to_vec(),
            }]
        }
        fn parse_float(&self, text: &[u8]) -> Option<f32> {
            std::str::from_utf8(text).ok()?.parse().ok()
        }
        fn decide_create(
            &self,
            _: &Registry,
            request: &decide::Request,
        ) -> Result<decide::DecisionService, decide::DecisionError> {
            self.calls.borrow_mut().push(format!("{request:?}"));
            Err(decide::DecisionError { message: b"recorder".to_vec(), code: 11 })
        }
        fn decide(&self, _: &decide::DecisionService, _: &[u8]) -> decide::DecisionResponse {
            unreachable!("the recorder rejects service creation")
        }
        fn decide_close(&self, _: decide::DecisionService) {}
        fn transcribe(&self, _: &Registry, request: &transcribe::Request) -> i32 {
            self.calls.borrow_mut().push(format!("{request:?}"));
            12
        }
        fn speak_provider(&self, _: &[u8]) -> Option<speak::Provider> {
            Some(speak::Provider { id: b"recorder".to_vec(), has_driver: true, has_create: true })
        }
        fn speak_driver(&self, _: &speak::Provider, request: &speak::Request) -> i32 {
            self.calls.borrow_mut().push(format!("{request:?}"));
            13
        }
        fn video(&self, request: &video::Request) -> (i32, bool) {
            self.calls.borrow_mut().push(format!("{request:?}"));
            (14, false)
        }
        fn parse_float_chars(&self, text: &[u8]) -> Option<f32> {
            self.parse_float(text)
        }
        fn prepare_serve_process(&self) {
            self.calls.borrow_mut().push("prepare".into());
        }
        fn run_server(&self, _: &Registry, request: &serve::Request) -> (i32, bool) {
            let model = match &request.modality {
                serve::Modality::Text(config) => {
                    String::from_utf8_lossy(&config.model).into_owned()
                }
                other => format!("{other:?}"),
            };
            self.calls.borrow_mut().push(format!("Serve {:?} {model}", request.server.port));
            (15, false)
        }
        fn prompt(
            &self,
            _: &Registry,
            command: TextCommand,
            request: &prompt::Request,
        ) -> (i32, bool) {
            self.calls.borrow_mut().push(format!("{command:?} {request:?}"));
            (16, request.model.is_empty())
        }
        fn bench(&self, _: &Registry, request: &bench::Request) -> (i32, bool) {
            self.calls.borrow_mut().push(format!("{request:?}"));
            (17, false)
        }
        fn probe(&self) -> i32 {
            self.calls.borrow_mut().push("probe".into());
            18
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
        let (_, calls) = run(&["gufo", "serve", "--model", "--help"]);
        assert!(calls.iter().any(|c| c == "banner "));
        let (_, calls) = run(&["gufo", "serve", "--verbose", "--help"]);
        assert!(!calls.iter().any(|c| c.starts_with("banner ")));
        assert_eq!(
            run(&["gufo", "serve", "--port", "1"]),
            (
                15,
                vec![
                    "prepare".into(),
                    "open".into(),
                    "banner ".into(),
                    "Serve Some(1) ".into(),
                    "close".into()
                ]
            )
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
        assert_eq!(
            run(&["gufo", "diagnose", "--section", "gpu"]),
            (7, vec!["banner ".into(), "Diagnose gpu".into()])
        );
        assert_eq!(run(&["gufo", "diagnose", "x"]), (2, vec![]));
        assert_eq!(
            run(&["gufo", "diagnose", "--section", "--json"]),
            (7, vec!["banner ".into(), "Diagnose --json".into()])
        );
        assert_eq!(run(&["gufo", "diagnose", "--json"]), (7, vec!["Diagnose all".into()]));
    }

    #[test]
    fn rust_commands_parse_into_typed_requests() {
        let (code, calls) = run(&["gufo", "decide", "-m", "d", "--decide-level=2", "--jsonl"]);
        assert_eq!(code, 11);
        assert_eq!(calls[0], "open");
        assert_eq!(
            calls[1],
            format!(
                "{:?}",
                decide::Request {
                    model: b"d".to_vec(),
                    mmproj: vec![],
                    request: vec![],
                    context: 8192,
                    jsonl: true,
                    provider_options: vec![b"--decide-level=2".to_vec()],
                }
            )
        );
        assert_eq!(calls[2], "close");
        let (_, calls) = run(&["gufo", "decide", "--request", "--jsonl"]);
        assert_eq!(calls[1], "banner ");
        let (code, calls) = run(&["gufo", "transcribe", "a.wav", "-c", "64"]);
        assert_eq!((code, calls.len()), (12, 4));
        assert!(calls[2].contains("positionals: [[97, 46, 119, 97, 118]]"), "{}", calls[2]);
        let (code, calls) =
            run(&["gufo", "speak", "-m", "m", "-o", "out.wav", "--temperature", "0.5", "hi"]);
        assert_eq!(code, 13);
        assert!(calls[1].contains("temperature: 0.5") && calls[1].contains("top_k: 128"));
        let (code, calls) = run(&["gufo", "video", "-m", "m", "a", "cat", "--frames", "39"]);
        assert_eq!(code, 14);
        assert_eq!(&calls[1..3], ["open", "close"]);
        assert!(
            calls[3].contains("frames: Some(39)")
                && calls[3].contains("prompt: [97, 32, 99, 97, 116]")
        );
        // Parse errors and help stop before the host call.
        assert_eq!(run(&["gufo", "decide", "--nope"]).0, 2);
        assert_eq!(run(&["gufo", "speak", "--top-k", "x"]).0, 2);
        assert_eq!(run(&["gufo", "help", "video"]), (0, vec!["open".into(), "close".into()]));
        assert_eq!(
            run(&["gufo", "help", "transcribe"]),
            (0, vec!["open".into(), "open".into(), "close".into(), "close".into()])
        );
        // The text commands keep the run's registry open while the usage
        // the host asked for prints over a registry of its own.
        let (code, calls) = run(&["gufo", "prompt", "--prompt-level=1", "hi"]);
        assert_eq!(code, 16);
        assert_eq!(&calls[1], "open");
        assert!(calls[2].starts_with("Prompt Request {"));
        assert!(calls[2].contains("provider_options: [[45, 45, 112, 114, 111, 109, 112, 116, 45, 108, 101, 118, 101, 108, 61, 49]]"));
        assert_eq!(&calls[3..], ["open", "close", "close"]);
        let (code, calls) = run(&["gufo", "chat", "-m", "m"]);
        assert_eq!((code, &calls[3..]), (16, &["close".to_string()][..]));
        let (code, calls) = run(&["gufo", "bench", "-m", "m", "-p", "0,8", "--bench-level", "2"]);
        assert_eq!(code, 17);
        assert!(calls[2].contains("n_prompt: Some([8])"), "{}", calls[2]);
        assert_eq!(run(&["gufo", "probe"]), (18, vec!["banner probe".into(), "probe".into()]));
        assert_eq!(run(&["gufo", "probe", "x"]), (2, vec!["banner probe x".into()]));
        assert_eq!(run(&["gufo", "bench", "-p", "x"]).0, 2);
    }

    #[test]
    fn help_and_version_skip_the_banner() {
        assert_eq!(run(&["gufo"]), (0, vec![]));
        assert_eq!(run(&["gufo", "-h"]), (0, vec![]));
        assert_eq!(run(&["gufo", "--help", "serve"]), (0, vec![]));
        assert_eq!(run(&["gufo", "help"]), (0, vec![]));
        assert_eq!(run(&["gufo", "-v"]), (0, vec!["extensions".into()]));
        assert_eq!(run(&["gufo", "--version", "x"]), (0, vec!["extensions".into()]));
        assert_eq!(
            run(&["gufo", "help", "serve"]),
            (0, vec!["prepare".into(), "open".into(), "close".into()])
        );
        // `cache` is no section: the llm parser rejects it, then its help.
        assert_eq!(run(&["gufo", "help", "serve", "cache", "x"]).0, 2);
        assert_eq!(run(&["gufo", "help", "eval"]), (5, vec!["eval --help".into()]));
        assert_eq!(run(&["gufo", "help", "diagnose"]), (0, vec![]));
        assert_eq!(
            run(&["gufo", "help", "chat"]),
            (0, vec!["open".into(), "open".into(), "close".into(), "close".into()])
        );
        assert_eq!(run(&["gufo", "help", "probe"]), (0, vec![]));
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
        let (code, calls) = run(&["gufo", "serve", "--model=m"]);
        assert_eq!(code, 15);
        assert_eq!(calls[2], "banner ");
        assert_eq!(calls[3], "Serve None /store/m");
        assert_eq!(run(&["gufo", "--version", "--model=missing"]), (1, vec![]));
    }

    #[test]
    fn legacy_server_name_runs_serve_with_every_argument() {
        let (code, calls) = run(&["/usr/bin/gufo-server", "--port", "1"]);
        assert_eq!(code, 15);
        assert_eq!(calls[2], "banner ");
        assert_eq!(calls[3], "Serve Some(1) ");
        let (code, calls) = run(&["gufo-server", "prompt", "x"]);
        assert_eq!((code, &calls[0]), (16, &"banner prompt x".to_string()));
        assert!(calls[2].starts_with("Prompt Request {"), "{}", calls[2]);
    }
}
