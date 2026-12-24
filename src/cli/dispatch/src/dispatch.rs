//! Routes a command line to its command, as the C++ `main` did.

use std::borrow::Cow;
use std::ffi::c_void;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use gufo_extension_manager::DRAFT_OPTIONS;

use gufo_video_parameters::Parameters;

use crate::args::os_string;
use crate::help::{print_help, unknown_command, usage_error as top_level_error};
use crate::parser::{self, Implied};
use crate::prompt::TextCommand;
use crate::provider::Declared;
use crate::video_host::Generation;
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
    /// `args` with the installed models resolved; or the exit code after the
    /// error was printed. A known model that is not installed is an error
    /// unless `missing`, which reports it instead.
    fn resolve_models(&self, args: &[&[u8]], missing: bool) -> Result<Resolved, i32>;
    /// Installs the missing model `id` and the draft model whose option is
    /// `draft`, when given; or the exit code after the error was printed.
    fn install_model(&self, id: &[u8], draft: Option<&[u8]>) -> Result<(), i32>;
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
    fn transcribe(&self, registry: &Registry, request: transcribe::Request) -> i32;
    /// Probes a speech provider after the Rust command validation.
    fn speak_provider(&self, model: &[u8]) -> Option<speak::Provider>;
    /// Runs the selected provider's speech driver.
    fn speak_driver(&self, provider: &speak::Provider, request: &speak::Request) -> i32;
    /// The parameters of a video preset, or an error, which may be empty.
    fn video_preset(&self, name: &[u8]) -> Result<Parameters, Vec<u8>>;
    /// The report of valid parameters, or an error, which may be empty.
    fn video_describe(
        &self,
        parameters: &Parameters,
        seed: u64,
        prompt_sha256: &str,
    ) -> Result<Vec<u8>, Vec<u8>>;
    /// Generates the video: the telemetry report, or the exit code and an
    /// error.
    fn video_generate(
        &self,
        generation: &Generation,
        handle: &mut dyn FnMut(crate::video_host::Reply) -> i32,
    ) -> i32;
    /// `PrepareServeProcess`, before `gufo serve` reads its command line.
    fn prepare_serve_process(&self);
    /// Runs the server; the exit code, and whether the usage follows the
    /// error printed.
    fn run_server(&self, registry: &Registry, request: &serve::Request) -> (i32, bool);
    /// Checks everything about `request` that needs no model file, before
    /// `missing` is downloaded; as `run_server`.
    fn check_server(
        &self,
        registry: &Registry,
        request: &serve::Request,
        missing: &Missing,
    ) -> (i32, bool);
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

/// `text` for a stream. Rust writes only UTF-8 to a Windows console and drops
/// the rest of a text that is not, such as a path in the ANSI code page: those
/// bytes are replaced there. Files and pipes get every byte, as from C++.
fn stream_text(text: &[u8], windows_console: bool) -> Cow<'_, [u8]> {
    if !windows_console {
        return Cow::Borrowed(text);
    }
    match String::from_utf8_lossy(text) {
        Cow::Borrowed(_) => Cow::Borrowed(text),
        Cow::Owned(replaced) => Cow::Owned(replaced.into_bytes()),
    }
}

/// The start of a character whose rest standard output still waits for; empty
/// except on a Windows console.
static HELD: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn held() -> MutexGuard<'static, Vec<u8>> {
    HELD.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `held` and `text`, without a character at the end that is not complete:
/// `held` keeps it for the next piece. A model streams a character of several
/// tokens in pieces.
fn whole_characters(held: &mut Vec<u8>, text: &[u8]) -> Vec<u8> {
    let mut whole = std::mem::take(held);
    whole.extend_from_slice(text);
    let end = whole.utf8_chunks().last().map_or(&b""[..], |chunk| chunk.invalid());
    // No error length: more bytes could complete the character.
    if std::str::from_utf8(end).is_err_and(|error| error.error_len().is_none()) {
        let start = whole.len() - end.len();
        *held = whole.split_off(start);
    }
    whole
}

/// Prints what `print` still holds: no other piece follows.
pub(crate) fn finish_output() {
    let rest = std::mem::take(&mut *held());
    if !rest.is_empty() {
        let mut out = io::stdout().lock();
        let _ = out.write_all(&stream_text(&rest, true));
        let _ = out.flush();
    }
}

/// Writes `parts` to standard error, as `std::cerr` did.
pub(crate) fn error(parts: &[&[u8]]) {
    finish_output();
    let mut err = io::stderr().lock();
    let console = cfg!(windows) && err.is_terminal();
    for part in parts {
        let _ = err.write_all(&stream_text(part, console));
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
    if cfg!(windows) && out.is_terminal() {
        let whole = whole_characters(&mut held(), text);
        let _ = out.write_all(&stream_text(&whole, true));
    } else {
        let _ = out.write_all(text);
    }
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
/// code. `--model` values are resolved first, as the C++ `main` did; the
/// options an installed model's other components imply then apply to the
/// command that registers them.
pub(crate) fn dispatch(args: &[&[u8]], host: &impl Host) -> i32 {
    let serve = args.get(1) == Some(&&b"serve"[..]);
    let resolved = match host.resolve_models(args, serve) {
        Ok(resolved) => resolved,
        Err(code) => return code,
    };
    if !resolved.missing.is_empty() {
        return serve::run_missing(host, args, resolved);
    }
    resolved.run(true, |args| route(args, host))
}

/// A known model that is not installed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Missing {
    /// Its ID or repository, as given.
    pub id: Vec<u8>,
    /// The provider that runs it; empty for a repository.
    pub provider: Vec<u8>,
    /// The extension that offers it or resolves its repository.
    pub extension: Vec<u8>,
}

/// A command line after `--model <id>` was looked up.
#[derive(Debug, Default)]
pub(crate) struct Resolved {
    /// The arguments, with the path of each installed model for its ID.
    pub args: Vec<Vec<u8>>,
    /// The options the models' other components imply; a missing model's
    /// have the paths they will be installed at.
    pub implied: Vec<Implied>,
    pub missing: Vec<Missing>,
}

impl Resolved {
    /// Runs `run` with the arguments and the options they leave to the
    /// models, which `report` tells about on stderr.
    pub(crate) fn run<R>(self, report: bool, run: impl FnOnce(&[&[u8]]) -> R) -> R {
        let args: Vec<&[u8]> = self.args.iter().map(Vec::as_slice).collect();
        let implied = applicable(&args, self.implied);
        parser::with_implied(implied, report, || run(&args))
    }
}

/// The value `args[i]` gives option `name`, in either spelling.
fn value<'a>(args: &[&'a [u8]], i: usize, name: &[u8]) -> Option<&'a [u8]> {
    match args[i].strip_prefix(name)? {
        b"" => Some(args.get(i + 1).copied().unwrap_or_default()),
        rest => rest.strip_prefix(b"="),
    }
}

/// The value the last `name` option of `args` gives.
pub(crate) fn last<'a>(args: &[&'a [u8]], name: &[u8]) -> Option<&'a [u8]> {
    (0..args.len()).rev().find_map(|i| value(args, i, name))
}

/// True when the command line takes nothing from the installed model: a TP=2
/// pair, whose ranks must agree on every option, or `--cpu`, which takes
/// neither a draft model nor a projector.
fn explicit_only(args: &[&[u8]]) -> bool {
    let pair = last(args, b"--tp-world-size").is_some_and(|size| size != b"1");
    pair || args.contains(&&b"--cpu"[..])
}

/// The option of the draft model `--speculative` names and `args` leaves to
/// the installed model.
pub(crate) fn named_draft(args: &[&[u8]]) -> Option<&'static [u8]> {
    let option: &[u8] = match last(args, b"--speculative")? {
        b"mtp" => b"--mtp-model",
        b"dflash2" => b"--dflash-model",
        b"dspark" => b"--dspark-model",
        _ => return None,
    };
    (!explicit_only(args) && last(args, option).is_none()).then_some(option)
}

/// The `implied` options the command line `args` leaves to the installed
/// model:
///
/// - none when it takes only explicit ones (`explicit_only`);
/// - one draft model: that of the `--speculative` mode, else the first when
///   the command line names none;
/// - for `prompt` and `chat`, the projector only with an `--image`.
fn applicable(args: &[&[u8]], implied: Vec<Implied>) -> Vec<Implied> {
    if explicit_only(args) {
        return Vec::new();
    }
    let given = || DRAFT_OPTIONS.iter().any(|name| last(args, name.as_bytes()).is_some());
    let any = last(args, b"--speculative").unwrap_or_default().is_empty() && !given();
    let named = named_draft(args);
    let mut drafting = true;
    let text_only =
        matches!(args.get(1), Some(&(b"prompt" | b"chat"))) && last(args, b"--image").is_none();
    let mut kept: Vec<Implied> = Vec::new();
    for option in implied {
        if DRAFT_OPTIONS.iter().any(|name| name.as_bytes() == option.option) {
            if !drafting || !(any || named == Some(&option.option)) {
                continue;
            }
            drafting = false;
        }
        let unused = text_only && option.option == b"--mmproj";
        if !unused && !kept.iter().any(|k| k.option == option.option) {
            kept.push(option);
        }
    }
    kept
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

    /// Where a `gufo video` run of this test writes its parameter report.
    fn video_report(test: &str) -> String {
        let name = format!("gufo-dispatch-{test}-{}.json", std::process::id());
        std::env::temp_dir().join(name).to_string_lossy().into_owned()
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
        fn resolve_models(&self, args: &[&[u8]], missing: bool) -> Result<Resolved, i32> {
            let has = |arg: &[u8]| args.contains(&arg);
            if has(b"--model=missing") {
                return Err(1);
            }
            let implied = |option: &[u8], path: &[u8], present| Implied {
                option: option.to_vec(),
                path: path.to_vec(),
                present,
            };
            let mut resolved = Resolved {
                args: args.iter().map(|arg| arg.to_vec()).collect(),
                ..Resolved::default()
            };
            // `new` is known but not installed until `install_model`.
            if has(b"--model=new") {
                let installed = self.calls.borrow().iter().any(|call| call.starts_with("install"));
                if !missing && !installed {
                    self.calls.borrow_mut().push("not installed".into());
                    return Err(1);
                }
                if !installed {
                    resolved.missing.push(Missing { id: b"new".to_vec(), ..Missing::default() });
                }
                resolved.implied = vec![
                    implied(b"--dflash-model", b"/store/new/draft.gguf", true),
                    implied(b"--mtp-model", b"/store/new/mtp.gguf", true),
                ];
                return Ok(resolved);
            }
            for arg in &mut resolved.args {
                if arg == b"--model=m" {
                    *arg = b"--model=/store/m".to_vec();
                }
            }
            // `--model=d` is installed with a drafter, a projector and a
            // missing MTP head.
            if has(b"--model=d") {
                resolved.implied = vec![
                    implied(b"--dflash-model", b"/store/d/draft.gguf", true),
                    implied(b"--mmproj", b"/store/d/mmproj.gguf", true),
                    implied(b"--mtp-model", b"/store/d/mtp.gguf", false),
                    implied(b"--dflash-model", b"/store/other.gguf", true),
                ];
            }
            Ok(resolved)
        }
        fn install_model(&self, id: &[u8], draft: Option<&[u8]>) -> Result<(), i32> {
            let draft = String::from_utf8_lossy(draft.unwrap_or(b"-")).into_owned();
            self.calls.borrow_mut().push(format!("install {} {draft}", text(&[id])));
            Ok(())
        }
        fn check_server(
            &self,
            _: &Registry,
            request: &serve::Request,
            missing: &Missing,
        ) -> (i32, bool) {
            self.calls.borrow_mut().push(format!("check {} {request:?}", text(&[&missing.id])));
            (if request.server.port == Some(0) { 2 } else { 0 }, false)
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
        fn transcribe(&self, _: &Registry, request: transcribe::Request) -> i32 {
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
        fn video_preset(&self, name: &[u8]) -> Result<Parameters, Vec<u8>> {
            self.calls.borrow_mut().push(format!("preset {}", String::from_utf8_lossy(name)));
            Ok(Parameters::default())
        }
        fn video_describe(&self, _: &Parameters, _: u64, _: &str) -> Result<Vec<u8>, Vec<u8>> {
            Ok(b"{}".to_vec())
        }
        fn video_generate(
            &self,
            generation: &Generation,
            handle: &mut dyn FnMut(crate::video_host::Reply) -> i32,
        ) -> i32 {
            self.calls.borrow_mut().push(format!("{generation:?}"));
            handle(Err((14, b"stop".to_vec())))
        }
        fn parse_float_chars(&self, text: &[u8]) -> Option<f32> {
            self.parse_float(text)
        }
        fn prepare_serve_process(&self) {
            self.calls.borrow_mut().push("prepare".into());
        }
        fn run_server(&self, _: &Registry, request: &serve::Request) -> (i32, bool) {
            let model = match &request.modality {
                serve::Modality::Text(config)
                    if !config.dflash_model_path.is_empty()
                        || !config.mtp_model_path.is_empty() =>
                {
                    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
                    format!(
                        "{} dflash={} mmproj={} mtp={} speculative={}",
                        text(&config.model),
                        text(&config.dflash_model_path),
                        text(&config.vision_model_path),
                        text(&config.mtp_model_path),
                        text(&config.speculative_backend),
                    )
                }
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
    fn a_windows_console_gets_a_whole_text() {
        let text = b"Error: C:\\M\xfcller: missing\n";
        assert_eq!(*stream_text(text, false), *text);
        assert_eq!(*stream_text(text, true), *"Error: C:\\M\u{fffd}ller: missing\n".as_bytes());
        assert_eq!(*stream_text("caffè".as_bytes(), true), *"caffè".as_bytes());
    }

    #[test]
    fn a_character_in_pieces_is_printed_whole() {
        let owl = "\u{1f989}".as_bytes();
        for (pieces, printed, rest) in [
            (&[&owl[..1], &owl[1..3], &owl[3..]][..], &["", "", "\u{1f989}"][..], &b""[..]),
            (&[b"caf\xc3", b"\xa9 au"], &["caf", "\u{e9} au"], b""),
            // Other bytes follow the start of a character, or none.
            (&[b"a\xf0\x9f", b"\n"], &["a", "\u{fffd}\n"], b""),
            (&[b"a", b"b\xf0\x9f"], &["a", "b"], b"\xf0\x9f"),
            // Not UTF-8: no piece completes it.
            (&[b"M\xfc", b"ller\xff"], &["M\u{fffd}", "ller\u{fffd}"], b""),
            (&[b"\xff\xc3", b"", b"\xa9"], &["\u{fffd}", "", "\u{e9}"], b""),
        ] {
            let mut held = Vec::new();
            for (piece, expected) in pieces.iter().zip(printed) {
                let whole = whole_characters(&mut held, piece);
                assert_eq!(*stream_text(&whole, true), *expected.as_bytes());
            }
            assert_eq!(held, rest);
        }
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
        let report = video_report("routes");
        let video = ["gufo", "video", "-o", "a.mp4", "--parameters", &report];
        let (code, calls) = run(&[&video[..], &["-m", "m", "a", "cat", "--frames", "39"]].concat());
        assert_eq!(code, 14);
        assert_eq!(&calls[1..4], ["open", "close", "preset exact"]);
        assert!(
            calls[4].contains(" frames: 39") && calls[4].contains("prompt: [97, 32, 99, 97, 116]"),
            "{}",
            calls[4]
        );
        std::fs::remove_file(&report).unwrap();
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
    fn serve_installs_a_missing_model_after_every_other_check() {
        // The calls without the process setup and the registry.
        let serve = |args: &[&str]| {
            let (code, mut calls) = run(&[&["gufo", "serve"], args].concat());
            assert_eq!((calls[0].as_str(), calls[1].as_str()), ("prepare", "open"));
            assert_eq!(calls.pop().unwrap(), "close");
            (code, calls.split_off(2))
        };
        let (code, calls) = serve(&["llm", "--model=new"]);
        assert_eq!(calls.len(), 4, "{calls:?}");
        let draft = format!("dflash_model_path: {:?}", b"/store/new/draft.gguf");
        // The check sees the draft model the install will add.
        assert!(calls[0].starts_with("check new ") && calls[0].contains(&draft), "{calls:?}");
        assert_eq!(calls[1..3], ["install new -", "banner "]);
        assert!(calls[3].contains("Serve None new dflash=/store/new/draft.gguf"), "{calls:?}");
        assert_eq!(code, 15);
        // A named optional draft model is installed too, unless it is given.
        for (extra, draft) in [
            (&["--speculative=mtp"][..], "--mtp-model"),
            (&["--speculative=mtp", "--mtp-model=Cargo.toml"], "-"),
            (&["--speculative=off"], "-"),
            (&["--speculative=mtp", "--tp-world-size=2"], "-"),
        ] {
            let (_, calls) = serve(&[&["--model=new"][..], extra].concat());
            assert_eq!(calls[1], format!("install new {draft}"), "{extra:?}");
        }
        // No download: refused, a wrong option, help, or a model not served.
        for refused in
            [&["--no-download", "llm", "--model=new"][..], &["llm", "--model=new", "-m", "x"]]
        {
            assert_eq!(serve(refused), (1, vec!["not installed".to_owned()]), "{refused:?}");
        }
        // A mistyped companion does not surface after the download.
        for option in ["--dflash-model=/no/such.gguf", "--mmproj=/no/such.gguf"] {
            assert_eq!(serve(&["llm", "--model=new", option]), (2, vec![]), "{option}");
        }
        let (code, calls) = serve(&["rerank", "--model=new", "--bogus"]);
        assert_eq!((code, calls.len()), (2, 0));
        assert_eq!(serve(&["llm", "--model=new", "--help"]).0, 0);
        let (code, calls) = serve(&["llm", "--model=new", "--port=0"]);
        assert_eq!((code, calls.len()), (2, 1), "{calls:?}");
        for command in ["prompt", "chat", "bench"] {
            let refused = run(&["gufo", command, "--model=new"]);
            assert_eq!(refused, (1, vec!["not installed".to_owned()]));
        }
    }

    #[test]
    fn installed_components_apply_where_the_command_accepts_them() {
        let serve = |args: &[&str]| {
            let calls = run(args).1;
            calls.into_iter().find(|call| call.starts_with("Serve ")).unwrap()
        };
        // The drafter and projector apply; the missing MTP head is skipped
        // with a warning; a repeated option keeps the first path.
        assert_eq!(
            serve(&["gufo", "serve", "--model=d"]),
            "Serve None d dflash=/store/d/draft.gguf mmproj=/store/d/mmproj.gguf mtp= speculative="
        );
        assert_eq!(
            serve(&["gufo", "serve", "llm", "--port", "1", "--model=d"]),
            "Serve Some(1) d dflash=/store/d/draft.gguf mmproj=/store/d/mmproj.gguf mtp= speculative="
        );
        // An explicit option wins, in either spelling.
        assert_eq!(
            serve(&["gufo", "serve", "--model=d", "--dflash-model", "x.gguf"]),
            "Serve None d dflash=x.gguf mmproj=/store/d/mmproj.gguf mtp= speculative="
        );
        assert_eq!(
            serve(&["gufo", "serve", "--mmproj=", "--dflash-model=y", "--model=d"]),
            "Serve None d dflash=y mmproj= mtp= speculative="
        );
        // Another explicit drafter is not replaced.
        assert_eq!(
            serve(&["gufo", "serve", "--model=d", "--mtp-model", "m.gguf"]),
            "Serve None d dflash= mmproj=/store/d/mmproj.gguf mtp=m.gguf speculative="
        );
        // Turning drafting off keeps the drafter out; the projector applies.
        for off in [&["--speculative", "off"][..], &["--speculative=off"]] {
            let args = [&["gufo", "serve", "--model=d"][..], off].concat();
            let call = serve(&args);
            assert!(call.starts_with("Serve None d") && !call.contains("draft.gguf"), "{call}");
        }
        let (code, calls) = run(&["gufo", "prompt", "--model=d", "--speculative", "none", "hi"]);
        assert_eq!(code, 16);
        assert!(calls[2].contains("dflash_model: []"), "{}", calls[2]);
        // A text prompt has no use for the projector; one with an image does.
        let projector = format!("mmproj: {:?}", b"/store/d/mmproj.gguf");
        assert!(!calls[2].contains(&projector), "{}", calls[2]);
        let (_, calls) = run(&["gufo", "prompt", "--model=d", "--image", "a.png", "hi"]);
        assert!(calls[2].contains(&projector), "{}", calls[2]);
        // prompt, chat and bench accept the draft models.
        let draft = format!("dflash_model: {:?}", b"/store/d/draft.gguf");
        for args in
            [&["prompt", "--model=d", "hi"][..], &["chat", "--model=d"], &["bench", "--model=d"]]
        {
            let (_, calls) = run(&[&["gufo"][..], args].concat());
            assert!(calls.iter().any(|call| call.contains(&draft)), "{args:?}: {calls:?}");
        }
        // A command without the options is untouched rather than rejected.
        let report = video_report("draft");
        let (code, calls) =
            run(&["gufo", "video", "--model=d", "-o", "a.mp4", "--parameters", &report, "a cat"]);
        assert_eq!(code, 14);
        assert!(!calls[4].contains("/store/d"), "{}", calls[4]);
        std::fs::remove_file(&report).unwrap();
        let (code, calls) = run(&["gufo", "decide", "--model=d", "--jsonl"]);
        assert_eq!(code, 11);
        assert!(calls[1].contains(&format!("mmproj: {:?}", b"/store/d/mmproj.gguf")));
        assert!(!calls[1].contains("draft.gguf"));
    }

    #[test]
    fn applicable_keeps_one_draft_model_and_what_the_command_uses() {
        let implied =
            |option: &[u8]| Implied { option: option.to_vec(), path: b"p".to_vec(), present: true };
        // MTP is the default here: the order decides, not the mode's name.
        let all = [&b"--mtp-model"[..], b"--dflash-model", b"--mmproj", b"--mmproj"].map(implied);
        let with = |command: &[u8], extra: &[&[u8]]| -> Vec<String> {
            let kept = applicable(&[&[&b"gufo"[..], command], extra].concat(), all.to_vec());
            kept.iter().map(|k| String::from_utf8_lossy(&k.option).into_owned()).collect()
        };
        let serve = |extra: &[&[u8]]| with(b"serve", extra);
        let (mtp, dflash) = (["--mtp-model", "--mmproj"], ["--dflash-model", "--mmproj"]);
        assert_eq!(serve(&[]), mtp);
        assert_eq!(serve(&[b"--tp-world-size", b"1"]), mtp);
        assert_eq!(serve(&[b"--speculative-x", b"off"]), mtp);
        assert_eq!(serve(&[b"--speculative", b"mtp"]), mtp);
        assert_eq!(serve(&[b"--speculative=dflash2"]), dflash);
        // The last mode counts, as it does for the command.
        assert_eq!(serve(&[b"--speculative=off", b"--speculative", b"dflash2"]), dflash);
        // A named mode takes its installed file beside another explicit one.
        assert_eq!(serve(&[b"--speculative=dflash2", b"--mtp-model=m"]), dflash);
        for none in [
            &[&b"--speculative"[..], b"none"][..],
            &[b"--speculative=off"],
            // Not installed, so nothing stands in for it.
            &[b"--speculative=dspark"],
            &[b"--mtp-model", b"m.gguf"],
            &[b"--dspark-model=d.gguf"],
        ] {
            assert_eq!(serve(none), ["--mmproj"], "{none:?}");
        }
        for pair in [&[&b"--tp-world-size"[..], b"2"][..], &[b"--tp-world-size=2"]] {
            assert!(serve(pair).is_empty(), "{pair:?}");
        }
        for command in [&b"prompt"[..], b"chat"] {
            assert_eq!(with(command, &[]), ["--mtp-model"]);
            assert_eq!(with(command, &[b"--image=a.png"]), mtp);
            assert!(with(command, &[b"--cpu", b"--image=a.png"]).is_empty());
        }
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
