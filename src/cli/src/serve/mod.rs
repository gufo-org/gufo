//! `gufo serve`: the modality routing, help and server options of the C++
//! command line it replaces (src/cli/serve/serve.cpp at gufo-org/gufo#1587).
//! Each modality's options and configuration live in its own module; the
//! host validates the parsed values, loads the model and serves
//! (src/serving/launch through src/serving/program/model/cpp/serve_request.cpp).

mod decision;
mod embedding;
mod image;
mod media;
mod model;
mod rerank;
mod speech;
mod text;
mod video;

use gufo_extension_manager::DRAFT_OPTIONS;
use gufo_program_model::{GufoCliBytes, GufoCliServePair, GufoCliServeRequest, GufoCliServeServer};

use crate::args::{into_bytes, os_string};
use crate::dispatch::{Host, Missing, Registry, Resolved, error, last, named_draft, print};
use crate::options::command::{self, Bytes, text};
use crate::options::provider::{Declared, provider_tokens};
use crate::options::values::or_empty;
pub(crate) use crate::options::values::{signed, string, texts, unsigned};
use clap::builder::{OsStringValueParser, PossibleValuesParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::{ArgMatches, Command};
use std::ffi::OsString;

impl Request {
    /// Calls `run` with the C mirror of the request, valid for the call; with
    /// a `missing` model, a request to check only.
    pub(crate) fn with_ffi<R>(
        &self,
        missing: Option<&Missing>,
        version: &[u8],
        run: impl FnOnce(&GufoCliServeRequest) -> R,
    ) -> R {
        let options = texts(&self.provider_options);
        let server = self
            .server
            .resolved(|name| std::env::var_os(name).map(|value| value.as_encoded_bytes().to_vec()));
        let mut request = GufoCliServeRequest {
            version: GufoCliBytes::new(version),
            server: server.ffi(),
            provider_command: GufoCliBytes::new(&self.provider_command),
            provider_options: options.as_ptr(),
            provider_option_count: options.len(),
            llm: std::ptr::null(),
            speech: std::ptr::null(),
            model: std::ptr::null(),
            check_only: missing.is_some(),
            model_provider: missing.map_or(GufoCliBytes::EMPTY, |m| GufoCliBytes::new(&m.provider)),
            model_extension: missing
                .map_or(GufoCliBytes::EMPTY, |m| GufoCliBytes::new(&m.extension)),
        };
        match &self.modality {
            Modality::Text(config) => {
                let (config, _arrays) = config.ffi();
                request.llm = &config;
                run(&request)
            }
            Modality::Video(config) => config.serve(|model| {
                request.model = model;
                run(&request)
            }),
            Modality::Speech(config) => {
                let (config, _arrays) = config.ffi();
                request.speech = &config;
                run(&request)
            }
            Modality::Embedding(config) => config.serve(|model| {
                request.model = model;
                run(&request)
            }),
            Modality::Decision(config) => config.serve(|model| {
                request.model = model;
                run(&request)
            }),
            Modality::Rerank(config) => config.serve(|model| {
                request.model = model;
                run(&request)
            }),
            Modality::Image(config) => config.serve(|model| {
                request.model = model;
                run(&request)
            }),
            Modality::Media(config) => config.serve(|model| {
                request.model = model;
                run(&request)
            }),
        }
    }
}

/// A `NAME=VALUE`.
pub(crate) type Pair = (Bytes, Bytes);

/// Reads `NAME=VALUE` with both sides non-empty.
pub(crate) fn pair() -> impl TypedValueParser<Value = Pair> {
    OsStringValueParser::new().try_map(|spec| {
        let mut name = into_bytes(spec);
        let separator = name.iter().position(|&byte| byte == b'=');
        let value = name.split_off(separator.map_or(name.len(), |at| at + 1));
        name.pop();
        if name.is_empty() || value.is_empty() {
            Err("must be NAME=VALUE")
        } else {
            Ok((name, value))
        }
    })
}

pub(crate) fn pairs(values: &[Pair]) -> Vec<GufoCliServePair> {
    values
        .iter()
        .map(|(name, value)| GufoCliServePair {
            name: GufoCliBytes::new(name),
            value: GufoCliBytes::new(value),
        })
        .collect()
}

/// The server options a command line set; `None` keeps the default. They are
/// accepted on either side of the modality subcommand.
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct Server {
    /// Bind address
    #[arg(short = 'i', long, value_name = "IP", value_parser = text(), help_heading = "Server")]
    pub host: Option<Bytes>,
    /// Port to listen on
    #[arg(short, long, value_name = "N", help_heading = "Server")]
    pub port: Option<i32>,
    /// Preallocated GPU request sessions
    #[arg(short = 'j', long = "sessions", value_name = "N", help_heading = "Server")]
    pub session_count: Option<u64>,
    /// Maximum simultaneous HTTP connections
    #[arg(long, value_name = "N", help_heading = "Server")]
    pub max_connections: Option<u64>,
    /// Maximum HTTP request body bytes
    #[arg(long, value_name = "N", help_heading = "Server")]
    pub max_request_bytes: Option<u64>,
    /// Fail when the model is not installed instead of downloading it. The host does not see it.
    #[arg(long, help_heading = "Server")]
    #[arg(help = "Fail when the model is not installed instead of downloading it")]
    pub no_download: bool,
    /// The level as `gufo::server::LogLevel` counts them.
    #[arg(long, value_name = "LEVEL", value_parser = log_level(), help_heading = "Logging")]
    #[arg(hide_possible_values = true)]
    #[arg(help = "Log verbosity: error, warn, info or debug (default: info)")]
    pub log_level: Option<u64>,
    /// Shorthand for --log-level=debug
    #[arg(short, long, help_heading = "Logging")]
    pub verbose: bool,
}

/// Reads the name of a log level.
fn log_level() -> impl TypedValueParser<Value = u64> {
    PossibleValuesParser::new(["error", "warn", "info", "debug"]).map(|name| match &name[..] {
        "debug" => 0,
        "info" => 1,
        "warn" => 2,
        _ => 3,
    })
}

/// The whole decimal integer `text`, at the end of the range it exceeds, so
/// that the check of the port reports it.
fn environment_port(text: &[u8]) -> Option<i32> {
    let digits = text.strip_prefix(b"-").unwrap_or(text);
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let beyond = if digits.len() == text.len() { i32::MAX } else { i32::MIN };
    Some(std::str::from_utf8(text).ok()?.parse().unwrap_or(beyond))
}

impl Server {
    /// Without `--host` and `--port`, a nonempty `HOST` and a whole `PORT` of
    /// the environment apply.
    fn resolved(&self, environment: impl Fn(&str) -> Option<Vec<u8>>) -> Self {
        let environment = |name| environment(name).filter(|value| !value.is_empty());
        let mut server = self.clone();
        server.host = server.host.or_else(|| environment("HOST"));
        server.port =
            server.port.or_else(|| environment("PORT").and_then(|port| environment_port(&port)));
        server
    }

    pub(crate) fn ffi(&self) -> GufoCliServeServer {
        GufoCliServeServer {
            host: string(&self.host),
            port: signed(self.port.map(i64::from)),
            session_count: unsigned(self.session_count),
            max_connections: unsigned(self.max_connections),
            max_request_bytes: unsigned(self.max_request_bytes),
            verbose: self.verbose,
            log_level: unsigned(self.log_level),
        }
    }
}

/// One modality's parsed configuration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Modality {
    Text(Box<text::Config>),
    Video(video::Config),
    Image(image::Config),
    Speech(speech::Config),
    Embedding(embedding::Config),
    Decision(decision::Config),
    Rerank(rerank::Config),
    Media(media::Config),
}

impl Modality {
    /// `--model`, as given.
    fn model(&self) -> &[u8] {
        or_empty(match self {
            Modality::Text(config) => &config.model,
            Modality::Video(config) => &config.model,
            Modality::Image(config) => &config.model,
            Modality::Speech(config) => &config.model,
            Modality::Embedding(config) => &config.model,
            Modality::Decision(config) => &config.model,
            Modality::Rerank(config) => &config.model,
            Modality::Media(config) => &config.model,
        })
    }

    /// The subcommand and the name other processes learn: the first served
    /// name, or the last part of `--model`, never a path.
    pub(crate) fn identity(&self) -> (&'static str, String) {
        let (kind, names) = match self {
            Modality::Text(config) => ("llm", &config.served_model_names),
            Modality::Video(config) => ("video", &config.served_model_names),
            Modality::Image(config) => ("image", &config.served_model_names),
            Modality::Speech(config) => {
                (if config.tts { "tts" } else { "asr" }, &config.served_model_names)
            }
            Modality::Embedding(config) => ("embedding", &config.served_model_names),
            Modality::Decision(config) => ("decision", &config.served_model_names),
            Modality::Rerank(config) => ("rerank", &config.served_model_names),
            Modality::Media(config) => ("media", &config.served_model_names),
        };
        let path = os_string(self.model());
        let last = || {
            let name = std::path::Path::new(&path).file_name().unwrap_or_default();
            name.to_string_lossy().into_owned()
        };
        let name = names.first().map(|name| String::from_utf8_lossy(name).into_owned());
        (kind, name.unwrap_or_else(last))
    }
}

/// The parsed `gufo serve` command line (`GufoCliServeRequest`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Request {
    pub server: Server,
    /// The command provider options were declared for; empty for video,
    /// which takes none.
    pub provider_command: Vec<u8>,
    pub provider_options: Vec<Vec<u8>>,
    pub modality: Modality,
}

/// `gufo serve` before the modality: the server options.
#[derive(clap::Parser)]
#[command(
    name = "gufo serve",
    about = "Start the OpenAI-compatible HTTP server for a specific model modality."
)]
struct Overview {
    #[command(flatten)]
    _server: Server,
}

/// `gufo serve MODALITY`.
#[derive(clap::Parser)]
struct Line<C: clap::Args> {
    #[command(flatten)]
    config: C,
    #[command(flatten)]
    server: Server,
}

/// The options of a modality.
pub(crate) trait Config: clap::Args {
    /// `--served-model-name`: the first ID is primary and the rest are
    /// accepted aliases (#957).
    fn names(&mut self) -> &mut Vec<Bytes>;
    /// Changes the texts of `modality`, when several share the options.
    fn describe(command: Command, _modality: &[u8]) -> Command {
        command
    }
    /// Completes and checks the values; the error is a usage error.
    fn finish(&mut self, _modality: &[u8], _matches: &ArgMatches) -> Result<(), String> {
        Ok(())
    }
    fn modality(self) -> Modality;
}

type ReadFn = fn(&[u8], &[Declared], &[&[u8]]) -> Result<Request, clap::Error>;

/// How the command line of a modality is described and read.
struct Reader {
    command: fn(&[u8], &[Declared]) -> Command,
    read: ReadFn,
}

/// The reader of a subcommand in `MODALITIES`.
fn reader(modality: &[u8]) -> Reader {
    fn of<C: Config>() -> Reader {
        Reader { command: line::<C>, read: read::<C> }
    }
    match modality {
        b"llm" => of::<text::Config>(),
        b"video" => of::<video::Config>(),
        b"tts" | b"asr" => of::<speech::Config>(),
        b"image" => of::<image::Config>(),
        b"embedding" => of::<embedding::Config>(),
        b"decision" => of::<decision::Config>(),
        b"rerank" => of::<rerank::Config>(),
        _ => of::<media::Config>(),
    }
}

/// The clap command of `modality`: its options, the server options and those
/// providers declare.
fn line<C: Config>(modality: &[u8], declared: &[Declared]) -> Command {
    let mut without = Vec::new();
    if !matches!(modality, b"llm" | b"video") {
        without.push("session_count");
    }
    if modality == b"asr" {
        without.extend(speech::VOICES);
    }
    let modality_name = String::from_utf8_lossy(modality);
    let name = format!("gufo serve {modality_name}");
    let about = MODALITIES.iter().find(|(name, _, _)| *name == modality_name);
    let command = command::command_without::<Line<C>>(declared, &without)
        .name(name.clone())
        .bin_name(name)
        .about(about.map_or("", |(_, _, about)| about));
    C::describe(command, modality)
}

/// Reads the arguments of `modality`.
fn read<C: Config>(
    modality: &[u8],
    declared: &[Declared],
    args: &[&[u8]],
) -> Result<Request, clap::Error> {
    let command = line::<C>(modality, declared);
    let (mut line, matches) = command::parse::<Line<C>>(command.clone(), args)?;
    let names = line.config.names();
    if (1..names.len()).any(|at| names[..at].contains(&names[at])) {
        return Err(command::conflict(command, "duplicate --served-model-name"));
    }
    names.retain(|name| !name.is_empty());
    if let Err(message) = line.config.finish(modality, &matches) {
        return Err(command::conflict(command, message));
    }
    Ok(Request {
        server: line.server,
        provider_command: provider_command(modality),
        provider_options: provider_tokens(&matches, declared),
        modality: line.config.modality(),
    })
}

/// The command providers declare the options of `modality` for; video takes
/// none.
fn provider_command(modality: &[u8]) -> Vec<u8> {
    match modality {
        b"llm" => b"serve".to_vec(),
        b"video" => Vec::new(),
        _ => [b"serve ", modality].concat(),
    }
}

fn declared(host: &impl Host, registry: &Registry, modality: &[u8]) -> Vec<Declared> {
    match &provider_command(modality)[..] {
        b"" => Vec::new(),
        command => host.provider_options(registry, command),
    }
}

/// The modalities `gufo serve` takes as a subcommand: the name, the line in
/// the overview and that of its own help.
const MODALITIES: &[(&str, &str, &str)] = &[
    (
        "llm",
        "Serve text LLM endpoints (/v1/chat/completions, /v1/completions) [default]",
        "Start the OpenAI/Anthropic-compatible text LLM HTTP server.",
    ),
    (
        "video",
        "Serve MiniMax H3 video generation endpoint (/v1/videos)",
        "Start the MiniMax H3 text-to-video HTTP generation server.",
    ),
    (
        "image",
        "Serve Qwen-Image-2.1 (/v1/images/generations, /v1/images/edits)",
        "Serve image generation and editing (Qwen-Image-2.1 or an image extension provider).",
    ),
    (
        "tts",
        "Serve Qwen3-TTS speech synthesis (/v1/audio/speech)",
        "Serve Qwen3-TTS speech synthesis.",
    ),
    (
        "asr",
        "Serve Qwen3-ASR transcription (/v1/audio/transcriptions)",
        "Serve Qwen3-ASR transcription.",
    ),
    (
        "embedding",
        "Serve EmbeddingGemma 2 text, image, audio and video embeddings (/v1/embeddings)",
        "Serve EmbeddingGemma 2 text, image, audio and video embeddings.",
    ),
    ("decision", "Serve decision models (/v1/systemone)", "Serve decision models (/v1/systemone)."),
    (
        "rerank",
        "Serve reranking models (/v1/rerank, /v1/reranking, /rerank, /reranking, /v2/rerank)",
        "Serve reranking models (/v1/rerank, /v1/reranking, /rerank, /reranking, /v2/rerank).",
    ),
    (
        "audio-generation",
        "Serve music and sound effects (experimental: /v1/audio/music)",
        "Serve an audio generation model (experimental: /v1/audio/music, /v1/audio/sound-effects).",
    ),
    (
        "frame-postprocess",
        "Serve upscaling and frame interpolation (experimental)",
        "Serve an upscaling or frame interpolation model (experimental: /v1/images/upscale, \
         /v1/videos/upscale, /v1/videos/interpolate).",
    ),
    (
        "object-generation",
        "Serve 3D object generation (experimental: /v1/3d/generations)",
        "Serve a 3D object generation model (experimental: /v1/3d/generations).",
    ),
];

fn is_modality(name: &[u8]) -> bool {
    MODALITIES.iter().any(|(modality, _, _)| modality.as_bytes() == name)
}

/// The help of `modality`, or the overview without one.
fn print_help(host: &impl Host, registry: &Registry, modality: &[u8]) {
    print(&if modality.is_empty() {
        overview()
    } else {
        let declared = declared(host, registry, modality);
        command::help((reader(modality).command)(modality, &declared))
    });
}

/// The command line of `gufo serve` in one command: the modalities, and the
/// options of the default one, which need no modality before them.
pub(crate) fn command() -> Command {
    let of = |name: &'static str| (reader(name.as_bytes()).command)(name.as_bytes(), &[]);
    of("llm")
        .about("")
        .subcommands(MODALITIES.iter().map(|&(name, about, _)| of(name).name(name).about(about)))
}

/// `gufo serve --help`: the server options and the modalities.
fn overview() -> Vec<u8> {
    let modalities = MODALITIES.iter().map(|(name, about, _)| Command::new(*name).about(*about));
    let command = command::command::<Overview>(&[])
        .disable_help_subcommand(true)
        .subcommands(modalities)
        .subcommand_value_name("COMMAND")
        .subcommand_help_heading("Commands");
    command::help(command)
}

/// Runs `gufo serve` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    host.prepare_serve_process();
    let registry = host.open_registry();
    let code = serve(host, &registry, args);
    host.close_registry(registry);
    code
}

fn serve(host: &impl Host, registry: &Registry, args: &[&[u8]]) -> i32 {
    run_with(host, registry, args, &mut |request| {
        host.print_banner(&[]);
        host.run_server(registry, &request)
    })
}

/// Runs the command line `args` of `gufo serve`, whose model `resolved` found
/// missing: checks everything else, installs the model, then serves it.
pub(crate) fn run_missing(host: &impl Host, args: &[&[u8]], resolved: Resolved) -> i32 {
    host.prepare_serve_process();
    let registry = host.open_registry();
    let missing = resolved.missing.clone();
    let mut installed = false;
    let mut install = |request: Request| {
        let missing = match missing.as_slice() {
            [missing] if !request.server.no_download && request.modality.model() == missing.id => {
                missing
            }
            // Nothing to download: the error every other command prints,
            // unless another process installed the model since.
            _ => {
                let resolved = host.resolve_models(args, false);
                installed = resolved.is_ok();
                return (resolved.err().unwrap_or(0), false);
            }
        };
        if let Some((option, path)) = unreadable(args) {
            error(&[b"Error: ", option, b" file '", path, b"' does not exist\n"]);
            return (2, false);
        }
        let checked = host.check_server(&registry, &request, missing);
        if checked.0 != 0 {
            return checked;
        }
        match host.install_model(&missing.id, named_draft(args)) {
            Ok(()) => installed = true,
            Err(code) => return (code, false),
        }
        (0, false)
    };
    let mut code = resolved.run(false, |args| run_with(host, &registry, &args[2..], &mut install));
    if installed {
        code = match host.resolve_models(args, false) {
            Ok(resolved) => resolved.run(true, |args| serve(host, &registry, &args[2..])),
            Err(code) => code,
        };
    }
    host.close_registry(registry);
    code
}

/// The first draft model or projector of `args` that names no file.
fn unreadable<'a>(args: &[&'a [u8]]) -> Option<(&'static [u8], &'a [u8])> {
    let options = DRAFT_OPTIONS.iter().chain(&["--mmproj"]).map(|option| option.as_bytes());
    let mut given = options.filter_map(|option| Some((option, last(args, option)?)));
    given.find(|(_, path)| !path.is_empty() && std::fs::metadata(os_string(path)).is_err())
}

/// Parses `args` and calls `launch` with the request, unless help or a usage
/// error ends the command; the exit code.
fn run_with(
    host: &impl Host,
    registry: &Registry,
    args: &[&[u8]],
    launch: &mut dyn FnMut(Request) -> (i32, bool),
) -> i32 {
    // The modality follows the server options, if any; its own parser then
    // reads every option together. The parser of the default modality reports
    // an argument that this one does not know.
    let mut leading = command::command::<Overview>(&[])
        .disable_help_subcommand(true)
        .allow_external_subcommands(true);
    let words = args.iter().map(|arg| os_string(arg));
    // Where the first word after the server options is.
    let word = match leading.try_get_matches_from_mut(words) {
        Err(error) if error.kind() == ErrorKind::DisplayHelp => {
            print_help(host, registry, b"");
            return 0;
        }
        // Not a server option: one of the modality, or a wrong one.
        Err(error) if error.kind() == ErrorKind::UnknownArgument => None,
        Err(error) => return command::refuse(&error),
        Ok(matches) => matches.subcommand().map(|(_, rest)| {
            let after = rest.get_many::<OsString>("").map_or(0, Iterator::count);
            args.len() - after - 1
        }),
    };
    let mut args = args.to_vec();
    let mut modality: &[u8] = b"llm";
    match word.map(|at| (at, args[at])) {
        Some((at, b"help")) => {
            let topic = args.get(at + 1).copied().unwrap_or_default();
            if !topic.is_empty() && !is_modality(topic) {
                error(&[b"Error: unknown serve command '", topic, b"'\n"]);
                return 2;
            }
            print_help(host, registry, topic);
            return 0;
        }
        Some((at, name)) if is_modality(name) => {
            modality = name;
            args.remove(at);
        }
        // The parser of the default modality refuses another word.
        _ => {}
    }
    let declared = declared(host, registry, modality);
    match (reader(modality).read)(modality, &declared, &args) {
        Err(refused) => command::refuse(&refused),
        Ok(request) => {
            let (code, print_usage) = launch(request);
            if print_usage {
                print_help(host, registry, modality);
            }
            code
        }
    }
}

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;
