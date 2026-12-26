//! `gufo serve`: the modality routing, help and server options of the C++
//! command line it replaces (src/cli/serve/serve.cpp at gufo-org/gufo#1587).
//! Each modality's options and configuration live in its own module; the
//! host validates the parsed values, loads the model and serves
//! (src/serving/launch through src/cli/serve/serve_request.cpp).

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

use crate::abi::GufoCliBytes;
use crate::args::os_string;
use crate::dispatch::{
    Host, Missing, Registry, Resolved, error, last, named_draft, print, usage_error,
};
use crate::parser::{Kind, Parsed, Parser};
use crate::provider::ProviderOptions;
pub(crate) use crate::values::{
    GufoCliSigned, GufoCliString, GufoCliUnsigned, signed, string, texts, unsigned,
};

pub(crate) use model::GufoCliServeModel;
pub(crate) use speech::GufoCliServeSpeech;
pub(crate) use text::GufoCliServeLlm;

/// `NAME=VALUE`, as `--voice` and `--lora` give it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliServePair {
    pub name: GufoCliBytes,
    pub value: GufoCliBytes,
}

/// The parsed `gufo serve` command line: the server options, the provider
/// options and exactly one non-null modality.
#[repr(C)]
pub struct GufoCliServeRequest {
    pub server: GufoCliServeServer,
    /// The command provider options were declared for; empty for video.
    pub provider_command: GufoCliBytes,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
    pub llm: *const GufoCliServeLlm,
    pub speech: *const GufoCliServeSpeech,
    /// A model whose service this command owns.
    pub model: *const GufoCliServeModel,
    /// Only check the request, before its model is downloaded.
    pub check_only: bool,
    /// With `check_only`, what runs the model: its provider, or only the
    /// extension when the provider is not known yet.
    pub model_provider: GufoCliBytes,
    pub model_extension: GufoCliBytes,
}

impl Request {
    /// Calls `run` with the C mirror of the request, valid for the call; with
    /// a `missing` model, a request to check only.
    pub(crate) fn with_ffi<R>(
        &self,
        missing: Option<&Missing>,
        run: impl FnOnce(&GufoCliServeRequest) -> R,
    ) -> R {
        let options = texts(&self.provider_options);
        let server = self
            .server
            .resolved(|name| std::env::var_os(name).map(|value| value.as_encoded_bytes().to_vec()));
        let mut request = GufoCliServeRequest {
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

/// The options every modality shares (`ServeServerConfig`). Without `--host`
/// or `--port`, the host applies `HOST` and `PORT` as before.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliServeServer {
    pub host: GufoCliString,
    pub port: GufoCliSigned,
    pub session_count: GufoCliUnsigned,
    pub max_connections: GufoCliUnsigned,
    pub max_request_bytes: GufoCliUnsigned,
    pub verbose: bool,
    /// `--log-level`, already checked.
    pub log_level: GufoCliString,
}

pub(crate) fn pairs(values: &[(Vec<u8>, Vec<u8>)]) -> Vec<GufoCliServePair> {
    values
        .iter()
        .map(|(name, value)| GufoCliServePair {
            name: GufoCliBytes::new(name),
            value: GufoCliBytes::new(value),
        })
        .collect()
}

/// The server options a command line set; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Server {
    pub host: Option<Vec<u8>>,
    pub port: Option<i32>,
    pub session_count: Option<u64>,
    pub max_connections: Option<u64>,
    pub max_request_bytes: Option<u64>,
    pub verbose: bool,
    pub log_level: Option<Vec<u8>>,
    /// Never download a missing model; the host does not see it.
    pub no_download: bool,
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
            log_level: string(&self.log_level),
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
        match self {
            Modality::Text(config) => &config.model,
            Modality::Video(config) => &config.model,
            Modality::Image(config) => &config.model,
            Modality::Speech(config) => &config.model,
            Modality::Embedding(config) => &config.model,
            Modality::Decision(config) => &config.model,
            Modality::Rerank(config) => &config.model,
            Modality::Media(config) => &config.model,
        }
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

/// Help text of the options shared with `gufo serve --help`.
const LOG_LEVEL_HELP: &[u8] = b"Log verbosity: error, warn, info or debug (default: info)";
const VERBOSE_HELP: &[u8] = b"Shorthand for --log-level=debug";

/// The modalities `gufo serve` takes as a subcommand.
const MODALITIES: &[&[u8]] = &[
    b"llm",
    b"video",
    b"tts",
    b"asr",
    b"image",
    b"embedding",
    b"decision",
    b"rerank",
    b"audio-generation",
    b"frame-postprocess",
    b"object-generation",
];

/// Indices of the server options in a parser.
pub(crate) struct ServerOptions {
    host: usize,
    port: usize,
    session_count: Option<usize>,
    max_connections: usize,
    max_request_bytes: usize,
    no_download: usize,
    log_level: usize,
    verbose: usize,
}

/// `AddServerOptions`: accepted on either side of the modality subcommand.
pub(crate) fn add_server_options(parser: &mut Parser, sessions: bool) -> ServerOptions {
    let host = parser.add(b"-i", b"--host", b"IP", b"Bind address", b"Server", Kind::Bytes);
    let port = parser.add(b"-p", b"--port", b"N", b"Port to listen on", b"Server", Kind::Int);
    let session_count = sessions.then(|| {
        parser.add(
            b"-j",
            b"--sessions",
            b"N",
            b"Preallocated GPU request sessions",
            b"Server",
            Kind::Unsigned,
        )
    });
    let max_connections = parser.add(
        b"",
        b"--max-connections",
        b"N",
        b"Maximum simultaneous HTTP connections",
        b"Server",
        Kind::Unsigned,
    );
    let max_request_bytes = parser.add(
        b"",
        b"--max-request-bytes",
        b"N",
        b"Maximum HTTP request body bytes",
        b"Server",
        Kind::Unsigned,
    );
    let no_download = parser.add(
        b"",
        b"--no-download",
        b"",
        b"Fail when the model is not installed instead of downloading it",
        b"Server",
        Kind::Flag,
    );
    let log_level =
        parser.add(b"", b"--log-level", b"LEVEL", LOG_LEVEL_HELP, b"Logging", Kind::Custom);
    let verbose = parser.add(b"-v", b"--verbose", b"", VERBOSE_HELP, b"Logging", Kind::Flag);
    ServerOptions {
        host,
        port,
        session_count,
        max_connections,
        max_request_bytes,
        no_download,
        log_level,
        verbose,
    }
}

impl ServerOptions {
    /// Checks a custom server option; `None` when `index` is not one.
    pub(crate) fn check(
        &self,
        index: usize,
        name: &[u8],
        value: &[u8],
    ) -> Option<Result<(), Vec<u8>>> {
        if index != self.log_level {
            return None;
        }
        Some(if matches!(value, b"debug" | b"info" | b"warn" | b"error") {
            Ok(())
        } else {
            Err([name, b" must be error, warn, info or debug"].concat())
        })
    }

    pub(crate) fn values(&self, parsed: &Parsed) -> Server {
        Server {
            host: parsed.bytes(self.host),
            port: parsed.int(self.port),
            session_count: self.session_count.and_then(|index| parsed.unsigned(index)),
            max_connections: parsed.unsigned(self.max_connections),
            max_request_bytes: parsed.unsigned(self.max_request_bytes),
            verbose: parsed.flag(self.verbose),
            log_level: parsed.bytes(self.log_level),
            no_download: parsed.flag(self.no_download),
        }
    }
}

/// `SplitNameValue`: a `NAME=VALUE` spec with both sides non-empty.
pub(crate) fn split_name_value(spec: &[u8], flag: &[u8]) -> Result<(Vec<u8>, Vec<u8>), Vec<u8>> {
    match spec.iter().position(|&byte| byte == b'=') {
        Some(separator) if separator != 0 && separator + 1 < spec.len() => {
            Ok((spec[..separator].to_vec(), spec[separator + 1..].to_vec()))
        }
        _ => Err([flag, b" expects NAME=VALUE"].concat()),
    }
}

/// `--served-model-name`, repeatable for every modality: the first ID is
/// primary and the rest are accepted aliases (#957).
#[derive(Debug, Default)]
pub(crate) struct ServedNames(pub Vec<Vec<u8>>);

impl ServedNames {
    pub(crate) fn add(&mut self, value: &[u8]) -> Result<(), Vec<u8>> {
        if self.0.iter().any(|name| name == value) {
            return Err(b"duplicate --served-model-name".to_vec());
        }
        if !value.is_empty() {
            self.0.push(value.to_vec());
        }
        Ok(())
    }
}

pub(crate) fn add_served_model_names(parser: &mut Parser) -> usize {
    parser.add(
        b"",
        b"--served-model-name",
        b"NAME",
        b"Public API model ID (repeatable; the first is primary)",
        b"Model",
        Kind::Custom,
    )
}

/// The provider-option command and capability of each modality, as its
/// `ProviderOptions` named them.
fn provider_command(modality: &[u8]) -> Vec<u8> {
    if modality == b"llm" { b"serve".to_vec() } else { [b"serve ", modality].concat() }
}

/// A modality's parser for help and for parsing, with its server and
/// provider options registered in the C++ order.
pub(crate) trait Command {
    /// Registers the modality's own options.
    fn new(modality: &[u8]) -> Self;
    fn parser(&mut self) -> &mut Parser;
}

/// `PrintServeHelp`: one modality's help, or the overview for any other
/// topic. Modalities with provider options open a registry for them.
fn print_help(host: &impl Host, topic: &[u8]) {
    let text = match topic {
        b"llm" => modality_help::<text::Options>(host, topic, true),
        b"video" => {
            let mut options = video::Options::new(topic);
            add_server_options(options.parser(), true);
            options.parser().help()
        }
        b"tts" | b"asr" => modality_help::<speech::Options>(host, topic, false),
        b"image" => modality_help::<image::Options>(host, topic, false),
        b"embedding" => modality_help::<embedding::Options>(host, topic, false),
        b"decision" => modality_help::<decision::Options>(host, topic, false),
        b"rerank" => modality_help::<rerank::Options>(host, topic, false),
        b"audio-generation" | b"frame-postprocess" | b"object-generation" => {
            modality_help::<media::Options>(host, topic, false)
        }
        _ => overview(),
    };
    print(&text);
}

fn modality_help<C: Command>(host: &impl Host, topic: &[u8], sessions: bool) -> Vec<u8> {
    let mut options = C::new(topic);
    add_server_options(options.parser(), sessions);
    let registry = host.open_registry();
    let declared = host.provider_options(&registry, &provider_command(topic));
    ProviderOptions::register(options.parser(), &declared);
    let text = options.parser().help();
    host.close_registry(registry);
    text
}

/// The modalities, for the overview: name and description.
const MODALITY_HELP: &[(&str, &str)] = &[
    ("llm", "Serve text LLM endpoints (/v1/chat/completions, /v1/completions) [default]"),
    ("video", "Serve MiniMax H3 video generation endpoint (/v1/videos)"),
    ("image", "Serve Qwen-Image-2.1 (/v1/images/generations, /v1/images/edits)"),
    ("tts", "Serve Qwen3-TTS speech synthesis (/v1/audio/speech)"),
    ("asr", "Serve Qwen3-ASR transcription (/v1/audio/transcriptions)"),
    (
        "embedding",
        "Serve EmbeddingGemma 2 text, image, audio and video embeddings (/v1/embeddings)",
    ),
    ("decision", "Serve decision models (/v1/systemone)"),
    (
        "rerank",
        "Serve reranking models (/v1/rerank, /v1/reranking, /rerank, /reranking, /v2/rerank)",
    ),
    ("audio-generation", "Serve music and sound effects (experimental: /v1/audio/music)"),
    ("frame-postprocess", "Serve upscaling and frame interpolation (experimental)"),
    ("object-generation", "Serve 3D object generation (experimental: /v1/3d/generations)"),
];

/// `gufo serve --help`: the server options and the modalities.
fn overview() -> Vec<u8> {
    let mut parser = Parser::new(
        b"gufo serve",
        b"Start the OpenAI-compatible HTTP server for a specific model modality.",
    );
    add_server_options(&mut parser, true);
    parser.help_with(MODALITY_HELP)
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
    // Identify the modality only after leading server options. The selected
    // parser consumes every option together, so --served-model-name -v and
    // --model audio cannot be mistaken for server flags or subcommands.
    let mut server_parser = Parser::new(b"gufo serve", b"");
    add_server_options(&mut server_parser, true);
    let mut subcommand: &[u8] = b"llm";
    let mut sub_args: Vec<&[u8]> = args.to_vec();
    let mut i = 0;
    while i < args.len() {
        let arg = args[i];
        let name = match arg.iter().position(|&byte| byte == b'=') {
            Some(equals) => &arg[..equals],
            None => arg,
        };
        if let Some(index) = server_parser.find(name) {
            if !server_parser.is_flag(index) && name.len() == arg.len() {
                i += 1;
            }
            i += 1;
            continue;
        }
        if MODALITIES.contains(&arg) {
            subcommand = arg;
            sub_args.remove(i);
        } else if matches!(arg, b"--help" | b"-h" | b"help") {
            let topic: &[u8] =
                if arg == b"help" { args.get(i + 1).copied().unwrap_or(b"") } else { b"" };
            if !topic.is_empty() && !MODALITIES.contains(&topic) {
                error(&[b"Error: unknown serve command '", topic, b"'\n"]);
                return 2;
            }
            print_help(host, topic);
            return 0;
        }
        break;
    }

    let mut run = |request: Request| {
        let (code, print_usage) = launch(request);
        if print_usage {
            print_help(host, subcommand);
        }
        code
    };
    let declared = |modality: &[u8]| host.provider_options(registry, &provider_command(modality));
    let float = |text: &[u8]| host.parse_float(text);
    let chars = |text: &[u8]| host.parse_float_chars(text);
    match subcommand {
        b"video" => match video::parse(&sub_args, &float) {
            Err(message) if usage_error(&message) => {
                error(&[&message]);
                2
            }
            Err(message) => {
                error(&[b"Error: ", &message, b"\n"]);
                print_help(host, b"video");
                2
            }
            Ok(None) => {
                print_help(host, b"video");
                0
            }
            Ok(Some((server, config))) => run(Request {
                server,
                provider_command: Vec::new(),
                provider_options: Vec::new(),
                modality: Modality::Video(config),
            }),
        },
        b"llm" => match text::parse(&sub_args, &declared(subcommand), &float) {
            Err(message) if usage_error(&message) => {
                error(&[&message]);
                2
            }
            Err(message) => {
                error(&[b"Error: ", &message, b"\n"]);
                print_help(host, b"llm");
                2
            }
            Ok(None) => {
                print_help(host, b"llm");
                0
            }
            Ok(Some((server, tokens, config))) => run(Request {
                server,
                provider_command: provider_command(subcommand),
                provider_options: tokens,
                modality: Modality::Text(Box::new(config)),
            }),
        },
        _ => {
            let parsed = match subcommand {
                b"tts" | b"asr" => {
                    speech::parse(subcommand, &sub_args, &declared(subcommand), &float)
                        .map(|parsed| parsed.map(|(s, t, c)| (s, t, Modality::Speech(c))))
                }
                b"image" => image::parse(&sub_args, &declared(subcommand), &float, &chars)
                    .map(|parsed| parsed.map(|(s, t, c)| (s, t, Modality::Image(c)))),
                b"embedding" => embedding::parse(&sub_args, &declared(subcommand), &float)
                    .map(|parsed| parsed.map(|(s, t, c)| (s, t, Modality::Embedding(c)))),
                b"decision" => decision::parse(&sub_args, &declared(subcommand), &float)
                    .map(|parsed| parsed.map(|(s, t, c)| (s, t, Modality::Decision(c)))),
                b"audio-generation" | b"frame-postprocess" | b"object-generation" => {
                    media::parse(subcommand, &sub_args, &declared(subcommand), &float)
                        .map(|parsed| parsed.map(|(s, t, c)| (s, t, Modality::Media(c))))
                }
                _ => rerank::parse(&sub_args, &declared(subcommand), &float)
                    .map(|parsed| parsed.map(|(s, t, c)| (s, t, Modality::Rerank(c)))),
            };
            match parsed {
                Err(message) if usage_error(&message) => {
                    error(&[&message]);
                    2
                }
                Err(message) => {
                    error(&[b"Error: ", &message, b"\n"]);
                    2
                }
                Ok(None) => {
                    print_help(host, subcommand);
                    0
                }
                Ok(Some((server, tokens, modality))) => run(Request {
                    server,
                    provider_command: provider_command(subcommand),
                    provider_options: tokens,
                    modality,
                }),
            }
        }
    }
}

/// What a modality's parse returns: `None` when help was requested.
pub(crate) type Outcome<C> = Result<Option<(Server, Vec<Vec<u8>>, C)>, Vec<u8>>;

/// Parses `args` with a modality's parser after its server and provider
/// options; `custom` checks the modality's own custom options.
pub(crate) fn parse_modality(
    parser: &mut Parser,
    sessions: bool,
    declared: &[crate::provider::Declared],
    args: &[&[u8]],
    float: &dyn Fn(&[u8]) -> Option<f32>,
    custom: &mut crate::parser::Custom<'_>,
) -> Outcome<Parsed> {
    let server = add_server_options(parser, sessions);
    let provider = ProviderOptions::register(parser, declared);
    let parsed = parser.parse_with(args, float, &mut |index, name, value| match server
        .check(index, name, value)
    {
        Some(result) => result,
        None => custom(index, name, value),
    })?;
    if parsed.help {
        return Ok(None);
    }
    let tokens = provider.tokens(&parsed);
    Ok(Some((server.values(&parsed), tokens, parsed)))
}

#[cfg(test)]
#[path = "serve_tests.rs"]
mod tests;
