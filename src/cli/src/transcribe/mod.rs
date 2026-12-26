//! `gufo transcribe`: the command line; `run` runs it.

pub(crate) mod host;
pub(crate) mod run;

use crate::dispatch::{Host, Registry, error, print, usage_error};
use crate::options::parser::{Kind, Parser};
use crate::options::provider::ProviderOptions;

/// The parsed command line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Request {
    pub model: Vec<u8>,
    pub mmproj: Vec<u8>,
    pub audio: Vec<u8>,
    pub language: Vec<u8>,
    pub prompt: Vec<u8>,
    pub format: Vec<u8>,
    /// None takes the provider's DefaultNewTokens().
    pub max_tokens: Option<u64>,
    pub context: u64,
    pub repeat: u64,
    pub warmup: u64,
    pub live: bool,
    pub positionals: Vec<Vec<u8>>,
    pub provider_options: Vec<Vec<u8>>,
}

struct Options {
    parser: Parser,
    provider: ProviderOptions,
    indices: [usize; 11],
}

fn options(host: &impl Host, registry: &Registry) -> Options {
    let mut parser = Parser::new(
        b"gufo transcribe [OPTIONS] [AUDIO]",
        b"Transcribe a recording with native speech recognition.",
    );
    let indices = [
        parser.add(
            b"-m",
            b"--model",
            b"PATH",
            b"Speech recognition model (Qwen3-ASR-1.7B directory, or an extension model's artifact)",
            b"Model",
            Kind::Bytes,
        ),
        parser.add(
            b"",
            b"--mmproj",
            b"GGUF",
            b"Audio projector sidecar of models that take one (default: the model's own lookup)",
            b"Model",
            Kind::Bytes,
        ),
        parser.add(
            b"-f",
            b"--audio",
            b"PATH",
            b"Input audio: WAV, FLAC, MP3, Ogg, WebM or M4A",
            b"Input",
            Kind::Bytes,
        ),
        parser.add(
            b"-l",
            b"--language",
            b"NAME",
            b"Optional language name or ISO code; auto-detect by default",
            b"Input",
            Kind::Bytes,
        ),
        parser.add(b"", b"--prompt", b"TEXT", b"Optional transcription context", b"Input", Kind::Bytes),
        parser.add(
            b"-n",
            b"--max-tokens",
            b"N",
            b"Maximum generated tokens per audio chunk (default: the model's, 256 for Qwen3-ASR)",
            b"Generation",
            Kind::Unsigned,
        ),
        parser.add(
            b"-c",
            b"--context",
            b"N",
            b"Prompt plus generation capacity (default: 1024)",
            b"Generation",
            Kind::Unsigned,
        ),
        parser.add(
            b"",
            b"--repeat",
            b"N",
            b"Measured transcriptions with one loaded runtime (default: 1)",
            b"Benchmark",
            Kind::Unsigned,
        ),
        parser.add(
            b"",
            b"--warmup",
            b"N",
            b"Discarded warmup transcriptions (default: 0)",
            b"Benchmark",
            Kind::Unsigned,
        ),
        parser.add(
            b"",
            b"--live",
            b"",
            b"Live transcription, for models that support it: feed the audio in 100 ms pieces and \
              print text as it is decoded",
            b"Input",
            Kind::Flag,
        ),
        parser.add(
            b"",
            b"--format",
            b"NAME",
            b"Output format: text or json (default: text)",
            b"Output",
            Kind::Bytes,
        ),
    ];
    parser.positionals(b"AUDIO", b"The WAV file to transcribe, when --audio is not given");
    let declared = host.provider_options(registry, b"transcribe");
    let provider = ProviderOptions::register(&mut parser, &declared);
    Options { parser, provider, indices }
}

/// `PrintTranscribeHelp`: built over a registry of its own, as before.
fn print_help(host: &impl Host) {
    let registry = host.open_registry();
    print(&options(host, &registry).parser.help());
    host.close_registry(registry);
}

/// Runs `gufo transcribe` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let registry = host.open_registry();
    let Options { parser, provider, indices } = options(host, &registry);
    let [model, mmproj, audio, language, prompt, max_tokens, context, repeat, warmup, live, format] =
        indices;
    let code = match parser.parse(args, &|text| host.parse_float(text)) {
        Err(message) if usage_error(&message) => {
            error(&[&message]);
            2
        }
        Err(message) => {
            error(&[b"Error: ", &message, b"\n"]);
            print_help(host);
            2
        }
        Ok(parsed) if parsed.help => {
            print_help(host);
            0
        }
        Ok(parsed) => host.transcribe(
            &registry,
            Request {
                model: parsed.bytes(model).unwrap_or_default(),
                mmproj: parsed.bytes(mmproj).unwrap_or_default(),
                audio: parsed.bytes(audio).unwrap_or_default(),
                language: parsed.bytes(language).unwrap_or_default(),
                prompt: parsed.bytes(prompt).unwrap_or_default(),
                format: parsed.bytes(format).unwrap_or_else(|| b"text".to_vec()),
                max_tokens: parsed.unsigned(max_tokens),
                context: parsed.unsigned(context).unwrap_or(1024),
                repeat: parsed.unsigned(repeat).unwrap_or(1),
                warmup: parsed.unsigned(warmup).unwrap_or(0),
                live: parsed.flag(live),
                provider_options: provider.tokens(&parsed),
                positionals: parsed.positionals,
            },
        ),
    };
    host.close_registry(registry);
    code
}
