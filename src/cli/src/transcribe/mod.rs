//! `gufo transcribe`: the command line; `run` runs it.

pub(crate) mod host;
pub(crate) mod run;

use crate::dispatch::Host;
use crate::options::command::{self, Bytes, path, text};
use crate::options::provider::provider_tokens;

/// The parsed command line.
#[derive(Debug, Clone, PartialEq, Eq, clap::Parser)]
#[command(
    name = "gufo transcribe",
    about = "Transcribe a recording with native speech recognition."
)]
pub(crate) struct Request {
    /// Speech recognition model (Qwen3-ASR-1.7B directory, or an extension model's artifact)
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Audio projector sidecar of models that take one (default: the model's own lookup)
    #[arg(long, value_name = "GGUF", value_parser = path(), help_heading = "Model")]
    pub mmproj: Option<Bytes>,
    /// Input audio: WAV, FLAC, MP3, Ogg, WebM or M4A
    #[arg(short = 'f', long, value_name = "PATH", value_parser = path(), help_heading = "Input")]
    pub audio: Option<Bytes>,
    /// Optional language name or ISO code; auto-detect by default
    #[arg(short, long, value_name = "NAME", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Input")]
    pub language: Bytes,
    /// Optional transcription context
    #[arg(long, value_name = "TEXT", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Input")]
    pub prompt: Bytes,
    /// Maximum generated tokens per audio chunk (default: the model's, 256 for Qwen3-ASR)
    #[arg(short = 'n', long, value_name = "N", help_heading = "Generation")]
    pub max_tokens: Option<u64>,
    /// Prompt plus generation capacity (default: 1024)
    #[arg(short, long, value_name = "N", default_value_t = 1024, help_heading = "Generation")]
    pub context: u64,
    /// Measured transcriptions with one loaded runtime (default: 1)
    #[arg(long, value_name = "N", default_value_t = 1, help_heading = "Benchmark")]
    pub repeat: u64,
    /// Discarded warmup transcriptions (default: 0)
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Benchmark")]
    pub warmup: u64,
    /// Live transcription, for models that support it: feed the audio in 100 ms pieces and print
    /// text as it is decoded
    #[arg(long, help_heading = "Input")]
    pub live: bool,
    /// Output format: text or json (default: text)
    #[arg(long, value_name = "NAME", value_parser = text(), default_value = "text")]
    #[arg(help_heading = "Output")]
    pub format: Bytes,
    /// The WAV file to transcribe, when --audio is not given
    #[arg(value_name = "AUDIO", value_parser = text())]
    pub positionals: Vec<Bytes>,
    #[arg(skip)]
    pub provider_options: Vec<Bytes>,
}

/// Runs `gufo transcribe` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    let registry = host.open_registry();
    let declared = host.provider_options(&registry, b"transcribe");
    let code =
        match command::parse::<Request>(command::command::<Request>(&declared), &declared, args) {
            Err(refused) => command::refuse(&refused),
            Ok((mut request, matches)) => {
                request.provider_options = provider_tokens(&matches, &declared);
                host.transcribe(&registry, request)
            }
        };
    host.close_registry(registry);
    code
}
