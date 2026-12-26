//! `gufo speak`: command-line parsing, validation and provider selection in
//! Rust; the provider's speech driver stays behind the host C ABI.

use crate::dispatch::{Host, error};
use crate::options::command::{self, Bytes, finite, path, text};

/// The parsed command line (`GufoCliSpeakRequest`, `ext::SpeakOptions`).
#[derive(Debug, Clone, PartialEq, clap::Parser)]
#[command(
    name = "gufo speak",
    about = "Synthesize speech, or answer a spoken or written message in interleaved text and \
             speech or in text, with a speech model that supports it."
)]
pub(crate) struct Request {
    /// Speech model artifact
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Audio projector sidecar of models that take one (default: the model's own lookup)
    #[arg(long, value_name = "GGUF", value_parser = path(), help_heading = "Model")]
    pub mmproj: Option<Bytes>,
    /// Text to speak, or the chat message
    #[arg(short = 'p', long, value_name = "TEXT", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Input")]
    pub text: Bytes,
    /// Spoken message (chat and text modes)
    #[arg(short = 'f', long, value_name = "WAV", value_parser = path(), help_heading = "Input")]
    pub audio: Option<Bytes>,
    /// tts (speak the text), chat (answer in interleaved text and speech) or text (answer in
    /// text) (default: tts)
    #[arg(long, value_name = "NAME", value_parser = text(), default_value = "tts")]
    #[arg(help_heading = "Input")]
    pub mode: Bytes,
    /// System instructions for chat and text modes (default: the model's prompt of the mode)
    #[arg(long, value_name = "TEXT", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Input")]
    pub system: Bytes,
    /// File with an array of OpenAI function tools; the model calls them or answers (chat and
    /// text modes)
    #[arg(long, value_name = "JSON", value_parser = path(), help_heading = "Input")]
    pub tools: Option<Bytes>,
    /// Reason before answering (text mode)
    #[arg(long, help_heading = "Input")]
    pub reasoning: bool,
    /// Speech language code or name, tts mode (default: en)
    #[arg(short, long, value_name = "NAME", value_parser = text(), default_value = "en")]
    #[arg(help_heading = "Voice")]
    pub language: Bytes,
    /// Voice name (default: the model's first voice)
    #[arg(long, value_name = "NAME", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Voice")]
    pub voice: Bytes,
    /// Output WAV path (tts and chat modes)
    #[arg(short, long, value_name = "WAV", value_parser = path(), help_heading = "Output")]
    pub output: Option<Bytes>,
    /// Report format: text or json (default: text)
    #[arg(long, value_name = "NAME", value_parser = text(), default_value = "text")]
    #[arg(help_heading = "Output")]
    pub format: Bytes,
    /// Maximum generated slots (default: 3000)
    #[arg(short = 'n', long, value_name = "N", default_value_t = 3000)]
    #[arg(help_heading = "Generation")]
    pub max_frames: u64,
    /// Prompt plus generation capacity (default: 4096)
    #[arg(short, long, value_name = "N", default_value_t = 4096, help_heading = "Generation")]
    pub context: u64,
    /// Speech code temperature; 0 is greedy (default: 1.0)
    #[arg(long, value_name = "T", value_parser = finite, default_value = "1.0")]
    #[arg(allow_negative_numbers = true, help_heading = "Generation")]
    pub temperature: f32,
    /// Speech code top-k (default: 128)
    #[arg(long, value_name = "K", default_value_t = 128, allow_negative_numbers = true)]
    #[arg(help_heading = "Generation")]
    pub top_k: i32,
    /// Sampling seed (default: 0)
    #[arg(long, value_name = "N", default_value_t = 0, help_heading = "Generation")]
    pub seed: u64,
    /// The text to speak, when --text is not given
    #[arg(value_name = "TEXT", value_parser = text())]
    pub positionals: Vec<Bytes>,
}

/// The provider capabilities needed after the command-line validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Provider {
    pub id: Vec<u8>,
    pub has_driver: bool,
    pub has_create: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValidationError {
    TextOnce,
    Options,
}

/// Applies the positional text and the validation that used to be in
/// `RunSpeak`. The provider probe and driver remain behind the host ABI.
fn validate(request: &mut Request) -> Result<(), ValidationError> {
    if request.text.is_empty() && request.positionals.len() == 1 {
        request.text = request.positionals[0].clone();
    } else if !request.positionals.is_empty() {
        return Err(ValidationError::TextOnce);
    }
    let text_mode = request.mode == b"text";
    if request.model.is_none()
        || (!matches!(request.mode.as_slice(), b"tts" | b"chat") && !text_mode)
        || !matches!(request.format.as_slice(), b"text" | b"json")
        || (request.output.is_none() != text_mode)
        || request.max_frames == 0
        || request.max_frames >= request.context
        || (request.text.is_empty() && request.audio.is_none())
    {
        return Err(ValidationError::Options);
    }
    Ok(())
}

fn execute(host: &impl Host, mut request: Request) -> i32 {
    match validate(&mut request) {
        Err(ValidationError::TextOnce) => {
            error(&[b"Error: supply the text once\n"]);
            return 2;
        }
        Err(ValidationError::Options) => {
            error(&[b"Error: speak needs --model, a known --mode and --format, text or --audio, --output except in text mode, and --max-frames below --context\n"]);
            return 2;
        }
        Ok(()) => {}
    }
    let model = request.model.as_deref().unwrap_or_default();
    let Some(provider) = host.speak_provider(model) else {
        error(&[&b"Error: no speech model claims "[..], model, b"\n"]);
        return 2;
    };
    if !provider.has_driver {
        let message: &[u8] = if provider.has_create {
            b" does not support gufo speak; use gufo serve tts\n"
        } else {
            b" is not available in this build\n"
        };
        error(&[&b"Error: "[..], &provider.id, message]);
        return 1;
    }
    host.speak_driver(&provider, &request)
}

/// Runs `gufo speak` with the arguments after its name.
pub(crate) fn run(host: &impl Host, args: &[&[u8]]) -> i32 {
    match command::parse::<Request>(command::command::<Request>(&[]), &[], args) {
        Err(refused) => command::refuse(&refused),
        Ok((request, _)) => execute(host, request),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Request, String> {
        let args: Vec<&[u8]> = args.iter().map(|arg| arg.as_bytes()).collect();
        let parsed = command::parse::<Request>(command::command::<Request>(&[]), &[], &args);
        parsed.map(|(request, _)| request).map_err(|error| error.to_string())
    }

    fn base_request() -> Request {
        parse(&["-m", "model", "-o", "out.wav"]).unwrap()
    }

    #[test]
    fn defaults_and_numbers() {
        let request = base_request();
        assert_eq!((&request.mode[..], &request.language[..]), (&b"tts"[..], &b"en"[..]));
        assert_eq!((&request.format[..], request.seed), (&b"text"[..], 0));
        assert_eq!((request.max_frames, request.context), (3000, 4096));
        assert_eq!((request.temperature, request.top_k), (1.0, 128));
        assert_eq!(parse(&["--top-k", "-1", "--temperature", "-0.5"]).unwrap().top_k, -1);
        for number in ["1e39", "inf", "nan"] {
            let error = parse(&["--temperature", number]).unwrap_err();
            assert!(error.contains("--temperature <T>': must be a finite number"), "{error}");
        }
    }

    #[test]
    fn one_positional_supplies_missing_text() {
        let mut request = base_request();
        request.positionals = vec![b"hello".to_vec()];
        assert_eq!(validate(&mut request), Ok(()));
        assert_eq!(request.text, b"hello");
    }

    #[test]
    fn repeated_text_is_rejected() {
        let mut request = base_request();
        request.positionals = vec![b"one".to_vec(), b"two".to_vec()];
        assert_eq!(validate(&mut request), Err(ValidationError::TextOnce));
    }

    #[test]
    fn output_and_capacity_rules_match_the_command() {
        let mut request = base_request();
        request.text = b"hello".to_vec();
        request.output = None;
        assert_eq!(validate(&mut request), Err(ValidationError::Options));
        let mut request = base_request();
        request.text = b"hello".to_vec();
        request.mode = b"text".to_vec();
        assert_eq!(validate(&mut request), Err(ValidationError::Options));
        let mut request = base_request();
        request.text = b"hello".to_vec();
        request.max_frames = request.context;
        assert_eq!(validate(&mut request), Err(ValidationError::Options));
    }

    #[test]
    fn text_mode_does_not_require_an_output_file() {
        let mut request = base_request();
        request.text = b"hello".to_vec();
        request.mode = b"text".to_vec();
        request.output = None;
        assert_eq!(validate(&mut request), Ok(()));
    }
}
