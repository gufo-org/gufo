//! `gufo speak`: command-line parsing, validation and provider selection in
//! Rust; the provider's speech driver stays behind the host C ABI.

use crate::dispatch::{Host, error, print, usage_error};
use crate::options::parser::{Kind, Parser};

/// The parsed command line (`GufoCliSpeakRequest`, `ext::SpeakOptions`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Request {
    pub model: Vec<u8>,
    pub mmproj: Vec<u8>,
    pub text: Vec<u8>,
    pub audio: Vec<u8>,
    pub mode: Vec<u8>,
    pub system: Vec<u8>,
    pub tools: Vec<u8>,
    pub reasoning: bool,
    pub language: Vec<u8>,
    pub voice: Vec<u8>,
    pub output: Vec<u8>,
    pub format: Vec<u8>,
    pub max_frames: u64,
    pub context: u64,
    pub temperature: f32,
    pub top_k: i32,
    pub seed: u64,
    pub positionals: Vec<Vec<u8>>,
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
    if request.model.is_empty()
        || (!matches!(request.mode.as_slice(), b"tts" | b"chat") && !text_mode)
        || !matches!(request.format.as_slice(), b"text" | b"json")
        || (request.output.is_empty() != text_mode)
        || request.max_frames == 0
        || request.max_frames >= request.context
        || (request.text.is_empty() && request.audio.is_empty())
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
    let Some(provider) = host.speak_provider(&request.model) else {
        error(&[&b"Error: no speech model claims "[..], &request.model, b"\n"]);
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
    let mut parser = Parser::new(
        b"gufo speak [OPTIONS] [TEXT]",
        b"Synthesize speech, or answer a spoken or written message in interleaved text and \
          speech or in text, with a speech model that supports it.",
    );
    let model =
        parser.add(b"-m", b"--model", b"PATH", b"Speech model artifact", b"Model", Kind::Bytes);
    let mmproj = parser.add(
        b"",
        b"--mmproj",
        b"GGUF",
        b"Audio projector sidecar of models that take one (default: the model's own lookup)",
        b"Model",
        Kind::Bytes,
    );
    let text = parser.add(
        b"-p",
        b"--text",
        b"TEXT",
        b"Text to speak, or the chat message",
        b"Input",
        Kind::Bytes,
    );
    let audio = parser.add(
        b"-f",
        b"--audio",
        b"WAV",
        b"Spoken message (chat and text modes)",
        b"Input",
        Kind::Bytes,
    );
    let mode = parser.add(
        b"",
        b"--mode",
        b"NAME",
        b"tts (speak the text), chat (answer in interleaved text and speech) or text (answer in \
          text) (default: tts)",
        b"Input",
        Kind::Bytes,
    );
    let system = parser.add(
        b"",
        b"--system",
        b"TEXT",
        b"System instructions for chat and text modes (default: the model's prompt of the mode)",
        b"Input",
        Kind::Bytes,
    );
    let tools = parser.add(
        b"",
        b"--tools",
        b"JSON",
        b"File with an array of OpenAI function tools; the model calls them or answers (chat and \
          text modes)",
        b"Input",
        Kind::Bytes,
    );
    let reasoning = parser.add(
        b"",
        b"--reasoning",
        b"",
        b"Reason before answering (text mode)",
        b"Input",
        Kind::Flag,
    );
    let language = parser.add(
        b"-l",
        b"--language",
        b"NAME",
        b"Speech language code or name, tts mode (default: en)",
        b"Voice",
        Kind::Bytes,
    );
    let voice = parser.add(
        b"",
        b"--voice",
        b"NAME",
        b"Voice name (default: the model's first voice)",
        b"Voice",
        Kind::Bytes,
    );
    let output = parser.add(
        b"-o",
        b"--output",
        b"WAV",
        b"Output WAV path (tts and chat modes)",
        b"Output",
        Kind::Bytes,
    );
    let format = parser.add(
        b"",
        b"--format",
        b"NAME",
        b"Report format: text or json (default: text)",
        b"Output",
        Kind::Bytes,
    );
    let max_frames = parser.add(
        b"-n",
        b"--max-frames",
        b"N",
        b"Maximum generated slots (default: 3000)",
        b"Generation",
        Kind::Unsigned,
    );
    let context = parser.add(
        b"-c",
        b"--context",
        b"N",
        b"Prompt plus generation capacity (default: 4096)",
        b"Generation",
        Kind::Unsigned,
    );
    let temperature = parser.add(
        b"",
        b"--temperature",
        b"T",
        b"Speech code temperature; 0 is greedy (default: 1.0)",
        b"Generation",
        Kind::Float,
    );
    let top_k = parser.add(
        b"",
        b"--top-k",
        b"K",
        b"Speech code top-k (default: 128)",
        b"Generation",
        Kind::Int,
    );
    let seed = parser.add(
        b"",
        b"--seed",
        b"N",
        b"Sampling seed (default: 0)",
        b"Generation",
        Kind::Unsigned,
    );
    parser.positionals(b"TEXT", b"The text to speak, when --text is not given");
    match parser.parse(args, &|text| host.parse_float(text)) {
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
        Ok(parsed) => execute(
            host,
            Request {
                model: parsed.bytes(model).unwrap_or_default(),
                mmproj: parsed.bytes(mmproj).unwrap_or_default(),
                text: parsed.bytes(text).unwrap_or_default(),
                audio: parsed.bytes(audio).unwrap_or_default(),
                mode: parsed.bytes(mode).unwrap_or_else(|| b"tts".to_vec()),
                system: parsed.bytes(system).unwrap_or_default(),
                tools: parsed.bytes(tools).unwrap_or_default(),
                reasoning: parsed.flag(reasoning),
                language: parsed.bytes(language).unwrap_or_else(|| b"en".to_vec()),
                voice: parsed.bytes(voice).unwrap_or_default(),
                output: parsed.bytes(output).unwrap_or_default(),
                format: parsed.bytes(format).unwrap_or_else(|| b"text".to_vec()),
                max_frames: parsed.unsigned(max_frames).unwrap_or(3000),
                context: parsed.unsigned(context).unwrap_or(4096),
                temperature: parsed.float(temperature).unwrap_or(1.0),
                top_k: parsed.int(top_k).unwrap_or(128),
                seed: parsed.unsigned(seed).unwrap_or(0),
                positionals: parsed.positionals,
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_request() -> Request {
        Request {
            model: b"model".to_vec(),
            mmproj: vec![],
            text: vec![],
            audio: vec![],
            mode: b"tts".to_vec(),
            system: vec![],
            tools: vec![],
            reasoning: false,
            language: b"en".to_vec(),
            voice: vec![],
            output: b"out.wav".to_vec(),
            format: b"text".to_vec(),
            max_frames: 3000,
            context: 4096,
            temperature: 1.0,
            top_k: 128,
            seed: 0,
            positionals: vec![],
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
        request.output.clear();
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
        request.output.clear();
        assert_eq!(validate(&mut request), Ok(()));
    }
}
