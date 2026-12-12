//! `gufo speak`: the command line; src/cli/speak runs it.

use crate::dispatch::{Host, error, print, usage_error};
use crate::parser::{Kind, Parser};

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
        Ok(parsed) => host.speak(&Request {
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
        }),
    }
}
