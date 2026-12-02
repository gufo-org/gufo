//! `gufo serve tts` and `gufo serve asr` (`SpeechServeConfig`).

use super::{
    Command, GufoCliServePair, Outcome, ServedNames, add_served_model_names, pairs, parse_modality,
    split_name_value, texts,
};
use crate::abi::GufoCliBytes;
use crate::parser::{Kind, Parser};
use crate::provider::Declared;

#[repr(C)]
pub struct GufoCliServeSpeech {
    /// `tts`; otherwise `asr`.
    pub tts: bool,
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub context: u64,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    /// `--voice NAME=PATH`, in command-line order.
    pub voices: *const GufoCliServePair,
    pub voice_count: usize,
    /// `--voice-text NAME=TEXT|PATH`; names are unique.
    pub voice_texts: *const GufoCliServePair,
    pub voice_text_count: usize,
    /// `--voice-lang NAME=LANGUAGE`; names are unique.
    pub voice_languages: *const GufoCliServePair,
    pub voice_language_count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Config {
    pub tts: bool,
    pub model: Vec<u8>,
    pub mmproj: Vec<u8>,
    pub context: u64,
    pub served_model_names: Vec<Vec<u8>>,
    pub voices: Vec<(Vec<u8>, Vec<u8>)>,
    pub voice_texts: Vec<(Vec<u8>, Vec<u8>)>,
    pub voice_languages: Vec<(Vec<u8>, Vec<u8>)>,
}

/// The arrays a `GufoCliServeSpeech` points into.
pub(crate) struct Ffi {
    names: Vec<GufoCliBytes>,
    voices: Vec<GufoCliServePair>,
    texts: Vec<GufoCliServePair>,
    languages: Vec<GufoCliServePair>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeSpeech, Ffi) {
        let ffi = Ffi {
            names: texts(&self.served_model_names),
            voices: pairs(&self.voices),
            texts: pairs(&self.voice_texts),
            languages: pairs(&self.voice_languages),
        };
        let config = GufoCliServeSpeech {
            tts: self.tts,
            model: GufoCliBytes::new(&self.model),
            mmproj: GufoCliBytes::new(&self.mmproj),
            context: self.context,
            served_model_names: ffi.names.as_ptr(),
            served_model_name_count: ffi.names.len(),
            voices: ffi.voices.as_ptr(),
            voice_count: ffi.voices.len(),
            voice_texts: ffi.texts.as_ptr(),
            voice_text_count: ffi.texts.len(),
            voice_languages: ffi.languages.as_ptr(),
            voice_language_count: ffi.languages.len(),
        };
        (config, ffi)
    }
}

pub(crate) struct Options {
    parser: Parser,
    tts: bool,
    model: usize,
    mmproj: usize,
    context: usize,
    names: usize,
    voice: Option<usize>,
    voice_language: Option<usize>,
    voice_text: Option<usize>,
}

impl Command for Options {
    fn new(modality: &[u8]) -> Self {
        let tts = modality == b"tts";
        let mut parser = Parser::new(
            &[b"gufo serve ", modality].concat(),
            if tts {
                b"Serve Qwen3-TTS speech synthesis."
            } else {
                b"Serve Qwen3-ASR transcription."
            },
        );
        let model = parser.add(
            b"-m",
            b"--model",
            b"PATH",
            if tts {
                b"Speech synthesis model (Qwen3-TTS 12Hz 1.7B directory, or an extension model's artifact)"
            } else {
                b"Speech recognition model (Qwen3-ASR 1.7B directory, or an extension model's artifact)"
            },
            b"Model",
            Kind::Bytes,
        );
        let mmproj = parser.add(
            b"",
            b"--mmproj",
            b"GGUF",
            b"Audio projector sidecar of models that take one (default: the model's own lookup)",
            b"Model",
            Kind::Bytes,
        );
        let context = parser.add(
            b"-c",
            b"--context",
            b"N",
            if tts {
                &b"Context capacity (default: 4096)"[..]
            } else {
                b"Context capacity per audio chunk (default: 1024)"
            },
            b"Model",
            Kind::Unsigned,
        );
        let names = add_served_model_names(&mut parser);
        let (mut voice, mut voice_language, mut voice_text) = (None, None, None);
        if tts {
            voice = Some(parser.add(
                b"",
                b"--voice",
                b"NAME=PATH",
                b"Register a named Qwen3-TTS Base voice from a reference WAV (repeatable)",
                b"Model",
                Kind::Custom,
            ));
            voice_language = Some(parser.add(
                b"",
                b"--voice-lang",
                b"NAME=LANGUAGE",
                b"Language a --voice speaks; used when a request omits 'language' (repeatable)",
                b"Model",
                Kind::Custom,
            ));
            voice_text = Some(parser.add(
                b"",
                b"--voice-text",
                b"NAME=TEXT|PATH",
                b"Reference transcript for a --voice, given inline or as a file path; defaults \
to a .txt sidecar beside the WAV (repeatable)",
                b"Model",
                Kind::Custom,
            ));
        }
        Self { parser, tts, model, mmproj, context, names, voice, voice_language, voice_text }
    }
    fn parser(&mut self) -> &mut Parser {
        &mut self.parser
    }
}

/// Adds `NAME=VALUE` to `specs` unless `NAME` is there, as `std::map::emplace`.
fn add_unique(
    specs: &mut Vec<(Vec<u8>, Vec<u8>)>,
    value: &[u8],
    flag: &[u8],
) -> Result<(), Vec<u8>> {
    let (name, text) = split_name_value(value, flag)?;
    if specs.iter().any(|(existing, _)| *existing == name) {
        return Err([b"duplicate ", flag, b" name"].concat());
    }
    specs.push((name, text));
    Ok(())
}

pub(crate) fn parse(
    modality: &[u8],
    args: &[&[u8]],
    declared: &[Declared],
    float: &dyn Fn(&[u8]) -> Option<f32>,
) -> Outcome<Config> {
    let mut options = Options::new(modality);
    let mut names = ServedNames::default();
    let (mut voices, mut voice_texts, mut voice_languages) = (Vec::new(), Vec::new(), Vec::new());
    let (names_index, voice, voice_language, voice_text) =
        (options.names, options.voice, options.voice_language, options.voice_text);
    let parsed = parse_modality(
        &mut options.parser,
        false,
        declared,
        args,
        float,
        &mut |index, _, value| {
            if index == names_index {
                names.add(value)
            } else if Some(index) == voice {
                voices.push(split_name_value(value, b"--voice")?);
                Ok(())
            } else if Some(index) == voice_language {
                add_unique(&mut voice_languages, value, b"--voice-lang")
            } else if Some(index) == voice_text {
                add_unique(&mut voice_texts, value, b"--voice-text")
            } else {
                Ok(())
            }
        },
    )?;
    let tts = options.tts;
    Ok(parsed.map(|(server, tokens, parsed)| {
        let config = Config {
            tts,
            model: parsed.bytes(options.model).unwrap_or_default(),
            mmproj: parsed.bytes(options.mmproj).unwrap_or_default(),
            context: parsed.unsigned(options.context).unwrap_or(if tts { 4096 } else { 1024 }),
            served_model_names: names.0,
            voices,
            voice_texts,
            voice_languages,
        };
        (server, tokens, config)
    }))
}
