//! `gufo serve tts` and `gufo serve asr` (`SpeechServeConfig`).

use super::{Modality, Pair, pair, pairs, texts};
use crate::options::command::{Bytes, path, text};
use crate::options::values::bytes;
use clap::{ArgMatches, Command};
use gufo_program_model::{GufoCliBytes, GufoCliServePair, GufoCliServeSpeech};

/// The options of both; the help is that of `tts`, and `asr` takes no
/// `VOICES`.
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
pub(crate) struct Config {
    #[arg(skip)]
    pub tts: bool,
    /// Speech synthesis model (Qwen3-TTS 12Hz 1.7B directory, or an extension model's artifact)
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Audio projector sidecar of models that take one (default: the model's own lookup)
    #[arg(long, value_name = "GGUF", value_parser = path(), help_heading = "Model")]
    pub mmproj: Option<Bytes>,
    /// Context capacity (default: 4096)
    #[arg(short, long, value_name = "N", help_heading = "Model")]
    pub context: Option<u64>,
    /// Public API model ID (repeatable; the first is primary)
    #[arg(long = "served-model-name", value_name = "NAME", value_parser = text())]
    #[arg(help_heading = "Model")]
    pub served_model_names: Vec<Bytes>,
    /// Register a named Qwen3-TTS Base voice from a reference WAV (repeatable)
    #[arg(long = "voice", value_name = "NAME=PATH", value_parser = pair())]
    #[arg(help_heading = "Model")]
    pub voices: Vec<Pair>,
    /// Language a --voice speaks; used when a request omits 'language' (repeatable)
    #[arg(long = "voice-lang", value_name = "NAME=LANGUAGE", value_parser = pair())]
    #[arg(help_heading = "Model")]
    pub voice_languages: Vec<Pair>,
    /// Reference transcript for a --voice, given inline or as a file path; defaults to a .txt
    /// sidecar beside the WAV (repeatable)
    #[arg(long = "voice-text", value_name = "NAME=TEXT|PATH", value_parser = pair())]
    #[arg(help_heading = "Model")]
    pub voice_texts: Vec<Pair>,
}

/// The IDs of the options `gufo serve asr` does not take.
pub(crate) const VOICES: &[&str] = &["voices", "voice_languages", "voice_texts"];

/// The arrays a `GufoCliServeSpeech` points into.
pub(crate) struct Ffi {
    names: Vec<GufoCliBytes>,
    voices: Vec<GufoCliServePair>,
    texts: Vec<GufoCliServePair>,
    languages: Vec<GufoCliServePair>,
}

impl Config {
    fn context_tokens(&self) -> u64 {
        self.context.unwrap_or(if self.tts { 4096 } else { 1024 })
    }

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
            model: bytes(&self.model),
            mmproj: bytes(&self.mmproj),
            context: self.context_tokens(),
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

impl super::Config for Config {
    fn names(&mut self) -> &mut Vec<Bytes> {
        &mut self.served_model_names
    }
    fn describe(command: Command, modality: &[u8]) -> Command {
        if modality == b"tts" {
            return command;
        }
        command.mut_args(|arg| match arg.get_id().as_str() {
            "model" => arg.help(
                "Speech recognition model (Qwen3-ASR 1.7B directory, or an extension model's \
                 artifact)",
            ),
            "context" => arg.help("Context capacity per audio chunk (default: 1024)"),
            _ => arg,
        })
    }
    fn finish(&mut self, modality: &[u8], _: &ArgMatches) -> Result<(), String> {
        self.tts = modality == b"tts";
        for (option, specs) in
            [("--voice-lang", &self.voice_languages), ("--voice-text", &self.voice_texts)]
        {
            let repeated = |(at, (name, _)): (usize, &Pair)| {
                specs[..at].iter().any(|(earlier, _)| earlier == name)
            };
            if specs.iter().enumerate().any(repeated) {
                return Err(format!("duplicate {option} name"));
            }
        }
        Ok(())
    }
    fn modality(self) -> Modality {
        Modality::Speech(self)
    }
}
