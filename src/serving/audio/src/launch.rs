//! `gufo serve asr` and `gufo serve tts` after parsing: the checks, the voice
//! presets, the model load and what users read when one of them fails.

use crate::synthesis::{Synthesis, SynthesisRunner};
use crate::transcription::{Transcription, TranscriptionRunner};
use crate::voices::{Voice, VoiceSpecs};
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames, prepare, require_model};

/// The command line of a server.
pub struct LaunchConfig<'a> {
    pub speech: bool,
    pub model: &'a [u8],
    pub served_model_names: ServedNames,
    pub context_tokens: usize,
    /// Read by the speech launch only.
    pub voices: VoiceSpecs<'a>,
}

/// What a launch asks beyond [`LaunchHost`]. A runner is described after it
/// opened; `None` when that failed.
pub trait Launch: LaunchHost {
    /// Decodes and keeps a voice preset, or says why it cannot.
    fn add_voice(&self, voice: &Voice<'_>) -> Result<(), Vec<u8>>;
    fn transcription_runner(&self) -> Option<TranscriptionRunner>;
    fn synthesis_runner(&self) -> Option<SynthesisRunner>;
}

/// The service to start.
pub enum Started {
    Transcription(Transcription),
    Synthesis(Synthesis),
}

/// Loads the model and returns the service to start, or the exit status after
/// the error was reported.
pub fn launch(host: &impl Launch, config: LaunchConfig<'_>) -> Result<Started, Exit> {
    let (subcommand, label, minimum_context) =
        if config.speech { ("tts", "Qwen3-TTS", 1) } else { ("asr", "Qwen3-ASR", 32) };
    let stop = |exit, parts: &[&[u8]]| {
        host.print_error(&parts.concat());
        exit
    };
    prepare(host, subcommand)?;
    require_model(host, subcommand, config.model)?;
    if config.context_tokens < minimum_context {
        let error = format!("Error: --context must be at least {minimum_context}");
        return Err(stop(Exit::USAGE, &[error.as_bytes()]));
    }
    if config.speech {
        config
            .voices
            .load(|voice| host.add_voice(voice))
            .map_err(|error| stop(Exit::USAGE, &[b"Error: ", &error]))?;
    }
    if host.check_only() {
        return Err(Exit::CHECKED);
    }
    host.load_started(subcommand, config.model);
    let refused = |reason: &[u8]| {
        stop(Exit::FAILED, &[b"Error enabling ", label.as_bytes(), b" service: ", reason])
    };
    match host.open_runner(config.model) {
        Ok(_) => {}
        Err(OpenFailure::Refused(reason)) => return Err(refused(&reason)),
        Err(OpenFailure::Threw(what)) => {
            return Err(stop(Exit::FAILED, &[b"Error loading ", label.as_bytes(), b": ", &what]));
        }
    }
    let names = config.served_model_names;
    let started = if config.speech {
        let runner = host.synthesis_runner().ok_or(Exit::RETHROW)?;
        Started::Synthesis(Synthesis::new(names, runner, Ok(())))
    } else {
        let runner = host.transcription_runner().ok_or(Exit::RETHROW)?;
        Started::Transcription(Transcription::new(names, runner, Ok(())))
    };
    let core = match &started {
        Started::Transcription(service) => &service.core,
        Started::Synthesis(service) => &service.core,
    };
    core.ready().map_err(refused)?;
    let context = format!(" sessions=1 context_tokens={}", config.context_tokens);
    host.load_completed(&[b"model=", &core.names.primary[..], context.as_bytes()].concat(), true);
    Ok(started)
}
