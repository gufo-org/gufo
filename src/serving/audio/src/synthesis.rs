//! The speech service.

use crate::core::Core;
use crate::gate::Gate;
use crate::request::{Outcome, Raised, Request};
use crate::speech_metrics::SpeechMetrics;
use crate::voices::Presets;
use gufo_audio_model::TtsModel;
use gufo_serve_host::ServedNames;
pub use gufo_speech_request::Mode;
use std::sync::Arc;

const BUILTIN: &[&str] = &["qwen3-tts"];
const MAXIMUM_SAMPLE_RATE: u32 = 192_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Base,
    VoiceDesign,
    CustomVoice,
    Unsupported,
}

impl Variant {
    fn default_name(self) -> &'static str {
        match self {
            Self::Base => "qwen3-tts-12hz-1.7b-base",
            Self::VoiceDesign => "qwen3-tts-12hz-1.7b-voice-design",
            Self::CustomVoice => "qwen3-tts-12hz-1.7b-customvoice",
            Self::Unsupported => "",
        }
    }
}

/// What a model can be told about the voice.
#[derive(Debug, Clone)]
pub struct Conditioning {
    pub unconditioned: bool,
    /// A request must name its voice.
    pub require_voice: bool,
    pub default_voice: Vec<u8>,
    pub reference_audio: Mode,
    pub reference_presets: bool,
    pub instructions: Mode,
}

impl Conditioning {
    fn check(&self) -> Result<(), &'static str> {
        if !self.unconditioned
            && self.reference_audio == Mode::Unsupported
            && !self.reference_presets
        {
            return Err("TTS provider does not support any synthesis conditioning mode");
        }
        if self.unconditioned && self.reference_audio == Mode::Required {
            return Err("TTS provider cannot require reference audio when unconditioned \
                        synthesis is enabled");
        }
        Ok(())
    }

    /// The voice listed for a model that names none.
    fn stand_in(&self) -> Option<Vec<u8>> {
        if !self.default_voice.is_empty() {
            Some(self.default_voice.clone())
        } else if self.instructions == Mode::Required {
            Some(b"voice-design".to_vec())
        } else if self.reference_audio != Mode::Unsupported {
            Some(b"voice-clone".to_vec())
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct SynthesisRunner {
    /// The runner's own model name.
    pub name: Vec<u8>,
    pub sample_rate: u32,
    pub variant: Variant,
    pub conditioning: Conditioning,
    pub voices: Vec<Vec<u8>>,
    /// Voices the operator registered with a reference recording.
    pub presets: Presets,
    /// The runner admits overlapping requests itself, for example by
    /// batching them.
    pub concurrent: bool,
    /// The runner reads a request's text while it speaks.
    pub text_streaming: bool,
    /// Absent when it did not open.
    pub model: Option<Arc<TtsModel>>,
}

/// Requests run on their callers' threads and may overlap.
pub struct Synthesis {
    pub(crate) core: Core,
    sample_rate: u32,
    voices: Vec<Vec<u8>>,
    text_streaming: bool,
    conditioning: Conditioning,
    presets: Presets,
    metrics: SpeechMetrics,
    model: Option<Arc<TtsModel>>,
}

impl Synthesis {
    /// `opened` says why there is no model runner.
    pub fn new(
        mut names: ServedNames,
        mut runner: SynthesisRunner,
        opened: Result<(), Vec<u8>>,
    ) -> Self {
        let ready = opened.and_then(|()| {
            name(&mut names, &runner.name);
            check(&mut names, &mut runner).map_err(|reason| reason.as_bytes().to_vec())
        });
        let gate = (!runner.concurrent).then(Gate::default);
        Self {
            core: Core { names, builtin: BUILTIN, ready, gate },
            sample_rate: runner.sample_rate,
            voices: runner.voices,
            // A live request waits for text while it runs; one at a time,
            // that wait would hold every other request.
            text_streaming: runner.text_streaming && runner.concurrent,
            conditioning: runner.conditioning,
            presets: runner.presets,
            metrics: SpeechMetrics::new(),
            model: runner.model,
        }
    }

    pub fn voices(&self) -> &[Vec<u8>] {
        &self.voices
    }

    /// The rate of the service's audio.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Whether a request's text may arrive while its speech plays.
    pub fn text_streaming(&self) -> bool {
        self.text_streaming
    }

    pub(crate) fn conditioning(&self) -> &Conditioning {
        &self.conditioning
    }

    pub(crate) fn presets(&self) -> &Presets {
        &self.presets
    }

    pub(crate) fn metrics(&self) -> &SpeechMetrics {
        &self.metrics
    }

    pub(crate) fn has_queue(&self) -> bool {
        self.core.gate.is_some()
    }

    pub fn render_metrics(&self) -> String {
        self.metrics.render()
    }

    pub(crate) fn model(&self) -> Option<&TtsModel> {
        self.model.as_deref()
    }

    /// Runs one request and checks the rate of its audio.
    pub fn run(&self, request: &impl Request) -> Outcome {
        match self.core.run(request) {
            Ok((Outcome::Ok, Some(report)))
                if !report.has_result || report.sample_rate != self.sample_rate =>
            {
                Outcome::InvalidResult
            }
            Ok((outcome, _)) => outcome,
            Err(Raised) => Outcome::Raised,
        }
    }
}

/// `given`, unless the primary name was chosen on the command line.
fn name(names: &mut ServedNames, given: &[u8]) {
    if names.primary.is_empty() {
        names.primary = given.to_vec();
    }
}

/// Checks a runner and completes its name and voices.
fn check(names: &mut ServedNames, runner: &mut SynthesisRunner) -> Result<(), &'static str> {
    if !(1..=MAXIMUM_SAMPLE_RATE).contains(&runner.sample_rate) {
        return Err("invalid TTS output sample rate");
    }
    runner.conditioning.check()?;
    name(names, runner.variant.default_name().as_bytes());
    if runner.voices.is_empty() {
        runner.voices.extend(runner.conditioning.stand_in());
    }
    if !runner.presets.is_empty() && !runner.conditioning.reference_presets {
        return Err("voice presets require a TTS model that supports reference presets");
    }
    for preset in runner.presets.keys() {
        if !runner.voices.contains(preset) {
            runner.voices.push(preset.clone());
        }
    }
    runner.voices.sort();
    Ok(())
}
