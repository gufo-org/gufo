//! `gufo transcribe` after its command line: checks it, reads the audio,
//! runs the model and reports. The model is behind `Engine`.

use std::fs;
use std::io::Read as _;
use std::path::Path;
use std::time::Instant;

use crate::args::os_string;
use crate::diagnose::machine::quote;
use crate::host::crt::{error_text, print_text};
use crate::transcribe::Request;

const MAXIMUM_AUDIO_BYTES: u64 = 256 << 20;

/// A failed step: the exit code and the whole message.
pub(crate) type Failure = (i32, Vec<u8>);

/// What the model says about itself once it is loaded.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Loaded {
    pub default_new_tokens: u64,
    pub supports_live: bool,
}

/// A provider that can hold the model, before it is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Provider {
    /// False for a provider this build registers without its model.
    pub opens: bool,
    pub takes_mmproj: bool,
}

/// What to transcribe, beside the audio. An empty language: the model
/// detects it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Options {
    pub language: Vec<u8>,
    pub context: Vec<u8>,
    pub maximum_new_tokens: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Timings {
    pub decode_audio_ms: f64,
    pub feature_extraction_ms: f64,
    pub audio_encoder_ms: f64,
    pub text_decoder_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Transcript {
    pub backend: Vec<u8>,
    pub language: Vec<u8>,
    pub text: Vec<u8>,
    pub audio_samples: usize,
    pub sample_rate: u32,
    pub mel_frames: usize,
    pub audio_tokens: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub chunks: usize,
    pub timings: Timings,
}

/// The speech recognition model of one command. The errors are the model's
/// own texts.
pub(crate) trait Engine {
    /// Reads the provider options, before every other check.
    fn create(&mut self, provider_options: &[Vec<u8>]) -> Result<(), Vec<u8>>;
    /// Selects the provider that claims the model.
    fn probe(&mut self, model: &[u8]) -> Option<Provider>;
    /// Selects the provider with this ID.
    fn find(&mut self, id: &[u8]) -> Option<Provider>;
    /// Opens the model with the selected provider.
    fn load(&mut self, model: &[u8], mmproj: &[u8], capacity: u64) -> Result<Loaded, Vec<u8>>;
    fn run(&mut self, file: &[u8], options: &Options) -> Result<Transcript, Vec<u8>>;
    /// The timestamps and other facts of the last run, as a JSON object.
    fn facts(&mut self) -> Result<Vec<u8>, Vec<u8>>;
    /// Decodes a file for a live transcription: its samples and their rate.
    fn live_audio(&mut self, file: &[u8]) -> Result<(usize, u32), Vec<u8>>;
    fn live_open(&mut self, options: &Options) -> Result<(), Vec<u8>>;
    /// Hears `count` samples from `begin`. Ctrl-C stops the model at its next
    /// text.
    fn live_push(
        &mut self,
        begin: usize,
        count: usize,
        on_text: &mut dyn FnMut(&[u8]),
    ) -> Result<(), Vec<u8>>;
    fn live_finish(&mut self, on_text: &mut dyn FnMut(&[u8])) -> Result<(), Vec<u8>>;
    fn live_text(&mut self) -> Vec<u8>;
    /// While on, Ctrl-C asks the model to stop. Turning it on forgets an
    /// earlier Ctrl-C.
    fn catch_interrupt(&self, on: bool);
    fn interrupted(&self) -> bool;
    /// A path as the C++ commands print it.
    fn native(&self, path: &[u8]) -> Vec<u8>;
}

/// Runs the command and returns the exit code.
pub(crate) fn run(engine: &mut impl Engine, request: Request) -> i32 {
    match transcribe(engine, request) {
        Ok(()) => 0,
        Err((code, message)) => {
            error_text(&[&message, b"\n"]);
            code
        }
    }
}

fn failure(code: i32, prefix: &str, message: &[u8]) -> Failure {
    (code, [prefix.as_bytes(), message].concat())
}

/// The provider for a model that none claims: its own error says what is
/// wrong with the path.
const DEFAULT_PROVIDER: &[u8] = b"qwen3-asr";

/// Opens the model: what it says about itself, and how long that took.
fn load(engine: &mut impl Engine, request: &Request) -> Result<(Loaded, f64), Failure> {
    let model = request.model.as_deref().unwrap_or_default();
    let provider = engine
        .probe(model)
        .or_else(|| engine.find(DEFAULT_PROVIDER))
        .filter(|provider| provider.opens)
        .ok_or_else(|| failure(1, "Error loading ASR: ", b"provider not available"))?;
    if request.mmproj.is_some() && !provider.takes_mmproj {
        return Err(failure(2, "Error: ", b"this model does not take --mmproj"));
    }
    let begin = Instant::now();
    let loaded = engine
        .load(model, request.mmproj.as_deref().unwrap_or_default(), request.context)
        .map_err(|e| failure(1, "Error loading ASR model: ", &e))?;
    Ok((loaded, milliseconds(begin)))
}

fn transcribe(engine: &mut impl Engine, request: Request) -> Result<(), Failure> {
    engine.create(&request.provider_options).map_err(|e| failure(2, "Error: ", &e))?;
    let audio = check(&request).map_err(|message| failure(2, "Error: ", message))?;
    let file = read_audio(engine, &audio).map_err(|e| failure(1, "Error: ", &e))?;
    let (loaded, load_ms) = load(engine, &request)?;
    let options = Options {
        // As over HTTP, the provider fits its own default to its capacity.
        maximum_new_tokens: request.max_tokens.unwrap_or(loaded.default_new_tokens),
        language: request.language,
        context: request.prompt,
    };
    let json = request.format == b"json";
    if request.live {
        if !loaded.supports_live {
            return Err(failure(2, "Error: ", b"--live is not supported by this model"));
        }
        return live(engine, &file, &options, json);
    }

    engine.catch_interrupt(true);
    let result = measure(engine, &file, &options, request.warmup, request.repeat);
    engine.catch_interrupt(false);
    let (transcript, runs) = result.map_err(|e| stopped(engine, &e))?;
    if !json {
        print_text(&[&transcript.text, &b"\n"[..]].concat());
        return Ok(());
    }
    let facts = engine.facts().map_err(|e| failure(1, "Error serializing transcription: ", &e))?;
    print_text(&report(&transcript, &runs, load_ms, request.warmup, request.repeat, &facts));
    Ok(())
}

/// The failure of a run; 130 after Ctrl-C.
fn stopped(engine: &impl Engine, message: &[u8]) -> Failure {
    let code = if engine.interrupted() { 130 } else { 1 };
    failure(code, "Error transcribing audio: ", message)
}

/// Checks the command line and returns the audio path.
fn check(request: &Request) -> Result<Vec<u8>, &'static [u8]> {
    if request.model.is_none() {
        return Err(b"--model <DIR> is required");
    }
    let audio = match (&request.audio, request.positionals.as_slice()) {
        (Some(audio), []) => audio.as_slice(),
        (None, []) => b"",
        (None, [audio]) => audio,
        _ => return Err(b"supply exactly one audio path"),
    };
    if audio.is_empty()
        || request.context < 32
        || request.max_tokens.is_some_and(|tokens| tokens == 0 || tokens >= request.context)
        || !(1..=100).contains(&request.repeat)
        || request.warmup > 100
        || !matches!(request.format.as_slice(), b"text" | b"json")
    {
        return Err(b"invalid audio, token capacity, or output format");
    }
    Ok(audio.to_vec())
}

fn read_audio(engine: &impl Engine, path: &[u8]) -> Result<Vec<u8>, Vec<u8>> {
    let name = os_string(path);
    let bytes = fs::metadata(Path::new(&name))
        .ok()
        .filter(fs::Metadata::is_file)
        .map(|metadata| metadata.len())
        .filter(|bytes| (1..=MAXIMUM_AUDIO_BYTES).contains(bytes))
        .ok_or_else(|| b"audio file must be between 1 byte and 256 MiB".to_vec())?;
    let with_path = |message: &[u8]| [message, &engine.native(path)].concat();
    let mut file =
        fs::File::open(Path::new(&name)).map_err(|_| with_path(b"cannot open audio file: "))?;
    let incomplete = || with_path(b"cannot read complete audio file: ");
    // At most 256 MiB, checked above.
    let mut audio = vec![0; usize::try_from(bytes).map_err(|_| incomplete())?];
    file.read_exact(&mut audio).map_err(|_| incomplete())?;
    Ok(audio)
}

/// Warms up, then runs `repeat` times: the last transcript, and the times of
/// each run. All must give the same text.
fn measure(
    engine: &mut impl Engine,
    file: &[u8],
    options: &Options,
    warmup: u64,
    repeat: u64,
) -> Result<(Transcript, Vec<Timings>), Vec<u8>> {
    for _ in 0..warmup {
        engine.run(file, options)?;
    }
    let mut last = engine.run(file, options)?;
    let mut runs = vec![last.timings];
    for _ in 1..repeat {
        let next = engine.run(file, options)?;
        if next.text != last.text {
            return Err(b"repeated ASR transcription changed its transcript".to_vec());
        }
        runs.push(next.timings);
        last = next;
    }
    Ok((last, runs))
}

fn milliseconds(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// Live transcription of a recording fed as a microphone would deliver it,
/// as fast as the model decodes. A piece's time is the delay it adds after
/// its audio arrives.
fn live(
    engine: &mut impl Engine,
    file: &[u8],
    options: &Options,
    json: bool,
) -> Result<(), Failure> {
    let (samples, rate) = engine.live_audio(file).map_err(|e| failure(1, "Error: ", &e))?;
    engine.catch_interrupt(true);
    if let Err(message) = engine.live_open(options) {
        engine.catch_interrupt(false);
        return Err(failure(1, "Error: ", &message));
    }
    let mut on_text = |piece: &[u8]| {
        if !json {
            print_text(piece);
        }
    };
    let result = listen(engine, samples, rate, &mut on_text);
    engine.catch_interrupt(false);
    let times = result.map_err(|e| stopped(engine, &e))?;
    if json {
        print_text(&live_report(&engine.live_text(), samples, rate, &times));
    } else {
        print_text(b"\n");
    }
    Ok(())
}

#[derive(Debug, Default)]
struct LiveTimes {
    slowest_piece_ms: f64,
    finish_ms: f64,
    total_ms: f64,
}

/// Feeds the audio in pieces of 100 ms.
fn listen(
    engine: &mut impl Engine,
    samples: usize,
    rate: u32,
    on_text: &mut dyn FnMut(&[u8]),
) -> Result<LiveTimes, Vec<u8>> {
    let piece = usize::try_from(rate / 10).unwrap_or(1).max(1);
    let mut times = LiveTimes::default();
    let start = Instant::now();
    for begin in (0..samples).step_by(piece) {
        let since = Instant::now();
        engine.live_push(begin, piece.min(samples - begin), on_text)?;
        times.slowest_piece_ms = times.slowest_piece_ms.max(milliseconds(since));
    }
    let since = Instant::now();
    engine.live_finish(on_text)?;
    times.finish_ms = milliseconds(since);
    times.total_ms = milliseconds(start);
    Ok(times)
}

/// A JSON object over bytes, spelled as C++ `json::Value::dump` does: a
/// transcript need not be UTF-8, which gufo_json's strings are.
struct Members(Vec<u8>);

impl Members {
    fn new() -> Self {
        Self(b"{".to_vec())
    }
    fn raw(mut self, key: &str, value: &[u8]) -> Self {
        if self.0.len() > 1 {
            self.0.push(b',');
        }
        quote(key.as_bytes(), &mut self.0);
        self.0.push(b':');
        self.0.extend_from_slice(value);
        self
    }
    fn text(self, key: &str, value: &[u8]) -> Self {
        let mut quoted = Vec::new();
        quote(value, &mut quoted);
        self.raw(key, &quoted)
    }
    fn number(self, key: &str, value: f64) -> Self {
        let number = gufo_json::Number::new(value).map(gufo_json::Value::Number);
        let text = number.and_then(|n| gufo_json::dump(&n, gufo_json::Numbers::Canonical).ok());
        self.raw(key, text.as_deref().unwrap_or("null").as_bytes())
    }
    /// C++ keeps every number as a double.
    #[allow(clippy::cast_precision_loss)]
    fn count(self, key: &str, value: u64) -> Self {
        self.number(key, value as f64)
    }
    /// Adds the members of `object`, a JSON object.
    fn all(mut self, object: &[u8]) -> Self {
        let members = object.strip_prefix(b"{").and_then(|rest| rest.strip_suffix(b"}"));
        if let Some(members) = members.filter(|members| !members.is_empty()) {
            if self.0.len() > 1 {
                self.0.push(b',');
            }
            self.0.extend_from_slice(members);
        }
        self
    }
    fn end(mut self) -> Vec<u8> {
        self.0.push(b'}');
        self.0
    }
    fn line(self) -> Vec<u8> {
        let mut text = self.end();
        text.push(b'\n');
        text
    }
}

fn timings_json(timings: &Timings, load_ms: f64) -> Vec<u8> {
    Members::new()
        .number("load_ms", load_ms)
        .number("decode_audio_ms", timings.decode_audio_ms)
        .number("feature_extraction_ms", timings.feature_extraction_ms)
        .number("audio_encoder_ms", timings.audio_encoder_ms)
        .number("text_decoder_ms", timings.text_decoder_ms)
        .number("total_ms", timings.total_ms)
        .end()
}

fn report(
    transcript: &Transcript,
    runs: &[Timings],
    load_ms: f64,
    warmup: u64,
    repeat: u64,
    facts: &[u8],
) -> Vec<u8> {
    let listed: Vec<Vec<u8>> = runs.iter().map(|run| timings_json(run, 0.0)).collect();
    let total: f64 = runs.iter().map(|run| run.total_ms).sum();
    #[allow(clippy::cast_precision_loss)] // At most 100 runs.
    let mean = total / runs.len() as f64;
    let benchmark = Members::new()
        .count("warmup", warmup)
        .count("repeat", repeat)
        .number("mean_total_ms", mean)
        .end();
    let t = transcript;
    Members::new()
        .text("schema", b"gufo.transcription.v1")
        .text("backend", &t.backend)
        .text("language", &t.language)
        .text("text", &t.text)
        .count("audio_samples", t.audio_samples as u64)
        .count("sample_rate", u64::from(t.sample_rate))
        .count("mel_frames", t.mel_frames as u64)
        .count("audio_tokens", t.audio_tokens as u64)
        .count("prompt_tokens", t.prompt_tokens as u64)
        .count("generated_tokens", t.generated_tokens as u64)
        .count("chunks", t.chunks as u64)
        .raw("timings", &timings_json(&t.timings, load_ms))
        .raw("runs", &[b"[", listed.join(&b","[..]).as_slice(), b"]"].concat())
        .raw("benchmark", &benchmark)
        .all(facts)
        .line()
}

fn live_report(text: &[u8], samples: usize, rate: u32, times: &LiveTimes) -> Vec<u8> {
    #[allow(clippy::cast_precision_loss)] // As C++ divides them.
    let seconds = if rate == 0 { 0.0 } else { samples as f64 / f64::from(rate) };
    let timings = Members::new()
        .number("slowest_piece_ms", times.slowest_piece_ms)
        .number("finish_ms", times.finish_ms)
        .number("total_ms", times.total_ms)
        .end();
    Members::new()
        .text("schema", b"gufo.live-transcription.v1")
        .text("text", text)
        .number("audio_seconds", seconds)
        .raw("timings", &timings)
        .line()
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
