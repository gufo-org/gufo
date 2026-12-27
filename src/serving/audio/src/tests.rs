use crate::audio_file::{Audio, encode_mono_float_wav};
use crate::gate::{Gate, Refusal};
use crate::launch::{Launch, LaunchConfig, Started, launch};
use crate::metrics::SessionKind;
use crate::pcm;
use crate::request::{Outcome, Raised, Report, Request};
use crate::resample::resample;
use crate::synthesis::{Conditioning, Mode, Synthesis, SynthesisRunner, Variant};
use crate::transcription::{Limits, Transcription, TranscriptionRunner};
use crate::voice_activity::{Event, EventKind, MINIMUM_SPEECH_MS, VoiceActivity};
use crate::voices::{Named, Preset, Presets, VoiceSpecs};
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames};
use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::Duration;

const REPORT: Report = Report {
    ok: true,
    invalid: false,
    has_result: true,
    queue_ms: -1.0,
    total_ms: 0.0,
    audio_samples: 0,
    sample_rate: 24_000,
};

struct Fake<C, R> {
    cancelled: C,
    run: R,
    error: Mutex<Vec<u8>>,
}

fn fake<C, R>(cancelled: C, run: R) -> Fake<C, R>
where
    C: Fn() -> Result<bool, Raised>,
    R: Fn() -> Result<Report, Raised>,
{
    Fake { cancelled, run, error: Mutex::default() }
}

impl<C, R> Request for Fake<C, R>
where
    C: Fn() -> Result<bool, Raised>,
    R: Fn() -> Result<Report, Raised>,
{
    fn cancelled(&self) -> Result<bool, Raised> {
        (self.cancelled)()
    }
    fn run(&self) -> Result<Report, Raised> {
        (self.run)()
    }
    fn set_error(&self, message: &[u8]) {
        *self.error.lock().unwrap() = message.to_vec();
    }
}

fn never() -> Result<bool, Raised> {
    Ok(false)
}

fn names(names: &[&str]) -> ServedNames {
    ServedNames::new(names.iter().map(|name| name.as_bytes().to_vec()))
}

fn transcription(runner: TranscriptionRunner) -> Transcription {
    Transcription::new(names(&[]), runner, Ok(()))
}

const LIMITS: Limits = Limits {
    maximum_audio_seconds: 1,
    default_new_tokens: 1,
    maximum_new_tokens: 1,
    input_sample_rate: 8_000,
};

fn silence() -> Arc<Preset> {
    Arc::new(Preset {
        audio: Audio { sample_rate: 24_000, channels: 1, samples: vec![0.0] },
        text: Vec::new(),
        language: Vec::new(),
        speaker_embedding_only: true,
    })
}

fn voiced() -> SynthesisRunner {
    SynthesisRunner {
        name: Vec::new(),
        sample_rate: 24_000,
        variant: Variant::Base,
        conditioning: Conditioning {
            unconditioned: false,
            require_voice: false,
            default_voice: Vec::new(),
            reference_audio: Mode::Optional,
            reference_presets: true,
            instructions: Mode::Unsupported,
        },
        voices: Vec::new(),
        presets: Presets::new(),
        concurrent: false,
        text_streaming: false,
        model: None,
    }
}

fn wait_until(reached: impl Fn() -> bool) {
    while !reached() {
        thread::sleep(Duration::from_millis(1));
    }
}

fn count(metrics: &str, sample: &str) -> Option<f64> {
    let line = metrics.lines().find(|line| line.strip_prefix(sample).is_some())?;
    line.rsplit(' ').next()?.parse().ok()
}

#[test]
fn requests_get_their_turn_in_order() {
    let gate = Gate::default();
    let order = Mutex::new(Vec::new());
    let polls: Vec<AtomicUsize> = (0..16).map(|_| AtomicUsize::new(0)).collect();
    thread::scope(|scope| {
        let first = gate.enter(never).unwrap().ok().unwrap();
        for (place, polls) in polls.iter().enumerate() {
            let (gate, order) = (&gate, &order);
            scope.spawn(move || {
                let turn = gate.enter(|| {
                    polls.fetch_add(1, Ordering::SeqCst);
                    Ok(false)
                });
                order.lock().unwrap().push(place);
                drop(turn.unwrap().ok().unwrap());
            });
            wait_until(|| polls.load(Ordering::SeqCst) >= 2);
        }
        assert_eq!(gate.enter(never).unwrap().err(), Some(Refusal::Full));
        drop(first);
    });
    assert_eq!(*order.lock().unwrap(), (0..16).collect::<Vec<_>>());
}

#[test]
fn a_place_is_given_up_however_the_wait_ends() {
    let gate = Gate::default();
    let turn = gate.enter(never).unwrap().ok().unwrap();
    // More of each than there are places.
    for _ in 0..20 {
        assert_eq!(gate.enter(|| Ok(true)).unwrap().err(), Some(Refusal::Cancelled));
        assert_eq!(gate.enter(|| Err(Raised)).err(), Some(Raised));
        assert!(catch_unwind(AssertUnwindSafe(|| gate.enter(|| panic!("check")).err())).is_err());
    }
    drop(turn);
    assert!(gate.enter(never).unwrap().is_ok());
}

#[test]
fn a_request_cancelled_while_the_turn_comes_free_does_not_run() {
    let gate = Gate::default();
    let running = RefCell::new(Some(gate.enter(never).unwrap().ok().unwrap()));
    // The first answer is from before a stop that ends the running request.
    let stopped = || Ok(running.borrow_mut().take().is_none());
    assert_eq!(gate.enter(stopped).unwrap().err(), Some(Refusal::Cancelled));
    assert!(gate.enter(never).unwrap().is_ok());
}

#[test]
fn a_cancellation_check_holds_no_lock() {
    let gate = Gate::default();
    // Entering again from the check would deadlock under the gate's lock.
    let inner = || {
        assert_eq!(gate.enter(|| Ok(true)).unwrap().err(), Some(Refusal::Cancelled));
        Ok(false)
    };
    assert!(gate.enter(inner).unwrap().is_ok());
}

#[test]
fn a_provider_admits_overlapping_requests_and_others_run_alone() {
    let both = Barrier::new(2);
    let service =
        transcription(TranscriptionRunner { name: Vec::new(), limits: Some(LIMITS), model: None });
    let meet = || {
        both.wait();
        Ok(REPORT)
    };
    thread::scope(|scope| {
        let other = scope.spawn(|| service.run(&fake(never, meet)));
        assert_eq!(service.run(&fake(never, meet)), Outcome::Ok);
        assert_eq!(other.join().unwrap(), Outcome::Ok);
    });

    let service = transcription(TranscriptionRunner::default());
    let inside = AtomicUsize::new(0);
    let alone = || {
        assert_eq!(inside.fetch_add(1, Ordering::SeqCst), 0);
        thread::sleep(Duration::from_millis(1));
        inside.fetch_sub(1, Ordering::SeqCst);
        Ok(REPORT)
    };
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| assert_eq!(service.run(&fake(never, alone)), Outcome::Ok));
        }
    });
}

#[test]
fn a_panicking_request_counts_and_frees_the_model() {
    let service = transcription(TranscriptionRunner::default());
    let panics = fake(never, || panic!("runner"));
    assert!(catch_unwind(AssertUnwindSafe(|| service.run(&panics))).is_err());
    assert_eq!(service.run(&fake(never, || Ok(REPORT))), Outcome::Ok);
    let metrics = service.render_metrics();
    assert_eq!(count(&metrics, "gufo_asr_requests_total{status=\"error\"}"), Some(1.0));
    assert_eq!(count(&metrics, "gufo_asr_requests_total{status=\"ok\"}"), Some(1.0));
    assert_eq!(count(&metrics, "gufo_asr_requests_in_flight "), Some(0.0));
}

#[test]
fn a_failure_asks_again_whether_the_client_left() {
    let service = transcription(TranscriptionRunner::default());
    let failed = Report { ok: false, invalid: true, ..REPORT };
    let left = AtomicBool::new(false);
    let leaves = fake(
        || Ok(left.load(Ordering::SeqCst)),
        || {
            left.store(true, Ordering::SeqCst);
            Ok(failed)
        },
    );
    assert_eq!(service.run(&leaves), Outcome::Failed);
    assert_eq!(service.run(&fake(never, || Ok(failed))), Outcome::Failed);
    // Without a result there is nobody to read the flags for.
    let blind = Report { has_result: false, ..failed };
    assert_eq!(service.run(&fake(never, || Ok(blind))), Outcome::Failed);
    let asked = Cell::new(0);
    let raises = fake(
        || {
            asked.set(asked.get() + 1);
            if asked.get() == 1 { Ok(false) } else { Err(Raised) }
        },
        || Ok(failed),
    );
    assert_eq!(service.run(&raises), Outcome::Raised);
    let metrics = service.render_metrics();
    for (status, expected) in [("cancelled", 1.0), ("invalid", 1.0), ("error", 2.0), ("ok", 0.0)] {
        let sample = format!("gufo_asr_requests_total{{status=\"{status}\"}}");
        assert_eq!(count(&metrics, &sample), Some(expected), "{status}");
    }
}

#[test]
fn sessions_count_beyond_their_service() {
    let service = transcription(TranscriptionRunner::default());
    let (live, voice) =
        (service.open_session(SessionKind::Live), service.open_session(SessionKind::Voice));
    live.heard(8_000, 16_000);
    live.heard(8_000, 0);
    let metrics = service.render_metrics();
    assert_eq!(count(&metrics, "gufo_asr_live_sessions "), Some(1.0));
    assert_eq!(count(&metrics, "gufo_asr_voice_sessions "), Some(1.0));
    assert_eq!(count(&metrics, "gufo_asr_audio_seconds_total{kind=\"live\"}"), Some(0.5));
    drop(voice);
    assert_eq!(count(&service.render_metrics(), "gufo_asr_voice_sessions "), Some(0.0));
    drop(service);
    live.heard(1, 1);
}

#[test]
fn a_provider_has_limits_that_make_sense() {
    let ready = |limits| {
        let runner = TranscriptionRunner { name: Vec::new(), limits: Some(limits), model: None };
        transcription(runner).core.ready().is_ok()
    };
    assert!(ready(LIMITS));
    assert!(ready(Limits { input_sample_rate: 192_000, ..LIMITS }));
    assert!(ready(Limits { default_new_tokens: 7, maximum_new_tokens: 7, ..LIMITS }));
    for wrong in [
        Limits { maximum_audio_seconds: 0, ..LIMITS },
        Limits { default_new_tokens: 0, ..LIMITS },
        Limits { default_new_tokens: 2, ..LIMITS },
        Limits { maximum_new_tokens: 0, ..LIMITS },
        Limits { input_sample_rate: 7_999, ..LIMITS },
        Limits { input_sample_rate: 192_001, ..LIMITS },
    ] {
        assert!(!ready(wrong), "{wrong:?}");
    }
}

#[test]
fn an_unready_service_keeps_an_empty_reason() {
    let service = Transcription::new(names(&[]), TranscriptionRunner::default(), Err(Vec::new()));
    assert_eq!(service.core.ready(), Err(&b""[..]));
    assert!(service.core.names.primary.is_empty(), "no model, no name");
    assert!(service.core.serves(b"qwen3-asr"));
    let request = fake(never, || panic!("must not run"));
    assert_eq!(service.run(&request), Outcome::NotReady);
}

#[test]
fn a_speech_service_lists_its_voices_and_presets() {
    let list = |runner: SynthesisRunner| {
        let service = Synthesis::new(names(&[]), runner, Ok(()));
        assert_eq!(service.core.ready(), Ok(()));
        service.voices().to_vec()
    };
    let bytes = |names: &[&str]| names.iter().map(|name| name.as_bytes().to_vec()).collect();
    let presets: Presets = ["zoe", "ada"].map(|name| (name.into(), silence())).into();
    assert_eq!(list(voiced()), [b"voice-clone"]);
    assert_eq!(
        list(SynthesisRunner { presets: presets.clone(), ..voiced() }),
        [&b"ada"[..], b"voice-clone", b"zoe"]
    );
    let voices = bytes(&["zoe", "bob"]);
    assert_eq!(
        list(SynthesisRunner { presets, voices, ..voiced() }),
        [&b"ada"[..], b"bob", b"zoe"],
        "a preset may take a voice's name"
    );
    let mut plain = voiced();
    plain.conditioning.reference_audio = Mode::Unsupported;
    assert_eq!(list(plain), Vec::<Vec<u8>>::new());
}

#[test]
fn speech_must_come_at_the_announced_rate() {
    let service = Synthesis::new(names(&[]), voiced(), Ok(()));
    let run = |report| service.run(&fake(never, || Ok(report)));
    assert_eq!(run(REPORT), Outcome::Ok);
    assert_eq!(run(Report { sample_rate: 8_000, ..REPORT }), Outcome::InvalidResult);
    assert_eq!(run(Report { has_result: false, ..REPORT }), Outcome::InvalidResult);
    assert_eq!(run(Report { ok: false, sample_rate: 0, ..REPORT }), Outcome::Failed);
}

#[test]
fn text_streams_only_into_a_concurrent_runner() {
    for (concurrent, text_streaming) in [(false, false), (false, true), (true, false), (true, true)]
    {
        let runner = SynthesisRunner { concurrent, text_streaming, ..voiced() };
        let service = Synthesis::new(names(&[]), runner, Ok(()));
        assert_eq!(service.text_streaming(), concurrent && text_streaming);
    }
}

/// A directory of its own, removed when dropped.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("gufo-audio-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> Vec<u8> {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path.to_str().unwrap().into()
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn named<'a>(name: &'a str, value: &'a [u8]) -> Named<'a> {
    Named { name: name.as_bytes(), value }
}

#[test]
fn a_voice_reads_its_text_from_an_option_a_file_or_a_sidecar() {
    let folder = Folder::new("texts");
    let wav = folder.write("a.wav", b"RIFF");
    let bare = folder.write("bare.wav", b"");
    folder.write("a.txt", b"sidecar\r\n\n");
    let file = folder.write("said.txt", b"one\ntwo\n");
    let missing = folder.write("gone.txt", b"");
    std::fs::remove_file(folder.0.join("gone.txt")).unwrap();
    let specs = VoiceSpecs {
        voices: vec![
            named("sidecar", &wav),
            named("file", &wav),
            named("literal", &wav),
            named("missing", &wav),
            named("bare", &bare),
        ],
        texts: vec![named("file", &file), named("literal", b"said\n"), named("missing", &missing)],
        languages: vec![named("bare", b"it")],
    };
    let mut heard = Vec::new();
    specs
        .load(|voice| {
            heard.push((voice.name.to_vec(), voice.text.clone(), voice.language.to_vec()));
            assert_eq!(voice.wav.is_empty(), voice.name == b"bare");
            Ok(())
        })
        .unwrap();
    let expected: [(&str, &[u8], &str); 5] = [
        ("sidecar", b"sidecar", ""),
        ("file", b"one\ntwo", ""),
        ("literal", b"said\n", ""),
        ("missing", &missing, ""),
        ("bare", b"", "it"),
    ];
    let expected = expected
        .map(|(name, text, language)| (name.into(), text.to_vec(), language.as_bytes().to_vec()));
    assert_eq!(heard, expected);
}

#[test]
fn the_first_wrong_voice_option_is_named() {
    let folder = Folder::new("errors");
    let wav = folder.write("a.wav", b"");
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    let load = |specs: VoiceSpecs<'_>| {
        text(
            &specs
                .load(|voice| if voice.name == b"bad" { Err(b"why".into()) } else { Ok(()) })
                .unwrap_err(),
        )
    };
    let voices = |names: &[&'static str]| -> Vec<Named<'_>> {
        names.iter().map(|name| Named { name: name.as_bytes(), value: &wav }).collect()
    };
    assert_eq!(
        load(VoiceSpecs { voices: voices(&["a", "a", "bad"]), ..VoiceSpecs::default() }),
        "duplicate --voice name 'a'"
    );
    assert_eq!(
        load(VoiceSpecs { voices: voices(&["bad", "a", "a"]), ..VoiceSpecs::default() }),
        format!("{}: why", text(&wav))
    );
    assert_eq!(
        load(VoiceSpecs { voices: vec![named("a", b"/no/such.wav")], ..VoiceSpecs::default() }),
        "cannot open voice reference /no/such.wav"
    );
    let (texts, languages) = (vec![named("b", b"")], vec![named("c", b"")]);
    assert_eq!(
        load(VoiceSpecs { voices: voices(&["a"]), texts, languages: languages.clone() }),
        "--voice-text names unknown voice 'b'"
    );
    assert_eq!(
        load(VoiceSpecs { voices: voices(&["a"]), texts: Vec::new(), languages }),
        "--voice-lang names unknown voice 'c'"
    );
}

#[cfg(unix)]
#[test]
fn a_file_that_opens_but_does_not_read_is_an_error() {
    let folder = Folder::new("unreadable");
    let wav = folder.write("a.wav", b"");
    std::fs::create_dir(folder.0.join("a.txt")).unwrap();
    let directory = folder.0.to_str().unwrap().as_bytes();
    for (path, unread) in [(directory, folder.0.clone()), (&wav, folder.0.join("a.txt"))] {
        let specs = VoiceSpecs { voices: vec![named("a", path)], ..VoiceSpecs::default() };
        let error = specs.load(|_| panic!("must not be added")).unwrap_err();
        let expected = format!("cannot read {}: ", unread.display());
        assert!(error.starts_with(expected.as_bytes()), "{}", String::from_utf8_lossy(&error));
    }
}

/// Records what a launch asks for.
struct Host {
    speech: bool,
    log: RefCell<Vec<String>>,
    parses: bool,
    prepares: bool,
    check_only: bool,
    opens: Result<Vec<u8>, OpenFailure>,
    describes: bool,
    /// The file of the voice holds a recording.
    recorded: bool,
}

impl Host {
    fn say(&self, line: impl Into<String>) {
        self.log.borrow_mut().push(line.into());
    }
}

impl LaunchHost for Host {
    fn parse_provider_options(&self) -> bool {
        self.say("parse");
        self.parses
    }
    fn prepare_server(&self, subcommand: &str) -> bool {
        self.say(format!("prepare {subcommand}"));
        self.prepares
    }
    fn check_only(&self) -> bool {
        self.check_only
    }
    fn print_error(&self, line: &[u8]) {
        self.say(String::from_utf8_lossy(line));
    }
    fn load_started(&self, kind: &str, _: &[u8]) {
        self.say(format!("load {kind}"));
    }
    fn open_runner(&self, _: &[u8]) -> Result<Vec<u8>, OpenFailure> {
        self.say("open");
        self.opens.clone()
    }
    fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
        assert!(gpu_loaded);
        self.say(String::from_utf8_lossy(details));
    }
}

impl Launch for Host {
    fn transcription_runner(&self) -> Option<TranscriptionRunner> {
        assert!(!self.speech);
        self.describes.then(|| TranscriptionRunner {
            name: b"heard".into(),
            limits: Some(LIMITS),
            model: None,
        })
    }
    fn synthesis_runner(&self, presets: Presets) -> Option<SynthesisRunner> {
        assert!(self.speech);
        assert!(presets.keys().eq([b"a"]));
        self.describes.then(|| SynthesisRunner { sample_rate: 0, ..voiced() })
    }
}

fn host(speech: bool) -> Host {
    Host {
        speech,
        log: RefCell::default(),
        parses: true,
        prepares: true,
        check_only: false,
        opens: Ok(Vec::new()),
        describes: true,
        recorded: true,
    }
}

/// How a launch ended, and what it asked for, in order.
fn run(host: &Host, model: &[u8], context_tokens: usize) -> (Result<(), Exit>, Vec<String>) {
    let folder = Folder::new(&format!("launch-{:?}", thread::current().id()));
    let recording = encode_mono_float_wav(&[0.5; 240], 24_000).unwrap();
    let wav = folder.write("a.wav", if host.recorded { &recording } else { b"RIFF" });
    let config = LaunchConfig {
        speech: host.speech,
        model,
        served_model_names: names(&[]),
        context_tokens,
        voices: VoiceSpecs { voices: vec![named("a", &wav)], ..VoiceSpecs::default() },
    };
    let ended = launch(host, config).map(|started| {
        assert_eq!(matches!(started, Started::Synthesis(_)), host.speech);
    });
    (ended, host.log.take())
}

#[test]
fn a_transcription_launch_goes_step_by_step() {
    let start = host(false);
    assert_eq!(
        run(&start, b"m", 32),
        (
            Ok(()),
            ["parse", "prepare asr", "load asr", "open"]
                .into_iter()
                .map(String::from)
                .chain(["model=heard sessions=1 context_tokens=32".into()])
                .collect()
        )
    );
    assert_eq!(run(&Host { parses: false, ..host(false) }, b"m", 32).1, ["parse"]);
    let unprepared = run(&Host { prepares: false, ..host(false) }, b"", 0);
    assert_eq!(unprepared, (Err(Exit::USAGE), vec!["parse".into(), "prepare asr".into()]));
    let last = |host: Host, model: &[u8], context| {
        let (ended, mut log) = run(&host, model, context);
        (ended.unwrap_err(), log.pop().unwrap())
    };
    assert_eq!(
        last(host(false), b"", 0),
        (Exit::USAGE, "Error: --model <DIR> is required for asr server".into())
    );
    assert_eq!(
        last(host(false), b"m", 31),
        (Exit::USAGE, "Error: --context must be at least 32".into())
    );
    let check = Host { check_only: true, ..host(false) };
    assert_eq!(last(check, b"m", 32), (Exit::CHECKED, "prepare asr".into()));
    let refused = Host { opens: Err(OpenFailure::Refused(Vec::new())), ..host(false) };
    assert_eq!(
        last(refused, b"m", 32),
        (Exit::FAILED, "Error enabling Qwen3-ASR service: ".into())
    );
    let undescribed = Host { describes: false, ..host(false) };
    assert_eq!(last(undescribed, b"m", 32), (Exit::RETHROW, "open".into()));
}

#[test]
fn a_speech_launch_reads_its_voices_before_the_model() {
    let (ended, log) = run(&host(true), b"m", 1);
    assert_eq!(ended, Err(Exit::FAILED));
    assert_eq!(
        log,
        [
            "parse",
            "prepare tts",
            "load tts",
            "open",
            "Error enabling Qwen3-TTS service: invalid TTS output sample rate"
        ]
    );
    let check = Host { check_only: true, ..host(true) };
    assert_eq!(run(&check, b"m", 1).1, ["parse", "prepare tts"]);
    // A wrong recording ends the launch before the model loads.
    let garbled = run(&Host { recorded: false, ..host(true) }, b"m", 1);
    assert_eq!(garbled.0, Err(Exit::USAGE));
    assert_eq!(garbled.1.len(), 3, "{:?}", garbled.1);
    let error = garbled.1.last().unwrap();
    assert!(error.starts_with("Error: ") && error.contains("a.wav: "), "{error}");
    let threw = Host { opens: Err(OpenFailure::Threw(b"what".into())), ..host(true) };
    assert_eq!(run(&threw, b"m", 1).1.last().unwrap(), "Error loading Qwen3-TTS: what");
}

#[test]
fn a_resampled_tone_keeps_its_pitch_and_level() {
    let tone = |rate: u32, len: usize| -> Vec<f32> {
        let step = std::f64::consts::TAU * 440.0 / f64::from(rate);
        (0..len).map(|index| (step * index as f64).sin() as f32 * 0.5).collect()
    };
    for (from, to) in [(24_000, 16_000), (44_100, 16_000), (8_000, 48_000)] {
        let output = resample(tone(from, from as usize), from, to);
        assert_eq!(output.len(), to as usize);
        // The ends mirror the input, which bends a tone.
        for (index, (actual, expected)) in
            output.iter().zip(tone(to, to as usize)).enumerate().skip(200).take(to as usize - 400)
        {
            assert!((actual - expected).abs() < 0.002, "{from} to {to} at {index}");
        }
    }
    assert_eq!(resample(vec![0.25], 24_000, 16_000), [0.25]);
    assert_eq!(resample(vec![0.25, 0.5], 16_000, 16_000), [0.25, 0.5]);
    assert_eq!(resample(Vec::new(), 24_000, 16_000), Vec::<f32>::new());
}

#[test]
fn resampling_mirrors_both_ends() {
    let output = resample(vec![0.5, -0.25, 0.75, 0.0, -1.0, 0.25], 24_000, 16_000);
    let expected = [-0.17015386, 0.5475233, -0.17376901, -0.42413327];
    assert_eq!(output.len(), expected.len());
    for (actual, expected) in output.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-6, "{output:?}");
    }
}

#[test]
fn pcm16_keeps_every_value_a_float_can() {
    assert_eq!(pcm::decode(&[0, 0x80, 0xff, 0x7f, 1]), [-1.0, 32767.0 / 32768.0]);
    let encoded = pcm::encode(&[-2.0, -1.0, 0.0, 0.5, 1.0, 2.0]).unwrap();
    let values: Vec<i16> =
        encoded.as_chunks().0.iter().map(|&bytes| i16::from_le_bytes(bytes)).collect();
    assert_eq!(values, [-32767, -32767, 0, 16383, 32767, 32767]);
    assert_eq!(pcm::encode(&[0.0, f32::NAN]), Err(pcm::Refused::Invalid));
    assert_eq!(pcm::encode(&[f32::INFINITY]), Err(pcm::Refused::Invalid));
}

#[test]
fn speech_starts_and_stops_with_its_level() {
    const RATE: usize = 16_000;
    let loud = |ms: usize, level: f32| -> Vec<f32> {
        (0..RATE * ms / 1000).map(|i| if i % 2 == 0 { level } else { -level }).collect()
    };
    let stream = [loud(1000, 0.0), loud(400, 0.3), loud(1000, 0.0)].concat();
    let events = [
        Event { kind: EventKind::Started, sample: 16_000, offset: 16_000 },
        Event { kind: EventKind::Stopped { voiced_ms: 400 }, sample: 30_400, offset: 30_400 },
    ];
    assert_eq!(VoiceActivity::new(0.5, 500, RATE as u32).push(&stream), events);

    // The same stream in uneven pieces: offsets are then within a piece.
    let mut detector = VoiceActivity::new(0.5, 500, RATE as u32);
    let pieces: Vec<Event> = stream.chunks(777).flat_map(|piece| detector.push(piece)).collect();
    assert_eq!(
        pieces.iter().map(|event| (event.kind, event.sample)).collect::<Vec<_>>(),
        events.map(|event| (event.kind, event.sample))
    );
    assert!(pieces.iter().all(|event| event.offset <= 777) && !detector.speaking());

    // A reply's echo at -40 dBFS starts a turn only when nothing plays.
    let echo = [loud(1000, 0.0), loud(400, 0.01)].concat();
    for guarded in [false, true] {
        let mut detector = VoiceActivity::new(0.5, 500, RATE as u32);
        detector.guard(guarded);
        assert_eq!(detector.push(&echo).is_empty(), guarded);
        assert_eq!(detector.speaking(), !guarded);
    }
}

/// Faint noise for `seconds`, with a loud tone in it or not.
fn sound(seconds: f64, loud: bool) -> Vec<f32> {
    let mut state = 1u32;
    (0..(seconds * 24_000.0) as usize)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((state >> 8) as f32 / (1 << 24) as f32 - 0.5) * 0.002;
            noise + if loud { 0.3 * (0.11 * i as f32).sin() } else { 0.0 }
        })
        .collect()
}

#[test]
fn a_turn_starts_with_speech_and_ends_after_silence() {
    let mut detector = VoiceActivity::new(0.5, 300, 24_000);
    assert!(detector.push(&sound(1.0, false)).is_empty());
    let start = detector.push(&sound(0.5, true));
    assert_eq!(start.len(), 1);
    assert_eq!(start[0].kind, EventKind::Started);
    // The first voiced frame, within one frame of the tone's onset.
    assert!((24_000..=24_480).contains(&start[0].sample));
    assert!(detector.speaking());
    let stop = detector.push(&sound(0.5, false));
    assert_eq!(stop.len(), 1);
    assert!(matches!(stop[0].kind, EventKind::Stopped { voiced_ms } if voiced_ms >= 400));
    assert!((43_200..=43_680).contains(&stop[0].sample));
    assert!(!detector.speaking());
    // An 80 ms click starts nothing; 140 ms of speech is too little for a turn.
    assert!(detector.push(&[sound(0.08, true), sound(0.5, false)].concat()).is_empty());
    let burst = detector.push(&[sound(0.14, true), sound(0.5, false)].concat());
    assert_eq!(burst.len(), 2);
    assert!(matches!(burst[1].kind,
        EventKind::Stopped { voiced_ms } if voiced_ms < MINIMUM_SPEECH_MS));
    // While the reply plays, quiet speech (its echo) starts no turn; loud
    // speech does.
    detector.guard(true);
    let quiet: Vec<f32> = (0..12_000).map(|i| 0.01 * (0.11 * i as f32).sin()).collect();
    assert!(detector.push(&quiet).is_empty());
    assert_eq!(detector.push(&sound(0.3, true)).len(), 1);
}

#[test]
fn steady_loud_noise_is_no_speech() {
    let mut detector = VoiceActivity::new(0.5, 500, 24_000);
    let late: Vec<Event> = (0..20)
        .flat_map(|_| detector.push(&sound(0.25, true)))
        .filter(|event| event.kind == EventKind::Started && event.sample > 4 * 24_000)
        .collect();
    assert!(late.is_empty(), "{late:?}");
}
