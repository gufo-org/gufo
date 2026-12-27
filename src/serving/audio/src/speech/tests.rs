//! What reaches the model, against a model that only listens.

use super::*;
use crate::synthesis::{SynthesisRunner, Variant};
use crate::voices::Presets;
use gufo_audio_model::{GufoAudioModelFailure, GufoAudioModelOut, GufoTtsModel, REFUSED, THREW};
use gufo_serve_host::ServedNames;
use std::sync::Arc;

const RATE: u32 = 24_000;
const DEFAULTS: GufoTtsSampling = GufoTtsSampling {
    max_new_tokens: 3_000,
    sample: true,
    predictor_sample: true,
    seed: 42,
    top_k: 50,
    predictor_top_k: 40,
    temperature: 0.9,
    top_p: 1.0,
    predictor_temperature: 0.8,
    predictor_top_p: 0.7,
    repetition_penalty: 1.05,
};

/// One request as the model got it.
#[derive(Debug, Clone, PartialEq)]
struct Asked {
    text: String,
    speaker: String,
    language: String,
    instruct: String,
    samples: Vec<f32>,
    rate: u32,
    channels: u32,
    reference_text: String,
    speaker_embedding_only: bool,
    sampling: GufoTtsSampling,
    streamed: bool,
    /// The text that came while it spoke.
    live: Option<String>,
}

/// The model's side: what it was asked, and how it ends.
struct Model {
    asked: Mutex<Vec<Asked>>,
    /// The rate it answers with, or its failure.
    answer: Result<u32, (u32, &'static str)>,
    taking: Duration,
    sample: f32,
}

#[allow(unsafe_code)]
unsafe extern "C" fn take_text(text: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: `text` is the `String` of `speak`, and the caller lends `data`.
    let (text, data) = unsafe { (&mut *text.cast::<String>(), input(data, len).unwrap()) };
    text.push_str(std::str::from_utf8(data).unwrap());
}

#[allow(unsafe_code)]
unsafe extern "C" fn speak(
    context: *mut c_void,
    request: *const GufoTtsInput,
    events: *const GufoSpeechEvents,
    out: *const GufoAudioModelOut,
) -> bool {
    // SAFETY: the test keeps its model, and the caller lends the rest.
    let (model, request, events, out) =
        unsafe { (&*context.cast::<Model>(), &*request, &*events, &*out) };
    // SAFETY: as above.
    let text = |text: GufoServeBytes| unsafe { String::from_utf8(text.get().unwrap().to_vec()) };
    let live = events.next_text.map(|next| {
        let mut live = String::new();
        // SAFETY: as above; `take_text` gets the text it takes.
        while unsafe { next(events.call, 1, take_text, (&raw mut live).cast()) }
            == GufoAudioInput::Text
        {}
        live
    });
    model.asked.lock().unwrap().push(Asked {
        text: text(request.text).unwrap(),
        speaker: text(request.speaker).unwrap(),
        language: text(request.language).unwrap(),
        instruct: text(request.instruct).unwrap(),
        // SAFETY: as above.
        samples: unsafe { input(request.reference_samples, request.reference_sample_count) }
            .unwrap()
            .to_vec(),
        rate: request.reference_sample_rate,
        channels: request.reference_channels,
        reference_text: text(request.reference_text).unwrap(),
        speaker_embedding_only: request.speaker_embedding_only,
        sampling: request.sampling,
        streamed: events.on_audio.is_some(),
        live,
    });
    std::thread::sleep(model.taking);
    match model.answer {
        Ok(sample_rate) => {
            let samples = [model.sample; 24];
            let mut count = samples.len();
            if let Some(on_audio) = events.on_audio {
                // SAFETY: as above.
                unsafe { on_audio(events.call, samples.as_ptr(), samples.len()) };
                // A streaming runner's result has no samples.
                count = 0;
            }
            let audio = GufoSpeechAudio {
                samples: samples.as_ptr(),
                sample_count: count,
                sample_rate,
                codec_steps: 7,
            };
            // SAFETY: as above.
            unsafe { (events.on_result)(events.call, &raw const audio) };
            true
        }
        Err((kind, message)) => {
            let message = GufoServeBytes::new(message.as_bytes());
            // SAFETY: as above.
            unsafe { (out.failed)(out.out, &GufoAudioModelFailure { kind, message }) };
            false
        }
    }
}

fn model(answer: Result<u32, (u32, &'static str)>) -> Model {
    Model { asked: Mutex::default(), answer, taking: Duration::ZERO, sample: 0.5 }
}

/// The table of `model`, which the caller keeps longer than the service.
#[allow(unsafe_code)]
fn table(model: &Model) -> TtsModel {
    let table = GufoTtsModel {
        context: (&raw const *model).cast_mut().cast(),
        free: None,
        name: GufoServeBytes::EMPTY,
        backend: GufoServeBytes::new(b"fake"),
        sample_rate: RATE,
        variant: 0,
        unconditioned: false,
        require_voice: false,
        reference_presets: true,
        reference_audio: 1,
        instructions: 1,
        default_voice: GufoServeBytes::EMPTY,
        voices: std::ptr::null(),
        voice_count: 0,
        concurrent: true,
        text_streaming: true,
        defaults: DEFAULTS,
        speak: Some(speak),
    };
    // SAFETY: the texts are static and `speak` takes a `Model`.
    unsafe { TtsModel::new(table) }
}

/// A cloning model with the presets "it", which knows its text and language,
/// and "bare", which knows neither.
fn service(model: Option<TtsModel>) -> Synthesis {
    service_in(model, true)
}

fn service_in(model: Option<TtsModel>, concurrent: bool) -> Synthesis {
    let preset = |sample, text: &str, language: &str| {
        Arc::new(Preset {
            audio: Audio { sample_rate: 16_000, channels: 2, samples: vec![sample; 4] },
            text: text.into(),
            language: language.into(),
            speaker_embedding_only: text.is_empty(),
        })
    };
    let runner = SynthesisRunner {
        name: b"tts".to_vec(),
        sample_rate: RATE,
        variant: Variant::Base,
        conditioning: crate::synthesis::Conditioning {
            unconditioned: false,
            require_voice: false,
            default_voice: b"clone".to_vec(),
            reference_audio: Mode::Optional,
            reference_presets: true,
            instructions: Mode::Optional,
        },
        voices: vec![b"clone".to_vec()],
        presets: Presets::from([
            (b"it".to_vec(), preset(0.25, "ciao", "italian")),
            (b"bare".to_vec(), preset(0.75, "", "")),
        ]),
        concurrent,
        text_streaming: true,
        model: model.map(Arc::new),
    };
    Synthesis::new(ServedNames::new(std::iter::empty()), runner, Ok(()))
}

/// A body with a recording of two samples.
fn clone_body(members: &str) -> String {
    let file = wav(&[0.0, 0.5], 8_000).unwrap();
    let mut text = vec![0; gufo_base64::encoded_len(file.len()).unwrap()];
    gufo_base64::encode(&file, &mut text);
    let audio = String::from_utf8(text).unwrap();
    format!(r#"{{"model":"tts","input":"hi","reference_audio":"{audio}"{members}}}"#)
}

fn whole_for(speech: &Speech<'_>, cancelled: bool) -> Result<Spoken, Fault> {
    let flight = speech.admit();
    let spoken = speech.whole(&flight, &|| cancelled);
    flight.delivered(spoken.is_ok());
    spoken
}

fn stream_for(speech: &Speech<'_>) -> Result<Streamed, Fault> {
    let flight = speech.admit();
    let streamed = speech.stream(&flight, &|| false, &mut |_| true);
    flight.delivered(streamed.is_ok());
    streamed
}

fn live_for(speech: &Speech<'_>, listener: &dyn Listener) -> Result<(), Fault> {
    let flight = speech.admit();
    let spoken = speech.run_live(&flight, listener);
    flight.delivered(spoken.is_ok());
    spoken
}

fn preset_body(voice: &str, members: &str) -> String {
    format!(r#"{{"model":"tts","input":"hi","voice":"{voice}"{members}}}"#)
}

/// What the model is asked for `body`.
fn asked(body: &str) -> Asked {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let speech = Speaker::of(&service).unwrap().read(body.as_bytes()).unwrap();
    let spoken = whole_for(&speech, false).unwrap();
    assert_eq!((spoken.codec_steps, spoken.audio_ms, spoken.wav.len()), (7, 1, 44 + 48));
    model.asked.lock().unwrap().pop().unwrap()
}

fn fault(body: &str) -> Fault {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let read = Speaker::of(&service).unwrap().read(body.as_bytes());
    assert!(model.asked.lock().unwrap().is_empty());
    read.err().unwrap()
}

#[test]
fn the_language_is_the_requests_then_the_presets_then_english() {
    let language = |body: &str| asked(body).language;
    assert_eq!(language(&preset_body("it", r#","language":"german""#)), "german");
    assert_eq!(language(&preset_body("it", "")), "italian");
    assert_eq!(language(&preset_body("it", r#","language":"""#)), "italian");
    assert_eq!(language(&preset_body("bare", "")), "english");
    assert_eq!(language(&clone_body(r#","reference_text":"t""#)), "english");
    assert_eq!(language(&clone_body(r#","reference_text":"t","language":"french""#)), "french");
}

#[test]
fn a_reference_is_the_presets_or_the_bodys() {
    let parts = |asked: Asked| {
        let Asked { samples, rate, channels, reference_text, speaker_embedding_only, .. } = asked;
        (samples, rate, channels, reference_text, speaker_embedding_only)
    };
    let it = parts(asked(&preset_body("it", "")));
    assert_eq!(it, (vec![0.25; 4], 16_000, 2, "ciao".into(), false));
    let bare = parts(asked(&preset_body("bare", "")));
    assert_eq!(bare, (vec![0.75; 4], 16_000, 2, String::new(), true));
    let (samples, rate, channels, text, embedding) =
        parts(asked(&clone_body(r#","reference_text":"hello""#)));
    assert_eq!((rate, channels, text.as_str(), embedding), (8_000, 1, "hello", false));
    assert_eq!(samples.len(), 2);
    assert!(samples[0] == 0.0 && (samples[1] - 0.5).abs() < 1e-3, "{samples:?}");
    let alone = clone_body(r#","voice_clone_mode":"speaker_embedding_only""#);
    let (.., text, embedding) = parts(asked(&alone));
    assert_eq!((text.as_str(), embedding), ("", true));
}

#[test]
fn a_refused_reference_says_why() {
    let refused = |code, message: &str| Fault::Rejected {
        status: 400,
        code,
        message: message.as_bytes().to_vec(),
    };
    let body = |audio: &str| {
        format!(
            r#"{{"model":"tts","input":"hi","reference_audio":"{audio}","reference_text":"t"}}"#
        )
    };
    let code = "invalid_reference_audio";
    assert_eq!(fault(&body("AAA")), refused(code, "reference audio base64 is invalid"));
    assert_eq!(fault(&body("AAAA")), refused(code, "reference audio must be a RIFF WAV"));
    let message = "ICL voice cloning requires non-empty 'reference_text'";
    assert_eq!(fault(&clone_body("")), refused("missing_reference_text", message));
    let message = "voice 'it' is a preset that already supplies reference audio";
    let both = preset_body("it", r#","reference_text":"t""#);
    assert_eq!(fault(&both), refused("unsupported_field", message));
}

#[test]
fn the_model_gets_the_whole_request() {
    let plain = asked(&preset_body("it", ""));
    let expected = Asked {
        text: "hi".into(),
        speaker: "it".into(),
        language: "italian".into(),
        instruct: String::new(),
        samples: vec![0.25; 4],
        rate: 16_000,
        channels: 2,
        reference_text: "ciao".into(),
        speaker_embedding_only: false,
        sampling: DEFAULTS,
        streamed: false,
        live: None,
    };
    assert_eq!(plain, expected);
    // Every setting has a value of its own, so none can take another's place.
    let set = asked(&preset_body(
        "it",
        r#","instructions":"calm","max_new_tokens":11,"seed":12,"greedy":true,
        "subtalker_dosample":true,"top_k":13,"subtalker_top_k":14,"temperature":1.5,"top_p":0.5,
        "subtalker_temperature":2.5,"subtalker_top_p":0.25,"repetition_penalty":3.5"#,
    ));
    let sampling = GufoTtsSampling {
        max_new_tokens: 11,
        sample: false,
        predictor_sample: true,
        seed: 12,
        top_k: 13,
        predictor_top_k: 14,
        temperature: 1.5,
        top_p: 0.5,
        predictor_temperature: 2.5,
        predictor_top_p: 0.25,
        repetition_penalty: 3.5,
    };
    assert_eq!(set, Asked { instruct: "calm".into(), sampling, ..expected });
}

/// Hands over one text, then ends.
struct Typist(Mutex<Option<String>>);

impl Listener for Typist {
    fn cancelled(&self) -> bool {
        false
    }
    fn next_text(&self, _: Duration) -> Input {
        self.0.lock().unwrap().take().map_or(Input::End, Input::Text)
    }
}

#[test]
fn a_live_request_takes_its_text_from_the_listener_alone() {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let speech = Speaker::of(&service).unwrap().read_live(preset_body("it", "").as_bytes());
    live_for(&speech.unwrap(), &Typist(Mutex::new(Some("later".into())))).unwrap();
    let asked = model.asked.lock().unwrap().pop().unwrap();
    assert_eq!((asked.text.as_str(), asked.live.as_deref()), ("", Some("later")));
    assert!(asked.streamed);
}

#[test]
fn a_failure_keeps_its_kind() {
    let end = |answer| {
        let model = model(answer);
        let service = service(Some(table(&model)));
        let speech = Speaker::of(&service).unwrap().read(preset_body("it", "").as_bytes());
        whole_for(&speech.unwrap(), false).map(drop)
    };
    let failed = |code, message: &str| Err(Fault::Failed { code, message: message.into() });
    assert_eq!(end(Ok(16_000)), failed("invalid_audio", WRONG_RATE));
    assert_eq!(end(Err((REFUSED, "busy"))), failed("generation_failed", "busy"));
    assert_eq!(end(Err((THREW, "device lost"))), Err(Fault::Threw("device lost".into())));
    assert_eq!(end(Err((3, ""))), Err(Fault::Raised));
}

#[test]
fn a_service_without_a_model_does_not_speak() {
    assert!(Speaker::of(&service(None)).is_none());
}

fn sample(service: &Synthesis, name: &str) -> Option<f64> {
    let metrics = service.render_metrics();
    let line = metrics.lines().find(|line| line.strip_prefix(name).is_some())?;
    line.rsplit(' ').next()?.parse().ok()
}

fn outcomes(service: &Synthesis) -> [Option<f64>; 3] {
    ["ok", "error", "cancelled"]
        .map(|status| sample(service, &format!("gufo_tts_requests_total{{status=\"{status}\"}}")))
}

#[test]
fn a_request_counts_once_by_its_outcome() {
    let end = |answer, cancelled: bool| {
        let model = model(answer);
        let service = service(Some(table(&model)));
        let speech = Speaker::of(&service).unwrap().read(preset_body("it", "").as_bytes());
        let _ = whole_for(&speech.unwrap(), cancelled);
        service
    };
    let service = end(Ok(RATE), false);
    assert_eq!(outcomes(&service), [Some(1.0), Some(0.0), Some(0.0)]);
    assert_eq!(sample(&service, "gufo_tts_input_characters_total "), Some(2.0));
    assert_eq!(sample(&service, "gufo_tts_audio_seconds_total "), Some(0.001));
    assert_eq!(sample(&service, "gufo_tts_real_time_factor_count "), Some(1.0));
    assert_eq!(sample(&service, "gufo_tts_request_seconds_count "), Some(1.0));
    assert_eq!(sample(&service, "gufo_tts_requests_in_flight "), Some(0.0));
    let service = end(Err((REFUSED, "busy")), false);
    assert_eq!(outcomes(&service), [Some(0.0), Some(1.0), Some(0.0)]);
    let service = end(Ok(16_000), false);
    assert_eq!(outcomes(&service), [Some(0.0), Some(1.0), Some(0.0)]);
    let service = end(Err((REFUSED, "gone")), true);
    assert_eq!(outcomes(&service), [Some(0.0), Some(0.0), Some(1.0)]);
    assert_eq!(sample(&service, "gufo_tts_input_characters_total "), Some(0.0));
    assert_eq!(sample(&service, "gufo_tts_audio_seconds_total "), Some(0.0));
    assert_eq!(sample(&service, "gufo_tts_real_time_factor_count "), Some(0.0));
}

struct Probe<'a> {
    service: &'a Synthesis,
    seen: Mutex<Option<String>>,
}

impl Listener for Probe<'_> {
    fn cancelled(&self) -> bool {
        false
    }
    fn on_audio(&self, _: &[f32]) -> bool {
        *self.seen.lock().unwrap() = Some(self.service.render_metrics());
        true
    }
}

#[test]
fn a_request_in_flight_is_counted_until_it_ends() {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let speech = Speaker::of(&service).unwrap().read(preset_body("it", "").as_bytes()).unwrap();
    let probe = Probe { service: &service, seen: Mutex::default() };
    speech.run(&speech.admit(), &probe, true).unwrap();
    let during = probe.seen.lock().unwrap().take().unwrap();
    assert!(during.contains("gufo_tts_requests_in_flight 1\n"), "{during}");
    assert_eq!(sample(&service, "gufo_tts_requests_in_flight "), Some(0.0));
    assert_eq!(sample(&service, "gufo_tts_time_to_first_audio_seconds_count "), Some(1.0));
}

#[test]
fn only_a_streamed_request_has_a_first_audio() {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let speaker = Speaker::of(&service).unwrap();
    whole_for(&speaker.read(preset_body("it", "").as_bytes()).unwrap(), false).unwrap();
    assert_eq!(sample(&service, "gufo_tts_time_to_first_audio_seconds_count "), Some(0.0));
    let body = preset_body("it", r#","response_format":"pcm""#);
    stream_for(&speaker.read(body.as_bytes()).unwrap()).unwrap();
    assert_eq!(sample(&service, "gufo_tts_time_to_first_audio_seconds_count "), Some(1.0));
    assert_eq!(sample(&service, "gufo_tts_requests_total{status=\"ok\"} "), Some(2.0));
    assert_eq!(sample(&service, "gufo_tts_audio_seconds_total "), Some(0.002));
    assert_eq!(sample(&service, "gufo_tts_real_time_factor_count "), Some(2.0));
}

#[test]
fn text_that_arrives_while_speaking_counts_and_has_no_real_time_factor() {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let speech = Speaker::of(&service).unwrap().read_live(preset_body("it", "").as_bytes());
    live_for(&speech.unwrap(), &Typist(Mutex::new(Some("héllo".into())))).unwrap();
    assert_eq!(sample(&service, "gufo_tts_input_characters_total "), Some(5.0));
    assert_eq!(sample(&service, "gufo_tts_audio_seconds_total "), Some(0.001));
    assert_eq!(sample(&service, "gufo_tts_real_time_factor_count "), Some(0.0));
}

#[test]
fn a_request_behind_another_waits_in_the_queue_and_a_concurrent_runner_has_none() {
    const TAKING: Duration = Duration::from_millis(200);
    let run = |concurrent| {
        let mut slow = model(Ok(RATE));
        slow.taking = TAKING;
        let service = service_in(Some(table(&slow)), concurrent);
        let speaker = Speaker::of(&service).unwrap();
        let speak = || {
            let body = preset_body("it", "");
            whole_for(&speaker.read(body.as_bytes()).unwrap(), false).unwrap();
        };
        std::thread::scope(|threads| {
            threads.spawn(speak);
            while slow.asked.lock().unwrap().is_empty() {
                std::thread::yield_now();
            }
            speak();
        });
        service
    };
    let queued = run(false);
    assert_eq!(sample(&queued, "gufo_tts_queue_seconds_count "), Some(2.0));
    assert!(sample(&queued, "gufo_tts_queue_seconds_sum ").unwrap() >= TAKING.as_secs_f64() / 2.0);
    assert_eq!(sample(&run(true), "gufo_tts_queue_seconds_count "), Some(0.0));
}

#[test]
fn a_reply_is_in_flight_and_uncounted_until_its_client_has_all_of_it() {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let speech = Speaker::of(&service).unwrap().read(preset_body("it", "").as_bytes()).unwrap();
    let flight = speech.admit();
    let delivery = flight.clone();
    speech.whole(&flight, &|| false).unwrap();
    drop(flight);
    assert_eq!(sample(&service, "gufo_tts_requests_in_flight "), Some(1.0));
    assert_eq!(outcomes(&service), [Some(0.0), Some(0.0), Some(0.0)]);
    delivery.delivered(true);
    assert_eq!(sample(&service, "gufo_tts_requests_in_flight "), Some(1.0));
    drop(delivery);
    assert_eq!(sample(&service, "gufo_tts_requests_in_flight "), Some(0.0));
    assert_eq!(outcomes(&service), [Some(1.0), Some(0.0), Some(0.0)]);
    assert_eq!(sample(&service, "gufo_tts_audio_seconds_total "), Some(0.001));
}

#[test]
fn a_reply_that_did_not_reach_its_client_is_not_counted_ok() {
    let outcome = |deliver: &dyn Fn(&Flight)| {
        let model = model(Ok(RATE));
        let service = service(Some(table(&model)));
        let speech = Speaker::of(&service).unwrap().read(preset_body("it", "").as_bytes());
        let speech = speech.unwrap();
        let flight = speech.admit();
        speech.whole(&flight, &|| false).unwrap();
        deliver(&flight);
        drop(flight);
        assert_eq!(sample(&service, "gufo_tts_requests_in_flight "), Some(0.0));
        assert_eq!(sample(&service, "gufo_tts_audio_seconds_total "), Some(0.0));
        outcomes(&service)
    };
    assert_eq!(outcome(&|flight| flight.delivered(false)), [Some(0.0), Some(0.0), Some(1.0)]);
    assert_eq!(outcome(&|_| {}), [Some(0.0), Some(1.0), Some(0.0)]);
    assert_eq!(
        outcome(&|flight| {
            flight.failed();
            flight.delivered(true);
        }),
        [Some(0.0), Some(1.0), Some(0.0)]
    );
}

#[test]
fn audio_that_cannot_be_encoded_is_an_error_after_the_model_succeeded() {
    let model = Model { sample: f32::NAN, ..model(Ok(RATE)) };
    let service = service(Some(table(&model)));
    let speaker = Speaker::of(&service).unwrap();
    let speech = speaker.read(preset_body("it", "").as_bytes()).unwrap();
    assert!(whole_for(&speech, false).is_err());
    assert_eq!(outcomes(&service), [Some(0.0), Some(1.0), Some(0.0)]);
    let body = preset_body("it", r#","response_format":"pcm""#);
    let speech = speaker.read(body.as_bytes()).unwrap();
    let flight = speech.admit();
    speech.stream(&flight, &|| false, &mut |_| true).unwrap();
    flight.delivered(true);
    drop(flight);
    assert_eq!(outcomes(&service), [Some(0.0), Some(2.0), Some(0.0)]);
}

#[test]
fn a_stream_the_client_left_counts_as_cancelled() {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let body = preset_body("it", r#","response_format":"pcm""#);
    let speech = Speaker::of(&service).unwrap().read(body.as_bytes()).unwrap();
    let flight = speech.admit();
    speech.stream(&flight, &|| false, &mut |_| false).unwrap();
    flight.delivered(true);
    drop(flight);
    assert_eq!(outcomes(&service), [Some(0.0), Some(0.0), Some(1.0)]);
}

#[test]
fn a_stream_whose_end_event_is_not_sent_counts_as_cancelled() {
    let model = model(Ok(RATE));
    let service = service(Some(table(&model)));
    let body = preset_body("it", r#","response_format":"pcm","stream_format":"sse""#);
    let speech = Speaker::of(&service).unwrap().read(body.as_bytes()).unwrap();
    let flight = speech.admit();
    let mut sent = 0;
    speech
        .stream(&flight, &|| false, &mut |piece| {
            sent += 1;
            !piece.starts_with(b"event: speech.audio.done")
        })
        .unwrap();
    assert_eq!(sent, 2, "one audio event and the end event");
    flight.delivered(true);
    drop(flight);
    assert_eq!(outcomes(&service), [Some(0.0), Some(0.0), Some(1.0)]);
}
