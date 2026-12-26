//! The speech route with a model that speaks silence. The C++ tests cover the
//! replies.

use crate::ffi::GufoApiCancel;
use crate::host::Host;
use crate::tests::{refuse_each, table};
use gufo_audio::speech::Fault;
use gufo_audio::{
    Conditioning, GufoAudioService, Mode, Presets, Started, Synthesis, SynthesisRunner, Variant,
};
use gufo_audio_model::{
    GufoAudioModelFailure, GufoAudioModelOut, GufoSpeechAudio, GufoSpeechEvents, GufoTtsInput,
    GufoTtsModel, GufoTtsSampling, REFUSED, TtsModel,
};
use gufo_ffi::testing::refuse_nth;
use gufo_serve_host::{GufoServeBytes, ServedNames};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const RATE: u32 = 24_000;
static AUDIO: [f32; 2_000] = [0.25; 2_000];
/// Models that the service has not freed.
static OPEN: AtomicUsize = AtomicUsize::new(0);
/// The model fails after its audio.
static FAILS: AtomicBool = AtomicBool::new(false);
/// The tests share the model's switches.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

extern "C" fn free(_: *mut c_void) {
    OPEN.fetch_sub(1, Ordering::SeqCst);
}

/// Speaks in two pieces, or once as a whole.
#[allow(unsafe_code)]
unsafe extern "C" fn speak(
    _: *mut c_void,
    _: *const GufoTtsInput,
    events: *const GufoSpeechEvents,
    out: *const GufoAudioModelOut,
) -> bool {
    // SAFETY: the route lends both for the call.
    let (events, out) = unsafe { (&*events, &*out) };
    let failed = || {
        let failure = GufoAudioModelFailure { kind: REFUSED, message: GufoServeBytes::EMPTY };
        // SAFETY: as above.
        unsafe { (out.failed)(out.out, &raw const failure) };
        false
    };
    if let Some(on_audio) = events.on_audio {
        for half in AUDIO.chunks(1_000) {
            // SAFETY: as above, with samples that live on.
            if !unsafe { on_audio(events.call, half.as_ptr(), half.len()) } {
                return failed();
            }
        }
    }
    if FAILS.load(Ordering::SeqCst) {
        return failed();
    }
    let audio = GufoSpeechAudio {
        samples: AUDIO.as_ptr(),
        sample_count: if events.on_audio.is_some() { 0 } else { AUDIO.len() },
        sample_rate: RATE,
        codec_steps: 3,
    };
    // SAFETY: as above.
    unsafe { (events.on_result)(events.call, &raw const audio) };
    true
}

fn model() -> TtsModel {
    let table = GufoTtsModel {
        context: std::ptr::null_mut(),
        free: Some(free),
        name: GufoServeBytes::new(b"tts"),
        backend: GufoServeBytes::new(b"fake"),
        sample_rate: RATE,
        variant: 2,
        unconditioned: true,
        require_voice: false,
        reference_presets: false,
        reference_audio: 1,
        instructions: 1,
        default_voice: GufoServeBytes::EMPTY,
        voices: std::ptr::null(),
        voice_count: 0,
        concurrent: true,
        text_streaming: false,
        defaults: GufoTtsSampling {
            max_new_tokens: 3_000,
            temperature: 1.0,
            top_p: 1.0,
            predictor_temperature: 1.0,
            predictor_top_p: 1.0,
            repetition_penalty: 1.0,
            ..GufoTtsSampling::default()
        },
        speak: Some(speak),
    };
    OPEN.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the texts are static, and the functions take any context.
    #[allow(unsafe_code)]
    unsafe {
        TtsModel::new(table)
    }
}

fn service() -> GufoAudioService {
    let runner = SynthesisRunner {
        name: b"tts".to_vec(),
        sample_rate: RATE,
        variant: Variant::CustomVoice,
        conditioning: Conditioning {
            unconditioned: true,
            require_voice: false,
            default_voice: Vec::new(),
            reference_audio: Mode::Optional,
            reference_presets: false,
            instructions: Mode::Optional,
        },
        voices: vec![b"ada".to_vec()],
        presets: Presets::new(),
        concurrent: true,
        text_streaming: false,
        model: Some(Arc::new(model())),
    };
    let names = ServedNames::new(std::iter::empty());
    GufoAudioService::new(Started::Synthesis(Synthesis::new(names, runner, Ok(()))))
}

fn with_host<R>(test: impl FnOnce(&Host) -> R) -> R {
    let service = service();
    let mut table = table(std::ptr::null_mut());
    table.speech = &raw const service;
    // SAFETY: the table's callbacks are functions, and the service outlives
    // the host.
    #[allow(unsafe_code)]
    let result = test(&unsafe { Host::new(&table) }.unwrap());
    drop(service);
    assert_eq!(OPEN.load(Ordering::SeqCst), 0, "a request kept the model");
    result
}

#[test]
fn a_refused_allocation_raises() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    let long = "y".repeat(20_000);
    with_host(|host| {
        for (body, status) in [
            (format!(r#"{{"model":"tts","input":"hi","instructions":"{long}"}}"#), 200),
            (format!(r#"{{"model":"tts","input":"hi","voice":"{long}"}}"#), 400),
            (format!(r#"{{"model":"{long}","input":"hi"}}"#), 400),
        ] {
            assert!(refuse_each(host, "/v1/audio/speech", &body, status) > 0);
        }
        stream_without_memory(host);
    });
}

/// A client that has left before the model fails gets no error event.
#[test]
fn a_cancelled_stream_has_no_error_event() {
    let _one = ONE_AT_A_TIME.lock().unwrap();
    with_host(|host| {
        let body = br#"{"model":"tts","input":"hi","response_format":"pcm","stream_format":"sse"}"#;
        for (leaves, code, told) in [(true, "cancelled", false), (false, "generation_failed", true)]
        {
            let speech = host.speech().unwrap().read(body).unwrap();
            let left = AtomicBool::new(false);
            let mut events = Vec::new();
            FAILS.store(true, Ordering::SeqCst);
            let end =
                speech.stream(&speech.admit(), &|| left.load(Ordering::SeqCst), &mut |piece| {
                    events.push(String::from_utf8_lossy(piece).into_owned());
                    left.store(leaves && events.len() == 2, Ordering::SeqCst);
                    true
                });
            FAILS.store(false, Ordering::SeqCst);
            let end = end.unwrap();
            assert_eq!((end.error, end.told), (Some(code), told));
            assert_eq!(events.len(), if told { 3 } else { 2 }, "{events:?}");
        }
    });
}

/// The base64 of 1,000 samples has 2,668 characters. A stream without memory for its audio ends early and raises.
fn stream_without_memory(host: &Host) {
    let speaker = host.speech().unwrap();
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    for (format, whole) in [("pcm", 4_000), ("pcm\",\"stream_format\":\"sse", 5_336)] {
        let body = format!(r#"{{"model":"tts","input":"hi","response_format":"{format}"}}"#);
        let speak = |nth| {
            let speech = speaker.read(body.as_bytes()).unwrap();
            let mut sent = 0;
            let (end, refused) = refuse_nth(nth, || {
                speech.stream(&speech.admit(), &|| cancel.is_cancelled(), &mut |piece| {
                    sent += piece.len();
                    true
                })
            });
            (end, refused, sent)
        };
        let (end, refused, sent) = speak(usize::MAX);
        let end = end.unwrap();
        assert_eq!((refused, end.error, end.audio_ms), (false, None, 83));
        assert!(sent >= whole, "{sent}");
        // The samples, and as events also their frame, of either piece.
        let blocks = if format == "pcm" { 2 } else { 4 };
        for nth in 1..=blocks {
            let (end, refused, less) = speak(nth);
            let Err(Fault::Threw(message)) = end else { panic!("{format} {nth}: no failure") };
            assert_eq!((refused, message.as_str()), (true, "std::bad_alloc"));
            assert!(less < sent, "{less}");
        }
    }
}
