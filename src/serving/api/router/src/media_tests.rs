//! The media routes on a real service, with a stand-in for the model.

use crate::app::{Call, answer_call};
use crate::ffi::{GufoApiCancel, GufoApiHost};
use crate::host::Host;
use crate::reply::Answer;
use crate::tests::{refuse_each, table};
use gufo_ffi::testing::pause_refusal;
use gufo_media_service::ffi::{
    GUFO_MEDIA_AUDIO_GENERATION, GUFO_MEDIA_FRAME_POSTPROCESS, GUFO_MEDIA_OBJECT_GENERATION,
    GUFO_MEDIA_OPENED, GUFO_MEDIA_STRING, GufoMediaAudio, GufoMediaAudioRequest,
    GufoMediaAudioResult, GufoMediaControl, GufoMediaFacts, GufoMediaFrame, GufoMediaHost,
    GufoMediaImage, GufoMediaModel, GufoMediaModelFn, GufoMediaObjectRequest,
    GufoMediaObjectResult, GufoMediaOption, GufoMediaProgram, GufoMediaRefuseFn, GufoMediaSamples,
    GufoMediaScheduled, GufoMediaServiceOptions, GufoMediaWork, gufo_media_service_free,
    gufo_media_service_new,
};
use gufo_media_service::{GufoMediaService, Status};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use http::HeaderMap;
use std::ffi::{c_int, c_void};
use std::io::Read;
use std::path::PathBuf;
use std::ptr::{NonNull, null, null_mut};
use std::time::Duration;

const CONTENT: &[u8] = b"the content of a job";
/// `GufoMediaStatus`.
const OK: c_int = 0;
const FAILED: c_int = 1;

fn text_of(text: &'static str) -> GufoServeBytes {
    GufoServeBytes::new(text.as_bytes())
}

/// The model of each capability; `context` points to it.
#[allow(unsafe_code)]
unsafe extern "C" fn open_model(
    context: *mut c_void,
    opened: GufoMediaModelFn,
    out: *mut c_void,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    let formats = [text_of("glb")];
    let factors = [2, 4];
    let options = [GufoMediaOption {
        name: text_of("text"),
        kind: GUFO_MEDIA_STRING,
        boolean: false,
        integer: 0,
        number: 0.0,
        text: text_of(""),
    }];
    let facts = GufoMediaFacts {
        // SAFETY: `Media::new` passes the capability.
        capability: unsafe { *context.cast::<u32>() },
        model_id: text_of("m"),
        description: text_of("{}"),
        prompt: 1,
        image: 1,
        video: 1,
        reference_audio: 1,
        seed: true,
        steps: true,
        guidance: true,
        formats: formats.as_ptr(),
        formats_len: formats.len(),
        options: options.as_ptr(),
        options_len: options.len(),
        interpolate: true,
        factors: factors.as_ptr(),
        factors_len: factors.len(),
        max_width: 100,
        max_height: 100,
        max_times: 1,
        sample_rate: 1000,
        channels: 1,
        plan_only: true,
        score_output: true,
        exact_duration: false,
        video_fps: 0.0,
        video_max_width: 0,
        video_max_height: 0,
    };
    let model = GufoMediaModel {
        context: null_mut(),
        device_lost,
        decode_image,
        image_free,
        decode_audio,
        audio_free,
        audio_new,
        frames_new,
        object_new,
        work_free,
        frame,
        end_video,
        set_duration,
        generate_audio,
        prepare,
        upscale,
        advance,
        interpolate,
        schedule,
        generate_object,
    };
    // SAFETY: both structs are valid for the call.
    unsafe { opened(out, &raw const facts, &raw const model) };
    GUFO_MEDIA_OPENED
}

extern "C" fn select_provider(_: *mut c_void, _: GufoServeWriteFn, _: *mut c_void) -> c_int {
    GUFO_MEDIA_OPENED
}

extern "C" fn lock_root(_: GufoServeBytes, _: GufoServeWriteFn, _: *mut c_void) -> *mut c_void {
    NonNull::<u8>::dangling().as_ptr().cast()
}

extern "C" fn unlock_root(_: *mut c_void) {}

extern "C" fn log(_: bool, _: GufoServeBytes) {}

/// There is no FFmpeg.
extern "C" fn run_program(
    _: *const GufoMediaProgram,
    _: *mut i32,
    _: GufoServeWriteFn,
    _: *mut c_void,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    FAILED
}

extern "C" fn device_lost(_: *mut c_void) -> bool {
    false
}

#[allow(unsafe_code)]
unsafe extern "C" fn decode_image(
    data: GufoServeBytes,
    width: *mut i32,
    height: *mut i32,
    set_error: GufoServeWriteFn,
    out: *mut c_void,
) -> *mut GufoMediaImage {
    // SAFETY: the caller passes its bytes, both sides and its callback.
    unsafe {
        if data.get() == Some(b"bad") {
            let long = [b'y'; 5_000];
            set_error(out, long.as_ptr(), long.len());
            return null_mut();
        }
        (*width, *height) = (8, 8);
    }
    NonNull::dangling().as_ptr()
}

extern "C" fn image_free(_: *mut GufoMediaImage) {}

extern "C" fn decode_audio(
    _: GufoServeBytes,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> *mut GufoMediaAudio {
    NonNull::dangling().as_ptr()
}

extern "C" fn audio_free(_: *mut GufoMediaAudio) {}

/// Refuses a prompt `refuse` with a long message.
#[allow(unsafe_code)]
unsafe extern "C" fn audio_new(
    _: *mut c_void,
    request: *const GufoMediaAudioRequest,
    refuse: GufoMediaRefuseFn,
    out: *mut c_void,
) -> *mut GufoMediaWork {
    // SAFETY: the caller passes a valid request and its callback.
    unsafe {
        if (*request).prompt.get() == Some(b"refuse") {
            let long = [b'y'; 5_000];
            let code = text_of("from_the_model");
            refuse(out, 400, text_of("prompt"), GufoServeBytes::new(&long), code);
            return null_mut();
        }
    }
    NonNull::dangling().as_ptr()
}

extern "C" fn frames_new(
    _: *mut c_void,
    _: *const GufoMediaImage,
    _: *const GufoMediaOption,
    _: usize,
    _: GufoMediaRefuseFn,
    _: *mut c_void,
) -> *mut GufoMediaWork {
    NonNull::dangling().as_ptr()
}

extern "C" fn object_new(
    _: *mut c_void,
    _: *const GufoMediaObjectRequest,
    _: GufoMediaRefuseFn,
    _: *mut c_void,
) -> *mut GufoMediaWork {
    NonNull::dangling().as_ptr()
}

extern "C" fn work_free(_: *mut GufoMediaWork) {}

extern "C" fn frame(_: *mut GufoMediaWork, _: i32, _: i32) -> *mut u8 {
    null_mut()
}

extern "C" fn end_video(
    _: *mut GufoMediaWork,
    _: f64,
    _: usize,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    FAILED
}

extern "C" fn set_duration(
    _: *mut GufoMediaWork,
    _: f64,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    FAILED
}

#[allow(unsafe_code)]
unsafe extern "C" fn generate_audio(
    _: *mut GufoMediaWork,
    _: *const GufoMediaControl,
    result: *mut GufoMediaAudioResult,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    static SAMPLES: [f32; 4] = [0.0; 4];
    let samples = GufoMediaSamples {
        data: SAMPLES.as_ptr(),
        count: SAMPLES.len(),
        sample_rate: 1000,
        channels: 1,
    };
    let empty = GufoServeBytes::EMPTY;
    // SAFETY: the caller passes a result to fill.
    unsafe {
        *result = GufoMediaAudioResult {
            samples,
            score: empty,
            score_format: empty,
            truncated: false,
            has_seed: false,
            seed: 0,
            telemetry: empty,
        };
    }
    OK
}

extern "C" fn prepare(
    _: *mut GufoMediaWork,
    _: i32,
    _: i32,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    OK
}

#[allow(unsafe_code)]
unsafe extern "C" fn upscale(
    _: *mut GufoMediaWork,
    factor: i32,
    _: *const GufoMediaControl,
    output: *mut GufoMediaFrame,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    // The PNG encoder aborts when it gets no memory.
    pause_refusal(true);
    static PIXELS: [u8; 4 * 32 * 32] = [7; 4 * 32 * 32];
    let side = 8 * factor;
    let bytes = 4 * side.unsigned_abs() as usize * side.unsigned_abs() as usize;
    // SAFETY: the caller passes a frame to fill.
    unsafe {
        *output = GufoMediaFrame {
            width: side,
            height: side,
            rgba: GufoServeBytes::new(&PIXELS[..bytes]),
        };
    }
    OK
}

extern "C" fn advance(_: *mut GufoMediaWork) {}

extern "C" fn interpolate(
    _: *mut GufoMediaWork,
    _: *const f32,
    _: usize,
    _: *const GufoMediaControl,
    _: *mut *const GufoMediaFrame,
    _: *mut usize,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    FAILED
}

extern "C" fn schedule(
    _: *mut GufoMediaWork,
    _: u64,
    _: f64,
    _: f64,
    _: *mut *const GufoMediaScheduled,
    _: *mut usize,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    FAILED
}

#[allow(unsafe_code)]
unsafe extern "C" fn generate_object(
    _: *mut GufoMediaWork,
    control: *const GufoMediaControl,
    result: *mut GufoMediaObjectResult,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> c_int {
    // SAFETY: the caller passes its control and a result to fill.
    unsafe {
        ((*control).progress)((*control).job, text_of("mesh"), 1, 2);
        *result = GufoMediaObjectResult {
            data: GufoServeBytes::new(CONTENT),
            has_seed: false,
            seed: 0,
            telemetry: GufoServeBytes::EMPTY,
        };
    }
    OK
}

struct Media {
    service: *mut GufoMediaService,
    root: PathBuf,
}

#[allow(unsafe_code)]
impl Media {
    fn new(name: &str, mut capability: u32) -> Self {
        let root = std::env::temp_dir().join(format!("gufo-media-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let host = GufoMediaHost {
            context: (&raw mut capability).cast(),
            select_provider,
            open_model,
            lock_root,
            unlock_root,
            log,
            run_program,
        };
        let options = GufoMediaServiceOptions {
            root: GufoServeBytes::new(root.to_str().unwrap().as_bytes()),
            queue_capacity: 1_000,
            ttl_seconds: 3600,
            names: null(),
            names_len: 0,
            default_name: text_of(""),
            max_frames: 100,
            max_frame_pixels: 1 << 20,
            max_total_pixels: 1 << 20,
        };
        // SAFETY: both structs are valid, and the callbacks are static; only
        // `open_model` reads the context, during this call.
        let service = unsafe {
            gufo_media_service_new(&raw const host, &raw const options, Some(ignore), null_mut())
        };
        assert!(!service.is_null());
        Self { service, root }
    }

    fn host(&self) -> Host {
        let host = GufoApiHost { media: self.service, ..table(null_mut()) };
        // SAFETY: the callbacks are static, and the service outlives the host.
        unsafe { Host::new(&host) }.unwrap()
    }

    fn finish(&self, id: &str) {
        // SAFETY: the service lives as long as `self`.
        let service = unsafe { &*self.service };
        let job = service.wait(id.as_bytes(), Duration::from_secs(60), || false).unwrap();
        assert_eq!(job.record().status, Status::Completed);
    }
}

impl Drop for Media {
    fn drop(&mut self) {
        // SAFETY: the service is freed once.
        #[allow(unsafe_code)]
        unsafe {
            gufo_media_service_free(self.service);
        }
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

extern "C" fn ignore(_: *mut c_void, _: *const u8, _: usize) {}

fn answer(host: &Host, method: &str, path: &str, headers: &HeaderMap, body: &str) -> Answer {
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    let body = body.as_bytes();
    let call = Call { id: "", method, path, query: "", client: "", headers, body, cancel };
    answer_call(host, &call).unwrap().unwrap().whole()
}

fn text(answer: &Answer) -> &str {
    std::str::from_utf8(&answer.body).unwrap()
}

#[test]
fn a_download_outlives_its_job() {
    let media = Media::new("download", GUFO_MEDIA_OBJECT_GENERATION);
    let host = media.host();
    let digits = "0123456789abcdef01234567";
    let mut headers = HeaderMap::new();
    headers.insert("content-type", "application/json".parse().unwrap());
    headers.insert("x-gufo-job-id", digits.parse().unwrap());
    let jobs = "/v1/3d/generations";
    let made = answer(&host, "POST", jobs, &headers, r#"{"prompt":"a"}"#);
    assert_eq!(made.status, 202, "{}", text(&made));
    let id = &format!("object_{digits}");
    media.finish(id);
    let path = &format!("{jobs}/{id}");
    let get = |path: &str| answer(&host, "GET", path, &HeaderMap::new(), "");
    let job = get(path);
    // The members of its kind come before those every job has.
    let fields = r#""gufo":{"format":"glb","phase":"completed","completed":1,"total":2,"files":["content"]}"#;
    assert!(text(&job).contains(fields), "{}", text(&job));
    let mut download = get(&format!("{path}/content"));
    assert!(media.root.join(id).exists());
    let deleted = answer(&host, "DELETE", path, &HeaderMap::new(), "");
    assert_eq!(deleted.status, 200);
    // On Windows a handle that does not share delete access would keep it.
    assert!(!media.root.join(id).exists());
    let mut content = Vec::new();
    download.file.take().unwrap().read_to_end(&mut content).unwrap();
    assert_eq!(content, CONTENT);
    assert_eq!(get(path).status, 404);
}

#[test]
fn the_model_checks_a_request_before_its_job_id() {
    let media = Media::new("suffix", GUFO_MEDIA_AUDIO_GENERATION);
    let host = media.host();
    let mut headers = HeaderMap::new();
    headers.insert("content-type", "application/json".parse().unwrap());
    headers.insert("x-gufo-job-id", "short".parse().unwrap());
    let post = |body| answer(&host, "POST", "/v1/audio/music", &headers, body);
    let refused = post(r#"{"prompt":"refuse"}"#);
    assert!(text(&refused).contains("from_the_model"), "{}", text(&refused));
    let refused = post(r#"{"prompt":"a"}"#);
    assert_eq!(refused.status, 400);
    assert!(text(&refused).contains(r#""param":"X-Gufo-Job-ID""#), "{}", text(&refused));
}

fn part(name: &str, file: bool, content: &str) -> String {
    let file = if file { "; filename=\"f\"" } else { "" };
    format!("--x\r\nContent-Disposition: form-data; name=\"{name}\"{file}\r\n\r\n{content}\r\n")
}

#[test]
fn a_refused_allocation_raises_in_the_media_routes() {
    let models = [
        Media::new("memory-audio", GUFO_MEDIA_AUDIO_GENERATION),
        Media::new("memory-frames", GUFO_MEDIA_FRAME_POSTPROCESS),
        Media::new("memory-objects", GUFO_MEDIA_OBJECT_GENERATION),
    ];
    let [audio, frames, objects] = models.each_ref().map(Media::host);
    let long = "y".repeat(5_000);
    let data = format!("data:image/png;base64,{}", "AAAA".repeat(1_500));
    let bad = "data:image/png;base64,YmFk";
    let form = part("prompt", false, &long)
        + &part("image", true, &long)
        + &part("video", true, &long)
        + &part("gufo", false, &format!(r#"{{"text":"{long}"}}"#))
        + "--x--\r\n";
    let twice = part(&long, false, "1") + &part(&long, false, "1") + "--x--\r\n";
    let music = "/v1/audio/music";
    let object = "/v1/3d/generations";
    let image = "/v1/images/upscale";
    let mut refusals = 0;
    for (host, path, body, status) in [
        (
            &audio,
            music,
            format!(r#"{{"prompt":"{long}","lyrics":"{long}","score":"{long}"}}"#),
            202,
        ),
        (&audio, music, format!(r#"{{"image":"{data}","reference_audio":"{data}"}}"#), 202),
        (&audio, music, form, 202),
        (&audio, music, twice, 400),
        (&audio, music, r#"{"prompt":"refuse"}"#.to_owned(), 400),
        (&audio, music, format!(r#"{{"image":"{bad}"}}"#), 400),
        (&audio, music, format!(r#"{{"{long}":1}}"#), 400),
        (&audio, music, format!(r#"{{"model":"{long}"}}"#), 404),
        (&audio, music, format!(r#"{{"gufo":{{"{long}":1}}}}"#), 400),
        (&audio, music, format!(r#"{{"gufo":{{"text":"{long}"}}}}"#), 202),
        (&audio, music, format!(r#"{{"prompt":"{long}"#), 400),
        (&frames, image, format!(r#"{{"image":"{data}"}}"#), 200),
        (&frames, "/v1/videos/upscale", format!(r#"{{"video":"{data}"}}"#), 202),
        (&frames, "/v1/videos/interpolate", format!(r#"{{"video":"{data}","fps":30}}"#), 202),
        (&objects, object, format!(r#"{{"image":"{data}","prompt":"{long}"}}"#), 202),
        (&objects, object, format!(r#"{{"response_format":"{long}"}}"#), 400),
    ] {
        refusals += refuse_each(host, path, &body, status);
    }
    assert!(refusals > 30, "{refusals}");
}
