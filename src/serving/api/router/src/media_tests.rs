//! The media routes on a real job store, with a stand-in for the model.

use crate::app::{Call, answer_call};
use crate::ffi::{
    GUFO_API_AUDIO_GENERATION, GUFO_API_FRAME_POSTPROCESS, GUFO_API_OBJECT_GENERATION,
    GUFO_API_OPTION_STRING, GufoApiAudioJob, GufoApiCancel, GufoApiHost, GufoApiMediaAudio,
    GufoApiMediaCreatedFn, GufoApiMediaFacts, GufoApiMediaFactsFn, GufoApiMediaImage,
    GufoApiMediaJobRequest, GufoApiMediaOption, GufoApiMediaPngFn, GufoApiMediaRefuseFn,
    GufoApiMediaRunner, GufoApiObjectJob,
};
use crate::host::{Host, bytes, view};
use crate::reply::Answer;
use crate::tests::{NO_MEDIA, refuse_each, table};
use gufo_http_server::GufoHttpSliceView;
use gufo_media_service::{
    GufoMediaJobRequest, GufoMediaJobResult, GufoMediaJobRun, GufoMediaJobs, GufoMediaJobsHost,
    GufoMediaJobsOptions, gufo_media_jobs_create, gufo_media_jobs_free, gufo_media_jobs_new,
};
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use http::HeaderMap;
use std::ffi::c_void;
use std::io::Read;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::time::Duration;

const CONTENT: &[u8] = b"the content of a job";

extern "C" fn now(_: *mut c_void) -> i64 {
    1
}

#[allow(unsafe_code)]
unsafe extern "C" fn run(
    _: *mut c_void,
    _: *mut c_void,
    run: *const GufoMediaJobRun,
    _: GufoServeWriteFn,
    _: *mut c_void,
) -> bool {
    // SAFETY: the store passes a valid run, whose directory lives as long.
    unsafe {
        let run = &*run;
        let directory = String::from_utf8(run.directory.get().unwrap().to_vec()).unwrap();
        std::fs::write(PathBuf::from(directory).join("content"), CONTENT).unwrap();
        let (name, kind) = (GufoServeBytes::new(b"content"), GufoServeBytes::new(b"video/mp4"));
        run.publish.unwrap()(run.job, name, kind);
    }
    true
}

extern "C" fn release(_: *mut c_void, _: *mut c_void) {}

extern "C" fn log(_: *mut c_void, _: bool, _: GufoServeBytes) {}

#[allow(unsafe_code)]
unsafe extern "C" fn metadata(
    _: *mut c_void,
    _: *mut c_void,
    write: GufoServeWriteFn,
    out: *mut c_void,
) -> bool {
    let text = br#"{"format":"glb","phase":"replaced"}"#;
    // SAFETY: the store's callback and its context.
    unsafe {
        write(out, text.as_ptr(), text.len());
    }
    true
}

struct Store {
    jobs: *mut GufoMediaJobs,
    root: PathBuf,
}

#[allow(unsafe_code)]
impl Store {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("gufo-media-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let host = GufoMediaJobsHost {
            context: std::ptr::null_mut(),
            now: Some(now),
            run: Some(run),
            release: Some(release),
            log: Some(log),
            metadata: Some(metadata),
        };
        let options = GufoMediaJobsOptions {
            root: GufoServeBytes::new(root.to_str().unwrap().as_bytes()),
            queue_capacity: 4,
            ttl_seconds: 3600,
        };
        // SAFETY: both structs are valid, and the callbacks are static.
        let jobs = unsafe { gufo_media_jobs_new(&raw const options, &raw const host) };
        assert!(!jobs.is_null());
        Self { jobs, root }
    }

    /// A finished job of the family `kind`.
    fn finished(&self, id: &str, kind: &str) {
        let request = GufoMediaJobRequest {
            id: GufoServeBytes::new(id.as_bytes()),
            kind: GufoServeBytes::new(kind.as_bytes()),
            model: GufoServeBytes::new(b"m"),
            payload: std::ptr::null_mut(),
            stage_context: std::ptr::null_mut(),
            stage: None,
        };
        let null = std::ptr::null_mut();
        // SAFETY: the store and the request are valid.
        let (made, job) = unsafe {
            let write = Some(ignore as GufoServeWriteFn);
            let request = &raw const request;
            let made = gufo_media_jobs_create(self.jobs, request, None, null, write, null);
            (made, (*self.jobs).wait(id.as_bytes(), Duration::from_secs(60), || false))
        };
        assert_eq!(made, GufoMediaJobResult::Ok);
        assert_eq!(job.unwrap().record().status.name(), b"completed");
    }

    fn host(&self, capability: u32) -> Host {
        let host = GufoApiHost {
            media: GufoApiMediaRunner {
                context: NonNull::<u8>::dangling().as_ptr().cast(),
                jobs: self.jobs,
                capability,
                facts: Some(facts),
                serves: Some(serves),
                decode_image: Some(decode_image),
                image_free: Some(image_free),
                decode_audio: Some(decode_audio),
                audio_free: Some(audio_free),
                create_audio: Some(create_audio),
                create_upscale: Some(create_upscale),
                create_interpolate: Some(create_interpolate),
                create_object: Some(create_object),
                upscale: Some(upscale),
            },
            ..table(std::ptr::null_mut())
        };
        // SAFETY: the callbacks are static, and the store outlives the host.
        unsafe { Host::new(&host) }.unwrap()
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // SAFETY: the store is freed once.
        #[allow(unsafe_code)]
        unsafe {
            gufo_media_jobs_free(self.jobs);
        }
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

extern "C" fn ignore(_: *mut c_void, _: *const u8, _: usize) {}

extern "C" fn facts(
    _: *mut c_void,
    pass: GufoApiMediaFactsFn,
    _: GufoApiMediaRefuseFn,
    out: *mut c_void,
) {
    let formats = [view(b"abc")];
    let factors = [2, 4];
    let options = [GufoApiMediaOption {
        name: view(b"text"),
        kind: GUFO_API_OPTION_STRING,
        boolean: false,
        integer: 0,
        number: 0.0,
        text: view(b""),
    }];
    let facts = GufoApiMediaFacts {
        model: view(b"m"),
        prompt: 1,
        image: 1,
        video: 1,
        reference_audio: 1,
        seed: true,
        steps: true,
        guidance: true,
        interpolate: true,
        formats: formats.as_ptr(),
        formats_len: formats.len(),
        factors: factors.as_ptr(),
        factors_len: factors.len(),
        max_width: 100,
        max_height: 100,
        options: options.as_ptr(),
        options_len: options.len(),
    };
    pass(out, &raw const facts);
}

extern "C" fn serves(_: *mut c_void, model: GufoHttpSliceView) -> bool {
    bytes(&model) == b"m"
}

#[allow(unsafe_code)]
unsafe extern "C" fn decode_image(
    data: GufoHttpSliceView,
    width: *mut i32,
    height: *mut i32,
    refuse: GufoApiMediaRefuseFn,
    out: *mut c_void,
) -> *mut GufoApiMediaImage {
    if bytes(&data) == b"bad" {
        let long = [b'y'; 5_000];
        refuse(out, 400, view(b""), view(&long), view(b"invalid_request"));
        return std::ptr::null_mut();
    }
    // SAFETY: the caller passes both sides.
    unsafe {
        (*width, *height) = (8, 8);
    }
    NonNull::dangling().as_ptr()
}

extern "C" fn image_free(_: *mut GufoApiMediaImage) {}

extern "C" fn decode_audio(
    _: GufoHttpSliceView,
    _: GufoApiMediaRefuseFn,
    _: *mut c_void,
) -> *mut GufoApiMediaAudio {
    NonNull::dangling().as_ptr()
}

extern "C" fn audio_free(_: *mut GufoApiMediaAudio) {}

/// Queues nothing; refuses a prompt `refuse` with a long message.
fn create(
    prompt: &[u8],
    request: *const GufoApiMediaJobRequest,
    created: GufoApiMediaCreatedFn,
    refuse: GufoApiMediaRefuseFn,
    out: *mut c_void,
) {
    if prompt == b"refuse" {
        let long = [b'y'; 5_000];
        return refuse(out, 400, view(b"prompt"), view(&long), view(b"from_the_model"));
    }
    // SAFETY: the caller passes a valid request.
    #[allow(unsafe_code)]
    let check_only = unsafe { (*request).check_only };
    if !check_only {
        created(out, view(b"job_1"), 1, view(b"{\"a\":1}"));
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn create_audio(
    _: *mut c_void,
    request: *const GufoApiMediaJobRequest,
    job: *const GufoApiAudioJob,
    created: GufoApiMediaCreatedFn,
    refuse: GufoApiMediaRefuseFn,
    out: *mut c_void,
) {
    // SAFETY: the caller passes a valid job.
    create(bytes(unsafe { &(*job).prompt }), request, created, refuse, out);
}

extern "C" fn create_upscale(
    _: *mut c_void,
    request: *const GufoApiMediaJobRequest,
    _: i32,
    created: GufoApiMediaCreatedFn,
    refuse: GufoApiMediaRefuseFn,
    out: *mut c_void,
) {
    create(b"", request, created, refuse, out);
}

extern "C" fn create_interpolate(
    _: *mut c_void,
    request: *const GufoApiMediaJobRequest,
    _: *const f64,
    _: *const f64,
    created: GufoApiMediaCreatedFn,
    refuse: GufoApiMediaRefuseFn,
    out: *mut c_void,
) {
    create(b"", request, created, refuse, out);
}

#[allow(unsafe_code)]
unsafe extern "C" fn create_object(
    _: *mut c_void,
    request: *const GufoApiMediaJobRequest,
    job: *const GufoApiObjectJob,
    created: GufoApiMediaCreatedFn,
    refuse: GufoApiMediaRefuseFn,
    out: *mut c_void,
) {
    // SAFETY: the caller passes a valid job.
    create(bytes(unsafe { &(*job).prompt }), request, created, refuse, out);
}

extern "C" fn upscale(
    _: *mut c_void,
    _: *const GufoApiMediaImage,
    factor: i32,
    _: *const GufoApiMediaOption,
    _: usize,
    _: GufoApiCancel,
    png: GufoApiMediaPngFn,
    _: GufoApiMediaRefuseFn,
    out: *mut c_void,
) {
    png(out, 8 * factor, 8 * factor, view(&[7; 5_000]));
}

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
    let store = Store::new("download");
    let host = store.host(GUFO_API_OBJECT_GENERATION);
    store.finished("object_1", "object");
    let get = |path| answer(&host, "GET", path, &HeaderMap::new(), "");
    let job = get("/v1/3d/generations/object_1");
    // The members every job has replace those of its kind, in place.
    let fields = r#""gufo":{"format":"glb","phase":"completed","completed":0,"total":0,"files":["content"]}"#;
    assert!(text(&job).contains(fields), "{}", text(&job));
    let mut download = get("/v1/3d/generations/object_1/content");
    assert!(store.root.join("object_1").exists());
    let deleted = answer(&host, "DELETE", "/v1/3d/generations/object_1", &HeaderMap::new(), "");
    assert_eq!(deleted.status, 200);
    // On Windows a handle that does not share delete access would keep it.
    assert!(!store.root.join("object_1").exists());
    let mut content = Vec::new();
    download.file.take().unwrap().read_to_end(&mut content).unwrap();
    assert_eq!(content, CONTENT);
    assert_eq!(get("/v1/3d/generations/object_1").status, 404);
}

#[test]
fn the_model_checks_a_request_before_its_job_id() {
    let store = Store::new("suffix");
    let host = store.host(GUFO_API_AUDIO_GENERATION);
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

#[test]
fn a_store_that_did_not_start_is_not_ready() {
    let table = GufoApiHost {
        media: GufoApiMediaRunner {
            context: NonNull::<u8>::dangling().as_ptr().cast(),
            ..NO_MEDIA
        },
        ..table(std::ptr::null_mut())
    };
    // SAFETY: the callbacks are static.
    #[allow(unsafe_code)]
    let host = unsafe { Host::new(&table) }.unwrap();
    let refused = answer(&host, "GET", "/v1/audio/music/a", &HeaderMap::new(), "");
    assert_eq!(refused.status, 503);
    assert!(text(&refused).contains("media service is not ready"));
    assert!(text(&refused).contains("media_service_unavailable"));
}

fn part(name: &str, file: bool, content: &str) -> String {
    let file = if file { "; filename=\"f\"" } else { "" };
    format!("--x\r\nContent-Disposition: form-data; name=\"{name}\"{file}\r\n\r\n{content}\r\n")
}

#[test]
fn a_refused_allocation_raises_in_the_media_routes() {
    let store = Store::new("memory");
    let audio = store.host(GUFO_API_AUDIO_GENERATION);
    let frames = store.host(GUFO_API_FRAME_POSTPROCESS);
    let objects = store.host(GUFO_API_OBJECT_GENERATION);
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
