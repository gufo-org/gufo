//! The video routes on a real job store, with a stand-in for the model: what
//! its callbacks may answer, and memory that is refused. The replies are
//! compared over sockets, with a recording, in http_video_replies_test.
#![allow(unsafe_code)]

use crate::app::{Call, answer_call};
use crate::ffi::{GufoApiCancel, GufoApiHost};
use crate::host::{Host, Raised};
use crate::reply::Answer;
use crate::tests::{refuse_each, table};
use crate::video::{byte_range, read_part};
use gufo_ffi::testing::{pause_refusal, refuse_nth};
use gufo_video_jobs::{
    Content, GufoVideoJobGeneration, GufoVideoJobLogLevel, GufoVideoJobs, GufoVideoJobsBytes,
    GufoVideoJobsBytesFn, GufoVideoJobsHost, GufoVideoJobsOptions, GufoVideoParametersFn,
    GufoVideoProvider, Status, gufo_video_jobs_free, gufo_video_jobs_new,
};
use gufo_video_parameters::{GufoVideoParameters, Parameters};
use http::{HeaderMap, HeaderValue};
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::fs;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::time::Duration;

const MOVIE: &[u8] = &[7; 5000];

/// What the stand-in counts, behind the store's context.
#[derive(Default)]
struct Counts {
    ids: AtomicUsize,
    /// Payloads made and not yet released.
    payloads: AtomicUsize,
}

unsafe extern "C" fn now(_: *mut c_void, now: *mut i64) -> bool {
    // SAFETY: the store passes a valid clock.
    unsafe { *now = 1000 };
    true
}

unsafe extern "C" fn new_id(
    context: *mut c_void,
    write: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> bool {
    // SAFETY: the context is the test's `Counts`; `write` takes these bytes.
    unsafe {
        let number = (*context.cast::<Counts>()).ids.fetch_add(1, SeqCst) + 1;
        let id = format!("video_{number:024}");
        write(out, id.as_ptr(), id.len());
    }
    true
}

unsafe extern "C" fn device_lost(_: *mut c_void) -> bool {
    false
}

unsafe extern "C" fn parameters_json(
    _: *mut c_void,
    _: *mut c_void,
    write: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> bool {
    // SAFETY: the store's writer and its context.
    unsafe { write(out, b"{}".as_ptr(), 2) };
    true
}

/// Refuses a file that starts with "bad"; the others have five seconds of sound.
unsafe extern "C" fn check_references(
    _: *mut c_void,
    _: *mut c_void,
    paths: *const GufoVideoJobsBytes,
    count: usize,
    seconds: Option<GufoVideoJobsBytesFn>,
    seconds_out: *mut c_void,
    message: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> c_int {
    // SAFETY: the store passes `count` paths.
    let paths = unsafe { gufo_ffi::input(paths, count) }.unwrap();
    for path in paths {
        let path = String::from_utf8(bytes(path).to_vec()).unwrap();
        if fs::read(path).unwrap().starts_with(b"bad") {
            say(message, out, b"a bad clip");
            return 0;
        }
    }
    if let Some(seconds) = seconds {
        say(seconds, seconds_out, b"5");
    }
    1
}

unsafe extern "C" fn generate(
    _: *mut c_void,
    _: *mut c_void,
    generation: *const GufoVideoJobGeneration,
    telemetry: GufoVideoJobsBytesFn,
    telemetry_out: *mut c_void,
    _: GufoVideoJobsBytesFn,
    _: *mut c_void,
) -> bool {
    // SAFETY: the store passes a valid generation and its writers.
    unsafe {
        let path = (*generation).output_path.get().unwrap().to_vec();
        std::fs::write(String::from_utf8(path).unwrap(), MOVIE).unwrap();
        telemetry(telemetry_out, b"{}".as_ptr(), 2);
    }
    true
}

unsafe extern "C" fn release(context: *mut c_void, _: *mut c_void) {
    // SAFETY: the context is the test's `Counts`.
    unsafe { (*context.cast::<Counts>()).payloads.fetch_sub(1, SeqCst) };
}

unsafe extern "C" fn log(_: *mut c_void, _: GufoVideoJobLogLevel, _: *const u8, _: usize, _: bool) {
}

fn say(sink: GufoVideoJobsBytesFn, out: *mut c_void, text: &[u8]) {
    // SAFETY: the service's writer and its context.
    unsafe { sink(out, text.as_ptr(), text.len()) };
}

fn bytes(lent: &GufoVideoJobsBytes) -> &[u8] {
    // SAFETY: the callbacks use what they are lent during the call only.
    unsafe { lent.get() }.unwrap()
}

/// What a preset whose name says so answers.
unsafe extern "C" fn preset(
    name: GufoVideoJobsBytes,
    pass: GufoVideoParametersFn,
    message: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> c_int {
    let mut parameters = Parameters {
        preset: b"exact-512".to_vec(),
        internal_width: 512,
        internal_height: 512,
        output_width: 512,
        output_height: 512,
        evaluations: 49,
        ..Parameters::default()
    };
    match bytes(&name) {
        b"throws" => {
            say(message, out, b"the provider threw");
            return -1;
        }
        b"silent" => return 1,
        b"null" => {
            // SAFETY: the route's visitor, which must bear a null.
            unsafe { pass(out, std::ptr::null()) };
            return 1;
        }
        b"long name" => parameters.preset = vec![b'x'; 257],
        b"many frames" => parameters.selected_frames = vec![0; 4097],
        b"largest" => {
            parameters.preset = vec![b'x'; 256];
            // The provider's own memory.
            pause_refusal(true);
            parameters.selected_frames = vec![0; 4096];
            pause_refusal(false);
        }
        b"exact" => {}
        b"turbo" => {
            parameters.preset = b"turbo-512".to_vec();
            parameters.evaluations = 6;
        }
        name => {
            say(message, out, name);
            return 0;
        }
    }
    let lent = parameters.lend();
    // SAFETY: the route's visitor and its context.
    unsafe { pass(out, &raw const lent) };
    1
}

unsafe extern "C" fn duration(
    seconds: GufoVideoJobsBytes,
    frames: *mut i32,
    message: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> c_int {
    match bytes(&seconds) {
        b"9" => {
            say(message, out, b"the clock threw");
            return -1;
        }
        b"5" => {}
        seconds => {
            say(message, out, seconds);
            return 0;
        }
    }
    // SAFETY: the route passes a valid count.
    unsafe { *frames = 124 };
    1
}

unsafe extern "C" fn validate(
    parameters: *const GufoVideoParameters,
    message: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> c_int {
    // SAFETY: the route passes valid parameters.
    let (frames, evaluations) = unsafe { ((*parameters).frames, (*parameters).evaluations) };
    match frames {
        _ if evaluations < 5 => {
            say(message, out, format!("{evaluations} steps").as_bytes());
            0
        }
        1 => {
            say(message, out, b"the check threw");
            -1
        }
        2 => {
            say(message, out, b"two frames");
            0
        }
        _ => 1,
    }
}

unsafe extern "C" fn read_image_url(
    url: GufoVideoJobsBytes,
    pass: GufoVideoJobsBytesFn,
    error: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> c_int {
    match bytes(&url) {
        b"data:throws" => {
            say(error, out, b"the reader threw");
            -1
        }
        b"data:none" => 0,
        b"data:big" => {
            say(pass, out, &[1; 5000]);
            1
        }
        _ => {
            say(pass, out, b"image");
            1
        }
    }
}

unsafe extern "C" fn is_image(bytes_: GufoVideoJobsBytes) -> bool {
    bytes(&bytes_) != b"no image"
}

thread_local! {
    /// The counts of the store this test made last.
    static COUNTS: Cell<*const Counts> = const { Cell::new(std::ptr::null()) };
}

unsafe extern "C" fn payload(
    prompt: GufoVideoJobsBytes,
    _: *const GufoVideoParameters,
    _: u64,
    error: GufoVideoJobsBytesFn,
    out: *mut c_void,
) -> *mut c_void {
    if bytes(&prompt) == b"no payload" {
        say(error, out, b"no payload");
        return std::ptr::null_mut();
    }
    // The store needs a few fixed blocks to keep an accepted job, whose prompt
    // is not "p" here. `refuse_nth` ends the pause.
    pause_refusal(bytes(&prompt) != b"p");
    // SAFETY: the test's store is alive.
    unsafe { (*COUNTS.get()).payloads.fetch_add(1, SeqCst) };
    NonNull::<u8>::dangling().as_ptr().cast()
}

const PROVIDER: GufoVideoProvider = GufoVideoProvider {
    preset: Some(preset),
    duration_frames: Some(duration),
    validate: Some(validate),
    read_image_url: Some(read_image_url),
    read_reference_url: Some(read_image_url),
    is_image: Some(is_image),
    payload: Some(payload),
};

struct Store {
    jobs: *mut GufoVideoJobs,
    counts: Box<Counts>,
    root: PathBuf,
}

impl Store {
    fn new(name: &str) -> Self {
        Self::with(name, PROVIDER, false)
    }

    fn with(name: &str, provider: GufoVideoProvider, loras: bool) -> Self {
        let root = std::env::temp_dir().join(format!("gufo-video-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let counts = Box::<Counts>::default();
        let host = GufoVideoJobsHost {
            context: (&raw const *counts).cast_mut().cast(),
            provider,
            now: Some(now),
            new_id: Some(new_id),
            parameters_json: Some(parameters_json),
            check_references: Some(check_references),
            generate: Some(generate),
            device_lost: Some(device_lost),
            release: Some(release),
            log: Some(log),
        };
        let options = GufoVideoJobsOptions {
            storage_root: gufo_ffi::Text::new(root.to_str().unwrap().as_bytes()),
            queue_capacity: 1000,
            artifact_ttl_seconds: 3600,
            aliases: std::ptr::null(),
            aliases_len: 0,
            loras,
        };
        // SAFETY: both structs are valid, the callbacks are static, and
        // `counts` outlives the store.
        let jobs = unsafe {
            gufo_video_jobs_new(&raw const options, &raw const host, None, std::ptr::null_mut())
        };
        assert!(!jobs.is_null());
        COUNTS.set(&raw const *counts);
        Self { jobs, counts, root }
    }

    /// Until every job is done.
    fn settle(&self) {
        for _ in 0..4000 {
            // SAFETY: the store lives as long as `self`.
            let last = self.counts.ids.load(SeqCst);
            let id = format!("video_{last:024}");
            // SAFETY: as above.
            let job = unsafe { &*self.jobs }.get(id.as_bytes());
            if job.is_err() || job.is_ok_and(|job| job.status == Status::Completed) {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("the jobs hang");
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // SAFETY: the store is freed once.
        unsafe { gufo_video_jobs_free(self.jobs) };
        assert_eq!(self.counts.payloads.load(SeqCst), 0, "payloads are released once");
        std::fs::remove_dir_all(&self.root).unwrap();
    }
}

fn host(video: *const GufoVideoJobs) -> Host {
    let host = GufoApiHost { video, ..table(std::ptr::null_mut()) };
    // SAFETY: the callbacks are static, and the tests keep the store.
    unsafe { Host::new(&host) }.unwrap()
}

/// The status and body, or 0 and the message raised.
fn ask(host: &Host, method: &str, path: &str, range: &'static str, body: &str) -> (u16, Vec<u8>) {
    let mut headers = HeaderMap::new();
    if body.starts_with("--x") {
        let form = HeaderValue::from_static("multipart/form-data; boundary=x");
        headers.insert("content-type", form);
    }
    if !range.is_empty() {
        headers.insert("range", HeaderValue::from_static(range));
    }
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    let (id, query, client, body) = ("", "", "", body.as_bytes());
    let call = Call { id, method, path, query, client, headers: &headers, body, cancel };
    match answer_call(host, &call).unwrap().map(crate::reply::Answered::whole) {
        Ok(Answer { status, body, .. }) => (status, body),
        Err(Raised(text)) => (0, text),
    }
}

fn post(host: &Host, members: &str) -> (u16, String) {
    let body = format!(r#"{{"model":"minimax-h3","prompt":"p",{members}}}"#);
    let (status, body) = ask(host, "POST", "/v1/videos", "", &body);
    (status, String::from_utf8(body).unwrap())
}

#[test]
fn what_the_model_answers() {
    let store = Store::new("answers");
    let server = host(store.jobs);
    let with = |members: &str| post(&server, &format!(r#""seconds":"5",{members}"#));
    let preset = |name: &str| with(&format!(r#""gufo":{{"preset":"{name}"}}"#));
    let raised = |text: &str| (0, text.to_owned());
    assert_eq!(preset("exact").0, 202);
    assert_eq!(preset("throws"), raised("the provider threw"));
    for name in ["silent", "null"] {
        assert_eq!(preset(name), raised("the video model gave no answer"));
    }
    for name in ["long name", "many frames"] {
        assert_eq!(preset(name), raised("the video preset is too large"));
    }
    // Read whole; the job store then refuses such a job.
    let (status, text) = preset("largest");
    assert!(status == 400 && text.contains("invalid_video_request"), "{text}");
    let (status, text) = preset("unknown");
    assert!(status == 400 && text.contains(r#""message":"unknown""#), "{text}");

    assert_eq!(post(&server, r#""seconds":9"#), raised("the clock threw"));
    assert!(post(&server, r#""seconds":"odd""#).1.contains(r#""message":"odd""#));
    assert_eq!(with(r#""gufo":{"frames":1}"#), raised("the check threw"));
    assert!(with(r#""gufo":{"frames":2}"#).1.contains(r#""message":"two frames""#));
    assert_eq!(with(r#""first_frame":"data:throws""#), raised("the reader threw"));
    assert!(with(r#""last_frame":"data:none""#).1.contains("'last_frame' could not be read"));
    assert_eq!(with(r#""first_frame":"data:big","last_frame":"data:x""#).0, 202);

    // References, from data URLs or a form's files.
    assert_eq!(with(r#""references":["data:x","data:big"],"gufo":{"aspect_ratio":"9:16"}"#).0, 202);
    assert_eq!(with(r#""references":["data:throws"]"#), raised("the reader threw"));
    for members in [r#""references":["data:x","data:none"]"#, r#""references":["data:x","file"]"#] {
        let (status, text) = with(members);
        assert_eq!(status, 400);
        assert!(text.contains("reference 2 must be a file upload or a base64 data URL"), "{text}");
        assert!(text.contains("invalid_references"), "{text}");
    }
    let form = |files: &[&str]| {
        let mut body = String::new();
        for (name, value) in [("model", "minimax-h3"), ("prompt", "p"), ("seconds", "5")] {
            body +=
                &format!("--x\r\nContent-Disposition: form-data; name={name}\r\n\r\n{value}\r\n");
        }
        for file in files {
            body += &format!(
                "--x\r\nContent-Disposition: form-data; name=references; filename=f\r\n\r\n\
                 {file}\r\n"
            );
        }
        let (status, body) = ask(&server, "POST", "/v1/videos", "", &(body + "--x--"));
        (status, String::from_utf8(body).unwrap())
    };
    assert_eq!(form(&["one", "two"]).0, 202);
    let (status, text) = form(&["one", "bad"]);
    assert!(status == 400 && text.contains("a bad clip") && text.contains("invalid_references"));
    assert!(form(&["one", ""]).1.contains("reference 2 must be"));

    // Without a length, the references give it.
    let (status, text) = post(&server, r#""references":["data:x"]"#);
    assert!(status == 202 && text.contains(r#""seconds":"5""#), "{text}");
    let (status, text) = post(&server, r#""references":["data:x"],"gufo":{"frames":124}"#);
    assert!(status == 400 && text.contains("must match the aligned 'seconds'"), "{text}");

    let body = r#"{"model":"minimax-h3","prompt":"no payload","seconds":5}"#;
    let reply = ask(&server, "POST", "/v1/videos", "", body);
    assert_eq!(reply, (0, b"no payload".to_vec()));
    store.settle();
}

#[test]
fn turbo_needs_a_lora() {
    let turbo = |server: &Host, members: &str| {
        let body = format!(r#"{{"model":"minimax-h3-turbo","prompt":"p","seconds":5{members}}}"#);
        let (status, body) = ask(server, "POST", "/v1/videos", "", &body);
        (status, String::from_utf8(body).unwrap())
    };
    let listed = |server: &Host| {
        let (_, body) = ask(server, "GET", "/v1/models", "", "");
        String::from_utf8(body).unwrap().matches("minimax-h3-turbo").count()
    };
    let plain = Store::new("plain");
    let server = host(plain.jobs);
    let (status, text) = turbo(&server, "");
    assert!(status == 400 && text.contains("the turbo presets need a LoRA"), "{text}");
    let named = post(&server, r#""seconds":5,"gufo":{"preset":"turbo"}"#);
    assert!(named.0 == 400 && named.1.contains("the turbo presets need a LoRA"), "{}", named.1);
    assert_eq!(listed(&server), 0);

    let loras = Store::with("loras", PROVIDER, true);
    let server = host(loras.jobs);
    assert_eq!(turbo(&server, "").0, 202);
    let (status, text) = turbo(&server, r#","gufo":{"steps":4}"#);
    assert!(status == 400 && text.contains("4 steps"), "{text}");
    assert_ne!(listed(&server), 0);
    loras.settle();
}

#[test]
fn a_model_without_a_callback_raises() {
    for provider in [
        GufoVideoProvider { preset: None, ..PROVIDER },
        GufoVideoProvider { duration_frames: None, ..PROVIDER },
        GufoVideoProvider { validate: None, ..PROVIDER },
        GufoVideoProvider { read_image_url: None, ..PROVIDER },
        GufoVideoProvider { payload: None, ..PROVIDER },
    ] {
        let store = Store::with("absent", provider, false);
        let reply = post(&host(store.jobs), r#""seconds":5,"first_frame":"data:x""#);
        assert_eq!(reply, (0, "the video model gave no answer".to_owned()));
    }
    let (status, body) = ask(&host(std::ptr::null()), "GET", "/v1/videos/x", "", "");
    assert_eq!(status, 503);
    assert!(String::from_utf8(body).unwrap().contains("is not configured"));
}

#[test]
fn ranges() {
    for (header, len, expected) in [
        ("bytes=0-", 10, Some(0..=9)),
        ("BYTES=2-4", 10, Some(2..=4)),
        ("bytes=9-", 10, Some(9..=9)),
        ("bytes=10-", 10, None),
        ("bytes=8-99", 10, Some(8..=9)),
        ("bytes=4-3", 10, None),
        ("bytes=-3", 10, Some(7..=9)),
        ("bytes=-11", 10, Some(0..=9)),
        ("bytes=-0", 10, None),
        ("bytes=-", 10, None),
        ("bytes=0-0", 0, None),
        ("bytes=-1", 0, None),
        ("bytes=0-1,3-4", 10, None),
        ("bytes=+1-2", 10, None),
        ("bytes=1-+2", 10, None),
        ("bytes=1", 10, None),
        ("bytes", 10, None),
        ("items=0-1", 10, None),
        ("bytes=0-18446744073709551615", u64::MAX, Some(0..=u64::MAX - 1)),
        ("bytes=0-18446744073709551616", 10, None),
    ] {
        assert_eq!(byte_range(header.as_bytes(), len), expected, "{header} of {len}");
    }
}

#[test]
fn a_refused_allocation_raises_in_the_video_routes() {
    let store = Store::new("memory");
    let server = host(store.jobs);
    let long = "y".repeat(5_000);
    let request = |rest: &str| format!(r#"{{"model":"minimax-h3","prompt":"p",{rest}}}"#);
    let part = |name: &str, value: &str| {
        format!("--x\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
    };
    let form = part("model", "minimax-h3")
        + &part("prompt", &long)
        + &part("seconds", "5")
        + &part("size", &long)
        + "--x--\r\n";
    let upload = part("model", "minimax-h3")
        + &part("prompt", "kept")
        + &part("seconds", "5")
        + &part("last_frame\"; filename=\"a", &long)
        + "--x--\r\n";
    let mut refusals = 0;
    for (body, status) in [
        (format!(r#"{{"model":"minimax-h3","prompt":"{long}","seconds":5}}"#), 202),
        (request(&format!(r#""seconds":"{long}""#)), 400),
        (request(&format!(r#""seconds":5,"size":"{long}""#)), 400),
        (request(&format!(r#""seconds":5,"gufo":{{"preset":"{long}"}}"#)), 400),
        (request(r#""seconds":5,"gufo":{"preset":"largest"}"#), 400),
        (format!(r#"{{"model":"{long}","prompt":"p","seconds":5}}"#), 400),
        (form, 400),
        (upload, 202),
    ] {
        refusals += refuse_each(&server, "/v1/videos", &body, status);
    }
    assert!(refusals > 10, "{refusals}");

    // The form parser says so itself when its own memory is refused.
    let named = part(&long, "x") + "--x--\r\n";
    let raised: Vec<_> = (1..20)
        .map(|nth| refuse_nth(nth, || ask(&server, "POST", "/v1/videos", "", &named)))
        .take_while(|(_, refused)| *refused)
        .map(|((status, text), _)| (status, String::from_utf8(text).unwrap()))
        .collect();
    let own = (0, "Rust multipart parser failed internally".to_owned());
    let copied = (0, "std::bad_alloc".to_owned());
    assert!(raised.contains(&copied), "{raised:?}");
    assert!(raised.iter().all(|reply| [&own, &copied].contains(&reply)), "{raised:?}");

    // As in C++, an image without memory for it could not be read.
    let body = r#"{"model":"minimax-h3","prompt":"image","seconds":5,"first_frame":"data:big"}"#;
    let run = || ask(&server, "POST", "/v1/videos", "", body);
    let unread = (1..20)
        .map(|nth| refuse_nth(nth, run))
        .take_while(|(_, refused)| *refused)
        .filter(|((status, text), _)| {
            *status == 400 && String::from_utf8_lossy(text).contains("could not be read")
        })
        .count();
    assert_eq!(unread, 1);

    store.settle();
    let path = "/v1/videos/video_000000000000000000000001/content";
    for (range, status, len) in [("", 200, 5000), ("bytes=100-4099", 206, 4000)] {
        let read = || ask(&server, "GET", path, range, "");
        let ((got, body), refused) = refuse_nth(usize::MAX, read);
        assert!(!refused && got == status && body == MOVIE[..len], "{range}");
        assert_eq!(refuse_nth(1, read), ((0, b"std::bad_alloc".to_vec()), true));
    }
}

#[test]
fn a_file_shorter_than_its_job_says_is_not_sent() {
    let store = Store::new("short");
    let path = store.root.join("output.mp4");
    fs::write(&path, b"short").unwrap();
    let content = Content { path, media_type: "video/mp4", bytes: 9 };
    assert_eq!(read_part(&content, 0, 5).unwrap(), Some(b"short".to_vec()));
    assert_eq!(read_part(&content, 0, 9).unwrap(), None);
    assert_eq!(read_part(&content, 3, 6).unwrap(), None);
}
