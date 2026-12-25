//! Limits, timeouts and shutdown hold alike for a route answered in Rust and
//! one that falls through to C++. `http_replies_test` covers the replies.

use crate::app::{Api, Call, Entry, Methods, answer_call, route_of, routes};
use crate::ffi::{
    GUFO_API_IMAGE_OK, GUFO_API_RUN_INVALID, GUFO_API_RUN_OK, GufoApiCacheEvents, GufoApiCancel,
    GufoApiDecisionRunner, GufoApiFloats, GufoApiHost, GufoApiImage, GufoApiImageMetrics,
    GufoApiImageOptions, GufoApiImageRunner, GufoApiInputs, GufoApiJobs, GufoApiMediaRunner,
    GufoApiModelFn, GufoApiModelRunner, GufoApiPixels, GufoApiReport, GufoApiRequestLog,
    GufoApiSocketModels, GufoApiSpeechRunner, GufoApiTextRunner, GufoApiTranscriptionRunner,
    GufoApiVideoRunner,
};
use crate::host::{Host, Raised, bytes, view};
use crate::reply::{Answer, Answered};
use gufo_audio::clip::GufoTranscriptionRunner;
use gufo_audio::speech::GufoSpeechRunner;
use gufo_decision::GufoDecisionService;
use gufo_embed::{Capability, GufoEmbedService, Prompts, Service};
use gufo_embedding_request::GufoEmbeddingOptions;
use gufo_ffi::testing::{OneRefusal, pause_refusal, refuse_nth};
use gufo_http_server::{
    GufoHttpBytesSink, GufoHttpServer, GufoHttpServerConfig, GufoHttpSliceView,
    gufo_http_server_port, gufo_http_server_run, gufo_http_server_stop,
};
use gufo_image_service::GufoImageService;
use gufo_serve_host::ServedNames;
use http::header::CONTENT_TYPE;
use http::{HeaderMap, HeaderValue};
use std::ffi::{c_int, c_void};
use std::hint::black_box;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Two routes that wait at the gate, one of them only in these tests.
const ROUTES: [&str; 2] = ["/ready", "/gated"];
const LONG: Duration = Duration::from_secs(20);

#[derive(Default)]
struct State {
    held: bool,
    waiting: usize,
    served: usize,
}

/// Holds handlers while closed.
#[derive(Default)]
pub struct Gate {
    state: Mutex<State>,
    changed: Condvar,
    /// Whether the device is lost, and how often the server was told so.
    pub lost: AtomicBool,
    pub told: AtomicUsize,
    /// The log waits at the gate with the next request's record.
    pub hold_record: AtomicBool,
}

impl Gate {
    pub fn hold(&self, held: bool) {
        self.state.lock().unwrap().held = held;
        self.changed.notify_all();
    }

    fn pass(&self) {
        let mut state = self.state.lock().unwrap();
        state.waiting += 1;
        self.changed.notify_all();
        state = self.changed.wait_while(state, |state| state.held).unwrap();
        state.waiting -= 1;
        state.served += 1;
        self.changed.notify_all();
    }

    /// Waits until `count` calls wait at the gate.
    pub fn wait_for(&self, count: usize) {
        self.wait(|state| state.waiting == count);
    }

    fn wait(&self, ready: impl Fn(&State) -> bool) {
        let state = self.state.lock().unwrap();
        let (_state, timeout) =
            self.changed.wait_timeout_while(state, LONG, |state| !ready(state)).unwrap();
        assert!(!timeout.timed_out());
    }
}

/// Uses 6 MiB of the 8 MiB of stack a handler has; the runtime's default is 2.
fn use_deep_stack(start: usize) {
    let frame = black_box([0u8; 16 << 10]);
    let here = frame.as_ptr().addr();
    if start.abs_diff(here) < 6 << 20 {
        use_deep_stack(start);
    }
    black_box(&frame);
}

#[allow(unsafe_code)]
fn enter(context: *mut c_void) {
    // SAFETY: the context is the server's gate, alive until the server is dropped.
    unsafe { &*context.cast::<Gate>() }.pass();
    let start = 0u8;
    use_deep_stack((&raw const start).addr());
}

/// A route that also waits at the gate, which is the table's context.
fn gated<'a>(host: &'a Host, _: &'a Call<'a>) -> Result<Answered<'a>, Raised> {
    host.ready()?;
    Ok(Answer::ok(b"gated".to_vec()))
}

extern "C" fn device_lost(_: *mut c_void, lost: bool) -> c_int {
    lost.into()
}

/// The state of the gate, which is the context of a `Server`'s table.
#[allow(unsafe_code)]
extern "C" fn gate_lost(context: *mut c_void, _: bool) -> c_int {
    // SAFETY: as in `enter`.
    let gate = unsafe { &*context.cast::<Gate>() };
    let lost = gate.lost.load(Ordering::SeqCst);
    gate.told.fetch_add(usize::from(lost), Ordering::SeqCst);
    c_int::from(lost)
}
extern "C" fn jobs(_: *mut c_void, _: *mut GufoApiJobs) {}
extern "C" fn ready(
    context: *mut c_void,
    model: GufoHttpBytesSink,
    _: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    enter(context);
    model.unwrap()(out, b"m".as_ptr(), 1);
    1
}
extern "C" fn models(
    _: *mut c_void,
    _: GufoApiModelFn,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    0
}
extern "C" fn log_enabled(_: *mut c_void, _: u32) -> c_int {
    0
}
extern "C" fn log(_: *mut c_void, _: u32, _: GufoHttpSliceView, _: GufoHttpSliceView) {}
extern "C" fn log_request(_: *mut c_void, _: *const GufoApiRequestLog) {}

extern "C" fn log_all(_: *mut c_void, _: u32) -> c_int {
    1
}

#[allow(unsafe_code)]
extern "C" fn gate_record(context: *mut c_void, _: *const GufoApiRequestLog) {
    // SAFETY: as in `enter`.
    let gate = unsafe { &*context.cast::<Gate>() };
    if gate.hold_record.swap(false, Ordering::SeqCst) {
        gate.pass();
    }
}

pub const NO_SPEECH: GufoApiSpeechRunner =
    GufoApiSpeechRunner { service: std::ptr::null(), runner: GufoSpeechRunner::NONE };

pub const NO_MEDIA: GufoApiMediaRunner = GufoApiMediaRunner {
    context: std::ptr::null_mut(),
    jobs: std::ptr::null(),
    capability: 0,
    facts: None,
    serves: None,
    decode_image: None,
    image_free: None,
    decode_audio: None,
    audio_free: None,
    create_audio: None,
    create_upscale: None,
    create_interpolate: None,
    create_object: None,
    upscale: None,
};
pub const NO_VIDEO: GufoApiVideoRunner = GufoApiVideoRunner {
    context: std::ptr::null_mut(),
    jobs: std::ptr::null(),
    serves: None,
    preset: None,
    duration_frames: None,
    validate: None,
    read_image_url: None,
    is_image: None,
    payload: None,
};
const NO_MODEL: GufoApiModelRunner = GufoApiModelRunner {
    service: std::ptr::null(),
    context: std::ptr::null_mut(),
    backend: GufoHttpSliceView { data: std::ptr::null(), len: 0 },
    inputs_new: None,
    inputs_free: None,
    add_input: None,
    add_part: None,
    embed: None,
    rerank: None,
};

/// A host without services.
const NO_CACHE_EVENTS: GufoApiCacheEvents = GufoApiCacheEvents {
    log: std::ptr::null_mut(),
    instance: GufoHttpSliceView { data: std::ptr::null(), len: 0 },
    only_connection: false,
    list: None,
    subscribe: None,
    unsubscribe: None,
    sequence: None,
    since: None,
    open: None,
    wait: None,
};

pub fn table(context: *mut c_void) -> GufoApiHost {
    GufoApiHost {
        context,
        device_lost_message: view(b"lost"),
        device_lost: Some(device_lost),
        jobs: Some(jobs),
        ready: Some(ready),
        models: Some(models),
        props: None,
        slots: None,
        metrics: None,
        embeddings: NO_MODEL,
        rerank: NO_MODEL,
        embedding_defaults: GufoEmbeddingOptions::default(),
        decisions: GufoApiDecisionRunner {
            service: std::ptr::null(),
            context: std::ptr::null_mut(),
            multimodal: false,
            parse: None,
            free: None,
            model: None,
            decide: None,
        },
        media: NO_MEDIA,
        video: NO_VIDEO,
        speech: NO_SPEECH,
        transcription: GufoApiTranscriptionRunner {
            service: std::ptr::null(),
            runner: GufoTranscriptionRunner::NONE,
        },
        text: GufoApiTextRunner::NONE,
        trace_enabled: None,
        trace_request: None,
        trace_response: None,
        images: GufoApiImageRunner {
            service: std::ptr::null(),
            context: std::ptr::null_mut(),
            steps_default: 0,
            image_new: None,
            image_free: None,
            load: None,
            start_from_upload: None,
            set: None,
            validate: None,
            run: None,
            lost: None,
            adapters: None,
        },
        log_enabled: Some(log_enabled),
        log: Some(log),
        log_request: Some(log_request),
        cache_events: NO_CACHE_EVENTS,
        voice_page: false,
        sockets: GufoApiSocketModels {
            context: std::ptr::null_mut(),
            converses: false,
            open_transcriber: None,
            open_conversation: None,
            close: None,
        },
    }
}

pub struct Server {
    server: Arc<GufoHttpServer>,
    pub gate: Arc<Gate>,
    pub port: u16,
    run: Option<JoinHandle<()>>,
}

#[allow(unsafe_code)]
impl Server {
    fn start(max_connections: usize) -> Self {
        Self::with_body_limit(max_connections, 1024)
    }

    fn with_body_limit(max_connections: usize, max_request_body_bytes: usize) -> Self {
        Self::open(&[(&["/gated"], Methods::Get, gated)], |config| {
            config.max_connections = max_connections;
            config.max_request_body_bytes = max_request_body_bytes;
        })
    }

    /// A server that also has the routes `extra`.
    pub fn open(extra: &[Entry], configure: impl FnOnce(&mut GufoHttpServerConfig)) -> Self {
        let gate = Arc::new(Gate::default());
        let table = GufoApiHost {
            device_lost: Some(gate_lost),
            log_enabled: Some(log_all),
            log_request: Some(gate_record),
            ..table(Arc::as_ptr(&gate).cast_mut().cast())
        };
        let address = "127.0.0.1";
        let mut config = GufoHttpServerConfig {
            host: address.as_ptr(),
            host_len: address.len(),
            port: 0,
            max_request_body_bytes: 1024,
            max_connections: 4,
            sse_heartbeat_interval_ms: 1000,
            keep_alive: 1,
            keep_alive_idle_timeout_ms: 200,
            max_requests_per_connection: 3,
            write_stall_timeout_ms: 0,
        };
        configure(&mut config);
        // SAFETY: the callbacks are static, and `Server` keeps the gate.
        let host = unsafe { Host::new(&table) }.unwrap();
        let mut routes = routes(&host);
        routes.extend_from_slice(extra);
        // SAFETY: the address is a static string.
        let server = unsafe {
            GufoHttpServer::with_application(&config, Arc::new(Api::with_routes(host, routes)))
        };
        let server = Arc::new(server.unwrap());
        // SAFETY: the server is alive; so for the calls below.
        let port = unsafe { gufo_http_server_port(Arc::as_ptr(&server)) };
        let running = Arc::clone(&server);
        let run = std::thread::spawn(move || {
            // SAFETY: as above.
            assert_eq!(unsafe { gufo_http_server_run(Arc::as_ptr(&running).cast_mut()) }, 0);
        });
        Self { server, gate, port: u16::try_from(port).unwrap(), run: Some(run) }
    }

    fn stop(&self) {
        // SAFETY: the server is alive.
        unsafe { gufo_http_server_stop(Arc::as_ptr(&self.server).cast_mut()) };
    }

    pub fn send(&self, request: &str) -> TcpStream {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream.set_read_timeout(Some(LONG)).unwrap();
        stream.write_all(request.as_bytes()).unwrap();
        stream
    }

    pub fn get(&self, path: &str) -> TcpStream {
        self.send(&format!("GET {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n"))
    }

    /// The status of `path` once a connection is free for it.
    pub fn status_when_free(&self, path: &str) -> u16 {
        let start = Instant::now();
        loop {
            let status = status(self.get(path));
            if status != 503 || start.elapsed() > LONG {
                return status;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.gate.hold(false);
        self.stop();
        if let Some(run) = self.run.take() {
            let _ = run.join();
        }
    }
}

/// Everything until the connection closes.
pub fn read(mut stream: TcpStream) -> String {
    let mut reply = Vec::new();
    if let Err(error) = stream.read_to_end(&mut reply) {
        assert_eq!(error.kind(), ErrorKind::ConnectionReset);
    }
    String::from_utf8(reply).unwrap()
}

fn status(stream: TcpStream) -> u16 {
    read(stream).split(' ').nth(1).map_or(0, |status| status.parse().unwrap())
}

#[test]
fn the_connection_limit_counts_running_handlers() {
    for path in ROUTES {
        let server = Server::start(2);
        server.gate.hold(true);
        let held = [server.get(path), server.get(path)];
        server.gate.wait_for(2);
        for other in ROUTES {
            assert_eq!(status(server.get(other)), 503, "{other} beside {path}");
        }
        server.gate.hold(false);
        for stream in held {
            assert_eq!(status(stream), 200, "{path}");
        }
        assert_eq!(server.status_when_free(path), 200);
    }
}

#[test]
fn a_client_that_leaves_keeps_its_place_until_the_handler_returns() {
    for path in ROUTES {
        let server = Server::start(1);
        server.gate.hold(true);
        let client = server.get(path);
        server.gate.wait_for(1);
        client.shutdown(Shutdown::Both).unwrap();
        drop(client);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(status(server.get(path)), 503, "{path}");
        server.gate.hold(false);
        assert_eq!(server.status_when_free(path), 200, "{path}");
    }
}

#[test]
fn refused_requests_reach_no_handler() {
    let server = Server::start(4);
    for path in ROUTES {
        let large = format!("POST {path} HTTP/1.1\r\nHost: t\r\nContent-Length: 1025\r\n\r\n");
        assert_eq!(status(server.send(&large)), 413, "{path}");
        // The unread body cannot be told from a next request.
        let kept = large.replace("Host: t", "Host: t\r\nConnection: keep-alive");
        let reply = read(server.send(&kept)).to_lowercase();
        assert!(reply.contains("\r\nconnection: close\r\n"), "{path}: {reply}");
        let fields = "X-A: 1\r\n".repeat(101);
        let many = format!("GET {path} HTTP/1.1\r\nHost: t\r\n{fields}\r\n");
        assert_eq!(status(server.send(&many)), 431, "{path}");
    }
    assert_eq!(server.gate.state.lock().unwrap().served, 0);
}

#[test]
fn connections_close_when_idle_and_after_their_last_request() {
    for path in ROUTES {
        let server = Server::start(4);
        let request = format!("GET {path} HTTP/1.1\r\nHost: t\r\n\r\n");
        let start = Instant::now();
        let reply = read(server.send(&request));
        assert!(reply.starts_with("HTTP/1.1 200 "), "{path}: {reply}");
        assert!(start.elapsed() >= Duration::from_millis(200), "{path}");
        let replies = read(server.send(&request.repeat(5)));
        assert_eq!(replies.matches("HTTP/1.1 200 ").count(), 3, "{path}: {replies}");
    }
}

#[test]
fn stopping_waits_for_running_handlers() {
    for path in ROUTES {
        let mut server = Server::start(4);
        server.gate.hold(true);
        let client = server.get(path);
        server.gate.wait_for(1);
        server.stop();
        let run = server.run.take().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!run.is_finished(), "{path}");
        assert!(TcpStream::connect(("127.0.0.1", server.port)).is_err(), "{path}");
        server.gate.hold(false);
        run.join().unwrap();
        assert_eq!(server.gate.state.lock().unwrap().served, 1, "{path}");
        drop(client);
    }
}

/// Resident memory of this process.
#[cfg(target_os = "linux")]
fn resident_kib() -> usize {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let line = status.lines().find_map(|line| line.strip_prefix("VmRSS:")).unwrap();
    line.trim().trim_end_matches(" kB").parse().unwrap()
}

#[test]
fn announced_bodies_that_never_arrive_use_no_memory() {
    const CLIENTS: usize = 128;
    for path in ROUTES {
        let server = Server::with_body_limit(CLIENTS, 128 << 20);
        let announce =
            format!("POST {path} HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n", 128 << 20);
        #[cfg(target_os = "linux")]
        let before = resident_kib();
        let clients: Vec<_> = (0..CLIENTS).map(|_| server.send(&announce)).collect();
        // The limit counts them all, so one more is refused.
        let start = Instant::now();
        while status(server.get(path)) != 503 {
            assert!(start.elapsed() < LONG, "{path}");
        }
        std::thread::sleep(Duration::from_millis(100));
        // Their buffers claim 512 MiB of address space.
        #[cfg(target_os = "linux")]
        {
            let grown = resident_kib().saturating_sub(before);
            println!("{path}: {CLIENTS} clients, {grown} KiB resident");
            assert!(grown < 64 << 10, "{path}: {grown} KiB");
        }
        drop(clients);
        assert_eq!(server.status_when_free(path), 200, "{path}");
    }
}

#[allow(unsafe_code)]
extern "C" fn flagged(context: *mut c_void, _: bool) -> c_int {
    // SAFETY: the context is the test's flag.
    c_int::from(unsafe { &*context.cast::<AtomicBool>() }.load(Ordering::Relaxed))
}
extern "C" fn new_inputs(_: usize) -> *mut GufoApiInputs {
    std::ptr::NonNull::dangling().as_ptr()
}
extern "C" fn no_inputs(_: usize) -> *mut GufoApiInputs {
    std::ptr::null_mut()
}
extern "C" fn free_inputs(_: *mut GufoApiInputs) {}
extern "C" fn add_input(_: *mut GufoApiInputs) -> c_int {
    0
}
extern "C" fn add_part(
    _: *mut GufoApiInputs,
    _: u32,
    _: GufoHttpSliceView,
    _: GufoHttpSliceView,
) -> c_int {
    0
}

type EmbedFn = unsafe extern "C" fn(
    *mut c_void,
    *mut GufoApiInputs,
    *const GufoEmbeddingOptions,
    GufoApiCancel,
    *mut GufoApiReport,
    GufoHttpBytesSink,
    *mut c_void,
) -> c_int;

const VALUES: &[f32] = &[0.5];
struct Vectors([GufoApiFloats; 1]);
// SAFETY: the pointer is to a constant.
#[allow(unsafe_code)]
unsafe impl Sync for Vectors {}
static VECTORS: Vectors = Vectors([GufoApiFloats { data: VALUES.as_ptr(), len: 1 }]);

/// Fills `report` with one embedding.
#[allow(unsafe_code)]
fn answer(report: *mut GufoApiReport) -> c_int {
    // SAFETY: the route passes a live report.
    let report = unsafe { &mut *report };
    report.status = GUFO_API_RUN_OK;
    report.values = VECTORS.0.as_ptr();
    report.values_len = 1;
    report.token_counts = &raw const ONE_TOKEN;
    report.token_counts_len = 1;
    1
}
static ONE_TOKEN: usize = 1;

extern "C" fn answers(
    _: *mut c_void,
    _: *mut GufoApiInputs,
    _: *const GufoEmbeddingOptions,
    _: GufoApiCancel,
    report: *mut GufoApiReport,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    answer(report)
}

extern "C" fn answers_and_loses_device(
    context: *mut c_void,
    _: *mut GufoApiInputs,
    _: *const GufoEmbeddingOptions,
    _: GufoApiCancel,
    report: *mut GufoApiReport,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    // SAFETY: the context is the test's flag.
    #[allow(unsafe_code)]
    unsafe { &*context.cast::<AtomicBool>() }.store(true, Ordering::Relaxed);
    answer(report)
}

extern "C" fn throws(
    _: *mut c_void,
    _: *mut GufoApiInputs,
    _: *const GufoEmbeddingOptions,
    _: GufoApiCancel,
    _: *mut GufoApiReport,
    error: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    error.unwrap()(out, b"runner broke".as_ptr(), 12);
    -1
}

fn embed_service(runner: Result<(), Vec<u8>>) -> GufoEmbedService {
    let names = ServedNames::new([b"m".to_vec()]);
    Service::new(Capability::Embedding, names, Prompts::default(), runner).into()
}

#[allow(unsafe_code)]
fn embed(service: &GufoEmbedService, run: EmbedFn, inputs_new: NewFn) -> Result<Answer, Raised> {
    let lost = AtomicBool::new(false);
    let context: *mut c_void = std::ptr::from_ref(&lost).cast_mut().cast();
    let mut table = table(context);
    table.device_lost = Some(flagged);
    table.embeddings = GufoApiModelRunner {
        service,
        context,
        inputs_new: Some(inputs_new),
        inputs_free: Some(free_inputs),
        add_input: Some(add_input),
        add_part: Some(add_part),
        embed: Some(run),
        ..NO_MODEL
    };
    // SAFETY: the callbacks are static, and the flag outlives the host.
    let host = unsafe { Host::new(&table) }.unwrap();
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    let body = br#"{"input":"a"}"#;
    let (id, headers) = ("", &HeaderMap::new());
    let (method, path) = ("POST", "/v1/embeddings");
    let call = Call { id, method, path, query: "", client: "", headers, body, cancel };
    answer_call(&host, &call).unwrap().map(Answered::whole)
}

type NewFn = extern "C" fn(usize) -> *mut GufoApiInputs;

#[test]
fn a_device_lost_during_a_request_replaces_its_answer() {
    let service = embed_service(Ok(()));
    let answer = embed(&service, answers, new_inputs).unwrap();
    assert_eq!(answer.status, 200, "{}", String::from_utf8_lossy(&answer.body));
    let answer = embed(&service, answers_and_loses_device, new_inputs).unwrap();
    assert_eq!((answer.status, answer.error_code), (503, Some("device_lost".into())));
}

extern "C" fn not_ready(
    _: *mut c_void,
    _: GufoHttpBytesSink,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    0
}

#[test]
#[allow(unsafe_code)]
fn the_services_say_what_they_serve() {
    let embed = |capability, name: &str, runner| -> GufoEmbedService {
        let names = ServedNames::new([name.into(), b"alias".to_vec()]);
        Service::new(capability, names, Prompts::default(), runner).into()
    };
    let unready = embed(Capability::Embedding, "e", Err(b"no model".to_vec()));
    let ready = embed(Capability::Embedding, "e", Ok(()));
    let rerank = embed(Capability::Rerank, "r", Ok(()));
    let decision = gufo_decision::Service::new(ServedNames::new([b"d".to_vec()]), Vec::new());
    let decision = GufoDecisionService::from(decision);
    let facts = |edit: &dyn Fn(&mut GufoApiHost)| {
        let mut table = table(std::ptr::null_mut());
        table.ready = Some(not_ready);
        edit(&mut table);
        // SAFETY: the callbacks and the services outlive the host.
        let host = unsafe { Host::new(&table) }.unwrap();
        let mut models = Vec::new();
        host.models(|model| {
            let id = String::from_utf8_lossy(bytes(&model.id)).into_owned();
            models.push(format!("{id} {}", model.modalities));
        })
        .unwrap();
        let ready = host.ready().unwrap().map(|id| String::from_utf8(id).unwrap());
        let metrics = String::from_utf8(host.metrics().unwrap()).unwrap();
        let kind = ["gufo_embedding", "gufo_rerank"].into_iter().find(|k| metrics.contains(k));
        assert_eq!(host.has_metrics(), kind.is_some());
        (ready.unwrap_or_default(), models.join(","), kind.unwrap_or_default())
    };
    assert_eq!(facts(&|_| {}), (String::new(), String::new(), ""));
    assert_eq!(
        facts(&|table| table.embeddings.service = &raw const unready),
        (String::new(), String::new(), "gufo_embedding")
    );
    let every = |table: &mut GufoApiHost| {
        table.embeddings.service = &raw const ready;
        table.rerank.service = &raw const rerank;
        table.decisions.service = &raw const decision;
        table.decisions.multimodal = true;
    };
    assert_eq!(facts(&every), ("e".into(), "e 0,alias 0,r 0,alias 0,d 7".into(), "gufo_embedding"));
    assert_eq!(
        facts(&|table| {
            every(table);
            table.embeddings.service = &raw const unready;
            table.decisions.multimodal = false;
        }),
        ("r".into(), "r 0,alias 0,d 1".into(), "gufo_embedding")
    );
}

#[test]
fn a_service_without_a_runner_is_not_called() {
    let service = embed_service(Err(b"no model".to_vec()));
    let answer = embed(&service, throws, no_inputs).unwrap();
    assert_eq!(
        (answer.status, answer.error_code),
        (503, Some("embedding_service_unavailable".into()))
    );
}

#[test]
fn a_failed_runner_keeps_its_message_and_counts() {
    let service = embed_service(Ok(()));
    for (inputs, message) in [(no_inputs as NewFn, "std::bad_alloc"), (new_inputs, "runner broke")]
    {
        let Err(Raised(text)) = embed(&service, throws, inputs) else { panic!("{message}") };
        assert_eq!(String::from_utf8_lossy(&text), message);
    }
    let metrics = service.service().render_metrics();
    assert!(metrics.contains("requests_total{status=\"error\"} 1"), "{metrics}");
}

#[global_allocator]
static ALLOCATOR: OneRefusal = OneRefusal;

const MANY: usize = 600;
static MANY_VALUES: [f32; MANY] = [0.123_456_78; MANY];
static MANY_TOKENS: [usize; MANY] = [1; MANY];
static LONG_TEXT: [u8; 20_000] = [b'x'; 20_000];
struct Shared<T>(T);
// SAFETY: the pointers are to constants.
#[allow(unsafe_code)]
unsafe impl<T> Sync for Shared<T> {}
static MANY_VECTORS: Shared<[GufoApiFloats; MANY]> =
    Shared([GufoApiFloats { data: MANY_VALUES.as_ptr(), len: 160 }; MANY]);
static SCORES: Shared<[GufoApiFloats; 2]> = Shared([
    GufoApiFloats { data: MANY_VALUES.as_ptr(), len: 1 },
    GufoApiFloats { data: MANY_VALUES.as_ptr(), len: MANY },
]);

/// As many embeddings as the context says.
extern "C" fn embeds_many(
    context: *mut c_void,
    _: *mut GufoApiInputs,
    _: *const GufoEmbeddingOptions,
    _: GufoApiCancel,
    report: *mut GufoApiReport,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    // SAFETY: the context is the test's count, and the report is live.
    #[allow(unsafe_code)]
    let (report, count) = unsafe { (&mut *report, *context.cast::<usize>()) };
    report.status = GUFO_API_RUN_OK;
    report.values = MANY_VECTORS.0.as_ptr();
    report.values_len = count;
    report.token_counts = MANY_TOKENS.as_ptr();
    report.token_counts_len = count;
    1
}

/// Refuses the input with a long text.
extern "C" fn refuses_at_length(
    _: *mut c_void,
    _: *mut GufoApiInputs,
    _: *const GufoEmbeddingOptions,
    _: GufoApiCancel,
    report: *mut GufoApiReport,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    // SAFETY: the route passes a live report.
    #[allow(unsafe_code)]
    let report = unsafe { &mut *report };
    report.status = GUFO_API_RUN_INVALID;
    report.message = GufoHttpSliceView { data: LONG_TEXT.as_ptr(), len: LONG_TEXT.len() };
    1
}

extern "C" fn throws_at_length(
    _: *mut c_void,
    _: *mut GufoApiInputs,
    _: *const GufoEmbeddingOptions,
    _: GufoApiCancel,
    _: *mut GufoApiReport,
    error: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    error.unwrap()(out, LONG_TEXT.as_ptr(), LONG_TEXT.len());
    -1
}

/// One score per document, of which the context tells the count: 1 or `MANY`.
extern "C" fn scores_many(
    context: *mut c_void,
    _: *mut GufoApiInputs,
    _: GufoHttpSliceView,
    _: bool,
    _: GufoApiCancel,
    report: *mut GufoApiReport,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> c_int {
    // SAFETY: as in `embeds_many`.
    #[allow(unsafe_code)]
    let (report, count) = unsafe { (&mut *report, *context.cast::<usize>()) };
    report.status = GUFO_API_RUN_OK;
    report.values = &raw const SCORES.0[usize::from(count > 1)];
    report.values_len = 1;
    report.token_counts = MANY_TOKENS.as_ptr();
    report.token_counts_len = count;
    1
}

/// Answers a request again and again, with another of its blocks refused each
/// time, which must raise; returns how many blocks there were.
pub fn refuse_each(host: &Host, path: &str, body: &str, status: u16) -> usize {
    let cancel =
        GufoApiCancel { cancelled: None, context: std::ptr::null(), retain: None, release: None };
    let mut headers = HeaderMap::new();
    let form = body.starts_with("--x\r\n");
    let content_type = if form { "multipart/form-data; boundary=x" } else { "application/json" };
    headers.insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    let call = Call {
        id: "",
        method: "POST",
        path,
        query: "",
        client: "",
        headers: &headers,
        body: body.as_bytes(),
        cancel,
    };
    // The table of routes has a fixed size, so its memory does not count.
    let route = route_of(host, call.method, call.path).unwrap();
    let run = || match route(host, &call) {
        Ok(answer) => (answer.status, answer.body),
        Err(Raised(text)) => (0, text),
    };
    let whole = run();
    let start = &body[..body.len().min(60)];
    assert_eq!(whole.0, status, "{start}: {}", String::from_utf8_lossy(&whole.1));
    for nth in 1.. {
        let ((status, text), refused) = refuse_nth(nth, run);
        if !refused {
            assert_eq!((status, text.len()), (whole.0, whole.1.len()), "{start}");
            // `created` is the time, and each video job has its own ID.
            let varies = path.starts_with("/v1/images") || path == "/v1/videos";
            assert!(text == whole.1 || varies, "{start}");
            return nth - 1;
        }
        let raised = status == 0 && text == b"std::bad_alloc";
        // A parser that finds no memory says so in its own error; that of the
        // speech route calls the body invalid.
        let text = String::from_utf8_lossy(&text);
        let refused =
            status >= 400 && ["std::bad_alloc", "parse_error"].iter().any(|why| text.contains(why));
        assert!(raised || refused, "{path} {start}, block {nth}: {status}");
    }
    unreachable!()
}

/// Rust ends the process when an allocation that cannot fail is refused. Each
/// request runs here again and again, with another of its blocks refused each
/// time, and must raise.
#[test]
fn a_refused_allocation_raises_and_does_not_end_the_server() {
    let list = |item: &str| vec![item; MANY].join(",");
    let long = "y".repeat(20_000);
    let strings = list("\"a\"");
    let texts = format!("{{\"text\":[{strings}]}}");
    let parts = list(r#"{"type":"text","text":"a\n"}"#);
    let embeddings = [
        (embeds_many as EmbedFn, format!(r#"{{"input":[{strings}]}}"#), MANY, 200),
        (embeds_many, format!(r#"{{"input":[{strings}],"encoding_format":"base64"}}"#), MANY, 200),
        (embeds_many, format!(r#"{{"input":[{strings}],"dimensions":128}}"#), MANY, 200),
        (embeds_many, format!(r#"{{"input":"a","{long}":1}}"#), 1, 200),
        (embeds_many, format!(r#"{{"input":"a","encoding_format":"{long}"}}"#), 1, 400),
        (refuses_at_length, r#"{"input":"a"}"#.to_string(), 1, 400),
        (throws_at_length, r#"{"input":"a"}"#.to_string(), 1, 0),
    ];
    let rerank = [
        (format!(r#"{{"query":"q","documents":[{strings}],"return_documents":true}}"#), MANY, 200),
        (format!(r#"{{"query":"q","texts":[{strings}],"return_text":true}}"#), MANY, 200),
        (format!(r#"{{"query":{texts},"documents":[{texts}],"return_documents":true}}"#), 1, 200),
        (
            format!(r#"{{"query":"q","texts":[{{"content":[{parts}]}}],"return_text":true}}"#),
            1,
            200,
        ),
        (format!(r#"{{"query":"q","documents":[{{"{long}":1}}]}}"#), 1, 400),
        (format!(r#"{{"query":{{"content":[{{"type":"{long}"}}]}},"documents":["a"]}}"#), 1, 400),
        (format!(r#"{{"model":"{long}","query":"q","documents":["a"]}}"#), 1, 404),
        (format!(r#"{{"query":"{long}"#), 1, 400),
    ];
    let mut refusals = 0;
    let mut check = |path: &str, embed: EmbedFn, body: &str, count: usize, status: u16| {
        let context = std::ptr::from_ref(&count).cast_mut().cast();
        let service = |capability| -> GufoEmbedService {
            let names = ServedNames::new([b"m".to_vec()]);
            Service::new(capability, names, Prompts::default(), Ok(())).into()
        };
        let services = (service(Capability::Embedding), service(Capability::Rerank));
        let runner = |service| GufoApiModelRunner {
            service,
            context,
            inputs_new: Some(new_inputs),
            inputs_free: Some(free_inputs),
            add_input: Some(add_input),
            add_part: Some(add_part),
            embed: Some(embed),
            rerank: Some(scores_many),
            ..NO_MODEL
        };
        let mut table = table(context);
        table.embeddings = runner(&raw const services.0);
        table.rerank = runner(&raw const services.1);
        // SAFETY: the callbacks are static; count and services outlive the host.
        #[allow(unsafe_code)]
        let host = unsafe { Host::new(&table) }.unwrap();
        refusals += refuse_each(&host, path, body, status);
    };
    for (run, body, count, status) in &embeddings {
        check("/v1/embeddings", *run, body, *count, *status);
    }
    for (body, count, status) in &rerank {
        check("/v1/rerank", embeds_many, body, *count, *status);
    }
    assert!(refusals > 100, "{refusals}");
}

const SIDE: i32 = 256;
static PIXELS: [u8; 4 * 256 * 256] = [7; 4 * 256 * 256];

struct NoAdapters;

impl gufo_image_service::Model for NoAdapters {
    fn capabilities(
        &self,
    ) -> Result<Option<gufo_image_service::Capabilities>, gufo_image_service::Raised> {
        Ok(Some(gufo_image_service::Capabilities {
            edits: true,
            transparent_background: true,
            guidance: true,
            image_to_image: true,
            inpainting: true,
        }))
    }

    fn add_adapter(
        &self,
        _: usize,
    ) -> Result<gufo_image_service::AdapterInfo, gufo_image_service::Raised> {
        Err(gufo_image_service::Raised)
    }

    fn log(&self, _: &[u8]) {}
}

/// The handle is the memory of the pixels, which the service may change.
extern "C" fn new_image() -> *mut GufoApiImage {
    let mut memory = Vec::new();
    if memory.try_reserve_exact(PIXELS.len()).is_err() {
        return std::ptr::null_mut();
    }
    memory.extend_from_slice(&PIXELS);
    Box::into_raw(memory.into_boxed_slice()).cast()
}

#[allow(unsafe_code)]
unsafe extern "C" fn free_image(image: *mut GufoApiImage) {
    // SAFETY: `new_image` made it.
    drop(unsafe { Box::from_raw(image.cast::<[u8; PIXELS.len()]>()) });
}

#[allow(unsafe_code)]
unsafe extern "C" fn load_image(
    image: *mut GufoApiImage,
    _: i32,
    _: GufoHttpSliceView,
    pixels: *mut GufoApiPixels,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> u32 {
    // SAFETY: the caller passes valid pointers.
    unsafe {
        *pixels =
            GufoApiPixels { width: SIDE, height: SIDE, data: image.cast(), len: PIXELS.len() };
    }
    GUFO_API_IMAGE_OK
}

extern "C" fn set_image(
    _: *mut GufoApiImage,
    _: *const GufoApiImageOptions,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> u32 {
    GUFO_API_IMAGE_OK
}

extern "C" fn validate_image(
    _: *mut c_void,
    _: *const GufoApiImage,
    _: GufoHttpBytesSink,
    _: *mut c_void,
) -> u32 {
    GUFO_API_IMAGE_OK
}

#[allow(unsafe_code)]
unsafe extern "C" fn run_image(
    _: *mut c_void,
    image: *mut GufoApiImage,
    _: u64,
    _: GufoHttpSliceView,
    _: GufoApiCancel,
    pixels: *mut GufoApiPixels,
    _: *mut GufoApiImageMetrics,
    error: GufoHttpBytesSink,
    out: *mut c_void,
) -> u32 {
    // SAFETY: as above.
    unsafe {
        load_image(image, 0, view(b""), pixels, error, out);
    }
    // The png crate grows its buffer without asking; the service bounds the
    // image instead. The copy of the PNG falls into the same pause.
    pause_refusal(true);
    GUFO_API_IMAGE_OK
}

/// The service logs each image once it is encoded and handed over.
extern "C" fn log_image(_: *mut c_void, _: u32, _: GufoHttpSliceView, _: GufoHttpSliceView) {
    pause_refusal(false);
}

extern "C" fn always(_: *const c_void) -> c_int {
    1
}

extern "C" fn lost(_: *mut c_void) -> bool {
    true
}

extern "C" fn working(_: *mut c_void) -> bool {
    false
}

/// The loss stops the server, which cancels every request: one that waited
/// must still name the loss, not the cancellation.
#[test]
fn a_lost_device_comes_before_the_cancellation_of_an_image_request() {
    let service: GufoImageService = gufo_image_service::Service::new(
        ServedNames::new([b"m".to_vec()]),
        gufo_image_service::Adapters::default(),
        &NoAdapters,
    )
    .unwrap()
    .into();
    let headers =
        HeaderMap::from_iter([(CONTENT_TYPE, HeaderValue::from_static("application/json"))]);
    for (state, status, text) in [
        (lost as extern "C" fn(*mut c_void) -> bool, 503, "lost"),
        (working, 500, "image request cancelled"),
    ] {
        let mut table = table(std::ptr::null_mut());
        table.images = GufoApiImageRunner {
            service: &raw const service,
            steps_default: 4,
            image_new: Some(new_image),
            image_free: Some(free_image),
            set: Some(set_image),
            validate: Some(validate_image),
            // Neither request reaches the runner.
            run: None,
            lost: Some(state),
            ..table.images
        };
        // SAFETY: the callbacks are static, and the service outlives the host.
        #[allow(unsafe_code)]
        let host = unsafe { Host::new(&table) }.unwrap();
        for path in ["/v1/images/generations", "/sdapi/v1/txt2img"] {
            let call = Call {
                id: "",
                client: "",
                method: "POST",
                path,
                query: "",
                headers: &headers,
                body: br#"{"prompt":"a"}"#,
                cancel: GufoApiCancel {
                    cancelled: Some(always),
                    context: std::ptr::null(),
                    retain: None,
                    release: None,
                },
            };
            let answer = answer_call(&host, &call).unwrap().unwrap();
            let body = String::from_utf8(answer.body).unwrap();
            assert_eq!(answer.status, status, "{path} {body}");
            assert!(body.contains(text), "{path} {body}");
            assert_eq!(body.contains("device_lost"), status == 503, "{path} {body}");
        }
    }
}

#[test]
fn a_refused_allocation_raises_in_the_image_routes() {
    let service: GufoImageService = gufo_image_service::Service::new(
        ServedNames::new([b"m".to_vec()]),
        gufo_image_service::Adapters::default(),
        &NoAdapters,
    )
    .unwrap()
    .into();
    let mut table = table(std::ptr::null_mut());
    table.log = Some(log_image);
    table.images = GufoApiImageRunner {
        service: &raw const service,
        steps_default: 4,
        image_new: Some(new_image),
        image_free: Some(free_image),
        load: Some(load_image),
        set: Some(set_image),
        validate: Some(validate_image),
        run: Some(run_image),
        ..table.images
    };
    // SAFETY: the callbacks are static, and the service outlives the host.
    #[allow(unsafe_code)]
    let host = unsafe { Host::new(&table) }.unwrap();
    let long = "y".repeat(5_000);
    let sizes = r#""width":256,"height":256,"seed":1"#;
    let texts = format!(r#""prompt":"{long}","negative_prompt":"{long}""#);
    let mut refusals = 0;
    for (path, body, status) in [
        (
            "/v1/images/generations",
            format!(r#"{{"prompt":"{long}","size":"256x256","n":2,"seed":1}}"#),
            200,
        ),
        ("/v1/images/generations", format!(r#"{{"prompt":"a","size":"{long}"}}"#), 400),
        ("/v1/images/generations", format!(r#"{{"prompt":"a","model":"{long}"}}"#), 404),
        ("/sdapi/v1/txt2img", format!(r#"{{{texts},{sizes},"batch_size":2}}"#), 200),
        ("/sdapi/v1/txt2img", format!(r#"{{"prompt":"a","{long}":1,{sizes}}}"#), 200),
        ("/sdapi/v1/txt2img", format!(r#"{{"prompt":"{long}"#), 400),
        ("/sdapi/v1/txt2img", format!(r#"{{"prompt":"a","lora":[{{"{long}":1}}]}}"#), 400),
        (
            "/sdapi/v1/img2img",
            format!(r#"{{{texts},{sizes},"init_images":["{long}"],"denoising_strength":0.5}}"#),
            200,
        ),
        ("/sdapi/v1/options", format!(r#"{{"sd_model_checkpoint":"m","a":"{long}"}}"#), 200),
    ] {
        refusals += refuse_each(&host, path, &body, status);
    }
    assert!(refusals > 40, "{refusals}");
}

#[test]
fn a_path_without_a_route_gets_404() {
    let server = Server::start(4);
    let missing = r#"{"error":{"message":"no route for this path","type":"invalid_request_error","code":"not_found"}}"#;
    for request in [
        "GET /nowhere HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
        "POST /nowhere HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Length: 2\r\n\r\n{}",
        // A route of another method.
        "DELETE /ready HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
    ] {
        let reply = read(server.send(request));
        assert!(reply.starts_with("HTTP/1.1 404 "), "{reply}");
        assert!(reply.ends_with(missing), "{reply}");
    }
}
