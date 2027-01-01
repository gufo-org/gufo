//! The C interface, `include/gufo/api.h`.

use crate::app::{Api, Call, answer_call};
use crate::host::{Host, Raised, bytes, view};
use crate::reply::{Broken, Ended};
use gufo_audio::GufoAudioService;
use gufo_decision::GufoDecisionService;
use gufo_embed::GufoEmbedService;
use gufo_embedding_request::GufoEmbeddingOptions;
use gufo_ffi::guard;
use gufo_http_server::{
    GufoHttpBytesSink, GufoHttpServer, GufoHttpServerConfig, GufoHttpSliceView,
};
use gufo_image_service::GufoImageService;
use gufo_media_service::GufoMediaService;
use gufo_text_backend::Backend;
use gufo_video_jobs::GufoVideoJobs;
use http::{HeaderMap, HeaderName, HeaderValue};
use std::ffi::{c_int, c_void};
use std::io::Read;
use std::sync::Arc;

pub const GUFO_API_TEXT: u32 = 1;
pub const GUFO_API_IMAGE: u32 = 2;
pub const GUFO_API_AUDIO: u32 = 4;

pub const GUFO_API_LOG_DEBUG: u32 = 0;
pub const GUFO_API_LOG_INFO: u32 = 1;
pub const GUFO_API_LOG_ERROR: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiModel {
    pub id: GufoHttpSliceView,
    pub owned_by: GufoHttpSliceView,
    pub context_length: usize,
    pub root: GufoHttpSliceView,
    pub capability: GufoHttpSliceView,
    pub gufo: GufoHttpSliceView,
    pub modalities: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiRequestLog {
    pub id: GufoHttpSliceView,
    pub method: GufoHttpSliceView,
    pub path: GufoHttpSliceView,
    pub status: c_int,
    pub duration_ms: f64,
    pub details: GufoHttpSliceView,
    pub outcome: GufoHttpSliceView,
    pub level: u32,
}

pub type GufoApiModelFn = Option<extern "C" fn(out: *mut c_void, model: *const GufoApiModel)>;

pub const GUFO_API_PART_TEXT: u32 = 0;
pub const GUFO_API_PART_IMAGE: u32 = 1;
pub const GUFO_API_PART_AUDIO: u32 = 2;
pub const GUFO_API_PART_VIDEO: u32 = 3;

pub const GUFO_API_RUN_OK: u32 = 0;
pub const GUFO_API_RUN_CANCELLED: u32 = 1;
pub const GUFO_API_RUN_TOO_LONG: u32 = 2;
pub const GUFO_API_RUN_INVALID: u32 = 3;
pub const GUFO_API_RUN_INVALID_AUDIO: u32 = 4;
pub const GUFO_API_RUN_INVALID_VIDEO: u32 = 5;
pub const GUFO_API_RUN_UNSUPPORTED: u32 = 6;
pub const GUFO_API_RUN_FAILED: u32 = 7;
pub const GUFO_API_RUN_DEVICE_LOST: u32 = 8;

pub const GUFO_API_MAX_INPUT_TOKENS: usize = 8192;
pub const GUFO_API_MAX_DOCUMENTS: usize = 2048;

pub const GUFO_API_DECIDE_ANSWERED: c_int = 1;
pub const GUFO_API_DECIDE_INVALID_REQUEST: c_int = 2;
pub const GUFO_API_DECIDE_FAILED: c_int = 3;
pub const GUFO_API_DECIDE_INPUT_TOO_LONG: c_int = 4;
pub const GUFO_API_DECIDE_CANCELLED: c_int = 5;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiCancel {
    pub cancelled: Option<extern "C" fn(context: *const c_void) -> c_int>,
    pub context: *const c_void,
    pub retain: Option<extern "C" fn(context: *const c_void) -> *const c_void>,
    pub release: Option<extern "C" fn(context: *const c_void)>,
}

// SAFETY: the flag is an atomic that `is_cancelled` reads, so that a runner may
// poll it from any thread.
#[allow(unsafe_code)]
unsafe impl Sync for GufoApiCancel {}

impl GufoApiCancel {
    /// Whether the client gave the request up.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.is_some_and(|cancelled| cancelled(self.context) != 0)
    }
}

/// The inputs of a request, owned by C++.
#[repr(C)]
pub struct GufoApiInputs {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiFloats {
    pub data: *const f32,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiReport {
    pub status: u32,
    pub device_lost: bool,
    pub queue_ms: f64,
    pub failed_index: usize,
    pub message: GufoHttpSliceView,
    pub values: *const GufoApiFloats,
    pub values_len: usize,
    pub token_counts: *const usize,
    pub token_counts_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiModelRunner {
    pub service: *const GufoEmbedService,
    pub context: *mut c_void,
    pub backend: GufoHttpSliceView,
    pub inputs_new: Option<unsafe extern "C" fn(expected: usize) -> *mut GufoApiInputs>,
    pub inputs_free: Option<unsafe extern "C" fn(inputs: *mut GufoApiInputs)>,
    pub add_input: Option<unsafe extern "C" fn(inputs: *mut GufoApiInputs) -> c_int>,
    pub add_part: Option<
        unsafe extern "C" fn(
            inputs: *mut GufoApiInputs,
            kind: u32,
            prefix: GufoHttpSliceView,
            value: GufoHttpSliceView,
        ) -> c_int,
    >,
    pub embed: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            inputs: *mut GufoApiInputs,
            options: *const GufoEmbeddingOptions,
            cancel: GufoApiCancel,
            report: *mut GufoApiReport,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub rerank: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            inputs: *mut GufoApiInputs,
            instruction: GufoHttpSliceView,
            truncate: bool,
            cancel: GufoApiCancel,
            report: *mut GufoApiReport,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
}

/// A decision request after parsing, owned by C++.
#[repr(C)]
pub struct GufoApiDecision {
    _private: [u8; 0],
}

pub type GufoApiDecisionSink = Option<
    unsafe extern "C" fn(
        answered: *mut c_void,
        index: usize,
        outcome: c_int,
        text: *const u8,
        len: usize,
    ),
>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiDecisionRunner {
    pub service: *const GufoDecisionService,
    pub context: *mut c_void,
    pub images: bool,
    pub audio: bool,
    pub parse: Option<
        unsafe extern "C" fn(
            body: GufoHttpSliceView,
            request: *mut *mut GufoApiDecision,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub free: Option<unsafe extern "C" fn(request: *mut GufoApiDecision)>,
    pub model: Option<
        unsafe extern "C" fn(
            request: *const GufoApiDecision,
            name: *mut GufoHttpSliceView,
        ) -> c_int,
    >,
    pub decide: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *const GufoApiDecision,
            model: GufoHttpSliceView,
            cancel: GufoApiCancel,
            milliseconds: *mut f64,
            reply: GufoHttpBytesSink,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub max_batch: usize,
    pub decide_batch: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            requests: *const *const GufoApiDecision,
            count: usize,
            model: GufoHttpSliceView,
            answer: GufoApiDecisionSink,
            answered: *mut c_void,
        ) -> usize,
    >,
}

pub const GUFO_API_CACHE_STORED: u32 = 0;
pub const GUFO_API_CACHE_REMOVED: u32 = 1;
pub const GUFO_API_CACHE_CLEARED: u32 = 2;

const CACHE_ID_BYTES: usize = 16;
const CACHE_PARTITION_BYTES: usize = 32;

/// A checkpoint of the cache listing or of an event.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiCacheEntry {
    pub sequence: u64,
    pub kind: u32,
    pub id: *const u8,
    pub parent: *const u8,
    pub children: *const u8,
    pub child_count: usize,
    pub depth_tokens: u64,
    pub bytes: u64,
    pub tier: GufoHttpSliceView,
    pub purpose: GufoHttpSliceView,
    pub reason: GufoHttpSliceView,
    pub partition: *const u8,
    pub last_used_at: i64,
}

// SAFETY of the methods: an entry reaches this crate only inside a callback,
// whose contract in api.h keeps its bytes valid for the call.
#[allow(unsafe_code)]
impl GufoApiCacheEntry {
    pub fn id(&self) -> Option<&[u8]> {
        // SAFETY: as above.
        unsafe { optional(self.id, CACHE_ID_BYTES) }
    }

    pub fn parent(&self) -> Option<&[u8]> {
        // SAFETY: as above.
        unsafe { optional(self.parent, CACHE_ID_BYTES) }
    }

    pub fn partition(&self) -> Option<&[u8]> {
        // SAFETY: as above.
        unsafe { optional(self.partition, CACHE_PARTITION_BYTES) }
    }

    pub fn children(&self) -> impl Iterator<Item = &[u8]> {
        let bytes = self.child_count.saturating_mul(CACHE_ID_BYTES);
        // SAFETY: as above.
        unsafe { optional(self.children, bytes) }
            .unwrap_or_default()
            .as_chunks::<CACHE_ID_BYTES>()
            .0
            .iter()
            .map(|id| &id[..])
    }
}

/// `length` bytes, or `None` for a null pointer.
///
/// # Safety
/// As `gufo_ffi::input`.
#[allow(unsafe_code)]
unsafe fn optional<'a>(data: *const u8, length: usize) -> Option<&'a [u8]> {
    // SAFETY: the caller's promise.
    if data.is_null() { None } else { unsafe { gufo_ffi::input(data, length) } }
}

pub type GufoApiCacheEntryFn =
    Option<unsafe extern "C" fn(out: *mut c_void, entry: *const GufoApiCacheEntry)>;

/// The event log of the prompt cache.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiCacheEvents {
    pub log: *mut c_void,
    pub instance: GufoHttpSliceView,
    pub only_connection: bool,
    pub list: Option<
        unsafe extern "C" fn(
            log: *mut c_void,
            sequence: *mut u64,
            entry: GufoApiCacheEntryFn,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub subscribe: Option<unsafe extern "C" fn(log: *mut c_void) -> *mut c_void>,
    pub unsubscribe: Option<unsafe extern "C" fn(slot: *mut c_void)>,
    pub sequence: Option<unsafe extern "C" fn(log: *mut c_void) -> u64>,
    pub since: Option<
        unsafe extern "C" fn(
            log: *mut c_void,
            after: u64,
            limit: usize,
            sequence: *mut u64,
            lagged: *mut bool,
            entry: GufoApiCacheEntryFn,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub open: Option<unsafe extern "C" fn(log: *mut c_void) -> bool>,
    pub wait: Option<unsafe extern "C" fn(log: *mut c_void, after: u64, milliseconds: u32)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiHost {
    pub context: *mut c_void,
    pub device_lost_message: GufoHttpSliceView,
    pub device_lost: Option<unsafe extern "C" fn(context: *mut c_void, lost: bool) -> c_int>,
    pub ready: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            model: GufoHttpBytesSink,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub models: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            model: GufoApiModelFn,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub metrics: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            text: GufoHttpBytesSink,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub embeddings: GufoApiModelRunner,
    pub rerank: GufoApiModelRunner,
    pub embedding_defaults: GufoEmbeddingOptions,
    pub decisions: GufoApiDecisionRunner,
    pub images: *const GufoImageService,
    pub media: *const GufoMediaService,
    pub video: *const GufoVideoJobs,
    pub speech: *const GufoAudioService,
    pub transcription: *const GufoAudioService,
    pub text: *const Backend,
    pub image_budget_bytes: usize,
    pub trace_enabled: Option<unsafe extern "C" fn(context: *mut c_void) -> c_int>,
    pub trace_request: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            id: GufoHttpSliceView,
            method: GufoHttpSliceView,
            path: GufoHttpSliceView,
            body: GufoHttpSliceView,
        ),
    >,
    pub trace_response: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            id: GufoHttpSliceView,
            status: c_int,
            outcome: GufoHttpSliceView,
            stream: bool,
            body: GufoHttpSliceView,
        ),
    >,
    pub log_enabled: Option<unsafe extern "C" fn(context: *mut c_void, level: u32) -> c_int>,
    pub log: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            level: u32,
            component: GufoHttpSliceView,
            message: GufoHttpSliceView,
        ),
    >,
    pub log_request:
        Option<unsafe extern "C" fn(context: *mut c_void, request: *const GufoApiRequestLog)>,
    pub cache_events: GufoApiCacheEvents,
}

/// Binds and listens; the error is the message to show.
///
/// # Safety
/// `config`'s address is valid for the call; `host`'s callbacks and context
/// stay valid until the server is dropped, for calls from any thread.
#[allow(unsafe_code)]
pub(crate) unsafe fn start(
    config: &GufoHttpServerConfig,
    host: &GufoApiHost,
) -> Result<GufoHttpServer, String> {
    // SAFETY: as the caller guarantees.
    let host = unsafe { Host::new(host) }.ok_or("missing server callback")?;
    // SAFETY: as the caller guarantees.
    unsafe { GufoHttpServer::with_application(config, Arc::new(Api::new(host))) }
}

/// # Safety
/// `config` and `host` must be null or valid, with the bytes they name;
/// `host`'s callbacks and context must stay valid until the server is freed,
/// for calls from any thread. `error_sink` must accept `error_context`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_api_server_start(
    config: *const GufoHttpServerConfig,
    host: *const GufoApiHost,
    error_sink: GufoHttpBytesSink,
    error_context: *mut c_void,
) -> *mut GufoHttpServer {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller passes null or valid pointers.
        let (config, host) = unsafe { (config.as_ref(), host.as_ref()) };
        let started = config.zip(host).ok_or_else(|| "null server config".to_owned());
        // SAFETY: as the caller guarantees for `start`.
        let started = started.and_then(|(config, host)| unsafe { start(config, host) });
        match started {
            Ok(server) => gufo_ffi::try_box(server),
            Err(message) => {
                if let Some(sink) = error_sink {
                    sink(error_context, message.as_ptr(), message.len());
                }
                std::ptr::null_mut()
            }
        }
    })
}

#[repr(C)]
pub struct GufoApiAnswer {
    pub status: c_int,
    pub headers: *const GufoHttpSliceView,
    pub headers_len: usize,
    pub body: GufoHttpSliceView,
    pub log_details: GufoHttpSliceView,
    pub streams: bool,
    pub stream_error: GufoHttpSliceView,
    pub stream_error_sent: bool,
}

pub type GufoApiAnswerFn =
    Option<unsafe extern "C" fn(out: *mut c_void, answer: *const GufoApiAnswer)>;

/// The `out` of a test's writer, which may run on any thread.
struct Writer(*mut c_void);

// SAFETY: `gufo_api_answer`'s caller passes a writer for any thread.
#[allow(unsafe_code)]
unsafe impl Send for Writer {}

impl Writer {
    fn out(&self) -> *mut c_void {
        self.0
    }
}

/// Names and values by turns; an invalid one is left out.
fn header_map(views: &[GufoHttpSliceView]) -> HeaderMap {
    let header = |pair: &[GufoHttpSliceView]| {
        let name = HeaderName::from_bytes(bytes(pair.first()?)).ok()?;
        Some((name, HeaderValue::from_bytes(bytes(pair.get(1)?)).ok()?))
    };
    let mut map = HeaderMap::new();
    for (name, value) in views.chunks(2).filter_map(header) {
        map.append(name, value);
    }
    map
}

/// # Safety
/// As for `gufo_api_server_start`, during the call; the views must be valid,
/// and the sinks must accept `out`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_api_answer(
    host: *const GufoApiHost,
    id: GufoHttpSliceView,
    method: GufoHttpSliceView,
    path: GufoHttpSliceView,
    headers: *const GufoHttpSliceView,
    headers_len: usize,
    body: GufoHttpSliceView,
    client: GufoHttpSliceView,
    cancel: GufoApiCancel,
    answer: GufoApiAnswerFn,
    write: Option<unsafe extern "C" fn(out: *mut c_void, piece: GufoHttpSliceView) -> bool>,
    error: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    guard(-1, || {
        // SAFETY: the caller passes null or a valid table.
        let host = unsafe { host.as_ref().and_then(|table| Host::new(table)) };
        let (Some(host), Some(answer), Some(error)) = (host, answer, error) else { return -1 };
        // SAFETY: the caller passes `headers_len` valid views.
        let Some(headers) = (unsafe { gufo_ffi::input(headers, headers_len) }) else { return -1 };
        let text = |view| std::str::from_utf8(bytes(view)).unwrap_or("");
        let call = Call {
            id: text(&id),
            method: text(&method),
            path: text(&path),
            query: "",
            client: text(&client),
            headers: &header_map(headers),
            body: bytes(&body),
            cancel,
        };
        match answer_call(&host, &call) {
            None => 0,
            Some(Ok(mut reply)) => {
                if let Some(mut file) = reply.file.take()
                    && file.read_to_end(&mut reply.body).is_err()
                {
                    return -1;
                }
                let stream = reply.stream.take();
                let mut streams = stream.is_some();
                let mut ended = Ended::default();
                if let (Some(stream), Some(write)) = (stream, write) {
                    let writer = Writer(out);
                    // SAFETY: the caller's writer accepts `out`; the piece
                    // outlives the call.
                    match (stream.run)(&mut move |piece| unsafe {
                        write(writer.out(), view(piece))
                    }) {
                        Ok(end) => ended = end,
                        Err(Broken::Instead(answer)) => {
                            reply = *answer;
                            streams = false;
                        }
                        Err(Broken::Raised(Raised(message))) => {
                            error(out, message.as_ptr(), message.len());
                            return -1;
                        }
                    }
                    if streams {
                        reply.details = std::mem::take(&mut ended.details);
                    }
                }
                let headers: Vec<_> = reply
                    .headers
                    .iter()
                    .flat_map(|(name, value)| [view(name.as_bytes()), view(value)])
                    .collect();
                let whole = GufoApiAnswer {
                    status: c_int::from(reply.status),
                    headers: headers.as_ptr(),
                    headers_len: headers.len(),
                    body: view(&reply.body),
                    log_details: view(&reply.details),
                    streams,
                    stream_error: view(ended.error_code.as_deref().unwrap_or("").as_bytes()),
                    stream_error_sent: ended.error_sent,
                };
                // SAFETY: the caller's sink accepts `out`; every view outlives
                // the call.
                unsafe { answer(out, &raw const whole) };
                1
            }
            Some(Err(Raised(message))) => {
                error(out, message.as_ptr(), message.len());
                -1
            }
        }
    })
}
