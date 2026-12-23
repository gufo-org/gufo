//! The C interface, `include/gufo/api.h`.

use crate::app::{Api, Call, answer_call};
use crate::host::{Host, Raised, bytes, view};
use gufo_decision::GufoDecisionService;
use gufo_embed::GufoEmbedService;
use gufo_embedding_request::GufoEmbeddingOptions;
use gufo_ffi::guard;
use gufo_http_server::{
    GufoHttpBytesSink, GufoHttpHandlerFn, GufoHttpServer, GufoHttpServerConfig, GufoHttpSliceView,
};
use gufo_image_service::GufoImageService;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

pub const GUFO_API_TEXT: u32 = 1;
pub const GUFO_API_IMAGE: u32 = 2;
pub const GUFO_API_AUDIO: u32 = 4;

pub const GUFO_API_LOG_DEBUG: u32 = 0;
pub const GUFO_API_LOG_INFO: u32 = 1;
pub const GUFO_API_LOG_ERROR: u32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoApiJobs {
    pub counted: bool,
    pub queued: u64,
    pub running: u64,
}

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
pub struct GufoApiProps {
    pub model: GufoHttpSliceView,
    pub model_path: GufoHttpSliceView,
    pub build_info: GufoHttpSliceView,
    pub slots: usize,
    pub shared_state: bool,
    pub max_prompt_tokens: usize,
    pub context: usize,
    pub images: bool,
    pub temperature: f64,
    pub top_k: f64,
    pub top_p: f64,
    pub min_p: f64,
    pub seed: f64,
    pub repeat_penalty: f64,
    pub repeat_last_n: f64,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub max_tokens: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiSlot {
    pub model: GufoHttpSliceView,
    pub context: usize,
    pub processing: bool,
    pub speculative: bool,
    pub request: u64,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub processed_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub remaining_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub draft_rounds: usize,
    pub draft_tokens: usize,
    pub draft_accepted_tokens: usize,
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
pub type GufoApiPropsFn = Option<extern "C" fn(out: *mut c_void, props: *const GufoApiProps)>;
pub type GufoApiSlotFn = Option<extern "C" fn(out: *mut c_void, slot: *const GufoApiSlot)>;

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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiCancel {
    pub cancelled: Option<extern "C" fn(context: *const c_void) -> c_int>,
    pub context: *const c_void,
    pub retain: Option<extern "C" fn(context: *const c_void) -> *const c_void>,
    pub release: Option<extern "C" fn(context: *const c_void)>,
}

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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiDecisionRunner {
    pub service: *const GufoDecisionService,
    pub context: *mut c_void,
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
            reply: GufoHttpBytesSink,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
}

/// An image request and its images, owned by C++.
#[repr(C)]
pub struct GufoApiImage {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoApiPixels {
    pub width: i32,
    pub height: i32,
    pub data: *mut u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiImageLora {
    pub name: GufoHttpSliceView,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiImageOptions {
    pub prompt: GufoHttpSliceView,
    pub negative_prompt: GufoHttpSliceView,
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub background: u32,
    pub strength: f64,
    pub has_guidance: bool,
    pub guidance_scale: f32,
    pub loras: *const GufoApiImageLora,
    pub loras_len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoApiImageMetrics {
    pub prompt_ms: f64,
    pub denoise_ms: f64,
    pub vae_ms: f64,
    pub total_ms: f64,
    pub lora_ms: f64,
    pub resident_weight_bytes: usize,
    pub steps: i32,
    pub has_guidance: bool,
    pub guidance_scale: f32,
}

pub const GUFO_API_IMAGE_OK: u32 = 0;
pub const GUFO_API_IMAGE_INVALID: u32 = 1;
pub const GUFO_API_IMAGE_NO_GPU_MEMORY: u32 = 2;
pub const GUFO_API_IMAGE_FAILED: u32 = 3;
pub const GUFO_API_IMAGE_NOT_BASE64: u32 = 4;
pub const GUFO_API_IMAGE_DEVICE_LOST: u32 = 5;
pub const GUFO_API_IMAGE_UNKNOWN: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiImageAdapter {
    pub name: GufoHttpSliceView,
    pub format: GufoHttpSliceView,
    pub targets: usize,
    pub min_rank: i32,
    pub max_rank: i32,
    pub default_scale: *const f32,
    pub active_scale: *const f32,
}

pub type GufoApiImageAdapterFn =
    Option<unsafe extern "C" fn(out: *mut c_void, adapter: *const GufoApiImageAdapter)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiImageRunner {
    pub service: *const GufoImageService,
    pub context: *mut c_void,
    pub steps_default: i32,
    pub image_new: Option<unsafe extern "C" fn() -> *mut GufoApiImage>,
    pub image_free: Option<unsafe extern "C" fn(image: *mut GufoApiImage)>,
    pub load: Option<
        unsafe extern "C" fn(
            image: *mut GufoApiImage,
            source: i32,
            bytes: GufoHttpSliceView,
            pixels: *mut GufoApiPixels,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> u32,
    >,
    pub start_from_upload: Option<unsafe extern "C" fn(image: *mut GufoApiImage) -> bool>,
    pub set: Option<
        unsafe extern "C" fn(
            image: *mut GufoApiImage,
            options: *const GufoApiImageOptions,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> u32,
    >,
    pub validate: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            image: *const GufoApiImage,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> u32,
    >,
    pub run: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            image: *mut GufoApiImage,
            seed: u64,
            prompt: GufoHttpSliceView,
            cancel: GufoApiCancel,
            pixels: *mut GufoApiPixels,
            metrics: *mut GufoApiImageMetrics,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> u32,
    >,
    pub lost: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
    pub adapters: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            adapter: GufoApiImageAdapterFn,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiHost {
    pub context: *mut c_void,
    pub device_lost_message: GufoHttpSliceView,
    pub handle: GufoHttpHandlerFn,
    pub device_lost: Option<unsafe extern "C" fn(context: *mut c_void) -> c_int>,
    pub jobs: Option<unsafe extern "C" fn(context: *mut c_void, jobs: *mut GufoApiJobs)>,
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
    pub props: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            props: GufoApiPropsFn,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub slots: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            slot: GufoApiSlotFn,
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
    pub images: GufoApiImageRunner,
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
        let started = match config.zip(host) {
            None => Err("null server config".to_string()),
            Some((config, host)) => {
                // SAFETY: the caller keeps the callbacks and context valid
                // for the server's lifetime, on every thread.
                let host = unsafe { Host::new(host) };
                host.ok_or_else(|| "missing server callback".to_string()).and_then(|host| {
                    // SAFETY: the caller guarantees the configured address.
                    unsafe { GufoHttpServer::with_application(config, Arc::new(Api::new(host))) }
                })
            }
        };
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

pub type GufoApiAnswerFn = Option<
    extern "C" fn(
        out: *mut c_void,
        status: c_int,
        headers: *const GufoHttpSliceView,
        headers_len: usize,
        body: GufoHttpSliceView,
        log_details: GufoHttpSliceView,
    ),
>;

/// # Safety
/// As for `gufo_api_server_start`, during the call; the views must be valid,
/// and the sinks must accept `out`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_api_answer(
    host: *const GufoApiHost,
    method: GufoHttpSliceView,
    path: GufoHttpSliceView,
    content_type: GufoHttpSliceView,
    body: GufoHttpSliceView,
    cancel: GufoApiCancel,
    answer: GufoApiAnswerFn,
    error: GufoHttpBytesSink,
    out: *mut c_void,
) -> c_int {
    guard(-1, || {
        // SAFETY: the caller passes null or a valid table.
        let host = unsafe { host.as_ref().and_then(|table| Host::new(table)) };
        let (Some(host), Some(answer), Some(error)) = (host, answer, error) else { return -1 };
        let text = |view| std::str::from_utf8(bytes(view)).unwrap_or("");
        let call = Call {
            id: "",
            method: text(&method),
            path: text(&path),
            query: "",
            content_type: bytes(&content_type),
            body: bytes(&body),
            cancel,
        };
        match answer_call(&host, &call) {
            None => 0,
            Some(Ok(reply)) => {
                let headers: Vec<_> = reply
                    .headers
                    .iter()
                    .flat_map(|(name, value)| [view(name.as_bytes()), view(value)])
                    .collect();
                let status = c_int::from(reply.status);
                let (body, details) = (view(&reply.body), view(&reply.details));
                answer(out, status, headers.as_ptr(), headers.len(), body, details);
                1
            }
            Some(Err(Raised(message))) => {
                error(out, message.as_ptr(), message.len());
                -1
            }
        }
    })
}
