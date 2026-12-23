//! The C interface, `include/gufo/api.h`.

use crate::app::Api;
use crate::host::Host;
use gufo_ffi::guard;
use gufo_http_server::{
    GufoHttpBytesSink, GufoHttpHandlerFn, GufoHttpServer, GufoHttpServerConfig, GufoHttpSliceView,
};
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
