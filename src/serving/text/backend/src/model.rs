//! The C types of `gufo/text_model.h`.

use gufo_chat_request::{GufoChatApi, GufoChatSampling};
use gufo_generation_parse::GufoGenerationConfig;
use gufo_model_record::GufoModelRecord;
use gufo_text_scheduler::{GufoSchedulerEvent, GufoSchedulerOptions};
use std::ffi::{c_int, c_void};

pub type GufoTextModelBytes = gufo_ffi::Text;

pub const GUFO_TEXT_MODEL_MISSING: u32 = 1;
pub const GUFO_TEXT_MODEL_REJECTED: u32 = 2;

pub const GUFO_TEXT_MODEL_TOO_LONG: u32 = 3;

pub const GUFO_TEXT_MODEL_INVALID: u32 = 4;

pub const GUFO_TEXT_MODEL_GENERATION: u32 = 5;

pub const GUFO_TEXT_MODEL_THREW: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelFailure {
    pub kind: u32,
    pub message: GufoTextModelBytes,
    pub status: i32,
    pub code: GufoTextModelBytes,
    pub error: u32,
    pub has_required_bytes: bool,
    pub has_remaining_bytes: bool,
    pub required_bytes: u64,
    pub remaining_bytes: u64,
    pub has_sizes: bool,
    pub prompt_tokens: u64,
    pub max_prompt_tokens: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelOut {
    pub out: *mut c_void,
    pub failed: unsafe extern "C" fn(out: *mut c_void, failure: *const GufoTextModelFailure),
    pub text: unsafe extern "C" fn(out: *mut c_void, text: GufoTextModelBytes),
    pub tokens: unsafe extern "C" fn(out: *mut c_void, tokens: *const u32, count: usize),
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelCaller {
    pub request_id: GufoTextModelBytes,
    pub client: GufoTextModelBytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelCancel {
    pub check: Option<unsafe extern "C" fn(context: *const c_void) -> c_int>,
    pub context: *const c_void,
    pub retain: Option<unsafe extern "C" fn(context: *const c_void) -> *const c_void>,
    pub release: Option<unsafe extern "C" fn(context: *const c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelLora {
    pub id: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelAdapter {
    pub id: u64,
    pub path: GufoTextModelBytes,
    pub scale: f32,
    pub task_name: GufoTextModelBytes,
    pub prompt_prefix: GufoTextModelBytes,
    pub steering: GufoTextModelBytes,
}

#[repr(C)]
pub struct GufoTextModelChat {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelNamespace {
    pub tool: GufoTextModelBytes,
    pub name: GufoTextModelBytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelChatFacts {
    pub model: GufoTextModelBytes,
    pub has_model: bool,
    pub has_max_tokens: bool,
    pub max_tokens: u64,
    pub stream: bool,
    pub include_usage: bool,
    pub return_progress: bool,
    pub cache_persist: bool,
    pub parallel_tool_calls: bool,
    pub has_logprobs: bool,
    pub top_logprobs: u32,
    pub tool_choice: u32,
    pub forced_tool: GufoTextModelBytes,
    pub tools: *const GufoTextModelBytes,
    pub tool_count: usize,
    pub namespaces: *const GufoTextModelNamespace,
    pub namespace_count: usize,
    pub stops: *const GufoTextModelBytes,
    pub stop_count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelCompletion {
    pub prompt: GufoTextModelBytes,
    pub sampling: *const GufoChatSampling,
    pub own_sampling: *const c_void,
    pub stops: *const GufoTextModelBytes,
    pub stop_count: usize,
    pub lora: *const GufoTextModelLora,
    pub lora_count: usize,
    pub cache_prompt: bool,
    pub cache_persist: bool,
    pub cache_capture: bool,
    pub ignore_eos: bool,
    pub has_logprobs: bool,
    pub top_logprobs: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelLane {
    pub lane: *mut c_void,
    pub prompt_tokens: usize,
    pub cache_prompt: bool,
    pub cache_capture: bool,
    pub adapted: bool,
    pub external_cancellation: bool,
    pub invalid: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelLogprob {
    pub token: GufoTextModelBytes,
    pub logprob: f64,
    pub id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelLogprobs {
    pub entries: *const GufoTextModelLogprob,
    pub count: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelLaneEnd {
    pub reasoning_tokens: usize,
    pub incremental_prefill: bool,
    pub cache_miss_reason: GufoTextModelBytes,
    pub logprobs: *const GufoTextModelLogprobs,
    pub logprobs_count: usize,
    pub has_component_cache: bool,
    pub component_reuse: GufoTextModelBytes,
    pub component_captures: u64,
    pub component_captured_bytes: u64,
    pub component_ledger_bytes: u64,
    pub component_cache_json: GufoTextModelBytes,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModelSharedState {
    pub max_prompt_tokens: usize,
    pub shared_bytes: usize,
    pub charged_bytes: usize,
    pub reclaimable_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextModel {
    pub context: *mut c_void,
    pub served: unsafe extern "C" fn(
        context: *mut c_void,
        record: *mut *const GufoModelRecord,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub ready: unsafe extern "C" fn(context: *mut c_void) -> bool,
    pub shared_state:
        unsafe extern "C" fn(context: *mut c_void, state: *mut GufoTextModelSharedState) -> bool,
    pub host_shortfall: unsafe extern "C" fn(context: *mut c_void, bytes: *mut usize) -> bool,
    pub list_lora: unsafe extern "C" fn(
        context: *mut c_void,
        adapter: unsafe extern "C" fn(out: *mut c_void, adapter: *const GufoTextModelAdapter),
        out: *const GufoTextModelOut,
    ) -> bool,
    pub replace_lora: unsafe extern "C" fn(
        context: *mut c_void,
        lora: *const GufoTextModelLora,
        count: usize,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub check_sampling: unsafe extern "C" fn(
        context: *mut c_void,
        options: *const GufoChatSampling,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub tokenize: unsafe extern "C" fn(
        context: *mut c_void,
        caller: *const GufoTextModelCaller,
        text: GufoTextModelBytes,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub decode_chat: unsafe extern "C" fn(
        context: *mut c_void,
        caller: *const GufoTextModelCaller,
        api: GufoChatApi,
        body: GufoTextModelBytes,
        image_budget_bytes: usize,
        chat: *mut *mut GufoTextModelChat,
        facts: *mut GufoTextModelChatFacts,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub release_chat: unsafe extern "C" fn(chat: *mut GufoTextModelChat),
    pub count_chat: unsafe extern "C" fn(
        context: *mut c_void,
        caller: *const GufoTextModelCaller,
        chat: *const GufoTextModelChat,
        tokens: *mut usize,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub render_chat: unsafe extern "C" fn(
        context: *mut c_void,
        caller: *const GufoTextModelCaller,
        chat: *const GufoTextModelChat,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub chat_parse:
        unsafe extern "C" fn(chat: *const GufoTextModelChat) -> *const GufoGenerationConfig,
    pub chat_reasoning: unsafe extern "C" fn(
        chat: *const GufoTextModelChat,
        open: *mut GufoTextModelBytes,
        close: *mut GufoTextModelBytes,
    ),
    pub parse_failure:
        unsafe extern "C" fn(chat: *const GufoTextModelChat, out: *const GufoTextModelOut) -> bool,
    pub prepare_chat: unsafe extern "C" fn(
        context: *mut c_void,
        caller: *const GufoTextModelCaller,
        chat: *mut GufoTextModelChat,
        observe: bool,
        cancel: GufoTextModelCancel,
        lane: *mut GufoTextModelLane,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub prepare_completion: unsafe extern "C" fn(
        context: *mut c_void,
        caller: *const GufoTextModelCaller,
        completion: *const GufoTextModelCompletion,
        cancel: GufoTextModelCancel,
        lane: *mut GufoTextModelLane,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub trace_start: unsafe extern "C" fn(
        context: *mut c_void,
        caller: *const GufoTextModelCaller,
        lane: *mut c_void,
        id: u64,
        max_tokens: usize,
        token_limit: usize,
    ),
    pub trace_end: unsafe extern "C" fn(
        lane: *mut c_void,
        end: *const GufoSchedulerEvent,
        cancelled: bool,
        piece_ends: *const usize,
        piece_end_count: usize,
    ),
    pub lane_end: unsafe extern "C" fn(
        context: *mut c_void,
        lane: *mut c_void,
        end: *const GufoSchedulerEvent,
        facts: *mut GufoTextModelLaneEnd,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub lane_failure: unsafe extern "C" fn(lane: *mut c_void, out: *const GufoTextModelOut),
    pub tp_begin: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            lane: *mut c_void,
            token_limit: usize,
            request: *mut *mut c_void,
            out: *const GufoTextModelOut,
        ) -> bool,
    >,
    pub tp_finish:
        Option<unsafe extern "C" fn(request: *mut c_void, out: *const GufoTextModelOut) -> bool>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTextBackendOptions {
    pub model: *const GufoTextModel,
    pub scheduler: *const GufoSchedulerOptions,
    pub max_context: usize,
    pub state_bytes_per_token: usize,
    pub state_budget_bytes: usize,
    pub request_timeout_ms: u64,
    pub stream_start_delay_ms: u64,
    pub release: Option<unsafe extern "C" fn(owner: *mut c_void)>,
    pub owner: *mut c_void,
}
