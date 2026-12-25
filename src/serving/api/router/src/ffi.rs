//! The C interface, `include/gufo/api.h`.

use crate::app::{Api, Call, answer_call};
use crate::host::{Host, Raised, bytes, view};
use crate::reply::{Broken, Ended};
use gufo_audio::clip::GufoTranscriptionRunner;
use gufo_audio::speech::GufoSpeechRunner;
use gufo_audio::{GufoAudioConversation, GufoAudioService, GufoAudioTranscriber};
use gufo_chat_request::GufoChatSampling;
use gufo_chat_response::{GufoChatFinishReason, GufoChatMetrics};
use gufo_decision::GufoDecisionService;
use gufo_embed::GufoEmbedService;
use gufo_embedding_request::GufoEmbeddingOptions;
use gufo_ffi::guard;
use gufo_generation_parse::GufoGenerationConfig;
use gufo_http_server::{
    GufoHttpBytesSink, GufoHttpServer, GufoHttpServerConfig, GufoHttpSliceView, GufoWsSession,
};
use gufo_image_service::GufoImageService;
use gufo_media_service::GufoMediaJobs;
use gufo_video_jobs::GufoVideoJobs;
use gufo_video_parameters::GufoVideoParameters;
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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiDecisionRunner {
    pub service: *const GufoDecisionService,
    pub context: *mut c_void,
    pub multimodal: bool,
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
            milliseconds: *mut f64,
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

pub const GUFO_API_AUDIO_GENERATION: u32 = 0;
pub const GUFO_API_FRAME_POSTPROCESS: u32 = 1;
pub const GUFO_API_OBJECT_GENERATION: u32 = 2;

pub const GUFO_API_MEDIA_UNSUPPORTED: u32 = 0;
pub const GUFO_API_MEDIA_REQUIRED: u32 = 2;

pub const GUFO_API_OPTION_BOOLEAN: u32 = 0;
pub const GUFO_API_OPTION_INTEGER: u32 = 1;
pub const GUFO_API_OPTION_NUMBER: u32 = 2;
pub const GUFO_API_OPTION_STRING: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiMediaOption {
    pub name: GufoHttpSliceView,
    pub kind: u32,
    pub boolean: bool,
    pub integer: i64,
    pub number: f64,
    pub text: GufoHttpSliceView,
}

#[repr(C)]
pub struct GufoApiMediaFacts {
    pub model: GufoHttpSliceView,
    pub prompt: u32,
    pub image: u32,
    pub video: u32,
    pub reference_audio: u32,
    pub seed: bool,
    pub steps: bool,
    pub guidance: bool,
    pub interpolate: bool,
    pub formats: *const GufoHttpSliceView,
    pub formats_len: usize,
    pub factors: *const i32,
    pub factors_len: usize,
    pub max_width: i32,
    pub max_height: i32,
    pub options: *const GufoApiMediaOption,
    pub options_len: usize,
}

/// Opaque; the C++ side owns the decoded pixels.
#[repr(C)]
pub struct GufoApiMediaImage {
    private: [u8; 0],
}

/// Opaque; the C++ side owns the decoded samples.
#[repr(C)]
pub struct GufoApiMediaAudio {
    private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiMediaVideo {
    pub bytes: GufoHttpSliceView,
    pub job: GufoHttpSliceView,
}

#[repr(C)]
pub struct GufoApiMediaJobRequest {
    pub suffix: GufoHttpSliceView,
    pub check_only: bool,
    pub video: GufoApiMediaVideo,
    pub options: *const GufoApiMediaOption,
    pub options_len: usize,
}

#[repr(C)]
pub struct GufoApiAudioJob {
    pub music: bool,
    pub prompt: GufoHttpSliceView,
    pub negative_prompt: GufoHttpSliceView,
    pub lyrics: GufoHttpSliceView,
    pub language: *const GufoHttpSliceView,
    pub bpm: *const f64,
    pub key: *const GufoHttpSliceView,
    pub beats_per_bar: *const i32,
    pub duration: *const f64,
    pub score: GufoHttpSliceView,
    pub score_format: GufoHttpSliceView,
    pub plan_only: bool,
    pub guidance: *const f32,
    pub steps: *const i32,
    pub seed: *const u64,
    pub response_format: GufoHttpSliceView,
    pub image: *mut GufoApiMediaImage,
    pub reference_audio: *mut GufoApiMediaAudio,
}

#[repr(C)]
pub struct GufoApiObjectJob {
    pub prompt: GufoHttpSliceView,
    pub image: *mut GufoApiMediaImage,
    pub seed: *const u64,
    pub steps: *const i32,
    pub guidance: *const f32,
    pub format: GufoHttpSliceView,
}

pub type GufoApiMediaFactsFn = extern "C" fn(out: *mut c_void, facts: *const GufoApiMediaFacts);
pub type GufoApiMediaRefuseFn = extern "C" fn(
    out: *mut c_void,
    status: c_int,
    param: GufoHttpSliceView,
    message: GufoHttpSliceView,
    code: GufoHttpSliceView,
);
pub type GufoApiMediaCreatedFn = extern "C" fn(
    out: *mut c_void,
    id: GufoHttpSliceView,
    created_at: i64,
    metadata: GufoHttpSliceView,
);
pub type GufoApiMediaPngFn =
    extern "C" fn(out: *mut c_void, width: i32, height: i32, png: GufoHttpSliceView);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiMediaRunner {
    pub context: *mut c_void,
    pub jobs: *const GufoMediaJobs,
    pub capability: u32,
    pub facts: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            facts: GufoApiMediaFactsFn,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ),
    >,
    pub serves:
        Option<unsafe extern "C" fn(context: *mut c_void, model: GufoHttpSliceView) -> bool>,
    pub decode_image: Option<
        unsafe extern "C" fn(
            bytes: GufoHttpSliceView,
            width: *mut i32,
            height: *mut i32,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ) -> *mut GufoApiMediaImage,
    >,
    pub image_free: Option<unsafe extern "C" fn(image: *mut GufoApiMediaImage)>,
    pub decode_audio: Option<
        unsafe extern "C" fn(
            bytes: GufoHttpSliceView,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ) -> *mut GufoApiMediaAudio,
    >,
    pub audio_free: Option<unsafe extern "C" fn(audio: *mut GufoApiMediaAudio)>,
    pub create_audio: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *const GufoApiMediaJobRequest,
            job: *const GufoApiAudioJob,
            created: GufoApiMediaCreatedFn,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ),
    >,
    pub create_upscale: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *const GufoApiMediaJobRequest,
            factor: i32,
            created: GufoApiMediaCreatedFn,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ),
    >,
    pub create_interpolate: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *const GufoApiMediaJobRequest,
            fps: *const f64,
            multiplier: *const f64,
            created: GufoApiMediaCreatedFn,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ),
    >,
    pub create_object: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            request: *const GufoApiMediaJobRequest,
            job: *const GufoApiObjectJob,
            created: GufoApiMediaCreatedFn,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ),
    >,
    pub upscale: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            image: *const GufoApiMediaImage,
            factor: i32,
            options: *const GufoApiMediaOption,
            options_len: usize,
            cancel: GufoApiCancel,
            png: GufoApiMediaPngFn,
            refuse: GufoApiMediaRefuseFn,
            out: *mut c_void,
        ),
    >,
}

pub type GufoApiVideoParametersFn =
    unsafe extern "C" fn(out: *mut c_void, parameters: *const GufoVideoParameters);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiVideoRunner {
    pub context: *mut c_void,
    pub jobs: *const GufoVideoJobs,
    pub serves:
        Option<unsafe extern "C" fn(context: *mut c_void, model: GufoHttpSliceView) -> bool>,
    pub preset: Option<
        unsafe extern "C" fn(
            name: GufoHttpSliceView,
            parameters: GufoApiVideoParametersFn,
            message: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub duration_frames: Option<
        unsafe extern "C" fn(
            seconds: GufoHttpSliceView,
            frames: *mut i32,
            message: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub validate: Option<
        unsafe extern "C" fn(
            parameters: *const GufoVideoParameters,
            message: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub read_image_url: Option<
        unsafe extern "C" fn(
            url: GufoHttpSliceView,
            bytes: GufoHttpBytesSink,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> c_int,
    >,
    pub is_image: Option<unsafe extern "C" fn(bytes: GufoHttpSliceView) -> bool>,
    pub payload: Option<
        unsafe extern "C" fn(
            prompt: GufoHttpSliceView,
            parameters: *const GufoVideoParameters,
            seed: u64,
            error: GufoHttpBytesSink,
            out: *mut c_void,
        ) -> *mut c_void,
    >,
}

/// Transcription, without a service unless the server hears.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiTranscriptionRunner {
    pub service: *const GufoAudioService,
    pub runner: GufoTranscriptionRunner,
}

/// Speech, without a service unless the server speaks.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiSpeechRunner {
    pub service: *const GufoAudioService,
    pub runner: GufoSpeechRunner,
}

pub const GUFO_API_END_OK: u32 = 0;
pub const GUFO_API_END_MISSING: u32 = 1;
pub const GUFO_API_END_STREAMS: u32 = 2;
pub const GUFO_API_END_REJECTED: u32 = 3;
pub const GUFO_API_END_TOO_LONG: u32 = 4;
pub const GUFO_API_END_INVALID: u32 = 5;
pub const GUFO_API_END_GENERATION: u32 = 6;
pub const GUFO_API_END_THREW: u32 = 7;
pub const GUFO_API_END_UNKNOWN: u32 = 8;

pub const GUFO_API_CHAT_COUNT: u32 = 0;
pub const GUFO_API_CHAT_COUNT_RESPONSES: u32 = 1;
pub const GUFO_API_CHAT_COUNT_MESSAGES: u32 = 2;
pub const GUFO_API_CHAT_RENDER: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiTextEnded {
    pub end: u32,
    pub text: GufoHttpSliceView,
    pub status: c_int,
    pub code: GufoHttpSliceView,
    pub retryable: bool,
    pub has_required_bytes: bool,
    pub has_remaining_bytes: bool,
    pub required_bytes: u64,
    pub remaining_bytes: u64,
    pub count: u64,
    pub tokens: *const u32,
}

pub type GufoApiTextEndedFn = extern "C" fn(out: *mut c_void, ended: *const GufoApiTextEnded);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiLora {
    pub id: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiLoraListing {
    pub id: u64,
    pub path: GufoHttpSliceView,
    pub scale: f32,
    pub task_name: GufoHttpSliceView,
    pub prompt_prefix: GufoHttpSliceView,
    pub steering: GufoHttpSliceView,
}

pub type GufoApiLoraFn = extern "C" fn(out: *mut c_void, adapter: *const GufoApiLoraListing);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiCompletion {
    pub prompt: GufoHttpSliceView,
    pub max_tokens: u32,
    pub sampling: *const GufoChatSampling,
    pub stops: *const GufoHttpSliceView,
    pub stops_len: usize,
    pub lora: *const GufoApiLora,
    pub lora_len: usize,
    pub cache_prompt: bool,
    pub cache_persist: bool,
    pub cache_capture: bool,
    pub stream: bool,
    pub return_progress: bool,
    pub ignore_eos: bool,
    pub has_logprobs: bool,
    pub top_logprobs: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiCompleted {
    pub text: GufoHttpSliceView,
    pub limited: bool,
    pub matched: bool,
    pub cancelled: bool,
    pub stop_sequence: GufoHttpSliceView,
    pub prompt_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub completion_tokens: u64,
    pub ttft_ms: f64,
    pub mean_inter_token_ms: f64,
    pub max_inter_token_ms: f64,
    pub timings: GufoHttpSliceView,
    pub usage: GufoHttpSliceView,
    pub log_details: GufoHttpSliceView,
}

pub type GufoApiCompletedFn = extern "C" fn(out: *mut c_void, completed: *const GufoApiCompleted);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiCaller {
    pub request_id: GufoHttpSliceView,
    pub client: GufoHttpSliceView,
}

/// The text model, without a context unless the server has one.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiTextRunner {
    pub context: *mut c_void,
    pub lora_count: usize,
    pub serves_model:
        Option<unsafe extern "C" fn(context: *mut c_void, name: GufoHttpSliceView) -> c_int>,
    pub check_sampling: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            options: *const GufoChatSampling,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub complete: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            caller: *const GufoApiCaller,
            request: *const GufoApiCompletion,
            cancel: GufoApiCancel,
            completed: GufoApiCompletedFn,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub tokenize: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            caller: *const GufoApiCaller,
            text: GufoHttpSliceView,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub chat: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            caller: *const GufoApiCaller,
            chat_use: u32,
            body: GufoHttpSliceView,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub list_lora: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            adapter: GufoApiLoraFn,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub replace_lora: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            lora: *const GufoApiLora,
            len: usize,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub start_chat: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            caller: *const GufoApiCaller,
            api: u32,
            body: GufoHttpSliceView,
            cancel: GufoApiCancel,
            started: *mut GufoApiStarted,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub start_completion: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            caller: *const GufoApiCaller,
            request: *const GufoApiCompletion,
            cancel: GufoApiCancel,
            started: *mut GufoApiStarted,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub run: Option<
        unsafe extern "C" fn(
            generation: *mut GufoApiGeneration,
            events: *const GufoApiGenerationEvents,
            generated: *mut GufoApiGenerated,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub record: Option<unsafe extern "C" fn(generation: *const GufoApiGeneration)>,
    pub parse_failure: Option<
        unsafe extern "C" fn(
            generation: *mut GufoApiGeneration,
            ended: GufoApiTextEndedFn,
            out: *mut c_void,
        ),
    >,
    pub cancel: Option<unsafe extern "C" fn(generation: *mut GufoApiGeneration)>,
    pub release: Option<unsafe extern "C" fn(generation: *mut GufoApiGeneration)>,
}

/// A request that the text model has admitted, with its result.
#[repr(C)]
pub struct GufoApiGeneration {
    _private: [u8; 0],
}

pub const GUFO_API_BODY_CHAT: u32 = 0;
pub const GUFO_API_BODY_RESPONSES: u32 = 1;
pub const GUFO_API_BODY_MESSAGES: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiToolNamespace {
    pub tool: GufoHttpSliceView,
    pub name: GufoHttpSliceView,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiStarted {
    pub generation: *mut GufoApiGeneration,
    pub model: GufoHttpSliceView,
    pub stream: bool,
    pub include_usage: bool,
    pub return_progress: bool,
    pub cache_persist: bool,
    pub parallel_tool_calls: bool,
    pub has_logprobs: bool,
    pub top_logprobs: u32,
    pub tool_choice: u32,
    pub forced_tool: GufoHttpSliceView,
    pub tools: *const GufoHttpSliceView,
    pub tools_len: usize,
    pub namespaces: *const GufoApiToolNamespace,
    pub namespaces_len: usize,
    pub parse: *const GufoGenerationConfig,
}

impl GufoApiStarted {
    pub const NONE: Self = Self {
        generation: std::ptr::null_mut(),
        model: EMPTY,
        stream: false,
        include_usage: false,
        return_progress: false,
        cache_persist: false,
        parallel_tool_calls: false,
        has_logprobs: false,
        top_logprobs: 0,
        tool_choice: 0,
        forced_tool: EMPTY,
        tools: std::ptr::null(),
        tools_len: 0,
        namespaces: std::ptr::null(),
        namespaces_len: 0,
        parse: std::ptr::null(),
    };
}

const EMPTY: GufoHttpSliceView = GufoHttpSliceView { data: std::ptr::null(), len: 0 };

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiLogprob {
    pub token: GufoHttpSliceView,
    pub logprob: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiTokenLogprobs {
    pub entries: *const GufoApiLogprob,
    pub len: usize,
}

#[repr(C)]
pub struct GufoApiGenerationEvents {
    pub call: *mut c_void,
    pub start: Option<unsafe extern "C" fn(call: *mut c_void) -> bool>,
    pub piece: Option<
        unsafe extern "C" fn(
            call: *mut c_void,
            text: GufoHttpSliceView,
            logprobs: *const GufoApiTokenLogprobs,
        ) -> bool,
    >,
    pub progress: Option<
        unsafe extern "C" fn(
            call: *mut c_void,
            total: usize,
            cached: usize,
            processed: usize,
            time_ms: i64,
        ) -> bool,
    >,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiGenerated {
    pub text: GufoHttpSliceView,
    pub stop_sequence: GufoHttpSliceView,
    pub finish_reason: GufoChatFinishReason,
    pub cancelled: bool,
    pub logprobs: *const GufoApiTokenLogprobs,
    pub logprobs_len: usize,
    pub metrics: *const GufoChatMetrics,
    pub log_details: GufoHttpSliceView,
    pub usage: GufoHttpSliceView,
}

impl GufoApiGenerated {
    pub const NONE: Self = Self {
        text: EMPTY,
        stop_sequence: EMPTY,
        finish_reason: GufoChatFinishReason::Stop,
        cancelled: false,
        logprobs: std::ptr::null(),
        logprobs_len: 0,
        metrics: std::ptr::null(),
        log_details: EMPTY,
        usage: EMPTY,
    };
}

impl GufoApiTextRunner {
    pub const NONE: Self = Self {
        context: std::ptr::null_mut(),
        lora_count: 0,
        serves_model: None,
        check_sampling: None,
        complete: None,
        tokenize: None,
        chat: None,
        list_lora: None,
        replace_lora: None,
        start_chat: None,
        start_completion: None,
        run: None,
        record: None,
        parse_failure: None,
        cancel: None,
        release: None,
    };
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

/// The models behind the realtime socket.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoApiSocketModels {
    pub context: *mut c_void,
    pub converses: bool,
    pub open_transcriber: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            session: *const GufoWsSession,
            id: GufoHttpSliceView,
            transcriber: *mut GufoAudioTranscriber,
        ) -> *mut c_void,
    >,
    pub open_conversation: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            id: GufoHttpSliceView,
            conversation: *mut GufoAudioConversation,
        ) -> *mut c_void,
    >,
    pub close: Option<
        unsafe extern "C" fn(
            model: *mut c_void,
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
    pub device_lost: Option<unsafe extern "C" fn(context: *mut c_void, lost: bool) -> c_int>,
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
    pub media: GufoApiMediaRunner,
    pub video: GufoApiVideoRunner,
    pub speech: GufoApiSpeechRunner,
    pub transcription: GufoApiTranscriptionRunner,
    pub text: GufoApiTextRunner,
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
    pub voice_page: bool,
    pub sockets: GufoApiSocketModels,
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
