use gufo_serve_host::GufoServeLaunch;
use std::ffi::c_void;

use crate::GufoCliBytes;
use crate::values::GufoCliLora;
use crate::values::GufoCliLoraFile;
use crate::values::GufoCliSampling;
use crate::values::GufoCliSigned;
use crate::values::GufoCliString;
use crate::values::GufoCliUnsigned;
use gufo_api::GufoServedModel;

pub type GufoCliOpenServerFn = Option<
    unsafe extern "C" fn(
        registry: *mut c_void,
        request: *const GufoCliServeRequest,
        served: *mut GufoServedModel,
        exit_code: *mut i32,
        print_usage: *mut bool,
    ) -> *mut c_void,
>;

pub type GufoCliCloseServerFn = Option<unsafe extern "C" fn(server: *mut c_void)>;

/// `NAME=VALUE`, as `--voice` and `--lora` give it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliServePair {
    pub name: GufoCliBytes,
    pub value: GufoCliBytes,
}

/// The parsed `gufo serve` command line: the server options, the provider
/// options and exactly one non-null modality.
#[repr(C)]
pub struct GufoCliServeRequest {
    /// The version and revision of this program.
    pub version: GufoCliBytes,
    pub server: GufoCliServeServer,
    /// The command provider options were declared for; empty for video.
    pub provider_command: GufoCliBytes,
    pub provider_options: *const GufoCliBytes,
    pub provider_option_count: usize,
    pub llm: *const GufoCliServeLlm,
    pub speech: *const GufoCliServeSpeech,
    /// A model whose service this command owns.
    pub model: *const GufoCliServeModel,
    /// Only check the request, before its model is downloaded.
    pub check_only: bool,
    /// With `check_only`, what runs the model: its provider, or only the
    /// extension when the provider is not known yet.
    pub model_provider: GufoCliBytes,
    pub model_extension: GufoCliBytes,
}

/// The options every modality shares (`ServeServerConfig`). Without `--host`
/// or `--port`, the host applies `HOST` and `PORT` as before.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoCliServeServer {
    pub host: GufoCliString,
    pub port: GufoCliSigned,
    pub session_count: GufoCliUnsigned,
    pub max_connections: GufoCliUnsigned,
    pub max_request_bytes: GufoCliUnsigned,
    pub verbose: bool,
    /// `--log-level`, as the log counts its levels.
    pub log_level: GufoCliUnsigned,
}

/// `GufoCliModelKind`, which C++ reads.
pub type GufoCliModelKind = u32;

/// What C++ needs to open the model of a [`GufoServeLaunch`].
#[repr(C)]
pub struct GufoCliServeModel {
    pub kind: GufoCliModelKind,
    pub launch: GufoServeLaunch,
    pub model: GufoCliBytes,
    pub served_model_name: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub context: usize,
    pub manifest: GufoCliString,
    /// Of a video model, in the order they apply, all of kind 0.
    pub loras: *const GufoCliLoraFile,
    pub lora_count: usize,
}

#[repr(C)]
pub struct GufoCliServeSpeech {
    /// `tts`; otherwise `asr`.
    pub tts: bool,
    pub model: GufoCliBytes,
    pub mmproj: GufoCliBytes,
    pub context: u64,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    /// `--voice NAME=PATH`, in command-line order.
    pub voices: *const GufoCliServePair,
    pub voice_count: usize,
    /// `--voice-text NAME=TEXT|PATH`; names are unique.
    pub voice_texts: *const GufoCliServePair,
    pub voice_text_count: usize,
    /// `--voice-lang NAME=LANGUAGE`; names are unique.
    pub voice_languages: *const GufoCliServePair,
    pub voice_language_count: usize,
}

/// Options left unset keep the C++ defaults.
/// Sampling options that are set are the ones the command line supplied.
#[repr(C)]
pub struct GufoCliServeLlm {
    pub model: GufoCliBytes,
    pub lora: GufoCliLora,
    /// `--mmproj`.
    pub vision_model_path: GufoCliBytes,
    pub served_model_names: *const GufoCliBytes,
    pub served_model_name_count: usize,
    pub max_context: GufoCliUnsigned,
    pub enable_yarn: bool,
    pub max_tokens: GufoCliSigned,
    pub sampling: GufoCliSampling,
    /// `--think`.
    pub reasoning_mode: GufoCliString,
    pub reasoning_effort: GufoCliString,
    pub preserve_thinking: GufoCliString,
    pub reasoning_budget: GufoCliSigned,
    /// `--speculative`; empty when not given.
    pub speculative_backend: GufoCliBytes,
    pub dflash_model_path: GufoCliBytes,
    pub dspark_model_path: GufoCliBytes,
    pub mtp_model_path: GufoCliBytes,
    /// Deprecated options given on the command line; each is logged and
    /// ignored.
    pub draft_policy_given: bool,
    pub draft_tokens_given: bool,
    pub min_draft_tokens_given: bool,
    pub prefill_chunk_given: bool,
    pub max_pending_requests: GufoCliUnsigned,
    pub max_pending_requests_per_client: GufoCliUnsigned,
    pub request_timeout_ms: GufoCliUnsigned,
    pub stall_timeout_ms: GufoCliUnsigned,
    pub max_output_bytes: GufoCliUnsigned,
    pub max_buffered_output_bytes: GufoCliUnsigned,
    pub max_buffered_output_bytes_total: GufoCliUnsigned,
    /// `--cache-ram-bytes`: `off`, or the byte count, of which 0 is automatic.
    pub cache_ram_off: bool,
    pub cache_ram_bytes: GufoCliUnsigned,
    pub cache_disk_directory: GufoCliBytes,
    /// `--cache-ram-reserve-bytes`: RAM left to the OS and other processes.
    pub cache_ram_reserve_bytes: GufoCliUnsigned,
    /// `--cache-min-tokens`: shorter prompts keep no checkpoint.
    pub cache_min_tokens: GufoCliUnsigned,
    pub cache_disk_bytes: GufoCliUnsigned,
    pub cache_disk_staging_bytes: GufoCliUnsigned,
    /// `--cache-disk-max-age`, already checked, in seconds.
    pub cache_disk_max_age_seconds: GufoCliUnsigned,
    /// `--cache-events`: the experimental cache listing and event routes.
    pub cache_events: bool,
    pub log_progress: bool,
    pub trace_path: GufoCliBytes,
    /// `--tp-*`: one rank of a TP=2 pair.
    pub tp_world_size: GufoCliUnsigned,
    pub tp_rank: GufoCliUnsigned,
    pub tp_bind: GufoCliBytes,
    pub tp_peer: GufoCliBytes,
    pub tp_token_file: GufoCliBytes,
    /// Empty when not given.
    pub tp_transport: GufoCliBytes,
    pub tp_rdma_device: GufoCliBytes,
    pub tp_rdma_port: GufoCliUnsigned,
    pub tp_gid_index: GufoCliUnsigned,
    /// Any `--tp-*` option other than `--tp-world-size` was given, even with
    /// its default value.
    pub tp_options_given: bool,
}
