//! `gufo serve llm`, the default modality (`TextServeConfig`).

use super::{Modality, signed, string, texts, unsigned};
use crate::options::command::{Bytes, path, text};
use crate::options::draft::{DEPRECATED, MTP_MODEL_HELP};
use crate::options::lora::Lora;
use crate::options::sampling::Sampling;
use crate::options::values::bytes;
use clap::{ArgMatches, Command};
use gufo_program_model::{GufoCliBytes, GufoCliServeLlm};

/// The parsed options; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq, clap::Args)]
pub(crate) struct Config {
    /// Model ID, or path to a GGUF model file (required)
    #[arg(short, long, value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub model: Option<Bytes>,
    /// Qwen BF16 vision sidecar (auto-discovered beside model)
    #[arg(long = "mmproj", value_name = "PATH", value_parser = path(), help_heading = "Model")]
    pub vision_model_path: Option<Bytes>,
    /// Model identifier exposed by the OpenAI API (repeatable; the first is primary)
    #[arg(long = "served-model-name", value_name = "ID", value_parser = text())]
    #[arg(help_heading = "Model")]
    pub served_model_names: Vec<Bytes>,
    /// Context tokens per session (default: 0 = model native context)
    #[arg(short = 'c', long = "context", value_name = "N", help_heading = "Model")]
    pub max_context: Option<u32>,
    /// Flash-Next: YaRN for --context above the native 262144; each session stays native until it
    /// holds more than 262144 tokens
    #[arg(long, help_heading = "Model")]
    pub enable_yarn: bool,
    /// Default new-token limit (default: -1 = until EOS or context full)
    #[arg(short = 'n', long, value_name = "N", allow_negative_numbers = true)]
    #[arg(help_heading = "Sampling Defaults")]
    pub max_tokens: Option<i64>,
    #[command(flatten)]
    pub sampling: Sampling,
    /// Default reasoning mode: on, off, or auto (default: model)
    #[arg(long = "think", value_name = "MODE", value_parser = text())]
    #[arg(help_heading = "Reasoning Defaults")]
    pub reasoning_mode: Option<Bytes>,
    /// Default effort: auto, minimal, low, medium, high, xhigh, or max
    #[arg(long, value_name = "LEVEL", value_parser = text(), help_heading = "Reasoning Defaults")]
    pub reasoning_effort: Option<Bytes>,
    /// Replay prior reasoning: on, off, or auto
    #[arg(long, value_name = "MODE", value_parser = text(), help_heading = "Reasoning Defaults")]
    pub preserve_thinking: Option<Bytes>,
    /// Reasoning tokens before </think> is forced: -1 unlimited, 0 none (default: -1)
    #[arg(long, value_name = "N", allow_negative_numbers = true)]
    #[arg(help_heading = "Reasoning Defaults")]
    pub reasoning_budget: Option<i64>,
    /// HTTP draft backend: dspark, dflash2, mtp, or off
    #[arg(long = "speculative", value_name = "MODE", value_parser = text(), default_value = "")]
    #[arg(help_heading = "Speculative")]
    pub speculative_backend: Bytes,
    /// Path to the DFlash2 drafter
    #[arg(long = "dflash-model", value_name = "PATH", value_parser = path())]
    #[arg(help_heading = "Speculative")]
    pub dflash_model_path: Option<Bytes>,
    #[arg(long, value_name = "POLICY", value_parser = text(), help = DEPRECATED)]
    #[arg(help_heading = "Speculative")]
    pub draft_policy: Option<Bytes>,
    /// Path to DeepSeek V4.1 Flash DSpark draft GGUF file
    #[arg(long = "dspark-model", value_name = "PATH", value_parser = path())]
    #[arg(help_heading = "Speculative")]
    pub dspark_model_path: Option<Bytes>,
    #[arg(long = "mtp-model", value_name = "PATH", value_parser = path(), help = MTP_MODEL_HELP)]
    #[arg(help_heading = "Speculative")]
    pub mtp_model_path: Option<Bytes>,
    #[arg(short = 'd', long, value_name = "N", help = DEPRECATED, help_heading = "Speculative")]
    pub draft_tokens: Option<u64>,
    #[arg(long, value_name = "N", help = DEPRECATED, help_heading = "Speculative")]
    pub min_draft_tokens: Option<u64>,
    /// Deprecated and ignored: prompts beside decoders are split by layers
    #[arg(long = "prefill-chunk", value_name = "N", help_heading = "Scheduling")]
    pub prefill_chunk: Option<u64>,
    /// Maximum queued generation requests; 0 rejects when every session is busy (default: 16)
    #[arg(long = "max-pending", value_name = "N", help_heading = "Scheduling")]
    pub max_pending_requests: Option<u64>,
    /// Maximum queued requests per client IP (default: --max-pending)
    #[arg(long = "max-pending-per-client", value_name = "N", help_heading = "Scheduling")]
    pub max_pending_requests_per_client: Option<u64>,
    /// Queue plus generation timeout; 0 disables it (default: 0)
    #[arg(long = "request-timeout-ms", value_name = "MS", help_heading = "Scheduling")]
    pub request_timeout_ms: Option<u64>,
    /// Exit as device_lost when generation makes no progress for this long; at least 60000, 0
    /// disables it (default: 0)
    #[arg(long = "stall-timeout-ms", value_name = "MS", help_heading = "Scheduling")]
    pub stall_timeout_ms: Option<u64>,
    /// Maximum generated bytes per request (default: 1048576)
    #[arg(long = "max-output-bytes", value_name = "N", help_heading = "Scheduling")]
    pub max_output_bytes: Option<u64>,
    /// Maximum queued stream bytes per request (default: 65536)
    #[arg(long = "max-buffered-output-bytes", value_name = "N", help_heading = "Scheduling")]
    pub max_buffered_output_bytes: Option<u64>,
    /// Maximum queued stream bytes across requests (default: 262144)
    #[arg(long = "max-buffered-output-total", value_name = "N", help_heading = "Scheduling")]
    pub max_buffered_output_bytes_total: Option<u64>,
    /// Retained RAM-cache byte budget (default: 0 = auto: half of free RAM, at most 32 GiB;
    /// explicit values may use free RAM minus 4 GiB). off keeps no RAM checkpoints and commits no
    /// cache memory; sessions still reuse their own live state, and --cache-disk still works (Qwen
    /// and Flash-Next then use up to 512 MiB of backing for disk captures)
    #[arg(long = "cache-ram-bytes", value_name = "N|off", value_parser = cache_ram)]
    #[arg(help_heading = "Cache")]
    pub cache_ram: Option<CacheRam>,
    /// RAM the cache leaves to the OS and other processes (default: 4294967296). When set, the
    /// automatic RAM-cache budget uses all free RAM above it instead of half, without the 32 GiB
    /// cap; the cache gives memory back when other processes push free RAM below it
    #[arg(long = "cache-ram-reserve-bytes", value_name = "N", help_heading = "Cache")]
    pub cache_ram_reserve_bytes: Option<u64>,
    /// Prompts shorter than N tokens keep no checkpoint in RAM or on disk, so they never displace
    /// another conversation's. They still reuse existing checkpoints and their session's live state
    /// (default: 0 = every prompt may keep checkpoints)
    #[arg(long = "cache-min-tokens", value_name = "N", help_heading = "Cache")]
    pub cache_min_tokens: Option<u64>,
    /// Opt-in restart-safe continuation cache directory (Flash-Next: owned by one process)
    #[arg(long = "cache-disk", value_name = "DIR", value_parser = path(), help_heading = "Cache")]
    pub cache_disk_directory: Option<Bytes>,
    /// Retained disk-cache byte budget (default: 8589934592)
    #[arg(long = "cache-disk-bytes", value_name = "N", help_heading = "Cache")]
    pub cache_disk_bytes: Option<u64>,
    /// Flash-Next: pinned disk transfer buffer allocated at startup within the RAM ceiling, not a
    /// checkpoint size limit (default: 0 = 8 MiB). Other models: RAM limit for queued snapshots and
    /// each disk read (default: 0 = auto, at most the disk budget and 1/8 available RAM)
    #[arg(long = "cache-disk-staging-bytes", value_name = "N", help_heading = "Cache")]
    pub cache_disk_staging_bytes: Option<u64>,
    /// Retire a disk checkpoint not stored or restored for DURATION: a whole number followed by s,
    /// m, h or d, such as 24h (default: no limit)
    #[arg(long = "cache-disk-max-age", value_name = "DURATION", value_parser = seconds)]
    #[arg(help_heading = "Cache")]
    pub cache_disk_max_age_seconds: Option<u64>,
    /// Serve the experimental GET /cache listing and GET /cache/events stream of retained
    /// checkpoints
    #[arg(long, help_heading = "Cache")]
    pub cache_events: bool,
    /// Log live prefill and decode progress (needs --log-level=info or debug)
    #[arg(long, help_heading = "Logging")]
    pub log_progress: bool,
    /// Append text request bodies, rendered prompts, generated text and replies to PATH as JSON
    /// Lines; the file holds client content
    #[arg(long = "trace", value_name = "PATH", value_parser = path(), help_heading = "Logging")]
    pub trace_path: Option<Bytes>,
    #[command(flatten)]
    pub tp: Tp,
    #[command(flatten)]
    pub lora: Lora,
}

/// The options of a tensor-parallel pair.
#[derive(Debug, Clone, Default, PartialEq, Eq, clap::Args)]
#[command(next_help_heading = "Tensor Parallel (TP=2)")]
pub(crate) struct Tp {
    /// Hosts that split the model's weights: 1, or 2 for a TP=2 pair (Flash-Next; default: 1)
    #[arg(long, value_name = "N")]
    pub tp_world_size: Option<u32>,
    /// This host's rank: 0 serves HTTP, 1 runs rank 0's model calls and serves nothing (default: 0)
    #[arg(long, value_name = "N")]
    pub tp_rank: Option<u32>,
    /// Rank 0: address to accept rank 1 on, using PORT to PORT+2
    #[arg(long, value_name = "ADDR:PORT", value_parser = text())]
    pub tp_bind: Option<Bytes>,
    /// Rank 1: rank 0's --tp-bind
    #[arg(long, value_name = "HOST:PORT", value_parser = text())]
    pub tp_peer: Option<Bytes>,
    /// File holding the pair's shared secret, 32 to 4096 random bytes; both ranks read the same
    /// contents. It must belong to the serving user and be private to it (mode 0600 or 0400)
    #[arg(long, value_name = "PATH", value_parser = path())]
    pub tp_token_file: Option<Bytes>,
    /// How the pair's control and cache connections carry frames: tcp or rdma (default: rdma when
    /// the ranks find an RDMA device pair, otherwise tcp)
    #[arg(long, value_name = "MODE", value_parser = text())]
    pub tp_transport: Option<Bytes>,
    /// RDMA device of the tensor exchanges (default: a device on the same cable as the peer's, from
    /// node_desc)
    #[arg(long, value_name = "NAME", value_parser = text())]
    pub tp_rdma_device: Option<Bytes>,
    /// RDMA device port (default: 1)
    #[arg(long, value_name = "N")]
    pub tp_rdma_port: Option<u32>,
    /// RDMA GID index (default: 0 on InfiniBand, the port's RoCE v2 GID on RoCE)
    #[arg(long, value_name = "N")]
    pub tp_gid_index: Option<u32>,
}

impl Tp {
    /// Whether the command line gave one beside the world size.
    pub(crate) fn given(&self) -> bool {
        Self { tp_world_size: None, ..self.clone() } != Self::default()
    }
}

/// `--cache-ram-bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheRam {
    Off,
    Bytes(u64),
}

fn cache_ram(text: &str) -> Result<CacheRam, &'static str> {
    match text {
        "off" => Ok(CacheRam::Off),
        _ => {
            text.parse().map(CacheRam::Bytes).map_err(|_| "must be off or a byte count (0 = auto)")
        }
    }
}

/// The arrays a `GufoCliServeLlm` points into.
pub(crate) struct Ffi {
    _names: Vec<GufoCliBytes>,
    _files: Vec<gufo_program_model::GufoCliLoraFile>,
}

impl Config {
    /// The C mirror, valid while `self` and the returned `Ffi` live.
    pub(crate) fn ffi(&self) -> (GufoCliServeLlm, Ffi) {
        let names = texts(&self.served_model_names);
        let (lora, files) = self.lora.ffi();
        let config = GufoCliServeLlm {
            lora,
            model: bytes(&self.model),
            vision_model_path: bytes(&self.vision_model_path),
            served_model_names: names.as_ptr(),
            served_model_name_count: names.len(),
            max_context: unsigned(self.max_context.map(u64::from)),
            enable_yarn: self.enable_yarn,
            max_tokens: signed(self.max_tokens),
            sampling: self.sampling.ffi(),
            reasoning_mode: string(&self.reasoning_mode),
            reasoning_effort: string(&self.reasoning_effort),
            preserve_thinking: string(&self.preserve_thinking),
            reasoning_budget: signed(self.reasoning_budget),
            speculative_backend: GufoCliBytes::new(&self.speculative_backend),
            dflash_model_path: bytes(&self.dflash_model_path),
            dspark_model_path: bytes(&self.dspark_model_path),
            mtp_model_path: bytes(&self.mtp_model_path),
            draft_policy_given: self.draft_policy.is_some(),
            draft_tokens_given: self.draft_tokens.is_some(),
            min_draft_tokens_given: self.min_draft_tokens.is_some(),
            prefill_chunk_given: self.prefill_chunk.is_some(),
            max_pending_requests: unsigned(self.max_pending_requests),
            // As many as --max-pending unless given.
            max_pending_requests_per_client: unsigned(
                self.max_pending_requests_per_client.or(self.max_pending_requests),
            ),
            request_timeout_ms: unsigned(self.request_timeout_ms),
            stall_timeout_ms: unsigned(self.stall_timeout_ms),
            max_output_bytes: unsigned(self.max_output_bytes),
            max_buffered_output_bytes: unsigned(self.max_buffered_output_bytes),
            max_buffered_output_bytes_total: unsigned(self.max_buffered_output_bytes_total),
            cache_ram_off: self.cache_ram == Some(CacheRam::Off),
            cache_ram_bytes: unsigned(match self.cache_ram {
                Some(CacheRam::Bytes(bytes)) => Some(bytes),
                _ => None,
            }),
            cache_disk_directory: bytes(&self.cache_disk_directory),
            cache_ram_reserve_bytes: unsigned(self.cache_ram_reserve_bytes),
            cache_min_tokens: unsigned(self.cache_min_tokens),
            cache_disk_bytes: unsigned(self.cache_disk_bytes),
            cache_disk_staging_bytes: unsigned(self.cache_disk_staging_bytes),
            cache_disk_max_age_seconds: unsigned(self.cache_disk_max_age_seconds),
            cache_events: self.cache_events,
            log_progress: self.log_progress,
            trace_path: bytes(&self.trace_path),
            tp_world_size: unsigned(self.tp.tp_world_size.map(u64::from)),
            tp_rank: unsigned(self.tp.tp_rank.map(u64::from)),
            tp_bind: bytes(&self.tp.tp_bind),
            tp_peer: bytes(&self.tp.tp_peer),
            tp_token_file: bytes(&self.tp.tp_token_file),
            tp_transport: bytes(&self.tp.tp_transport),
            tp_rdma_device: bytes(&self.tp.tp_rdma_device),
            tp_rdma_port: unsigned(self.tp.tp_rdma_port.map(u64::from)),
            tp_gid_index: unsigned(self.tp.tp_gid_index.map(u64::from)),
            tp_options_given: self.tp.given(),
        };
        (config, Ffi { _names: names, _files: files })
    }
}

/// `--cache-disk-max-age`: a positive whole number of seconds, minutes, hours
/// or days, in seconds.
pub(crate) fn duration_seconds(value: &[u8]) -> Option<u64> {
    let (&unit, digits) = value.split_last()?;
    let scale = match unit {
        b's' => 1,
        b'm' => 60,
        b'h' => 60 * 60,
        b'd' => 24 * 60 * 60,
        _ => return None,
    };
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let count: u64 = std::str::from_utf8(digits).ok()?.parse().ok()?;
    // Seconds the C++ side holds in a signed 64-bit count.
    count.checked_mul(scale).filter(|&seconds| seconds > 0 && seconds <= i64::MAX as u64)
}

fn seconds(text: &str) -> Result<u64, &'static str> {
    duration_seconds(text.as_bytes())
        .ok_or("must be a positive whole number followed by s, m, h or d, such as 24h")
}

impl super::Config for Config {
    fn names(&mut self) -> &mut Vec<Bytes> {
        &mut self.served_model_names
    }
    fn describe(command: Command, _: &[u8]) -> Command {
        command.mut_args(|arg| match arg.get_help_heading() {
            Some("Sampling") => arg.help_heading("Sampling Defaults"),
            _ => arg,
        })
    }
    fn finish(&mut self, _: &[u8], matches: &ArgMatches) -> Result<(), String> {
        self.lora.order(matches);
        Ok(())
    }
    fn modality(self) -> Modality {
        Modality::Text(Box::new(self))
    }
}
