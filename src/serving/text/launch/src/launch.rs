//! The steps of the launch.

use crate::options::{self, Draft, Drafter, Options, Reasoning};
use gufo_serve_host::{Exit, LaunchHost, OpenFailure};

/// What a loaded model tells the launch.
#[derive(Clone, Default)]
pub struct Loaded {
    pub context_tokens: u32,
    /// The requests the server runs at once.
    pub sessions: usize,
    /// The model runs on HIP, so the load line reports its GPU memory.
    pub uses_hip: bool,
    /// The fields about speculation in the load line.
    pub speculation: Vec<u8>,
}

/// What the text launch asks of C++ beside [`LaunchHost`]. The callbacks are
/// described in `include/gufo/text_launch.h`.
pub trait TextHost {
    fn warn(&self, component: &str, text: &[u8]);
    fn logs_info(&self) -> bool;
    fn reserve_host_memory(&self);
    fn record_cache_events(&self);
    /// The error is the reason.
    fn open_trace(&self) -> Result<(), Vec<u8>>;
    fn sampling_valid(&self) -> bool;
    fn has_own_mtp(&self) -> bool;
    fn split_tp_address(&self, address: &[u8]) -> Option<(Vec<u8>, u16)>;
    fn set_drafter(&self, draft: &Draft<'_>);
    fn start_loading(&self);
    fn stop_loading(&self);
    fn pair(&self) -> bool;
    /// Ends the process.
    fn fail_rank(&self);
    fn describe(&self) -> Loaded;
    /// Ends the process.
    fn run_worker(&self);
    fn watch_pair(&self);
    fn set_defaults(&self, reasoning: &Reasoning);
}

/// Loads the model, which the host keeps, or returns the exit status after
/// the error was reported.
pub fn launch(
    host: &impl LaunchHost,
    text: &impl TextHost,
    options: &Options<'_>,
) -> Result<(), Exit> {
    let usage = |parts: &[&[u8]]| {
        host.print_error(&[b"Error: ", parts.concat().as_slice()].concat());
        Exit::USAGE
    };
    if !host.prepare_server("llm") {
        return Err(Exit::USAGE);
    }
    let check_only = host.check_only();
    // Before any runner samples the host for its cache budget.
    text.reserve_host_memory();
    if !check_only {
        warn_deprecated(text, options);
    }
    // Progress lines are INFO-tier. Under a quieter threshold --log-progress
    // would be accepted and then silently discarded, so the combination is
    // rejected.
    if options.log_progress && !text.logs_info() {
        return Err(usage(&[b"--log-progress needs --log-level=info or --log-level=debug"]));
    }
    // Before the model loads, so its cache reports every checkpoint.
    if options.cache_events && !check_only {
        text.record_cache_events();
    }
    open_trace(text, options, check_only).map_err(|reason| {
        usage(&[b"cannot open --trace file '", options.trace_path, b"': ", &reason])
    })?;
    if !options.limits.valid() || !text.sampling_valid() {
        return Err(usage(&[b"sampling and scheduling limits are invalid"]));
    }
    let reasoning = options::reasoning(options).map_err(|error| usage(&[error.as_bytes()]))?;
    let Some(mut draft) = options::draft(options) else {
        return Err(usage(&[
            b"speculative backend '",
            options.speculative_backend,
            b"' is not supported by the HTTP server",
        ]));
    };
    if !host.parse_provider_options() {
        return Err(Exit::USAGE);
    }
    if options.model.is_empty() {
        return Err(usage(&[b"--model <PATH> is required"]));
    }
    // A GGUF that carries its own MTP block drafts from itself, as bench and
    // prompt do.
    if draft.drafter == Drafter::Mtp && draft.model_path.is_empty() && text.has_own_mtp() {
        draft.model_path = options.model;
    }
    let tp = &options.tp;
    tp.check(options.lora_given, options.host, options.port, |address| {
        text.split_tp_address(address)
    })
    .map_err(|error| usage(&[error.as_bytes()]))?;
    if check_only {
        return Err(Exit::CHECKED);
    }

    // The disk cache is walked during the load, which can take minutes, and
    // rank 0 of a pair first waits for rank 1. The port answers 503 `Loading
    // model` meanwhile, as llama-server's does, so a supervisor sees a loading
    // server and no refused connection. Rank 1 never serves HTTP.
    if !tp.is_worker() {
        text.start_loading();
    }
    if tp.pairs() {
        if !tp.supported {
            return Err(usage(&[b"this build has no TP=2 support"]));
        }
        if !text.pair() {
            return Err(Exit::FAILED);
        }
    }
    host.load_started("text", options.model);
    text.set_drafter(&draft);
    let opened = host.open_runner(options.model);
    text.stop_loading();
    let runner_name = match opened {
        Ok(name) => name,
        Err(OpenFailure::Threw(_)) => return Err(Exit::RETHROW),
        Err(OpenFailure::Refused(reason)) => {
            host.print_error(
                &[b"Error loading model '", options.model, b"': ", &reason[..]].concat(),
            );
            // A failed load leaves the peer waiting in the pairing.
            if tp.pairs() {
                text.fail_rank();
            }
            return Err(Exit::FAILED);
        }
    };
    let loaded = text.describe();
    let sizes = |rank: &str| {
        format!("{rank} sessions={} context_tokens={}", loaded.sessions, loaded.context_tokens)
    };
    if tp.is_worker() {
        let details = [b"model=", &runner_name[..], sizes(" tp_rank=1").as_bytes()].concat();
        host.load_completed(&details, loaded.uses_hip);
        text.run_worker();
        return Err(Exit::RETHROW);
    }
    if tp.pairs() {
        text.watch_pair();
    }
    text.set_defaults(&reasoning);
    let names = &options.served_names;
    let disk_cache: &[u8] =
        if options.limits.cache_disk_bytes.is_some() { b"enabled" } else { b"off" };
    let mut details = [
        b"model=",
        names.first().copied().unwrap_or(&runner_name),
        sizes("").as_bytes(),
        b" ",
        &loaded.speculation,
        b" disk_cache=",
        disk_cache,
    ]
    .concat();
    if names.len() > 1 {
        details.extend_from_slice(b" served_names=");
        details.extend_from_slice(&names.join(&b','));
    }
    host.load_completed(&details, loaded.uses_hip);
    Ok(())
}

fn warn_deprecated(text: &impl TextHost, options: &Options<'_>) {
    let warn = |component, option, reason| {
        let line =
            format!("event=deprecated_option option={option} action=ignored reason={reason}");
        text.warn(component, line.as_bytes());
    };
    // Every text runner declares a scheduling profile and the host splits
    // prompt passes beside decoders by layers.
    if options.prefill_chunk_given {
        warn("scheduling", "--prefill-chunk", "layered_prefill");
    }
    // Each model sets its draft settings (TextSpeculativeDefaults).
    for (option, given) in [
        ("--draft-tokens", options.draft_tokens_given),
        ("--min-draft-tokens", options.min_draft_tokens_given),
        ("--draft-policy", options.draft_policy_given),
    ] {
        if given {
            warn("speculative", option, "model_owned");
        }
    }
}

/// Before the model loads, so that an unwritable path fails at once and not
/// after the weights are resident.
fn open_trace(
    text: &impl TextHost,
    options: &Options<'_>,
    check_only: bool,
) -> Result<(), Vec<u8>> {
    if options.trace_path.is_empty() {
        return Ok(());
    }
    text.open_trace()?;
    if !check_only {
        let line = [
            b"event=trace_enabled path=",
            options.trace_path,
            b" content=prompts,generated_text,replies",
        ]
        .concat();
        text.warn("trace", &line);
    }
    Ok(())
}
