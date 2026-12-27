//! The `/metrics` series of the text model, for the whole process: several
//! schedulers add to them while a model is replaced.

use crate::abi::{FINISH_LENGTH, GufoSchedulerNumbers};
use crate::sync::lock;
use gufo_metrics::{Family, Kind, Registry, Series, Value};
use std::ops::Deref;
use std::sync::{Arc, Mutex, OnceLock};

/// Prompts can wait or prefill for minutes, so the range reaches 20 minutes.
const REQUEST_SECONDS: &[f64] = &[
    0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0,
];
const TOKEN_SECONDS: &[f64] =
    &[0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];
const DECODE_ROWS: &[f64] = &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0, 32.0, 64.0];
const REQUEST_TOKENS: &[f64] = &[
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    512.0,
    1024.0,
    2048.0,
    4096.0,
    8192.0,
    16384.0,
    32768.0,
    65536.0,
    131_072.0,
    262_144.0,
    524_288.0,
    1_048_576.0,
];
const COMPLETIONS: &[f64] = &[1.0];

/// One series.
pub struct Cell(Arc<Series>);

impl Deref for Cell {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.0.value
    }
}

/// Registers families whose names and labels are constants, so that a
/// refusal is a bug.
#[derive(Default)]
struct Builder(Registry);

impl Builder {
    fn family(&self, kind: Kind, name: &str, help: &str, bounds: &[f64]) -> Arc<Family> {
        self.0.add_family(kind, name, help, bounds).expect("a valid, unregistered family")
    }

    fn single(&self, kind: Kind, name: &str, help: &str) -> Cell {
        series(&self.family(kind, name, help, &[]), &[])
    }

    fn count(&self, name: &str, help: &str) -> Cell {
        self.single(Kind::CounterU64, name, help)
    }

    fn histogram(&self, name: &str, help: &str, bounds: &[f64]) -> Cell {
        series(&self.family(Kind::Histogram, name, help, bounds), &[])
    }
}

fn series(family: &Family, labels: &[(&str, &str)]) -> Cell {
    Cell(family.add_series(labels).expect("valid, unregistered labels"))
}

/// Families shown only while the model has what they describe.
struct Optional<'a> {
    builder: &'a Builder,
    families: Vec<Arc<Family>>,
}

impl<'a> Optional<'a> {
    fn new(builder: &'a Builder) -> Self {
        Self { builder, families: Vec::new() }
    }

    fn add(&mut self, kind: Kind, name: &str, help: &str) -> Cell {
        let family = self.builder.family(kind, name, help, &[]);
        family.set_visible(false);
        let cell = series(&family, &[]);
        self.families.push(family);
        cell
    }
}

fn show(families: &[Arc<Family>], visible: bool) {
    for family in families {
        family.set_visible(visible);
    }
}

/// Session state that the sessions share.
struct SharedState {
    bytes: Cell,
    charged_bytes: Cell,
    reclaimable_bytes: Cell,
    max_prompt_tokens: Cell,
    waits: Cell,
    pauses: Cell,
    preemptions: Cell,
    families: Vec<Arc<Family>>,
}

/// Host memory for prompts.
struct PromptState {
    budget_bytes: Cell,
    reserved_bytes: Cell,
    available_bytes: Cell,
    families: Vec<Arc<Family>>,
}

/// One session's share of the scheduled tokens and time, labelled by its index
/// in the session pool.
pub struct SlotMetrics {
    pub prompt_tokens: Cell,
    pub prefill_seconds: Cell,
    pub generated_tokens: Cell,
    pub decode_seconds: Cell,
    pub draft_tokens: Cell,
    pub draft_accepted_tokens: Cell,
}

struct SlotFamilies {
    prompt_tokens: Arc<Family>,
    prefill_seconds: Arc<Family>,
    generated_tokens: Arc<Family>,
    decode_seconds: Arc<Family>,
    draft_tokens: Arc<Family>,
    draft_accepted_tokens: Arc<Family>,
}

/// What a scrape reads from the model.
#[derive(Debug, Clone, Copy, Default)]
pub struct Gauges {
    /// Prompt and generated tokens of the running requests, and the most all
    /// sessions hold together.
    pub used_tokens: usize,
    pub capacity_tokens: usize,
    pub shared: Option<SharedStateGauges>,
    pub budget: Option<PromptStateGauges>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SharedStateGauges {
    pub shared_bytes: u64,
    pub charged_bytes: u64,
    pub reclaimable_bytes: u64,
    pub max_prompt_tokens: u64,
    pub waits: u64,
    pub pauses: u64,
    pub preemptions: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PromptStateGauges {
    pub budget_bytes: u64,
    pub used_bytes: u64,
    pub available_bytes: u64,
}

/// Schedulers add their own changes to the request gauges, so one that drains
/// and its replacement both contribute.
pub struct TextMetrics {
    pub(crate) registry: Registry,
    pub(crate) device_lost: Cell,
    pub(crate) prompt_tokens: Cell,
    cached_prompt_tokens: Cell,
    prompt_seconds: Cell,
    pub(crate) generated_tokens: Cell,
    generated_seconds: Cell,
    max_sequence_tokens: Cell,
    pub(crate) draft_rounds: Cell,
    pub(crate) draft_tokens: Cell,
    pub(crate) draft_accepted_tokens: Cell,
    pub(crate) lookup_tokens: Cell,
    pub(crate) lookup_accepted_tokens: Cell,
    last_prompt_speed: Cell,
    last_generated_speed: Cell,
    pub(crate) requests_processing: Cell,
    pub(crate) requests_deferred: Cell,
    kv_cache_usage_ratio: Cell,
    pub(crate) queue_seconds: Cell,
    pub(crate) first_token_seconds: Cell,
    request_seconds: Cell,
    time_per_output_token_seconds: Cell,
    pub(crate) inter_token_seconds: Cell,
    decode_submission_rows: Cell,
    request_prefill_seconds: Cell,
    request_decode_seconds: Cell,
    request_prompt_tokens: Cell,
    request_generation_tokens: Cell,
    request_params_n: Cell,
    request_params_max_tokens: Cell,
    pub(crate) prefix_cache_queries: Cell,
    pub(crate) prefix_cache_hits: Cell,
    pub(crate) logical_prompt_tokens: Cell,
    finished_stop: Cell,
    finished_length: Cell,
    pub(crate) request_preemptions: Cell,
    shared_state: SharedState,
    prompt_state: PromptState,
    slot_families: SlotFamilies,
    /// Never freed; as many as the largest session pool so far.
    slots: Mutex<Vec<&'static SlotMetrics>>,
    /// One scrape at a time: the gauges it sets are the process's.
    scrape: Mutex<()>,
}

impl TextMetrics {
    /// The process's series, never freed.
    pub fn get() -> &'static Self {
        static METRICS: OnceLock<TextMetrics> = OnceLock::new();
        METRICS.get_or_init(Self::new)
    }

    /// `/metrics` lists the families in the order they are added here.
    pub(crate) fn new() -> Self {
        let add = Builder::default();
        let device_lost = add.count("gufo_device_lost_total", "Confirmed GPU context losses");
        let prompt_tokens = add.count(
            "llamacpp:prompt_tokens_total",
            "Total prompt tokens processed, excluding cache hits",
        );
        let cached_prompt_tokens = add
            .count("llamacpp:prompt_tokens_cached_total", "Total prompt tokens reused from cache");
        let prompt_seconds =
            add.single(Kind::CounterF64, "llamacpp:prompt_seconds_total", "Prompt process time");
        let generated_tokens =
            add.count("llamacpp:tokens_predicted_total", "Total tokens generated");
        let generated_seconds = add.single(
            Kind::CounterF64,
            "llamacpp:tokens_predicted_seconds_total",
            "Predict process time",
        );
        let max_sequence_tokens = add.count("llamacpp:n_tokens_max", "Largest observed n_tokens.");
        let draft_rounds = add.count(
            "llamacpp:spec_decode_num_drafts_total",
            "Total speculative verification rounds",
        );
        let draft_tokens =
            add.count("llamacpp:spec_decode_num_draft_tokens_total", "Total draft tokens proposed");
        let draft_accepted_tokens = add
            .count("llamacpp:spec_decode_num_accepted_tokens_total", "Total draft tokens accepted");
        let lookup_tokens =
            add.count("gufo_spec_lookup_tokens_total", "Total prompt-lookup copies proposed");
        let lookup_accepted_tokens = add
            .count("gufo_spec_lookup_accepted_tokens_total", "Total prompt-lookup copies accepted");
        let last_prompt_speed = add.single(
            Kind::GaugeF64,
            "llamacpp:prompt_tokens_seconds",
            "Prompt processing speed in tokens per second",
        );
        let last_generated_speed = add.single(
            Kind::GaugeF64,
            "llamacpp:predicted_tokens_seconds",
            "Generation speed in tokens per second",
        );
        let requests_processing = add.single(
            Kind::GaugeI64,
            "llamacpp:requests_processing",
            "Number of admitted requests, including cache preparation",
        );
        let requests_deferred = add.single(
            Kind::GaugeI64,
            "llamacpp:requests_deferred",
            "Number of requests waiting for a session",
        );
        let kv_cache_usage_ratio = add.single(
            Kind::GaugeF64,
            "llamacpp:kv_cache_usage_ratio",
            "In-flight prompt and generated tokens over sessions times context; excludes \
             retained cache",
        );
        let queue_seconds = add.histogram(
            "gufo_request_queue_seconds",
            "Time from request arrival until a session admits it, including cache preparation; \
             requests that end before admission are not counted",
            REQUEST_SECONDS,
        );
        let first_token_seconds = add.histogram(
            "gufo_time_to_first_token_seconds",
            "Time from request arrival until the first generated token; requests that end before \
             one are not counted",
            REQUEST_SECONDS,
        );
        let request_seconds = add.histogram(
            "gufo_e2e_request_latency_seconds",
            "Time from request arrival until successful engine completion",
            REQUEST_SECONDS,
        );
        let time_per_output_token_seconds = add.histogram(
            "gufo_time_per_output_token_seconds",
            "Mean time between generated tokens in a successful request with at least two \
             generated tokens",
            TOKEN_SECONDS,
        );
        let inter_token_seconds = add.histogram(
            "gufo_inter_token_latency_seconds",
            "Time between consecutive generated tokens within a request",
            TOKEN_SECONDS,
        );
        let decode_submission_rows = add.histogram(
            "gufo_decode_submission_rows",
            "Rows submitted per text runner decode call, including failed calls",
            DECODE_ROWS,
        );
        let request_prefill_seconds = add.histogram(
            "gufo_request_prefill_time_seconds",
            "Timed prefill work per successful request",
            REQUEST_SECONDS,
        );
        let request_decode_seconds = add.histogram(
            "gufo_request_decode_time_seconds",
            "Timed decode work per successful request",
            REQUEST_SECONDS,
        );
        let request_prompt_tokens = add.histogram(
            "gufo_request_prompt_tokens",
            "Prompt tokens per successful request, including cached tokens",
            REQUEST_TOKENS,
        );
        let request_generation_tokens = add.histogram(
            "gufo_request_generation_tokens",
            "Generated tokens per successful request",
            REQUEST_TOKENS,
        );
        let request_params_n = add.histogram(
            "gufo_request_params_n",
            "Number of completions requested per successful request",
            COMPLETIONS,
        );
        let request_params_max_tokens = add.histogram(
            "gufo_request_params_max_tokens",
            "Positive output token limit per successful request before engine caps, including \
             configured defaults",
            REQUEST_TOKENS,
        );
        let prefix_cache_queries = add.count(
            "gufo_prefix_cache_queries_total",
            "Prompt tokens queried on successful cache-enabled admission",
        );
        let prefix_cache_hits = add.count(
            "gufo_prefix_cache_hits_total",
            "Prompt tokens reused on successful cache-enabled admission",
        );
        let logical_prompt_tokens = add.count(
            "gufo_prompt_tokens_total",
            "Total prompt tokens admitted, including cached tokens",
        );
        let finished = add.family(
            Kind::CounterU64,
            "gufo_request_success_total",
            "Successful requests by finish reason",
            &[],
        );
        let finished_stop = series(&finished, &[("finished_reason", "stop")]);
        let finished_length = series(&finished, &[("finished_reason", "length")]);
        let request_preemptions = add.count(
            "gufo_request_preemptions_total",
            "Requests stopped to free shared session state",
        );

        let mut shared = Optional::new(&add);
        let shared_state = SharedState {
            bytes: shared.add(
                Kind::GaugeU64,
                "gufo_shared_state_bytes",
                "Session state the configured sessions share when they do not all fit at full \
                 context",
            ),
            charged_bytes: shared.add(
                Kind::GaugeU64,
                "gufo_shared_state_charged_bytes",
                "Shared session state charged to sessions",
            ),
            reclaimable_bytes: shared.add(
                Kind::GaugeU64,
                "gufo_shared_state_reclaimable_bytes",
                "Charged session state held by idle sessions or mapped past a session's need",
            ),
            max_prompt_tokens: shared.add(
                Kind::GaugeU64,
                "gufo_shared_state_max_prompt_tokens",
                "Longest prompt the shared session state holds",
            ),
            waits: shared.add(
                Kind::CounterU64,
                "gufo_shared_state_waits_total",
                "Requests that waited for shared session state",
            ),
            pauses: shared.add(
                Kind::CounterU64,
                "gufo_shared_state_pauses_total",
                "Decoding requests paused until shared session state freed",
            ),
            preemptions: shared.add(
                Kind::CounterU64,
                "gufo_shared_state_preemptions_total",
                "Requests stopped with memory_pressure so others could continue",
            ),
            families: shared.families,
        };
        let mut prompt = Optional::new(&add);
        let prompt_state = PromptState {
            budget_bytes: prompt.add(
                Kind::GaugeU64,
                "gufo_prompt_state_budget_bytes",
                "Host RAM prompt state may claim before admission refuses",
            ),
            reserved_bytes: prompt.add(
                Kind::GaugeU64,
                "gufo_prompt_state_reserved_bytes",
                "Host prompt state charged to in-flight requests",
            ),
            available_bytes: prompt.add(
                Kind::GaugeU64,
                "gufo_prompt_state_available_bytes",
                "Remaining host prompt state budget",
            ),
            families: prompt.families,
        };
        let slot_families = SlotFamilies {
            prompt_tokens: add.family(
                Kind::CounterU64,
                "gufo_slot_prompt_tokens_total",
                "Prompt tokens prefilled by each session, excluding cache hits",
                &[],
            ),
            prefill_seconds: add.family(
                Kind::CounterF64,
                "gufo_slot_prefill_seconds_total",
                "Timed prefill work of each session's requests",
                &[],
            ),
            generated_tokens: add.family(
                Kind::CounterU64,
                "gufo_slot_generated_tokens_total",
                "Tokens generated by each session",
                &[],
            ),
            decode_seconds: add.family(
                Kind::CounterF64,
                "gufo_slot_decode_seconds_total",
                "Timed decode work of each session's requests",
                &[],
            ),
            draft_tokens: add.family(
                Kind::CounterU64,
                "gufo_slot_draft_tokens_total",
                "Draft tokens proposed by each session",
                &[],
            ),
            draft_accepted_tokens: add.family(
                Kind::CounterU64,
                "gufo_slot_draft_accepted_tokens_total",
                "Draft tokens accepted by each session",
                &[],
            ),
        };

        Self {
            registry: add.0,
            device_lost,
            prompt_tokens,
            cached_prompt_tokens,
            prompt_seconds,
            generated_tokens,
            generated_seconds,
            max_sequence_tokens,
            draft_rounds,
            draft_tokens,
            draft_accepted_tokens,
            lookup_tokens,
            lookup_accepted_tokens,
            last_prompt_speed,
            last_generated_speed,
            requests_processing,
            requests_deferred,
            kv_cache_usage_ratio,
            queue_seconds,
            first_token_seconds,
            request_seconds,
            time_per_output_token_seconds,
            inter_token_seconds,
            decode_submission_rows,
            request_prefill_seconds,
            request_decode_seconds,
            request_prompt_tokens,
            request_generation_tokens,
            request_params_n,
            request_params_max_tokens,
            prefix_cache_queries,
            prefix_cache_hits,
            logical_prompt_tokens,
            finished_stop,
            finished_length,
            request_preemptions,
            shared_state,
            prompt_state,
            slot_families,
            slots: Mutex::default(),
            scrape: Mutex::default(),
        }
    }

    /// The series of sessions 0 to `count`, made on first use. The largest
    /// session pool this process ran thus bounds the `slot` label; a scheduler
    /// that drains and its replacement share the indices both have.
    pub fn slots(&self, count: usize) -> Vec<&'static SlotMetrics> {
        let mut slots = lock(&self.slots);
        while slots.len() < count {
            let slot = slots.len().to_string();
            let add = |family: &Family| series(family, &[("slot", &slot)]);
            let families = &self.slot_families;
            slots.push(Box::leak(Box::new(SlotMetrics {
                prompt_tokens: add(&families.prompt_tokens),
                prefill_seconds: add(&families.prefill_seconds),
                generated_tokens: add(&families.generated_tokens),
                decode_seconds: add(&families.decode_seconds),
                draft_tokens: add(&families.draft_tokens),
                draft_accepted_tokens: add(&families.draft_accepted_tokens),
            })));
        }
        slots[..count].to_vec()
    }

    /// Counts the rows of one decode call of a runner.
    pub fn decode_rows(&self, rows: f64) {
        self.decode_submission_rows.observe(rows);
    }

    /// Adds an ended request, whether or not its client reads the result: one
    /// that succeeded after `seconds`, or a cancelled one. Failed requests are
    /// not added. `requested_max_tokens` is the client's limit, 0 without one.
    pub fn record_ended(
        &self,
        numbers: &GufoSchedulerNumbers,
        requested_max_tokens: usize,
        seconds: Option<f64>,
    ) {
        self.record_request(numbers);
        let Some(seconds) = seconds else { return };
        self.request_seconds.observe(seconds);
        self.request_prefill_seconds.observe(numbers.prefill_ms / 1e3);
        self.request_decode_seconds.observe(numbers.decode_ms / 1e3);
        self.request_prompt_tokens.observe(numbers.prompt_tokens as f64);
        self.request_generation_tokens.observe(numbers.completion_tokens as f64);
        // The text API supports exactly one completion per request.
        self.request_params_n.observe(1.0);
        if requested_max_tokens > 0 {
            self.request_params_max_tokens.observe(requested_max_tokens as f64);
        }
        if numbers.finish_reason == FINISH_LENGTH {
            self.finished_length.add_u64(1);
        } else {
            self.finished_stop.add_u64(1);
        }
        if numbers.completion_tokens > 1 {
            self.time_per_output_token_seconds.observe(numbers.mean_inter_token_ms / 1e3);
        }
    }

    /// Adds a request of a backend without this scheduler, which counts its
    /// own requests while they run and when they end.
    pub fn record_generated(&self, numbers: &GufoSchedulerNumbers) {
        // Some backends only report the prompt and what the cache held of it.
        // Infer the rest as processed, but never for a cancelled request.
        let prompt_tokens = if numbers.prefill_tokens > 0 || numbers.cancelled {
            numbers.prefill_tokens
        } else {
            numbers.prompt_tokens.saturating_sub(numbers.cached_prompt_tokens)
        };
        self.prompt_tokens.add_u64(prompt_tokens as u64);
        self.generated_tokens.add_u64(numbers.completion_tokens as u64);
        self.draft_rounds.add_u64(numbers.draft_rounds as u64);
        self.draft_tokens.add_u64(numbers.draft_tokens as u64);
        self.draft_accepted_tokens.add_u64(numbers.draft_accepted_tokens as u64);
        self.lookup_tokens.add_u64(numbers.lookup_tokens as u64);
        self.lookup_accepted_tokens.add_u64(numbers.lookup_accepted_tokens as u64);
        self.record_request(numbers);
    }

    /// The request totals and the speeds of the last request.
    fn record_request(&self, numbers: &GufoSchedulerNumbers) {
        let (prompt, completion) = (numbers.prompt_tokens, numbers.completion_tokens);
        self.cached_prompt_tokens.add_u64(numbers.cached_prompt_tokens.min(prompt) as u64);
        self.prompt_seconds.add_f64(numbers.prefill_ms / 1000.0);
        self.generated_seconds.add_f64(numbers.decode_ms / 1000.0);
        self.max_sequence_tokens.max_u64(prompt.wrapping_add(completion) as u64);
        // Without timed work the last speeds stay.
        let prompt_speed = numbers.prefill_tokens as f64 * 1000.0 / numbers.prefill_ms;
        if numbers.prefill_ms > 0.0 && prompt_speed > 0.0 {
            self.last_prompt_speed.set_f64(prompt_speed);
        }
        let generated_speed = completion as f64 / (numbers.decode_ms / 1000.0);
        if numbers.decode_ms > 0.0 && generated_speed > 0.0 {
            self.last_generated_speed.set_f64(generated_speed);
        }
    }

    /// Shows the families about shared session state, or leaves them out.
    pub(crate) fn show_shared_state(&self, visible: bool) {
        show(&self.shared_state.families, visible);
    }

    /// Shows the families about host memory for prompts, or leaves them out.
    pub(crate) fn show_prompt_state(&self, visible: bool) {
        show(&self.prompt_state.families, visible);
    }

    /// The text of `/metrics`.
    pub fn render(&self, gauges: &Gauges) -> String {
        let _scrape = lock(&self.scrape);
        self.kv_cache_usage_ratio.set_f64(match gauges.capacity_tokens {
            0 => 0.0,
            capacity => gauges.used_tokens as f64 / capacity as f64,
        });
        self.show_shared_state(gauges.shared.is_some());
        self.show_prompt_state(gauges.budget.is_some());
        if let Some(shared) = &gauges.shared {
            let series = &self.shared_state;
            series.bytes.set_u64(shared.shared_bytes);
            series.charged_bytes.set_u64(shared.charged_bytes);
            series.reclaimable_bytes.set_u64(shared.reclaimable_bytes);
            series.max_prompt_tokens.set_u64(shared.max_prompt_tokens);
            series.waits.set_u64(shared.waits);
            series.pauses.set_u64(shared.pauses);
            series.preemptions.set_u64(shared.preemptions);
        }
        if let Some(budget) = &gauges.budget {
            let series = &self.prompt_state;
            series.budget_bytes.set_u64(budget.budget_bytes);
            series.reserved_bytes.set_u64(budget.used_bytes);
            series.available_bytes.set_u64(budget.available_bytes);
        }
        self.registry.render()
    }
}
