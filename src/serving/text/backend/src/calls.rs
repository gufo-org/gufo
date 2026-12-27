//! Safe calls of the model's table, `gufo/text_model.h`.
//!
//! Every wrapper here relies on one contract, which `gufo_text_backend_new`
//! states: the table's functions are callable with its context, from any
//! thread, while the backend or a request of it lives.

use crate::error::Stop;
use crate::model::*;
use crate::result::{ComponentCache, Logprob};
use gufo_chat_request::{GufoChatApi, GufoChatSampling};
use gufo_ffi::{Text, guard, input};
use gufo_generation_parse::config::Unsatisfied;
use gufo_generation_parse::{Error, GufoGeneration, Sink, parse_whole};
use gufo_model_record::ModelRecord;
use gufo_text_scheduler::{GufoSchedulerEvent, Lane, Logprobs};
use std::ffi::c_void;
use std::sync::Arc;

/// Whose request it is, in the scheduler and in its trace.
#[derive(Clone, Copy)]
pub struct Caller<'a> {
    pub id: &'a str,
    pub client: &'a str,
}

impl Caller<'_> {
    fn views(self) -> GufoTextModelCaller {
        GufoTextModelCaller {
            request_id: Text::within(self.id.as_bytes()),
            client: Text::within(self.client.as_bytes()),
        }
    }
}

/// The API that a chat body follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatApi {
    Chat = 0,
    Responses = 1,
    Messages = 2,
}

/// A view of the model's, for as long as `'a` allows.
///
/// # Safety
/// `view` is valid for `'a`.
#[allow(unsafe_code)]
unsafe fn bytes<'a>(view: Text) -> &'a [u8] {
    // SAFETY: the caller's contract.
    unsafe { view.get() }.unwrap_or_default()
}

/// libstdc++'s `std::bad_alloc::what()`: a refused allocation whose size a
/// request decides ends the request, not the server.
pub fn no_memory() -> Stop {
    Stop::threw("std::bad_alloc")
}

pub fn copy<T: Clone>(values: &[T]) -> Result<Vec<T>, Stop> {
    let mut out = Vec::new();
    out.try_reserve_exact(values.len()).map_err(|_| no_memory())?;
    out.extend_from_slice(values);
    Ok(out)
}

fn silent() -> Stop {
    Stop::threw("the text model did not answer")
}

/// An adapter, valid during the call that reports it.
pub struct Adapter<'a> {
    pub id: u64,
    pub path: &'a [u8],
    pub scale: f32,
    pub task_name: &'a [u8],
    pub prompt_prefix: &'a [u8],
    /// How a steering vector acts; empty for a LoRA adapter.
    pub steering: &'a [u8],
}

/// What the callbacks of one call leave.
#[derive(Default)]
struct Got<'v> {
    stop: Option<Stop>,
    text: Vec<u8>,
    tokens: Vec<u32>,
    adapter: Option<&'v mut dyn FnMut(&Adapter<'_>)>,
}

/// The `Got` of the call that gets `out`.
#[allow(unsafe_code)]
fn got<'g>(out: *mut c_void, set: impl FnOnce(&mut Got<'g>)) {
    guard((), || {
        // SAFETY: `call` pairs the callbacks with a `Got` that outlives the
        // call and that nothing else uses meanwhile.
        if let Some(got) = unsafe { out.cast::<Got<'g>>().as_mut() } {
            set(got);
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_failed(out: *mut c_void, failure: *const GufoTextModelFailure) {
    got(out, |got| {
        // SAFETY: valid during the callback.
        let failure = unsafe { failure.as_ref() };
        // A copy that found no memory came first.
        got.stop.get_or_insert_with(|| failure.map_or(Stop::Unknown, Stop::of));
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_text(out: *mut c_void, text: Text) {
    got(out, |got| {
        // SAFETY: valid during the callback.
        match copy(unsafe { bytes(text) }) {
            Ok(text) => got.text = text,
            Err(stop) => got.stop = Some(stop),
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_tokens(out: *mut c_void, tokens: *const u32, count: usize) {
    got(out, |got| {
        // SAFETY: valid during the callback.
        match copy(unsafe { input(tokens, count) }.unwrap_or_default()) {
            Ok(tokens) => got.tokens = tokens,
            Err(stop) => got.stop = Some(stop),
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_adapter(out: *mut c_void, adapter: *const GufoTextModelAdapter) {
    got(out, |got| {
        // SAFETY: valid during the callback, as its views.
        unsafe {
            let (Some(add), Some(adapter)) = (&mut got.adapter, adapter.as_ref()) else { return };
            add(&Adapter {
                id: adapter.id,
                path: bytes(adapter.path),
                scale: adapter.scale,
                task_name: bytes(adapter.task_name),
                prompt_prefix: bytes(adapter.prompt_prefix),
                steering: bytes(adapter.steering),
            });
        }
    });
}

/// Runs a callback of the table and gives what it reported.
fn call<'v>(
    mut got: Got<'v>,
    run: impl FnOnce(*const GufoTextModelOut) -> bool,
) -> Result<Got<'v>, Stop> {
    let out = GufoTextModelOut {
        out: (&raw mut got).cast(),
        failed: on_failed,
        text: on_text,
        tokens: on_tokens,
    };
    let done = run(&raw const out);
    match got.stop.take() {
        Some(stop) => Err(stop),
        None if done => Ok(got),
        None => Err(silent()),
    }
}

/// A raw prompt to complete.
#[derive(Clone, Copy)]
pub struct Completion<'a> {
    pub prompt: &'a [u8],
    pub sampling: Sampling<'a>,
    pub stops: &'a [&'a [u8]],
    pub lora: &'a [(u32, f32)],
    pub cache_prompt: bool,
    pub cache_persist: bool,
    pub cache_capture: bool,
    pub ignore_eos: bool,
    /// How many alternatives of each token the client wants.
    pub logprobs: Option<u32>,
}

#[derive(Clone, Copy)]
pub enum Sampling<'a> {
    /// What the request sets over the server's defaults.
    Request(&'a GufoChatSampling),
    /// A C++ caller's own configuration, which has no defaults to apply.
    Own(&'a OwnSampling),
}

/// The `sampling::SamplingConfig` of a C++ caller.
pub struct OwnSampling(*const c_void);

impl OwnSampling {
    /// # Safety
    /// `config` is a live `sampling::SamplingConfig` while this value lives.
    #[allow(unsafe_code)]
    pub unsafe fn new(config: *const c_void) -> Self {
        Self(config)
    }
}

/// A request ready for the scheduler.
pub struct Prepared {
    /// `None` when the prompt has no tokens. Released by `Model::adopt`'s
    /// lane.
    pub lane: Option<*mut c_void>,
    pub facts: GufoTextModelLane,
}

fn adapters(entries: &[(u32, f32)]) -> Result<Vec<GufoTextModelLora>, Stop> {
    let mut lora = Vec::new();
    lora.try_reserve_exact(entries.len()).map_err(|_| no_memory())?;
    lora.extend(entries.iter().map(|&(id, scale)| GufoTextModelLora { id, scale }));
    Ok(lora)
}

/// The table, copied from the caller.
#[derive(Clone, Copy)]
pub struct Model(GufoTextModel);

// SAFETY: the table is constant, and its functions may be called from any
// thread by contract.
#[allow(unsafe_code)]
unsafe impl Send for Model {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Model {}

const NO_LANE: GufoTextModelLane = GufoTextModelLane {
    lane: std::ptr::null_mut(),
    prompt_tokens: 0,
    cache_prompt: false,
    cache_capture: false,
    adapted: false,
    external_cancellation: false,
    invalid: false,
};

#[allow(unsafe_code)]
impl Model {
    /// # Safety
    /// The table's functions and context stay valid, from any thread, while
    /// this value, a copy of it or a request made with one lives.
    pub unsafe fn new(table: GufoTextModel) -> Self {
        Self(table)
    }

    /// The record of the model as it is now.
    pub fn served(&self) -> Result<Arc<ModelRecord>, Stop> {
        let mut record = std::ptr::null();
        // SAFETY: the module's contract; what the call gets outlives it. This
        // holds for each call below.
        call(Got::default(), |out| unsafe {
            (self.0.served)(self.0.context, &raw mut record, out)
        })?;
        // SAFETY: the callback gives this reference away.
        unsafe { gufo_model_record::take(record) }
            .ok_or_else(|| Stop::threw("the text model has no record"))
    }

    pub fn ready(&self) -> bool {
        // SAFETY: as in `served`.
        unsafe { (self.0.ready)(self.0.context) }
    }

    /// `None` when each session has its own state.
    pub fn shared_state(&self) -> Option<GufoTextModelSharedState> {
        let mut state = GufoTextModelSharedState {
            max_prompt_tokens: 0,
            shared_bytes: 0,
            charged_bytes: 0,
            reclaimable_bytes: 0,
        };
        // SAFETY: as in `served`.
        unsafe { (self.0.shared_state)(self.0.context, &raw mut state) }.then_some(state)
    }

    /// Bytes the host is short of its memory reserve.
    pub fn host_shortfall(&self) -> Option<usize> {
        let mut missing = 0;
        // SAFETY: as in `served`.
        unsafe { (self.0.host_shortfall)(self.0.context, &raw mut missing) }.then_some(missing)
    }

    pub fn list_lora(&self, adapter: &mut dyn FnMut(&Adapter<'_>)) -> Result<(), Stop> {
        let got = Got { adapter: Some(adapter), ..Got::default() };
        // SAFETY: as in `served`.
        call(got, |out| unsafe { (self.0.list_lora)(self.0.context, on_adapter, out) }).map(drop)
    }

    pub fn replace_lora(&self, entries: &[(u32, f32)]) -> Result<(), Stop> {
        let lora = adapters(entries)?;
        // SAFETY: as in `served`.
        call(Got::default(), |out| unsafe {
            (self.0.replace_lora)(self.0.context, lora.as_ptr(), lora.len(), out)
        })
        .map(drop)
    }

    pub fn check_sampling(&self, options: &GufoChatSampling) -> Result<(), Stop> {
        // SAFETY: as in `served`.
        call(Got::default(), |out| unsafe { (self.0.check_sampling)(self.0.context, options, out) })
            .map(drop)
    }

    pub fn tokenize(&self, caller: Caller<'_>, text: &[u8]) -> Result<Vec<u32>, Stop> {
        let caller = caller.views();
        // SAFETY: as in `served`.
        call(Got::default(), |out| unsafe {
            (self.0.tokenize)(self.0.context, &raw const caller, Text::within(text), out)
        })
        .map(|got| got.tokens)
    }

    /// Reads a chat body.
    pub fn decode_chat(
        &self,
        caller: Caller<'_>,
        api: ChatApi,
        body: &[u8],
        image_budget_bytes: usize,
    ) -> Result<Chat, Stop> {
        let caller = caller.views();
        let mut raw = std::ptr::null_mut();
        let mut facts = std::mem::MaybeUninit::<GufoTextModelChatFacts>::zeroed();
        // SAFETY: as in `served`.
        let ended = call(Got::default(), |out| unsafe {
            (self.0.decode_chat)(
                self.0.context,
                &raw const caller,
                api as GufoChatApi,
                Text::within(body),
                image_budget_bytes,
                &raw mut raw,
                facts.as_mut_ptr(),
                out,
            )
        });
        // SAFETY: all zeros is a value of each member: no pointer, false or 0.
        let chat = Chat { model: *self, raw, facts: unsafe { facts.assume_init() } };
        ended?;
        if chat.raw.is_null() { Err(silent()) } else { Ok(chat) }
    }

    /// Takes over a conversation of a C++ caller.
    ///
    /// # Safety
    /// `raw` is a conversation of this model, given away, and `facts` are
    /// valid until its release.
    pub unsafe fn chat(&self, raw: *mut GufoTextModelChat, facts: GufoTextModelChatFacts) -> Chat {
        Chat { model: *self, raw, facts }
    }

    pub fn prepare_completion(
        &self,
        caller: Caller<'_>,
        request: &Completion<'_>,
        cancel: GufoTextModelCancel,
    ) -> Result<Prepared, Stop> {
        let caller = caller.views();
        let stops: Vec<_> = request.stops.iter().map(|stop| Text::within(stop)).collect();
        let lora = adapters(request.lora)?;
        let (sampling, own_sampling) = match request.sampling {
            Sampling::Request(options) => (std::ptr::from_ref(options), std::ptr::null()),
            Sampling::Own(config) => (std::ptr::null(), config.0),
        };
        let completion = GufoTextModelCompletion {
            prompt: Text::within(request.prompt),
            sampling,
            own_sampling,
            stops: stops.as_ptr(),
            stop_count: stops.len(),
            lora: lora.as_ptr(),
            lora_count: lora.len(),
            cache_prompt: request.cache_prompt,
            cache_persist: request.cache_persist,
            cache_capture: request.cache_capture,
            ignore_eos: request.ignore_eos,
            has_logprobs: request.logprobs.is_some(),
            top_logprobs: request.logprobs.unwrap_or(0),
        };
        prepare(|lane, out| {
            // SAFETY: as in `served`.
            unsafe {
                (self.0.prepare_completion)(
                    self.0.context,
                    &raw const caller,
                    &raw const completion,
                    cancel,
                    lane,
                    out,
                )
            }
        })
    }

    /// With `--trace`: keeps what the trace says of a request before the
    /// scheduler has it.
    pub fn trace_start(
        &self,
        caller: Caller<'_>,
        lane: &Lane,
        id: u64,
        max_tokens: usize,
        token_limit: usize,
    ) {
        let caller = caller.views();
        // SAFETY: as in `served`; the lane is live and not yet queued.
        unsafe {
            (self.0.trace_start)(
                self.0.context,
                &raw const caller,
                lane.raw(),
                id,
                max_tokens,
                token_limit,
            );
        }
    }

    /// Writes the trace's record of an ended request.
    pub fn trace_end(
        &self,
        lane: &Lane,
        end: &GufoSchedulerEvent,
        cancelled: bool,
        piece_ends: &[usize],
    ) {
        // SAFETY: as in `served`; an ended request's lane is the consumer's.
        unsafe {
            (self.0.trace_end)(lane.raw(), end, cancelled, piece_ends.as_ptr(), piece_ends.len());
        }
    }

    /// What only the model knows of an ended request.
    pub fn lane_end(&self, lane: &Lane, end: &GufoSchedulerEvent) -> Result<LaneEnd, Stop> {
        let mut facts = std::mem::MaybeUninit::<GufoTextModelLaneEnd>::zeroed();
        // SAFETY: as in `served` and `trace_end`.
        call(Got::default(), |out| unsafe {
            (self.0.lane_end)(self.0.context, lane.raw(), end, facts.as_mut_ptr(), out)
        })?;
        // SAFETY: all zeros is a value of each member; the views are valid
        // until the lane goes, which the caller holds.
        unsafe {
            let facts = facts.assume_init();
            let text = |view| String::from_utf8_lossy(bytes(view)).into_owned();
            Ok(LaneEnd {
                reasoning_tokens: facts.reasoning_tokens,
                incremental_prefill: facts.incremental_prefill,
                cache_miss_reason: text(facts.cache_miss_reason),
                logprobs: input(facts.logprobs, facts.logprobs_count)
                    .unwrap_or_default()
                    .iter()
                    .map(|token| entries(token))
                    .collect(),
                component_cache: facts.has_component_cache.then(|| ComponentCache {
                    reuse: text(facts.component_reuse),
                    captures: facts.component_captures,
                    captured_bytes: facts.component_captured_bytes,
                    ledger_bytes: facts.component_ledger_bytes,
                    json: text(facts.component_cache_json),
                }),
            })
        }
    }

    /// The exception a failed request's lane keeps.
    pub fn lane_failure(&self, lane: &Lane) -> Stop {
        call(Got::default(), |out| {
            // SAFETY: as in `trace_end`.
            unsafe { (self.0.lane_failure)(lane.raw(), out) };
            false
        })
        .map_or_else(|stop| stop, |_| silent())
    }

    /// Whether the model runs on a TP pair.
    pub fn paired(&self) -> bool {
        self.0.tp_begin.is_some()
    }

    /// Opens the request on both ranks; `None` without a pair.
    pub fn tp_begin(&self, lane: &Lane, token_limit: usize) -> Result<Option<Tp>, Stop> {
        let (Some(begin), Some(finish)) = (self.0.tp_begin, self.0.tp_finish) else {
            return Ok(None);
        };
        let mut request = std::ptr::null_mut();
        // SAFETY: as in `trace_start`.
        call(Got::default(), |out| unsafe {
            begin(self.0.context, lane.raw(), token_limit, &raw mut request, out)
        })?;
        Ok(Some(Tp { request, finish }))
    }
}

/// Runs a callback that prepares a request.
fn prepare(
    run: impl FnOnce(*mut GufoTextModelLane, *const GufoTextModelOut) -> bool,
) -> Result<Prepared, Stop> {
    let mut facts = NO_LANE;
    call(Got::default(), |out| run(&raw mut facts, out))?;
    Ok(Prepared { lane: (!facts.lane.is_null()).then_some(facts.lane), facts })
}

/// What only the model knows of an ended request.
pub struct LaneEnd {
    pub reasoning_tokens: usize,
    pub incremental_prefill: bool,
    pub cache_miss_reason: String,
    pub logprobs: Vec<Vec<Logprob>>,
    pub component_cache: Option<ComponentCache>,
}

/// # Safety
/// `token` and what it points to are valid during the call.
#[allow(unsafe_code)]
unsafe fn entries(token: &GufoTextModelLogprobs) -> Vec<Logprob> {
    // SAFETY: the caller's contract.
    unsafe {
        input(token.entries, token.count)
            .unwrap_or_default()
            .iter()
            .map(|entry| Logprob {
                token: bytes(entry.token).to_vec(),
                logprob: entry.logprob,
                id: entry.id,
            })
            .collect()
    }
}

/// The probabilities of a piece, which its lane keeps.
#[allow(unsafe_code)]
pub fn piece_logprobs(kept: Logprobs, _lane: &Lane) -> Option<Vec<Logprob>> {
    // SAFETY: the interface's contract: `keep_logprobs` gives a
    // `GufoTextModelLogprobs` that stays unchanged until the lane goes.
    unsafe { kept.0.cast::<GufoTextModelLogprobs>().as_ref().map(|token| entries(token)) }
}

/// A request that both ranks of a TP pair have open.
pub struct Tp {
    request: *mut c_void,
    finish: unsafe extern "C" fn(*mut c_void, *const GufoTextModelOut) -> bool,
}

// SAFETY: one thread at a time uses it, and the calls may come from any.
#[allow(unsafe_code)]
unsafe impl Send for Tp {}

impl Tp {
    /// Ends the request on both ranks, after its last model call. Fails when
    /// they disagree.
    #[allow(unsafe_code)]
    pub fn finish(self) -> Result<(), Stop> {
        // SAFETY: `tp_begin` gave the request away, and this ends it once.
        call(Got::default(), |out| unsafe { (self.finish)(self.request, out) }).map(drop)
    }
}

/// A conversation: a decoded chat body, or the command line's messages.
pub struct Chat {
    model: Model,
    raw: *mut GufoTextModelChat,
    facts: GufoTextModelChatFacts,
}

// SAFETY: the callbacks take it from any thread; `prepare` is the only one that
// changes it, and the model guards that itself.
#[allow(unsafe_code)]
unsafe impl Send for Chat {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Chat {}

impl Drop for Chat {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: it is this value's own, released once.
            unsafe { (self.model.0.release_chat)(self.raw) };
        }
    }
}

#[allow(unsafe_code)]
impl Chat {
    /// The flags and counts; the views have accessors of their own.
    pub fn facts(&self) -> &GufoTextModelChatFacts {
        &self.facts
    }

    /// The model the body names.
    pub fn model(&self) -> Option<&[u8]> {
        // SAFETY: valid until the release, as every view of the facts.
        self.facts.has_model.then(|| unsafe { bytes(self.facts.model) })
    }

    pub fn max_tokens(&self) -> Option<usize> {
        let limit = usize::try_from(self.facts.max_tokens).unwrap_or(usize::MAX);
        self.facts.has_max_tokens.then_some(limit)
    }

    /// How many alternatives of each token the client wants.
    pub fn logprobs(&self) -> Option<u32> {
        self.facts.has_logprobs.then_some(self.facts.top_logprobs)
    }

    pub fn forced_tool(&self) -> &[u8] {
        // SAFETY: as in `model`.
        unsafe { bytes(self.facts.forced_tool) }
    }

    /// The declared tools as JSON.
    pub fn tools(&self) -> impl Iterator<Item = &[u8]> {
        // SAFETY: as in `model`.
        let tools = unsafe { input(self.facts.tools, self.facts.tool_count) };
        // SAFETY: as in `model`.
        tools.unwrap_or_default().iter().map(|tool| unsafe { bytes(*tool) })
    }

    /// The tools with a namespace, and its name.
    pub fn namespaces(&self) -> impl Iterator<Item = (&[u8], &[u8])> {
        // SAFETY: as in `model`.
        let entries = unsafe { input(self.facts.namespaces, self.facts.namespace_count) };
        // SAFETY: as in `model`.
        let read =
            |entry: &GufoTextModelNamespace| unsafe { (bytes(entry.tool), bytes(entry.name)) };
        entries.unwrap_or_default().iter().map(read)
    }

    pub fn stops(&self) -> impl Iterator<Item = &[u8]> {
        // SAFETY: as in `model`.
        let stops = unsafe { input(self.facts.stops, self.facts.stop_count) };
        // SAFETY: as in `model`.
        stops.unwrap_or_default().iter().map(|stop| unsafe { bytes(*stop) })
    }

    /// The delimiters of its reasoning.
    pub fn reasoning(&self) -> (&[u8], &[u8]) {
        let (mut open, mut close) = (Text::EMPTY, Text::EMPTY);
        // SAFETY: as in `Model::served`; valid until the release.
        unsafe {
            (self.model.0.chat_reasoning)(self.raw, &raw mut open, &raw mut close);
            (bytes(open), bytes(close))
        }
    }

    /// The tokens of its prompt.
    pub fn count(&self, caller: Caller<'_>) -> Result<usize, Stop> {
        let (caller, mut tokens) = (caller.views(), 0);
        let model = &self.model.0;
        // SAFETY: as in `Model::served`.
        call(Got::default(), |out| unsafe {
            (model.count_chat)(model.context, &raw const caller, self.raw, &raw mut tokens, out)
        })?;
        Ok(tokens)
    }

    /// Its prompt as text.
    pub fn render(&self, caller: Caller<'_>) -> Result<Vec<u8>, Stop> {
        let caller = caller.views();
        let model = &self.model.0;
        // SAFETY: as in `Model::served`.
        call(Got::default(), |out| unsafe {
            (model.render_chat)(model.context, &raw const caller, self.raw, out)
        })
        .map(|got| got.text)
    }

    pub(crate) fn prepare(
        &self,
        caller: Caller<'_>,
        observe: bool,
        cancel: GufoTextModelCancel,
    ) -> Result<Prepared, Stop> {
        let caller = caller.views();
        let model = &self.model.0;
        prepare(|lane, out| {
            // SAFETY: as in `Model::served`.
            unsafe {
                (model.prepare_chat)(
                    model.context,
                    &raw const caller,
                    self.raw,
                    observe,
                    cancel,
                    lane,
                    out,
                )
            }
        })
    }

    /// The parser of its output, once it was prepared.
    pub fn parser(&self) -> Result<Parser<'_>, Stop> {
        // SAFETY: valid until the release, which the parser cannot outlive.
        let parser = unsafe {
            (self.model.0.chat_parse)(self.raw).as_ref().ok_or_else(silent).and_then(|config| {
                GufoGeneration::from_config(config).map_err(|error| self.parse_stop(&error))
            })
        }?;
        Ok(Parser { parser, chat: self })
    }

    /// Reports the final parse of a whole text.
    pub fn parse(&self, text: &[u8], enforce: bool, sink: &mut dyn Sink) -> Result<(), Stop> {
        // SAFETY: as in `parser`.
        unsafe {
            let config = (self.model.0.chat_parse)(self.raw).as_ref().ok_or_else(silent)?;
            parse_whole(config, text, enforce, sink).map_err(|error| self.parse_stop(&error))
        }
    }

    fn parse_stop(&self, error: &Error) -> Stop {
        let unsatisfied = |message: &str| {
            Stop::Generation(crate::Refusal::new(crate::Code::ToolChoiceUnsatisfied, message))
        };
        match error {
            Error::ToolChoiceUnsatisfied(Unsatisfied::NotCompleted) => {
                unsatisfied("model did not complete a declared tool call")
            }
            Error::ToolChoiceUnsatisfied(Unsatisfied::NotProduced) => {
                unsatisfied("model did not produce a declared tool call")
            }
            Error::UnsafeStream => Stop::threw("streamed tool call did not complete safely"),
            Error::NoMemory => no_memory(),
            Error::Internal => Stop::threw("generation parser failed"),
            Error::Stopped => {
                // SAFETY: as in `Model::served`.
                call(Got::default(), |out| unsafe { (self.model.0.parse_failure)(self.raw, out) })
                    .map_or_else(|stop| stop, |_| Stop::threw("generation parser failed"))
            }
        }
    }
}

/// Splits the text into reasoning, content and tool calls as it comes.
pub struct Parser<'c> {
    parser: GufoGeneration,
    chat: &'c Chat,
}

/// A sink that knows whether it stopped the parser itself.
pub trait Output: Sink {
    fn stopped(&self) -> bool;
}

impl Parser<'_> {
    /// False when `output` stopped the parser.
    fn ended(&self, result: Result<(), Error>, output: &dyn Output) -> Result<bool, Stop> {
        match result {
            Ok(()) => Ok(true),
            Err(Error::Stopped) if output.stopped() => Ok(false),
            Err(error) => Err(self.chat.parse_stop(&error)),
        }
    }

    pub fn feed(&mut self, text: &[u8], output: &mut impl Output) -> Result<bool, Stop> {
        let result = self.parser.feed(text, output);
        self.ended(result, output)
    }

    pub fn finish(&mut self, interrupted: bool, output: &mut impl Output) -> Result<bool, Stop> {
        let result = self.parser.finish(!interrupted, interrupted, output);
        self.ended(result, output)
    }
}
