//! Requests on the scheduler.

use crate::calls::{Caller, Chat, Completion, Model, Prepared, Tp, copy, piece_logprobs};
use crate::error::{Code, DEVICE_LOST_MESSAGE, Refusal, Stop};
use crate::model::GufoTextModelCancel;
use crate::request::{Budget, Cancel, Listener, Run, Source, Start};
use crate::result::Generated;
use gufo_text_scheduler::{
    Consumer, End, Event, FINISH_CANCELLED, GufoSchedulerRefusal, GufoSchedulerSession,
    GufoSchedulerStats, PromptMemory, REFUSED_CLIENT_QUEUE_FULL, REFUSED_DEVICE_LOST,
    REFUSED_HOST_MEMORY, REFUSED_PROMPT_MEMORY, REFUSED_QUEUE_FULL, REFUSED_STOPPING, Request,
    RequestOptions, Scheduler, StopFilter, Submission,
};
use std::any::Any;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// What the model's size and the server's options allow.
#[derive(Clone, Copy)]
pub struct Limits {
    pub max_context: usize,
    /// Host bytes a prompt token's state takes, and the budget they come
    /// from; both 0 without one.
    pub state_bytes_per_token: usize,
    pub state_budget_bytes: usize,
    /// Zero: no limit.
    pub request_timeout: Duration,
    /// A stream still queued starts after this.
    pub stream_start_delay: Duration,
}

/// How a prepared request enters the scheduler.
pub struct Submit {
    /// When the client asked.
    pub start: Instant,
    /// 0: up to the end of the context.
    pub max_tokens: usize,
    pub observe: bool,
    pub return_progress: bool,
    pub stops: Vec<Vec<u8>>,
    /// Instead of the server's timeout.
    pub deadline: Option<Instant>,
}

impl Submit {
    fn new(start: Instant, how: Start, stops: Vec<Vec<u8>>) -> Self {
        Self {
            start,
            max_tokens: how.max_tokens,
            observe: how.observe,
            return_progress: how.return_progress,
            stops,
            deadline: None,
        }
    }
}

fn client_name(client: &str) -> String {
    if client.is_empty() { "anonymous" } else { client }.to_owned()
}

/// The scheduler with what a request needs before it.
pub struct Requests {
    pub model: Model,
    pub limits: Limits,
    pub scheduler: Scheduler,
    /// Last: the scheduler uses it to its end.
    pub owner: Owner,
}

/// What the model's side keeps for as long as a scheduler runs.
pub struct Owner {
    pub release: Option<unsafe extern "C" fn(owner: *mut c_void)>,
    pub owner: *mut c_void,
}

// SAFETY: it is only released, from any thread by contract.
#[allow(unsafe_code)]
unsafe impl Send for Owner {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Owner {}

impl Drop for Owner {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: the owner was given away with this function.
            unsafe { release(self.owner) };
        }
    }
}

impl Requests {
    /// The prompt's place in the context, or why it has none.
    fn available(&self, prompt: usize) -> Result<usize, Stop> {
        let context = self.limits.max_context;
        if prompt == 0 {
            return Err(Stop::Invalid(b"text scheduler prompt must not be empty".to_vec()));
        }
        if prompt >= context {
            // Generation needs one free position, so the longest accepted
            // prompt is one token shorter than the context.
            return Err(Stop::TooLong {
                message: format!(
                    "prompt has {prompt} tokens but the context is {context}; increase --context \
                     or shorten the conversation"
                )
                .into_bytes(),
                sizes: Some((prompt as u64, context.saturating_sub(1) as u64)),
            });
        }
        Ok(context - prompt)
    }

    /// The host bytes of the prompt's state, without the host's own shortage.
    fn memory(&self, prompt: usize) -> Result<PromptMemory, Stop> {
        let Limits { state_bytes_per_token, state_budget_bytes, .. } = self.limits;
        let state_bytes = prompt.checked_mul(state_bytes_per_token).ok_or_else(|| {
            Stop::TooLong { message: b"prompt state byte claim overflows".to_vec(), sizes: None }
        })?;
        Ok(PromptMemory { state_bytes, budget_bytes: state_budget_bytes, host_shortfall: None })
    }

    /// Queues a prepared request, on a TP pair on both ranks.
    pub fn submit(
        &self,
        caller: Caller<'_>,
        prepared: Prepared,
        submit: Submit,
    ) -> Result<Scheduled, Stop> {
        let facts = prepared.facts;
        // Released on every way out until the scheduler has it.
        let lane = prepared.lane.map(|lane| self.scheduler.lane(lane));
        let prompt = facts.prompt_tokens;
        let available = self.available(if lane.is_some() { prompt } else { 0 })?;
        let lane = lane.ok_or(Stop::Unknown)?;
        if facts.invalid {
            return Err(self.model.lane_failure(&lane));
        }
        let mut memory = self.memory(prompt)?;
        let exact = self.scheduler.options().incremental_text_is_exact;
        if !submit.stops.is_empty() && !exact {
            let message = b"stop sequences require exact incremental token decoding";
            return Err(Stop::Invalid(message.to_vec()));
        }
        let limit =
            if submit.max_tokens > 0 { submit.max_tokens.min(available) } else { available };
        // Rank 1 is told the limit rank 0 uses.
        let max_tokens = if self.model.paired() { limit } else { submit.max_tokens };
        if self.model.paired() && u32::try_from(limit).is_err() {
            return Err(Stop::Invalid(b"TP2 token budget exceeds the protocol range".to_vec()));
        }
        // Shared session state (#715): a request ends where the shared state
        // ends, as at the context; one that cannot hold its prompt is refused
        // for good.
        let mut token_limit = limit;
        if let Some(shared) = self.model.shared_state() {
            let most = shared.max_prompt_tokens;
            if prompt > most {
                return Err(Stop::Generation(Refusal::new(
                    Code::InsufficientMemoryPermanent,
                    format!(
                        "prompt has {prompt} tokens but the shared session state holds at most \
                         {most}"
                    ),
                )));
            }
            token_limit = token_limit.min(most.saturating_add(1) - prompt);
        }
        // Rank 1 must know the request before its first model call.
        let tp = TpGuard(self.model.tp_begin(&lane, limit)?);
        let id = self.scheduler.next_id();
        // The prompt is decoded before the scheduler's thread takes it.
        self.model.trace_start(caller, &lane, id, max_tokens, token_limit);
        // Sampled before the scheduler locks its queue: it reads /proc/meminfo.
        memory.host_shortfall = self.model.host_shortfall();
        let timeout = self.limits.request_timeout;
        let deadline = submit.deadline.or_else(|| {
            // One out of reach is none.
            (!timeout.is_zero()).then(|| submit.start.checked_add(timeout)).flatten()
        });
        let submission = Submission {
            lane,
            id,
            options: RequestOptions {
                client_id: client_name(caller.client),
                requested_max_tokens: max_tokens,
                start: submit.start,
                stream_start: submit.start.checked_add(self.limits.stream_start_delay),
                deadline,
                cache_prompt: facts.cache_prompt,
                cache_capture: facts.cache_capture,
                // A client replays the previous answer as text, and the next
                // prompt's tokenization of it need not match the sampled
                // tokens (#1154). Comparing that text needs exact per-token
                // decoding. A prompt context with image positions decides at
                // admission whether it can move them (#1539).
                align_prompt: facts.cache_prompt && exact,
                adapted: facts.adapted,
                external_cancellation: facts.external_cancellation,
                publish_pieces: submit.observe,
                publish_progress: submit.observe && submit.return_progress,
            },
            stops: StopFilter::new(submit.stops),
            prompt_tokens: prompt,
            token_limit,
            memory,
        };
        let consumer =
            self.scheduler.submit(submission).map_err(|refusal| refused(refusal, &memory))?;
        Ok(Scheduled {
            model: self.model,
            capacity: self.scheduler.options().capacity,
            observe: submit.observe,
            request: Arc::clone(&consumer.request),
            consumer: Mutex::new(consumer),
            consumed: AtomicBool::new(false),
            tp: Mutex::new(tp.keep()),
            source: None,
        })
    }

    /// Runs a prepared request that starts when it is waited for. An empty
    /// prompt gives an empty text.
    fn generate(
        &self,
        caller: Caller<'_>,
        prepared: Prepared,
        cancel: GufoTextModelCancel,
        submit: Submit,
        listener: Option<&mut dyn Listener>,
    ) -> Result<Generated, Stop> {
        let mut result =
            Generated { client_id: client_name(caller.client), ..Generated::default() };
        result.numbers.prompt_tokens = prepared.facts.prompt_tokens;
        if prepared.lane.is_some() && !cancel.cancelled() {
            return self.submit(caller, prepared, submit)?.run(listener);
        }
        if let Some(lane) = prepared.lane {
            drop(self.scheduler.lane(lane));
            result.numbers.cancelled = true;
        }
        Ok(result)
    }
}

/// Ends a pair's request that the scheduler did not take: rank 0 made no model
/// call for it, so it ends on rank 1 with none either.
struct TpGuard(Option<Tp>);

impl TpGuard {
    fn keep(mut self) -> Option<Tp> {
        self.0.take()
    }
}

impl Drop for TpGuard {
    fn drop(&mut self) {
        if let Some(tp) = self.0.take() {
            // The refusal is what the client hears.
            drop(tp.finish());
        }
    }
}

fn refused(refusal: GufoSchedulerRefusal, memory: &PromptMemory) -> Stop {
    let refuse = |code, message: &str| Refusal::new(code, message);
    let sized = |message: String, required: usize, remaining: usize| Refusal {
        code: Code::InsufficientMemory,
        message: message.into_bytes(),
        required_bytes: Some(required as u64),
        remaining_bytes: Some(remaining as u64),
    };
    Stop::Generation(match refusal.kind {
        REFUSED_STOPPING => {
            refuse(Code::SchedulerStopping, "text generation scheduler is stopping")
        }
        REFUSED_DEVICE_LOST => refuse(Code::DeviceLost, DEVICE_LOST_MESSAGE),
        REFUSED_QUEUE_FULL => refuse(Code::QueueFull, "text generation pending queue is full"),
        REFUSED_CLIENT_QUEUE_FULL => {
            refuse(Code::ClientQueueFull, "text generation client pending queue is full")
        }
        REFUSED_HOST_MEMORY => {
            let missing = memory.host_shortfall.unwrap_or(0);
            let message = format!(
                "the host is {missing} bytes short of its memory reserve; retry once other \
                 processes free memory"
            );
            sized(message, missing, 0)
        }
        REFUSED_PROMPT_MEMORY => {
            let (required, remaining) = (memory.state_bytes, refusal.remaining_bytes);
            let message =
                format!("prompt state requires {required} host bytes but only {remaining} remain");
            sized(message, required, remaining)
        }
        _ => return Stop::threw("text generation scheduler failed internally"),
    })
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A request that the scheduler has.
pub struct Scheduled {
    model: Model,
    capacity: usize,
    observe: bool,
    request: Arc<Request>,
    /// Locked while the request runs.
    consumer: Mutex<Consumer>,
    consumed: AtomicBool,
    tp: Mutex<Option<Tp>>,
    /// Keeps the scheduler while the request lives. Last: the request goes first.
    source: Option<Arc<Requests>>,
}

impl Scheduled {
    pub fn request(&self) -> &Arc<Request> {
        &self.request
    }

    /// Hears the request to its end: what it left, and whether the listener
    /// ended it.
    fn follow(
        &self,
        mut listener: Option<&mut dyn Listener>,
        piece_ends: &mut Vec<usize>,
        panicked: &mut Option<Box<dyn Any + Send>>,
    ) -> (Box<End>, bool) {
        let consumer = lock(&self.consumer);
        // Only streams use the start's deadline.
        let mut started = listener.is_none() || !self.observe;
        let mut cancelled = false;
        loop {
            let event = consumer.wait(!started);
            if matches!(event, Event::Start) {
                started = true;
            }
            let event = match event {
                Event::End(end) => return (end, cancelled),
                event => event,
            };
            let Some(listener) = listener.as_deref_mut().filter(|_| !cancelled) else { continue };
            let hear = || match event {
                Event::Start => listener.start(),
                Event::Progress(progress) => listener.progress(progress),
                Event::Piece(piece) => {
                    piece_ends.push(piece_ends.last().copied().unwrap_or(0) + piece.text.len());
                    let logprobs = piece_logprobs(piece.logprobs, &self.request.lane);
                    listener.piece_with_held(&piece.text, logprobs.as_deref(), piece.held)
                }
                Event::End(_) => true,
            };
            // The scheduler still has the request, which ends before the
            // panic goes on.
            let go_on = catch_unwind(AssertUnwindSafe(hear)).unwrap_or_else(|panic| {
                *panicked = Some(panic);
                false
            });
            if !go_on {
                cancelled = true;
                self.request.cancel();
            }
        }
    }

    fn result(&self, end: Box<End>, cancelled: bool) -> Result<Generated, Stop> {
        let facts = self.model.lane_end(&self.request.lane, &end.event())?;
        let End { mut numbers, text, tokens, piece_ends, stop_sequence, .. } = *end;
        if cancelled {
            numbers.cancelled = true;
            numbers.finish_reason = FINISH_CANCELLED;
        }
        Ok(Generated {
            text,
            logprobs: facts.logprobs,
            tokens,
            piece_ends,
            stop_sequence,
            reasoning_tokens: facts.reasoning_tokens,
            capacity: self.capacity,
            execution_plan: Generated::plan(&numbers, self.capacity),
            client_id: self.request.options.client_id.clone(),
            cache_miss_reason: facts.cache_miss_reason,
            incremental_prefill: facts.incremental_prefill,
            component_cache: facts.component_cache,
            recorded: true,
            numbers,
        })
    }
}

impl Run for Scheduled {
    fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated, Stop> {
        if self.consumed.swap(true, Ordering::AcqRel) {
            return Err(Stop::threw("text scheduler request was already consumed"));
        }
        let mut heard = Vec::new();
        let mut panicked = None;
        let (end, cancelled) = self.follow(listener, &mut heard, &mut panicked);
        let lane = &self.request.lane;
        self.model.trace_end(lane, &end.event(), cancelled, &heard);
        // Rank 0 makes no further model calls for the request, so it can end on
        // rank 1 too.
        let tp = lock(&self.tp).take();
        let agreed = tp.map_or(Ok(()), Tp::finish);
        if let Some(panic) = panicked {
            resume_unwind(panic);
        }
        if end.failed {
            return Err(self.model.lane_failure(lane).admitted());
        }
        agreed.and_then(|()| self.result(end, cancelled)).map_err(Stop::admitted)
    }

    fn cancel(&self) {
        self.request.cancel();
    }
}

impl Drop for Scheduled {
    fn drop(&mut self) {
        self.request.cancel();
        // A pair's request whose result was never collected must still end on
        // rank 1, which otherwise keeps it open, and settle the requests that
        // reused its state.
        if lock(&self.tp).is_some() && !self.consumed.load(Ordering::Acquire) {
            drop(self.run(None));
        }
        let left = lock(&self.tp).take();
        if let Some(tp) = left {
            drop(tp.finish());
        }
    }
}

/// A conversation whose prompt was empty: it is prepared again when waited for,
/// with the adapters admitted at its start.
struct Deferred {
    requests: Arc<Requests>,
    chat: Arc<Chat>,
    id: String,
    client: String,
    max_tokens: usize,
    cancel: Arc<Cancel>,
    consumed: AtomicBool,
}

impl Run for Deferred {
    fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated, Stop> {
        if self.consumed.swap(true, Ordering::AcqRel) {
            return Err(Stop::threw("generation request was already consumed"));
        }
        let start = Instant::now();
        let caller = Caller { id: &self.id, client: &self.client };
        let cancel = self.cancel.view();
        let mut listener = listener.map(OnlyPieces);
        let prepared = self.chat.prepare(caller, listener.is_some(), cancel)?;
        if prepared.lane.is_none() {
            return Ok(Generated::default());
        }
        let submit = Submit {
            start,
            max_tokens: self.max_tokens,
            observe: listener.is_some(),
            return_progress: false,
            stops: self.chat.stops().map(copy).collect::<Result<_, _>>()?,
            deadline: None,
        };
        let listener = listener.as_mut().map(|listener| listener as &mut dyn Listener);
        self.requests.generate(caller, prepared, cancel, submit, listener)
    }

    fn cancel(&self) {
        self.cancel.set();
    }
}

/// Hears no start.
struct OnlyPieces<'l>(&'l mut dyn Listener);

impl Listener for OnlyPieces<'_> {
    fn start(&mut self) -> bool {
        true
    }

    fn piece(&mut self, text: &[u8], logprobs: Option<&[crate::result::Logprob]>) -> bool {
        self.0.piece(text, logprobs)
    }

    fn piece_with_held(
        &mut self,
        text: &[u8],
        logprobs: Option<&[crate::result::Logprob]>,
        held: Option<usize>,
    ) -> bool {
        self.0.piece_with_held(text, logprobs, held)
    }

    fn progress(&mut self, _: gufo_text_scheduler::Progress) -> bool {
        true
    }
}

/// The scheduler as the source of a backend.
pub struct OnScheduler(pub Arc<Requests>);

impl OnScheduler {
    fn held(&self, mut run: Scheduled) -> Scheduled {
        run.source = Some(Arc::clone(&self.0));
        run
    }
}

impl Source for OnScheduler {
    fn start_chat(
        &self,
        caller: Caller<'_>,
        chat: &Arc<Chat>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        let begin = Instant::now();
        let prepared = chat.prepare(caller, start.observe, start.cancel)?;
        if prepared.lane.is_none() {
            return Ok(Box::new(Deferred {
                requests: Arc::clone(&self.0),
                chat: Arc::clone(chat),
                id: caller.id.to_owned(),
                client: caller.client.to_owned(),
                max_tokens: start.max_tokens,
                cancel: Cancel::new(start.cancel),
                consumed: AtomicBool::new(false),
            }));
        }
        let stops = chat.stops().map(copy).collect::<Result<_, _>>()?;
        let submit = Submit::new(begin, start, stops);
        Ok(Box::new(self.held(self.0.submit(caller, prepared, submit)?)))
    }

    fn start_completion(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        let begin = Instant::now();
        let prepared = self.0.model.prepare_completion(caller, completion, start.cancel)?;
        let submit = {
            let stops = completion.stops.iter().map(|stop| copy(stop));
            Submit::new(begin, start, stops.collect::<Result<_, _>>()?)
        };
        Ok(Box::new(self.held(self.0.submit(caller, prepared, submit)?)))
    }

    fn complete(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Generated, Stop> {
        let begin = Instant::now();
        let prepared = self.0.model.prepare_completion(caller, completion, start.cancel)?;
        let submit = {
            let stops = completion.stops.iter().map(|stop| copy(stop));
            Submit::new(begin, start, stops.collect::<Result<_, _>>()?)
        };
        self.0.generate(caller, prepared, start.cancel, submit, None)
    }

    fn sessions(&self) -> Vec<GufoSchedulerSession> {
        let scheduler = &self.0.scheduler;
        let mut sessions = vec![GufoSchedulerSession::default(); scheduler.options().capacity];
        scheduler.sessions(&mut sessions);
        sessions
    }

    fn speculative(&self) -> bool {
        self.0.scheduler.options().multi_token_decode
    }

    fn stats(&self) -> GufoSchedulerStats {
        self.0.scheduler.stats()
    }

    fn prompt_budget(&self) -> Option<Budget> {
        let Limits { state_bytes_per_token, state_budget_bytes, .. } = self.0.limits;
        (state_bytes_per_token > 0).then(|| {
            let (budget_bytes, used_bytes) = self.0.scheduler.prompt_budget(state_budget_bytes);
            Budget { budget_bytes, used_bytes }
        })
    }

    fn device_lost(&self) -> bool {
        self.0.scheduler.stats().device_lost
    }
}
