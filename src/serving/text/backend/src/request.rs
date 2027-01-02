//! What a client of the text model sees: how it starts a request, hears it
//! and ends it.

use crate::calls::{Caller, Chat, Completion, Model};
use crate::error::{Code, Refusal, Stop};
use crate::model::GufoTextModelCancel;
use crate::result::{Generated, Logprob};
use gufo_text_scheduler::{GufoSchedulerSession, GufoSchedulerStats, Progress};
use std::ffi::{c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

/// Hears the model write. Each answers whether to go on.
pub trait Listener {
    /// At most once, before the others: the request runs, or waits for long.
    fn start(&mut self) -> bool;
    /// `logprobs`: the chosen token first, then the alternatives.
    fn piece(&mut self, text: &[u8], logprobs: Option<&[Logprob]>) -> bool;
    /// Like `piece`, with the number of characters still held by the stop filter.
    fn piece_with_held(
        &mut self,
        text: &[u8],
        logprobs: Option<&[Logprob]>,
        _held: Option<usize>,
    ) -> bool {
        self.piece(text, logprobs)
    }
    fn progress(&mut self, progress: Progress) -> bool;
}

/// How to run a request.
#[derive(Clone, Copy)]
pub struct Start {
    /// 0: up to the end of the context.
    pub max_tokens: usize,
    /// Someone reads the pieces as they come.
    pub observe: bool,
    pub return_progress: bool,
    pub cancel: GufoTextModelCancel,
}

/// A request that the model has admitted. One dropped before its end is
/// cancelled.
pub trait Run: Send + Sync {
    /// Runs it to its end, once.
    fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated, Stop>;
    /// Asks it to end early, also while it runs. Never waits.
    fn cancel(&self);
}

/// The host memory prompts may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub budget_bytes: usize,
    pub used_bytes: usize,
}

impl Budget {
    pub fn available_bytes(&self) -> usize {
        self.budget_bytes.saturating_sub(self.used_bytes)
    }
}

/// What runs the requests: the scheduler, or a scripted model of the tests.
pub trait Source: Send + Sync {
    fn start_chat(
        &self,
        caller: Caller<'_>,
        chat: &Arc<Chat>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop>;
    fn start_completion(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop>;
    /// Completes a prompt that nobody hears. An empty prompt gives an empty
    /// text.
    fn complete(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Generated, Stop>;
    /// The request on each session.
    fn sessions(&self) -> Vec<GufoSchedulerSession>;
    /// Whether the sessions draft tokens.
    fn speculative(&self) -> bool;
    fn stats(&self) -> GufoSchedulerStats;
    fn prompt_budget(&self) -> Option<Budget>;
    fn device_lost(&self) -> bool;
}

/// `GufoTextBackend`: a loaded text model and what runs its requests.
///
/// It stays where it is while the model behind it is loaded again. A request
/// keeps the source it started on.
pub struct Backend {
    pub model: Model,
    /// None once `stop` has ended it.
    source: RwLock<Option<Arc<dyn Source>>>,
}

impl Backend {
    pub fn new(model: Model, source: impl Source + 'static) -> Self {
        Self { model, source: RwLock::new(Some(Arc::new(source))) }
    }

    /// What runs requests now.
    pub fn source(&self) -> Arc<dyn Source> {
        let source = self.source.read().unwrap_or_else(PoisonError::into_inner);
        source.clone().unwrap_or_else(|| Arc::new(Stopped))
    }

    /// New requests go to `source`. The one it replaces ends after its last
    /// request.
    pub fn replace(&self, source: impl Source + 'static) {
        self.set(Some(Arc::new(source)));
    }

    /// Refuses new requests, and ends the source once it has no request.
    pub fn stop(&self) {
        self.set(None);
    }

    fn set(&self, next: Option<Arc<dyn Source>>) {
        let old = {
            let mut source = self.source.write().unwrap_or_else(PoisonError::into_inner);
            std::mem::replace(&mut *source, next)
        };
        // Outside the lock: it may join threads.
        drop(old);
    }
}

/// The source of a backend that has been stopped.
struct Stopped;

impl Stopped {
    fn refuse<T>() -> Result<T, Stop> {
        let message = "text generation scheduler is stopping";
        Err(Stop::Generation(Refusal::new(Code::SchedulerStopping, message)))
    }
}

impl Source for Stopped {
    fn start_chat(&self, _: Caller<'_>, _: &Arc<Chat>, _: Start) -> Result<Box<dyn Run>, Stop> {
        Self::refuse()
    }

    fn start_completion(
        &self,
        _: Caller<'_>,
        _: &Completion<'_>,
        _: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        Self::refuse()
    }

    fn complete(&self, _: Caller<'_>, _: &Completion<'_>, _: Start) -> Result<Generated, Stop> {
        Self::refuse()
    }

    fn sessions(&self) -> Vec<GufoSchedulerSession> {
        Vec::new()
    }

    fn speculative(&self) -> bool {
        false
    }

    fn stats(&self) -> GufoSchedulerStats {
        GufoSchedulerStats::default()
    }

    fn prompt_budget(&self) -> Option<Budget> {
        None
    }

    fn device_lost(&self) -> bool {
        false
    }
}

impl GufoTextModelCancel {
    /// For a request that nobody cancels.
    pub const NONE: Self =
        Self { check: None, context: std::ptr::null(), retain: None, release: None };

    #[allow(unsafe_code)]
    pub(crate) fn cancelled(&self) -> bool {
        // SAFETY: the interface's contract: the context lives while the request
        // starts, and longer with a reference of one's own.
        self.check.is_some_and(|check| unsafe { check(self.context) } != 0)
    }
}

/// A client's own cancellation check with a flag beside it, for a request that
/// has no lane yet.
pub(crate) struct Cancel {
    flag: AtomicBool,
    external: GufoTextModelCancel,
}

// SAFETY: a runner may call the check from any thread by contract.
#[allow(unsafe_code)]
unsafe impl Send for Cancel {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Cancel {}

impl Cancel {
    #[allow(unsafe_code)]
    pub fn new(mut external: GufoTextModelCancel) -> Arc<Self> {
        if let Some(retain) = external.retain {
            // SAFETY: the context is live during the start; `drop` gives the
            // reference back.
            external.context = unsafe { retain(external.context) };
        }
        Arc::new(Self { flag: AtomicBool::new(false), external })
    }

    pub fn set(&self) {
        self.flag.store(true, Ordering::Release);
    }

    fn cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire) || self.external.cancelled()
    }

    /// The check as the C interface names it, valid while `self` lives.
    pub fn view(self: &Arc<Self>) -> GufoTextModelCancel {
        GufoTextModelCancel {
            check: Some(check),
            context: Arc::as_ptr(self).cast(),
            retain: Some(retain),
            release: Some(release),
        }
    }
}

impl Drop for Cancel {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if let Some(release) = self.external.release {
            // SAFETY: the reference `new` took.
            unsafe { release(self.external.context) };
        }
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn check(context: *const c_void) -> c_int {
    // SAFETY: `view` pairs the functions with a live `Cancel`.
    gufo_ffi::guard(1, || c_int::from(unsafe { &*context.cast::<Cancel>() }.cancelled()))
}

#[allow(unsafe_code)]
unsafe extern "C" fn retain(context: *const c_void) -> *const c_void {
    // SAFETY: as in `check`; the pointer comes from an `Arc`.
    unsafe { Arc::increment_strong_count(context.cast::<Cancel>()) };
    context
}

#[allow(unsafe_code)]
unsafe extern "C" fn release(context: *const c_void) {
    gufo_ffi::guard((), || {
        // SAFETY: gives back a reference that `retain` took.
        unsafe { Arc::decrement_strong_count(context.cast::<Cancel>()) };
    });
}
