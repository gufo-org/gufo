//! The C interface, `include/gufo/text_scheduler.h`.

use crate::abi::*;
use crate::host::{Host, Settings};
use crate::metrics::{Metrics, SlotMetrics};
use crate::output::Consumer;
use crate::request::{Request, RequestOptions, Watch};
use crate::scheduler::{PromptMemory, Scheduler, Submission};
use crate::stops::StopFilter;
use gufo_ffi::{export_free, guard, guard_or, input, output, try_box};
use std::sync::Arc;
use std::time::{Duration, Instant};

export_free! {
    /// Frees a scheduler from `gufo_scheduler_new`: cancels every request and
    /// joins the threads.
    gufo_scheduler_free(Scheduler)
}

export_free! {
    /// Frees the watch a `GufoSchedulerAdmit` handed over.
    gufo_scheduler_watch_free(Watch)
}

/// The moment `nanoseconds` from now, or `None` for one out of reach.
fn from_now(now: Instant, nanoseconds: i64) -> Option<Instant> {
    let distance = Duration::from_nanos(nanoseconds.unsigned_abs());
    if nanoseconds < 0 {
        now.checked_sub(distance)
    } else {
        now.checked_add(distance).filter(|_| nanoseconds != NEVER)
    }
}

/// Starts the worker; null after an internal failure.
///
/// # Safety
/// The options and what they point to are valid for the call, and the host
/// table's functions until the scheduler is freed; the metrics are series of a
/// registry that is never destroyed.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_new(
    options: *const GufoSchedulerOptions,
) -> *mut Scheduler {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller's contract.
        unsafe {
            let options = *options.as_ref()?;
            let metrics = Metrics::new(options.metrics.as_ref()?)?;
            let slots = input(options.slots, options.capacity)?
                .iter()
                .map(|slot| SlotMetrics::new(slot))
                .collect::<Option<Vec<_>>>()?;
            let plans = input(options.plans, options.capacity)?.to_vec();
            let host = Host::new(*options.host.as_ref()?);
            let scheduler = Scheduler::start(host, Settings::new(options), metrics, slots, plans)?;
            Some(try_box(scheduler))
        }
    })
}

/// The next request ID.
///
/// # Safety
/// `scheduler` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_next_id(scheduler: *const Scheduler) -> u64 {
    // SAFETY: the caller's contract.
    guard_or(0, || unsafe { scheduler.as_ref() }.map(|scheduler| scheduler.shared.next_id()))
}

/// Queues a request; null and `refusal` when it is refused.
///
/// # Safety
/// `scheduler` is live, `submit` and what it points to are valid for the call,
/// its lane is handed over, and `refusal` is writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_submit(
    scheduler: *const Scheduler,
    submit: *const GufoSchedulerSubmit,
    refusal: *mut GufoSchedulerRefusal,
) -> *mut Consumer {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller's contract.
        let (shared, submit, refusal) =
            unsafe { (&scheduler.as_ref()?.shared, submit.as_ref()?, refusal.as_mut()?) };
        *refusal = GufoSchedulerRefusal { kind: REFUSED_INTERNAL, remaining_bytes: 0 };
        let lane = shared.common.host.lane(submit.lane);
        // SAFETY: the caller's contract.
        let (client_id, stops) = unsafe {
            let stops = input(submit.stop_sequences, submit.stop_sequence_count)?
                .iter()
                .map(|sequence| sequence.get().map(<[u8]>::to_vec))
                .collect::<Option<Vec<_>>>()?;
            (submit.client_id.str_lossy()?.into_owned(), stops)
        };
        let now = Instant::now();
        let submission = Submission {
            lane,
            id: submit.id,
            options: RequestOptions {
                client_id,
                start: from_now(now, submit.age_ns.saturating_neg()).unwrap_or(now),
                stream_start: from_now(now, submit.stream_start_ns),
                deadline: from_now(now, submit.deadline_ns),
                cache_prompt: submit.cache_prompt,
                cache_capture: submit.cache_capture,
                align_prompt: submit.align_prompt,
                adapted: submit.adapted,
                external_cancellation: submit.external_cancellation,
                publish_pieces: submit.publish_pieces,
                publish_progress: submit.publish_progress,
            },
            stops: StopFilter::new(stops),
            prompt_tokens: submit.prompt_tokens,
            token_limit: submit.token_limit,
            memory: PromptMemory {
                state_bytes: submit.prompt_state_bytes,
                budget_bytes: submit.prompt_budget_bytes,
                host_shortfall: submit.host_short.then_some(submit.host_shortfall_bytes),
            },
        };
        match shared.submit(submission) {
            Ok(request) => {
                let consumer = try_box(Consumer::new(Arc::clone(&request)));
                if consumer.is_null() {
                    // It is queued already, and nobody would read it.
                    request.cancel();
                }
                Some(consumer)
            }
            Err(refused) => {
                *refusal = refused;
                None
            }
        }
    })
}

/// The request on each session.
///
/// # Safety
/// `scheduler` is live and `sessions` has `count` writable entries.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_sessions(
    scheduler: *const Scheduler,
    sessions: *mut GufoSchedulerSession,
    count: usize,
) {
    guard((), || {
        // SAFETY: the caller's contract.
        let (scheduler, sessions) = unsafe { (scheduler.as_ref(), output(sessions, count)) };
        if let (Some(scheduler), Some(sessions)) = (scheduler, sessions) {
            scheduler.sessions(sessions);
        }
    });
}

/// The scheduler's counters.
///
/// # Safety
/// `scheduler` is live and `stats` is writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_stats(
    scheduler: *const Scheduler,
    stats: *mut GufoSchedulerStats,
) {
    guard((), || {
        // SAFETY: the caller's contract.
        if let (Some(scheduler), Some(stats)) = unsafe { (scheduler.as_ref(), stats.as_mut()) } {
            *stats = scheduler.stats();
        }
    });
}

/// Waits for the request's next event.
///
/// # Safety
/// `request` is live, one thread at a time calls this, and `event` is
/// writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_request_next(
    request: *mut Consumer,
    await_start: bool,
    event: *mut GufoSchedulerEvent,
) {
    // SAFETY: the caller's contract.
    let Some(event) = (unsafe { event.as_mut() }) else { return };
    *event = guard_or(GufoSchedulerEvent::empty(), || {
        // SAFETY: the caller's contract. `gufo_scheduler_request_cancel` only
        // reads the request, which this borrow does not change.
        unsafe { request.as_mut() }.map(|consumer| consumer.next(await_start))
    });
}

/// The shared part of a request, which stays put while its consumer waits.
///
/// # Safety
/// `request` is null or live.
#[allow(unsafe_code)]
unsafe fn shared_request<'a>(request: *const Consumer) -> Option<&'a Request> {
    if request.is_null() {
        return None;
    }
    // SAFETY: the caller's contract. Only the `Arc` is read, which no call
    // changes, so a waiting consumer's exclusive use of the rest is untouched.
    Some(unsafe { &(*request).request })
}

/// Asks for the request to end.
///
/// # Safety
/// `request` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_request_cancel(request: *const Consumer) {
    guard((), || {
        // SAFETY: the caller's contract.
        if let Some(request) = unsafe { shared_request(request) } {
            request.cancel();
        }
    });
}

/// Where the request is; a `TextRequestPhase`.
///
/// # Safety
/// `request` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_request_phase(request: *const Consumer) -> u32 {
    let ended = crate::request::Phase::Terminal as u32;
    // SAFETY: the caller's contract.
    guard_or(ended, || unsafe { shared_request(request) }.map(Request::phase))
}

/// Frees a request from `gufo_scheduler_submit`, and cancels it if it runs.
///
/// # Safety
/// `request` is null or live, and is not used afterwards.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_request_free(request: *mut Consumer) {
    // SAFETY: the caller's contract.
    unsafe {
        gufo_scheduler_request_cancel(request);
        gufo_ffi::free_box(request);
    }
}

/// Whether the runner should stop working on the request.
///
/// # Safety
/// `watch` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_scheduler_watch_stopped(watch: *const Watch) -> i32 {
    // SAFETY: the caller's contract.
    guard_or(YES, || match unsafe { watch.as_ref() }?.stopped() {
        Ok(stopped) => Some(if stopped { YES } else { NO }),
        Err(_) => Some(FAILED),
    })
}
