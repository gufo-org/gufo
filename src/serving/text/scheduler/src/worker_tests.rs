//! Whose turn it is, with a worker that runs one step at a time on the test's
//! own thread. The model side is scripted and records each decode step.

use super::Worker;
use crate::abi::{GufoSchedulerOptions, GufoSchedulerPlan};
use crate::fault_tests::{FakeLane, Fault, Model, gauge, host, lane, metrics, options};
use crate::host::{Host, Settings};
use crate::request::{Request, RequestOptions};
use crate::scheduler::{PromptMemory, Shared, Submission};
use crate::stops::StopFilter;
use crate::sync::{elapsed_ms, lock};
use std::ffi::c_void;
use std::panic::resume_unwind;
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

/// Runs `test` with a worker whose steps take up to three requests.
fn with_worker(
    options: impl FnOnce() -> GufoSchedulerOptions + Send + 'static,
    test: impl FnOnce(&mut Worker, &Model) + Send + 'static,
) {
    with_model(Fault::None, options, test);
}

/// A worker that makes no progress would keep the whole run from ending, so
/// the test fails after a minute and leaves its thread behind.
fn with_model(
    fault: Fault,
    options: impl FnOnce() -> GufoSchedulerOptions + Send + 'static,
    test: impl FnOnce(&mut Worker, &Model) + Send + 'static,
) {
    let (done, finished) = channel();
    let thread = std::thread::spawn(move || {
        run(fault, options(), test);
        done.send(()).unwrap();
    });
    let waited = finished.recv_timeout(Duration::from_secs(60));
    assert_ne!(waited, Err(RecvTimeoutError::Timeout), "the worker makes no progress");
    if let Err(panic) = thread.join() {
        resume_unwind(panic);
    }
}

fn run(fault: Fault, options: GufoSchedulerOptions, test: impl FnOnce(&mut Worker, &Model)) {
    let model = Model::new(fault);
    let metrics = metrics();
    let plans = (1..=3).map(|width| GufoSchedulerPlan { width, batched: width > 1 }).collect();
    let host = Host::new(host(&model));
    let shared = Shared::new(host, Settings::new(options), metrics, plans).unwrap();
    let mut worker = Worker::new(&shared);
    test(&mut worker, &model);
    worker.cancel_all();
    drop(worker);
    drop(std::mem::take(&mut *lock(&shared.common.retained)));
    assert_eq!(model.live.load(SeqCst), 0, "every lane is released");
    assert_eq!(gauge(&metrics.requests_processing), 0);
}

/// The client's side of a request, which keeps its lane.
struct Client {
    _request: Arc<Request>,
    lane: *mut c_void,
}

impl Client {
    fn lane(&self) -> &FakeLane {
        lane(self.lane)
    }
}

/// Admits a request with a prompt to prefill. Requests with the same
/// `adapters` share a step; those with any count as adapted.
fn admit(worker: &mut Worker, model: &Model, name: char, adapters: u32) -> Client {
    let shared = worker.core.shared;
    let mut lane = FakeLane::new(model, name);
    lane.adapters = adapters;
    let lane = Box::into_raw(Box::new(lane)).cast();
    let request = shared.submit(Submission {
        lane: shared.common.host.lane(lane),
        id: shared.next_id(),
        options: RequestOptions {
            client_id: String::new(),
            requested_max_tokens: 0,
            start: Instant::now(),
            stream_start: None,
            deadline: None,
            cache_prompt: false,
            cache_capture: false,
            align_prompt: false,
            adapted: adapters != 0,
            external_cancellation: true,
            publish_pieces: false,
            publish_progress: false,
        },
        stops: StopFilter::new(Vec::new()),
        prompt_tokens: 8,
        token_limit: usize::MAX,
        memory: PromptMemory { state_bytes: 0, budget_bytes: 0, host_shortfall: None },
    });
    worker.admit();
    Client { _request: request.ok().unwrap(), lane }
}

/// Admits a request that has its prompt and had its turn.
fn admit_decoder(worker: &mut Worker, model: &Model, name: char, adapters: u32) -> Client {
    let request = admit(worker, model, name, adapters);
    let mut job = worker.queues.prefilling.pop_back().unwrap();
    job.prefill_complete = true;
    worker.queues.decoding.push_back(job);
    request
}

fn steps(model: &Model) -> Vec<String> {
    let steps = std::mem::take(&mut *model.batches.lock().unwrap());
    steps.into_iter().map(|names| names.into_iter().collect()).collect()
}

#[test]
fn a_request_that_missed_its_step_for_a_capture_is_due_again() {
    with_worker(options, |worker, model| {
        let request = admit_decoder(worker, model, 'a', 0);
        // Finished right after the step was skipped for it.
        request.lane().captures.store(1, SeqCst);
        worker.step(false);
        assert!(steps(model).is_empty(), "the step was skipped");
        worker.resume_captured(false);
        assert_eq!(worker.queues.decoding.len(), 1);
        assert!(worker.queues.decoding[0].decode_due);
    });
}

#[test]
fn a_prompt_does_not_go_first_to_join_a_decoder_that_had_its_turn() {
    // One unit holds the prompt, so that it could go first.
    let options = || {
        let mut options = options();
        options.profile.unit_tokens = 8;
        options
    };
    with_worker(options, |worker, model| {
        let _due = admit_decoder(worker, model, 'a', 1);
        worker.queues.decoding[0].decode_due = true;
        let _served = admit_decoder(worker, model, 'b', 2);
        let _prompt = admit(worker, model, 'c', 2);
        worker.step(true);
        assert_eq!(steps(model), ["a"]);
        assert_eq!(model.prefills.load(SeqCst), 0);
    });
}

#[test]
fn a_decoder_with_a_token_does_not_wait_for_a_prompt_to_join_it() {
    let options = || {
        let mut options = options();
        options.profile.unit_tokens = 8;
        options
    };
    with_worker(options, |worker, model| {
        let _decoder = admit_decoder(worker, model, 'a', 0);
        worker.step(false);
        worker.queues.decoding[0].decode_due = true;
        let _prompt = admit(worker, model, 'b', 0);
        worker.step(false);
        assert_eq!(steps(model), ["a", "a"]);
        assert_eq!(model.prefills.load(SeqCst), 0);
    });
}

#[test]
fn a_round_between_layer_groups_ends_the_round_it_interrupts() {
    with_worker(options, |worker, model| {
        let _requests = ['a', 'b'].map(|name| admit_decoder(worker, model, name, 1));
        worker.core.round_remaining = 1;
        assert!(worker.yield_round());
        worker.step(true);
        assert_eq!(steps(model), ["ab", "ab"]);
    });
}

#[test]
fn the_last_adapted_request_ends_the_round() {
    with_worker(options, |worker, model| {
        let _requests = ['a', 'b'].map(|name| admit_decoder(worker, model, name, 0));
        let adapted = admit_decoder(worker, model, 'c', 1);
        worker.core.round_remaining = 1;
        // It waits for its capture, and the next round starts when it is back.
        let job = worker.queues.decoding.pop_back().unwrap();
        adapted.lane().captures.store(1, SeqCst);
        worker.requeue(job);
        assert_eq!(worker.core.adapted_running, 0);
        worker.resume_captured(false);
        worker.queues.decoding[2].decode_due = false;
        worker.step(true);
        assert_eq!(steps(model), ["ab"]);
    });
}

#[test]
fn a_decoder_paused_for_memory_leaves_the_round() {
    let options = || GufoSchedulerOptions { shared_state: true, ..options() };
    with_worker(options, |worker, model| {
        let requests = ['a', 'b', 'c'].map(|name| admit_decoder(worker, model, name, 1));
        // The third one had its turn.
        worker.core.round_remaining = 2;
        requests[0].lane().starved.store(true, SeqCst);
        worker.extend_decode_state();
        assert_eq!(worker.queues.paused.len(), 1);
        worker.step(true);
        assert_eq!(steps(model), ["b"]);
    });
}

#[test]
fn only_a_pass_that_nobody_waited_for_measures_the_rate() {
    let measured = |worker: &Worker| worker.core.prefill_rate.estimate(256).is_some();
    let run = |test: fn(&mut Worker, &Model) -> Vec<Client>, expected: bool| {
        with_worker(options, move |worker, model| {
            // Fewer tokens or less time are no sample.
            model.pass_tokens.store(256, SeqCst);
            model.pass_ms.store(2, SeqCst);
            let _others = test(worker, model);
            let _prompt = admit(worker, model, 'p', 0);
            worker.step(false);
            assert_eq!(model.prefills.load(SeqCst), 1);
            assert_eq!(measured(worker), expected);
        });
    };
    run(|_, _| Vec::new(), true);
    // A decoder waits.
    run(|worker, model| vec![admit_decoder(worker, model, 'a', 0)], false);
    // A capture waits.
    run(
        |worker, model| {
            let capturing = admit_decoder(worker, model, 'a', 0);
            worker.queues.capturing.append(&mut worker.queues.decoding);
            vec![capturing]
        },
        false,
    );
}

#[test]
fn the_time_of_a_pass_excludes_the_round_between_its_groups() {
    with_model(Fault::RoundInEachPass, options, |worker, model| {
        model.step_ms.store(50, SeqCst);
        let _decoder = admit_decoder(worker, model, 'a', 0);
        let _prompt = admit(worker, model, 'p', 0);
        let start = Instant::now();
        worker.step(false);
        let elapsed = elapsed_ms(start);
        assert_eq!(steps(model), ["a"]);
        let pass = worker.core.prefill_rate.estimate_context(0).unwrap();
        assert!(worker.core.yield_ms >= 50.0);
        assert!(pass + worker.core.yield_ms <= elapsed, "{pass} ms of {elapsed}");
    });
}
