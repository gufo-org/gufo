//! The service and its launch with a server made up here.

use crate::{Batches, LaunchConfig, Outcome, Service, launch};
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, Mutex};

fn names(names: &[&str]) -> ServedNames {
    ServedNames::new(names.iter().map(|name| name.as_bytes().to_vec()))
}

#[test]
fn requests_that_overlap_take_turns() {
    let service = Service::new(names(&["m"]), Vec::new());
    let (running, calls) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let start = Barrier::new(8);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                start.wait();
                for _ in 0..200 {
                    service.run(|| {
                        assert_eq!(running.fetch_add(1, Ordering::SeqCst), 0);
                        std::thread::yield_now();
                        calls.fetch_add(1, Ordering::SeqCst);
                        running.fetch_sub(1, Ordering::SeqCst);
                    });
                }
            });
        }
    });
    assert_eq!(calls.into_inner(), 1600);
}

#[test]
fn a_panicking_request_gives_its_turn_back() {
    let service = Service::new(names(&["m"]), Vec::new());
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        service.run(|| panic!("runner bug"));
    }));
    assert!(caught.is_err());
    assert_eq!(service.run(|| 7), 7);
}

#[test]
fn a_request_cancelled_while_it_waits_gives_its_turn_away() {
    let service = Service::new(names(&["m"]), Vec::new());
    let (running, left) = (AtomicBool::new(false), AtomicBool::new(false));
    let cancelled = || {
        assert!(!running.load(Ordering::SeqCst), "asked before its turn");
        left.load(Ordering::SeqCst)
    };
    std::thread::scope(|scope| {
        let waiting = service.run(|| {
            running.store(true, Ordering::SeqCst);
            let waiting = scope.spawn(|| service.run_unless(cancelled, || 7));
            std::thread::sleep(std::time::Duration::from_millis(5));
            left.store(true, Ordering::SeqCst);
            running.store(false, Ordering::SeqCst);
            waiting
        });
        assert_eq!(waiting.join().unwrap(), None);
    });
    left.store(false, Ordering::SeqCst);
    assert_eq!(service.run_unless(cancelled, || 7), Some(7));
}

fn until(done: impl Fn() -> bool) {
    while !done() {
        std::thread::yield_now();
    }
}

/// Runs `count` requests of which the first holds the runner until the others
/// wait in order; `cancelled` names those that leave. Returns the batches the
/// runner saw and what every request got.
fn batches_of(
    count: usize,
    most: usize,
    cancelled: &[usize],
    decide: impl Fn(&[usize], &mut dyn FnMut(usize, usize)) -> usize + Sync,
) -> (Vec<Vec<usize>>, Vec<Outcome<usize>>) {
    let batches = Batches::default();
    let seen = Mutex::new(Vec::new());
    let outcomes = std::thread::scope(|scope| {
        let mut threads = Vec::new();
        for request in 0..count {
            let (batches, seen, decide) = (&batches, &seen, &decide);
            threads.push(scope.spawn(move || {
                let gone = || cancelled.contains(&request);
                batches.run(most, request, gone, |values, answer| {
                    seen.lock().unwrap().push(values.to_vec());
                    if values == [0] {
                        until(|| batches.waiting() == count - 1);
                    }
                    decide(values, answer)
                })
            }));
            // The next one comes when this one has its place.
            until(|| match request {
                0 => !seen.lock().unwrap().is_empty(),
                _ => batches.waiting() == request || threads[request].is_finished(),
            });
            if request + 1 < count {
                assert_eq!(batches.waiting(), request);
            }
        }
        threads.into_iter().map(|thread| thread.join().unwrap_or(Outcome::Lost)).collect()
    });
    (seen.into_inner().unwrap(), outcomes)
}

fn double(values: &[usize], answer: &mut dyn FnMut(usize, usize)) -> usize {
    for (index, value) in values.iter().enumerate() {
        answer(index, value * 2);
    }
    values.len()
}

#[test]
fn waiting_requests_share_batches_in_their_order() {
    let (seen, outcomes) = batches_of(6, 2, &[], double);
    assert_eq!(seen, [vec![0], vec![1, 2], vec![3, 4], vec![5]]);
    assert_eq!(outcomes, [0, 2, 4, 6, 8, 10].map(Outcome::Answered));
}

#[test]
fn requests_a_batch_leaves_wait_again_in_front() {
    let (seen, outcomes) =
        batches_of(7, 4, &[], |values, answer| double(&values[..values.len().min(2)], answer));
    assert_eq!(
        seen,
        [vec![0], vec![1, 2, 3, 4], vec![3, 4, 5, 6], vec![5, 6]],
        "the order of arrival holds"
    );
    assert_eq!(outcomes, [0, 2, 4, 6, 8, 10, 12].map(Outcome::Answered));
}

#[test]
fn a_request_cancelled_after_a_batch_left_it_does_not_run() {
    let left = AtomicBool::new(false);
    let batches = Batches::default();
    let started = AtomicBool::new(false);
    let decide = |values: &[usize], answer: &mut dyn FnMut(usize, usize)| {
        assert_ne!(values[0], 2, "a cancelled request ran");
        started.store(true, Ordering::SeqCst);
        if values == [0] {
            until(|| batches.waiting() == 2);
        }
        left.store(values.len() == 2, Ordering::SeqCst);
        answer(0, values[0]);
        1
    };
    std::thread::scope(|scope| {
        scope.spawn(|| batches.run(2, 0, || false, decide));
        until(|| started.load(Ordering::SeqCst));
        let kept = scope.spawn(|| batches.run(2, 1, || false, decide));
        until(|| batches.waiting() == 1);
        let gone = batches.run(2, 2, || left.load(Ordering::SeqCst), decide);
        assert_eq!(gone, Outcome::Cancelled);
        assert_eq!(kept.join().unwrap(), Outcome::Answered(1));
    });
}

#[test]
fn a_cancelled_request_leaves_its_place_to_the_next() {
    let (seen, outcomes) = batches_of(6, 3, &[1, 3], double);
    assert_eq!(seen, [vec![0], vec![2, 4, 5]]);
    assert_eq!(outcomes[1], Outcome::Cancelled);
    assert_eq!(outcomes[3], Outcome::Cancelled);
    assert_eq!(outcomes[5], Outcome::Answered(10));
}

#[test]
fn a_batch_without_an_answer_loses_only_that_request() {
    let (_, outcomes) = batches_of(4, 3, &[], |values, answer| {
        for (index, value) in values.iter().enumerate().filter(|(_, value)| **value != 2) {
            answer(index, *value);
            answer(index, 99); // a second answer is ignored
        }
        answer(values.len(), 99);
        values.len()
    });
    assert_eq!(
        outcomes,
        [Outcome::Answered(0), Outcome::Answered(1), Outcome::Lost, Outcome::Answered(3)]
    );
}

#[test]
fn a_panicking_batch_frees_the_runner() {
    let (seen, outcomes) = batches_of(5, 2, &[], |values, answer| {
        assert!(!values.contains(&2), "runner bug");
        double(values, answer)
    });
    assert_eq!(seen, [vec![0], vec![1, 2], vec![3, 4]]);
    assert_eq!(outcomes[1..3], [Outcome::Lost, Outcome::Lost]);
    assert_eq!(outcomes[3..], [Outcome::Answered(6), Outcome::Answered(8)]);
}

#[test]
fn a_request_returns_before_its_batch_ends() {
    let batches = Batches::default();
    let (started, returned) = (AtomicBool::new(false), AtomicBool::new(false));
    let decide = |values: &[usize], answer: &mut dyn FnMut(usize, usize)| {
        if values == [0] {
            started.store(true, Ordering::SeqCst);
            until(|| batches.waiting() == 2);
        }
        answer(0, values[0]);
        if values.len() == 2 {
            until(|| returned.load(Ordering::SeqCst)); // only the oldest request's return ends this
            answer(1, values[1]);
        }
        values.len()
    };
    std::thread::scope(|scope| {
        scope.spawn(|| batches.run(2, 0, || false, decide));
        until(|| started.load(Ordering::SeqCst));
        let oldest = scope.spawn(|| {
            let outcome = batches.run(2, 1, || false, decide);
            returned.store(true, Ordering::SeqCst);
            outcome
        });
        until(|| batches.waiting() == 1);
        let youngest = batches.run(2, 2, || false, decide);
        assert_eq!(oldest.join().unwrap(), Outcome::Answered(1));
        assert_eq!(youngest, Outcome::Answered(2));
    });
}

#[test]
fn a_request_answered_beyond_the_taken_ones_does_not_wait_again() {
    let batches = Batches::default();
    let (started, returned) = (AtomicBool::new(false), AtomicBool::new(false));
    let decide = |values: &[usize], answer: &mut dyn FnMut(usize, usize)| {
        assert!(!values.contains(&2) || !returned.load(Ordering::SeqCst), "it ran again");
        if values == [0] {
            started.store(true, Ordering::SeqCst);
            until(|| batches.waiting() == 3);
        }
        if values.len() == 3 {
            answer(1, values[1]);
            until(|| returned.load(Ordering::SeqCst));
        }
        answer(0, values[0]);
        1
    };
    std::thread::scope(|scope| {
        scope.spawn(|| batches.run(3, 0, || false, decide));
        until(|| started.load(Ordering::SeqCst));
        let first = scope.spawn(|| batches.run(3, 1, || false, decide));
        until(|| batches.waiting() == 1);
        let second = scope.spawn(|| {
            let outcome = batches.run(3, 2, || false, decide);
            returned.store(true, Ordering::SeqCst);
            outcome
        });
        until(|| batches.waiting() == 2);
        assert_eq!(batches.run(3, 3, || false, decide), Outcome::Answered(3));
        assert_eq!(first.join().unwrap(), Outcome::Answered(1));
        assert_eq!(second.join().unwrap(), Outcome::Answered(2));
    });
}

/// Records what a launch does.
#[derive(Default)]
struct Server {
    log: RefCell<Vec<String>>,
    options_fail: bool,
    server_fails: bool,
    check_only: bool,
    runner: Option<OpenFailure>,
}

impl Server {
    fn say(&self, line: String) {
        self.log.borrow_mut().push(line);
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl LaunchHost for Server {
    fn parse_provider_options(&self) -> bool {
        self.say("options".to_owned());
        !self.options_fail
    }
    fn prepare_server(&self, subcommand: &str) -> bool {
        self.say(format!("prepare {subcommand}"));
        !self.server_fails
    }
    fn check_only(&self) -> bool {
        self.check_only
    }
    fn print_error(&self, line: &[u8]) {
        self.say(text(line));
    }
    fn load_started(&self, kind: &str, artifact: &[u8]) {
        self.say(format!("started {kind} {}", text(artifact)));
    }
    fn open_runner(&self, _: &[u8]) -> Result<Vec<u8>, OpenFailure> {
        self.say("open".to_owned());
        self.runner.clone().map_or(Ok(b"runner".to_vec()), Err)
    }
    fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
        assert!(gpu_loaded);
        self.say(format!("completed {}", text(details)));
    }
}

/// The primary name of the started service or the exit status, and the log
/// after the two preparation steps.
fn start(
    server: Server,
    model: &str,
    context_tokens: Option<usize>,
    served: &[&str],
) -> (Result<String, Exit>, Vec<String>) {
    let config =
        LaunchConfig { model: model.as_bytes(), served_model_names: names(served), context_tokens };
    let started = launch(&server, config, || context_tokens.unwrap_or(16384))
        .map(|service| text(&service.names().primary));
    (started, server.log.into_inner().into_iter().skip(2).collect())
}

#[test]
fn a_launch_stops_at_the_first_failed_check() {
    const REQUIRED: &str =
        "Error: --model and a positive --context are required for decision server";
    let options = Server { options_fail: true, ..Server::default() };
    assert_eq!(start(options, "", Some(0), &[]), (Err(Exit::USAGE), vec![]));
    let server = Server { server_fails: true, ..Server::default() };
    assert_eq!(start(server, "", Some(0), &[]), (Err(Exit::USAGE), vec![]));
    for (model, context) in [("", Some(1)), ("", None), ("m", Some(0))] {
        let check = Server { check_only: true, ..Server::default() };
        let expected = (Err(Exit::USAGE), vec![REQUIRED.to_owned()]);
        assert_eq!(start(check, model, context, &[]), expected);
    }
    let check = Server { check_only: true, ..Server::default() };
    assert_eq!(start(check, "m", None, &[]), (Err(Exit::CHECKED), vec![]));
}

#[test]
fn a_launch_names_the_model() {
    for (served, name) in [(&[][..], "runner"), (&["", "b"], "runner"), (&["a", "b"], "a")] {
        let (started, log) = start(Server::default(), "m", Some(64), served);
        assert_eq!(started, Ok(name.to_owned()));
        let completed = format!("completed model={name} context_tokens=64");
        assert_eq!(log, ["started decision m", "open", &completed]);
    }
}

#[test]
fn a_launch_without_a_context_logs_the_models_own() {
    let (started, log) = start(Server::default(), "m", None, &[]);
    assert_eq!(started, Ok("runner".to_owned()));
    assert_eq!(log[2..], ["completed model=runner context_tokens=16384"]);
}

#[test]
fn a_launch_reports_a_refusal_and_an_exception() {
    let refused =
        Server { runner: Some(OpenFailure::Refused(b"no weights".to_vec())), ..Server::default() };
    let (started, log) = start(refused, "m", Some(1), &[]);
    assert_eq!(started, Err(Exit::FAILED));
    assert_eq!(log[2..], ["Error loading decision model: no weights"]);
    let threw = Server { runner: Some(OpenFailure::Threw(b"hip".to_vec())), ..Server::default() };
    let (started, log) = start(threw, "m", Some(1), &[]);
    assert_eq!(started, Err(Exit::FAILED));
    assert_eq!(log[2..], ["Error loading decision model: hip"]);
}
