//! The service and its launch with a server made up here.

use crate::{LaunchConfig, Service, launch};
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames};
use std::cell::RefCell;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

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
