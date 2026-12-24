//! The steps of a launch with a host that records them, and the checks the
//! golden of `text_scenario_test` does not reach.

use crate::launch::{Loaded, TextHost, launch};
use crate::options::{Draft, Limits, Options, Reasoning};
use crate::tp::TpOptions;
use gufo_serve_host::{Exit, LaunchHost, OpenFailure};
use std::cell::RefCell;

#[derive(Default)]
struct Server {
    check_only: bool,
    open: Option<OpenFailure>,
    own_mtp: bool,
    lone: bool,
    log: RefCell<Vec<String>>,
}

impl Server {
    fn say(&self, line: impl Into<String>) {
        self.log.borrow_mut().push(line.into());
    }
}

fn lossy(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

impl LaunchHost for Server {
    fn parse_provider_options(&self) -> bool {
        self.say("provider options");
        true
    }
    fn prepare_server(&self, subcommand: &str) -> bool {
        self.say(format!("prepare {subcommand}"));
        true
    }
    fn check_only(&self) -> bool {
        self.check_only
    }
    fn print_error(&self, line: &[u8]) {
        self.say(lossy(line));
    }
    fn load_started(&self, kind: &str, _: &[u8]) {
        self.say(format!("started {kind}"));
    }
    fn open_runner(&self, model: &[u8]) -> Result<Vec<u8>, OpenFailure> {
        self.say(format!("open {}", lossy(model)));
        self.open.clone().map_or_else(|| Ok(b"runner".to_vec()), Err)
    }
    fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
        self.say(format!("completed {} hip={gpu_loaded}", lossy(details)));
    }
}

impl TextHost for Server {
    fn warn(&self, component: &str, text: &[u8]) {
        self.say(format!("warn {component} {}", lossy(text)));
    }
    fn logs_info(&self) -> bool {
        true
    }
    fn reserve_host_memory(&self) {
        self.say("reserve");
    }
    fn record_cache_events(&self) {
        self.say("cache events");
    }
    fn open_trace(&self) -> Result<(), Vec<u8>> {
        self.say("trace");
        Ok(())
    }
    fn sampling_valid(&self) -> bool {
        true
    }
    fn has_own_mtp(&self) -> bool {
        self.say("look for an MTP block");
        self.own_mtp
    }
    fn split_tp_address(&self, address: &[u8]) -> Option<(Vec<u8>, u16)> {
        split(address)
    }
    fn set_drafter(&self, draft: &Draft<'_>) {
        let model = lossy(draft.model_path);
        self.say(format!("draft {:?} off={} '{model}'", draft.drafter, draft.off));
    }
    fn start_loading(&self) {
        self.say("503");
    }
    fn stop_loading(&self) {
        self.say("no 503");
    }
    fn pair(&self) -> bool {
        self.say("pair");
        !self.lone
    }
    fn fail_rank(&self) {
        self.say("end the rank");
    }
    fn describe(&self) -> Loaded {
        Loaded { context_tokens: 9, uses_hip: false, speculation: b"speculative=off".to_vec() }
    }
    fn run_worker(&self) {
        self.say("work");
    }
    fn watch_pair(&self) {
        self.say("watch");
    }
    fn set_defaults(&self, reasoning: &Reasoning) {
        self.say(format!("defaults {:?}", reasoning.budget));
    }
}

fn split(address: &[u8]) -> Option<(Vec<u8>, u16)> {
    let text = std::str::from_utf8(address).ok()?;
    let (host, port) = text.rsplit_once(':')?;
    Some((host.as_bytes().to_vec(), port.parse().ok()?))
}

fn limits() -> Limits {
    Limits {
        max_tokens: -1,
        max_pending_requests: 16,
        max_pending_requests_per_client: 16,
        max_output_bytes: 1,
        max_buffered_output_bytes: 1,
        max_buffered_output_bytes_total: 1,
        ..Limits::default()
    }
}

fn options<'a>() -> Options<'a> {
    Options {
        model: b"/m",
        session_count: 2,
        limits: limits(),
        reasoning_mode: b"auto",
        reasoning_effort: b"auto",
        preserve_thinking: b"auto",
        reasoning_budget: -1,
        ..Options::default()
    }
}

fn pair<'a>(rank: u32) -> TpOptions<'a> {
    let (bind, peer): (&[u8], &[u8]) =
        if rank == 0 { (b"a:29600", b"") } else { (b"", b"a:29600") };
    TpOptions { world_size: 2, rank, bind, peer, token_file: b"t", ..TpOptions::default() }
}

fn run(server: &Server, options: &Options<'_>) -> (Result<(), Exit>, Vec<String>) {
    let result = launch(server, server, options);
    (result, server.log.take())
}

#[test]
fn a_server_loads_between_its_checks_and_its_defaults() {
    let everything = Options {
        served_names: vec![b"first", b"\xff"],
        cache_events: true,
        trace_path: b"/t",
        prefill_chunk_given: true,
        speculative_backend: b"mtp",
        limits: Limits { cache_disk_bytes: Some(1), ..limits() },
        reasoning_budget: 0,
        ..options()
    };
    let server = Server { own_mtp: true, ..Server::default() };
    let (result, log) = run(&server, &everything);
    assert_eq!(result, Ok(()));
    let completed = "completed model=first sessions=2 context_tokens=9 speculative=off \
                     disk_cache=enabled served_names=first,\u{fffd} hip=false";
    let expected = [
        "prepare llm",
        "reserve",
        "warn scheduling event=deprecated_option option=--prefill-chunk action=ignored \
         reason=layered_prefill",
        "cache events",
        "trace",
        "warn trace event=trace_enabled path=/t content=prompts,generated_text,replies",
        "provider options",
        "look for an MTP block",
        "503",
        "started text",
        "draft Mtp off=false '/m'",
        "open /m",
        "no 503",
        "defaults Some(0)",
        completed,
    ];
    assert_eq!(log, expected);

    // A check stops before the port opens, and logs nothing.
    let server = Server { check_only: true, ..Server::default() };
    let (result, log) = run(&server, &everything);
    assert_eq!(result, Err(Exit::CHECKED));
    let expected = ["prepare llm", "reserve", "trace", "provider options", "look for an MTP block"];
    assert_eq!(log, expected);
}

#[test]
fn a_failed_load_says_why_or_leaves_it_to_the_host() {
    let refused = || Some(OpenFailure::Refused(b"no memory".to_vec()));
    let (result, log) = run(&Server { open: refused(), ..Server::default() }, &options());
    assert_eq!(result, Err(Exit::FAILED));
    assert_eq!(log[log.len() - 2..], ["no 503", "Error loading model '/m': no memory"]);

    let threw = Some(OpenFailure::Threw(b"bad_alloc".to_vec()));
    let (result, log) = run(&Server { open: threw, ..Server::default() }, &options());
    assert_eq!((result, log.last().map(String::as_str)), (Err(Exit::RETHROW), Some("no 503")));

    // The peer of a rank that cannot load must not wait for it.
    let paired = Options { tp: pair(0), ..options() };
    let (_, log) = run(&Server { open: refused(), ..Server::default() }, &paired);
    assert_eq!(log[log.len() - 2..], ["Error loading model '/m': no memory", "end the rank"]);
}

#[test]
fn a_rank_pairs_before_it_loads() {
    let after = |server: &Server, tp| {
        let (result, log) = run(server, &Options { tp, ..options() });
        (result, log[3..].join("; "))
    };
    let (result, log) = after(&Server::default(), pair(0));
    assert_eq!(result, Ok(()));
    assert!(log.starts_with("503; pair; started text; draft None off=false ''; open /m; no 503"));
    assert!(log.contains("; watch; defaults None; completed model=runner sessions=2"), "{log}");
    // Rank 1 has no port to answer on, and its process ends in the worker.
    let (_, log) = after(&Server::default(), pair(1));
    assert!(log.starts_with("pair; started text"), "{log}");
    assert!(
        log.ends_with(
            "completed model=runner tp_rank=1 sessions=2 context_tokens=9 hip=false; work"
        ),
        "{log}"
    );
    let lone = Server { lone: true, ..Server::default() };
    assert_eq!(after(&lone, pair(0)), (Err(Exit::FAILED), "503; pair".to_owned()));
    let unsupported = TpOptions { supported: false, ..pair(0) };
    let error = "503; Error: this build has no TP=2 support";
    assert_eq!(after(&Server::default(), unsupported), (Err(Exit::USAGE), error.to_owned()));
}

#[test]
fn a_build_without_pairs_leaves_the_address_unread() {
    let tp = TpOptions { supported: false, bind: b"no port", ..pair(0) };
    assert_eq!(tp.check(false, b"", 29600, |_| unreachable!()), Ok(()));
}

#[test]
fn a_pair_keeps_its_ports_from_the_http_server() {
    let check = |tp: &TpOptions<'_>, host: &[u8], port| tp.check(false, host, port, split);
    for host in [&b"a"[..], b"", b"*", b"::", b"0.0.0.0"] {
        for port in 29600..=29602 {
            assert!(check(&pair(0), host, port).is_err_and(|error| error.contains("pair's ports")));
        }
        for port in [29599, 29603, -1, 1 << 17] {
            assert_eq!(check(&pair(0), host, port), Ok(()));
        }
    }
    assert_eq!(check(&pair(0), b"b", 29600), Ok(()));
    assert_eq!(check(&pair(1), b"a", 29600), Ok(()));
}

#[test]
fn ipc_transport_is_accepted() {
    let check = |transport: &[u8]| {
        TpOptions { transport, ..pair(0) }.check(false, b"127.0.0.1", 8080, split)
    };
    assert_eq!(check(b"ipc"), Ok(()));
    assert_eq!(check(b"tcp"), Ok(()));
    assert_eq!(check(b"rdma"), Ok(()));
    assert!(check(b"bogus").is_err());
}
