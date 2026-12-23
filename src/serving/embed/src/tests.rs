//! The service and its launch with a runner and a server made up here.

use crate::launch::rerank_name;
use crate::prompts;
use crate::{
    Capability, LaunchConfig, Outcome, Parts, Prompts, Raised, Report, Request, RunnerOutcome,
    Service, launch,
};
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::sync::Barrier;

/// One input of three values, unless a test changes a field.
struct Fake {
    inputs: usize,
    truncate_to: usize,
    /// Polls that answer "no" before one answers this.
    polls: Cell<usize>,
    cancel: Result<bool, Raised>,
    vectors: Vec<Vec<f32>>,
    token_counts: Vec<usize>,
    outcome: RunnerOutcome,
    device_lost: bool,
    queue_ms: f64,
    during: Option<Box<dyn Fn()>>,
    raises: bool,
    runs: Cell<usize>,
    error: RefCell<Vec<u8>>,
}

impl Default for Fake {
    fn default() -> Self {
        Self {
            inputs: 1,
            truncate_to: 0,
            polls: Cell::new(usize::MAX),
            cancel: Ok(true),
            vectors: vec![vec![1.0, 2.0, 3.0]],
            token_counts: vec![5],
            outcome: RunnerOutcome::Ok,
            device_lost: false,
            queue_ms: -1.0,
            during: None,
            raises: false,
            runs: Cell::new(0),
            error: RefCell::default(),
        }
    }
}

impl Request for Fake {
    fn inputs(&self) -> usize {
        self.inputs
    }
    fn parts(&self) -> Parts {
        Parts { text: self.inputs, image: 1, ..Parts::default() }
    }
    fn truncate_to(&self) -> usize {
        self.truncate_to
    }
    fn cancelled(&self) -> Result<bool, Raised> {
        match self.polls.get() {
            0 => self.cancel,
            left => {
                self.polls.set(left - 1);
                Ok(false)
            }
        }
    }
    fn run(&self) -> Result<Report<'_>, Raised> {
        self.runs.set(self.runs.get() + 1);
        if let Some(during) = &self.during {
            during();
        }
        if self.raises {
            return Err(Raised);
        }
        Ok(Report {
            outcome: self.outcome,
            device_lost: self.device_lost,
            queue_ms: self.queue_ms,
            token_counts: &self.token_counts,
            vectors: self.vectors.iter().map(Vec::as_slice).collect(),
        })
    }
    fn set_error(&self, message: &[u8]) {
        *self.error.borrow_mut() = message.to_vec();
    }
}

fn names(names: &[&str]) -> ServedNames {
    ServedNames::new(names.iter().map(|name| name.as_bytes().to_vec()))
}

fn service(capability: Capability) -> Service {
    Service::new(capability, names(&["m"]), Prompts::default(), Ok(()))
}

/// The value of one sample.
fn sample(service: &Service, name: &str) -> String {
    let metrics = service.render_metrics();
    let line = metrics.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(' '));
    line.unwrap_or_else(|| panic!("no {name} in {metrics}")).to_owned()
}

fn requests(service: &Service, status: &str) -> String {
    sample(service, &format!("gufo_embedding_requests_total{{status=\"{status}\"}}"))
}

fn run(service: &Service, fake: &Fake) -> (Outcome, String) {
    fake.error.borrow_mut().clear();
    let outcome = service.run(fake);
    (outcome, String::from_utf8(fake.error.borrow().clone()).unwrap())
}

#[test]
fn a_result_is_checked_before_it_counts_as_ok() {
    const COUNT: &str = "embedding runtime returned an inconsistent batch";
    const EMPTY: &str = "embedding runtime returned an empty embedding";
    const FINITE: &str = "embedding runtime returned a non-finite value";
    const CUT: &str = "embedding cannot be truncated to the requested size";
    let cases: [(Vec<Vec<f32>>, usize, usize, &str); 9] = [
        (vec![vec![1.0]], 1, 0, ""),
        (vec![], 1, 0, COUNT),
        (vec![vec![1.0]], 2, 0, COUNT),
        (vec![vec![]], 1, 0, EMPTY),
        (vec![vec![1.0, f32::NAN]], 1, 0, FINITE),
        (vec![vec![1.0, f32::NAN]], 1, 1, FINITE),
        (vec![vec![0.0, 1.0]], 1, 1, CUT),
        (vec![vec![0.0, 1.0]], 1, 2, ""),
        (vec![vec![f32::MAX, 1.0]], 1, 1, ""),
    ];
    for (vectors, tokens, truncate_to, expected) in cases {
        let service = service(Capability::Embedding);
        let what = format!("{vectors:?} cut to {truncate_to}");
        let token_counts = vec![5; tokens];
        let fake = Fake { vectors, token_counts, truncate_to, ..Fake::default() };
        let outcome = if expected.is_empty() { Outcome::Ok } else { Outcome::Failed };
        assert_eq!(run(&service, &fake), (outcome, expected.to_owned()), "{what}");
        let ok = expected.is_empty();
        assert_eq!(requests(&service, "ok"), if ok { "1" } else { "0" }, "{what}");
        let counted = sample(&service, "gufo_embedding_input_tokens_total");
        assert_eq!(counted, if ok { "5" } else { "0" }, "{what}");
    }
}

#[test]
fn scores_need_one_finite_value_per_document() {
    let service = service(Capability::Rerank);
    let scores = |values: &[f32]| Fake {
        inputs: 2,
        vectors: vec![values.to_vec()],
        token_counts: vec![3, 4],
        ..Fake::default()
    };
    assert_eq!(run(&service, &scores(&[0.5, -1.0])).0, Outcome::Ok);
    let (outcome, error) = run(&service, &scores(&[0.5]));
    assert_eq!(
        (outcome, &error[..]),
        (Outcome::Failed, "rerank runtime returned an inconsistent result")
    );
    let (outcome, error) = run(&service, &scores(&[0.5, f32::INFINITY]));
    assert_eq!(
        (outcome, &error[..]),
        (Outcome::Failed, "rerank runtime returned a non-finite score")
    );
    assert_eq!(sample(&service, "gufo_rerank_documents_total"), "6");
    assert_eq!(sample(&service, "gufo_rerank_input_tokens_total"), "7");
}

#[test]
fn a_request_that_raises_counts_as_an_error() {
    let service = service(Capability::Embedding);
    let raising = [
        Fake { raises: true, queue_ms: 3.0, ..Fake::default() },
        Fake { polls: Cell::new(0), cancel: Err(Raised), ..Fake::default() },
        Fake { polls: Cell::new(1), cancel: Err(Raised), queue_ms: 3.0, ..Fake::default() },
    ];
    for (fake, runs) in raising.iter().zip([1, 0, 1]) {
        assert_eq!(run(&service, fake), (Outcome::Raised, String::new()));
        assert_eq!(fake.runs.get(), runs);
    }
    assert_eq!(requests(&service, "error"), "3");
    assert_eq!(sample(&service, "gufo_embedding_queue_seconds_count"), "0");
    assert_eq!(sample(&service, "gufo_embedding_requests_in_flight"), "0");
}

#[test]
fn a_request_without_inputs_never_reaches_the_runner() {
    let service = service(Capability::Embedding);
    let empty = || Fake { inputs: 0, polls: Cell::new(0), device_lost: true, ..Fake::default() };
    let fake = empty();
    assert_eq!(run(&service, &fake), (Outcome::Ok, String::new()));
    assert_eq!(fake.runs.get(), 0);
    assert_eq!(requests(&service, "ok"), "1");
    run(&service, &Fake { device_lost: true, ..Fake::default() });
    assert_eq!(run(&service, &empty()).0, Outcome::DeviceLost);
}

#[test]
fn a_panic_in_a_request_still_counts_it() {
    let service = service(Capability::Embedding);
    let fake = Fake { during: Some(Box::new(|| panic!("runner bug"))), ..Fake::default() };
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| service.run(&fake)));
    assert!(caught.is_err());
    assert_eq!(requests(&service, "error"), "1");
    assert_eq!(sample(&service, "gufo_embedding_requests_in_flight"), "0");
    assert_eq!(run(&service, &Fake::default()).0, Outcome::Ok);
}

#[test]
fn overlapping_requests_run_at_once_and_all_count() {
    const THREADS: usize = 8;
    const ROUNDS: usize = 200;
    let service = service(Capability::Embedding);
    // Every runner waits for the others: a service that held a lock across
    // a run would never get past the first round.
    let barrier = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                // `Fake::during` is 'static; reach the barrier by address.
                struct Meeting<'a>(&'a Barrier, Fake);
                impl Request for Meeting<'_> {
                    fn inputs(&self) -> usize {
                        self.1.inputs()
                    }
                    fn parts(&self) -> Parts {
                        self.1.parts()
                    }
                    fn truncate_to(&self) -> usize {
                        0
                    }
                    fn cancelled(&self) -> Result<bool, Raised> {
                        Ok(false)
                    }
                    fn run(&self) -> Result<Report<'_>, Raised> {
                        self.0.wait();
                        self.1.run()
                    }
                    fn set_error(&self, message: &[u8]) {
                        self.1.set_error(message);
                    }
                }
                for _ in 0..ROUNDS {
                    let request = Meeting(&barrier, Fake::default());
                    assert_eq!(service.run(&request), Outcome::Ok);
                }
            });
        }
    });
    let total = (THREADS * ROUNDS).to_string();
    assert_eq!(requests(&service, "ok"), total);
    assert_eq!(sample(&service, "gufo_embedding_request_seconds_count"), total);
    assert_eq!(sample(&service, "gufo_embedding_requests_in_flight"), "0");
}

#[test]
fn a_device_lost_by_many_requests_counts_once() {
    let service = service(Capability::Embedding);
    let barrier = Barrier::new(8);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                barrier.wait();
                // The runner can notice the loss while it still answers.
                service.run(&Fake { device_lost: true, ..Fake::default() });
            });
        }
    });
    assert!(service.device_lost());
    assert_eq!(sample(&service, "gufo_device_lost_total"), "1");
    let after = Fake::default();
    assert_eq!(run(&service, &after), (Outcome::DeviceLost, "embedding device lost".to_owned()));
    assert_eq!(after.runs.get(), 0);
}

// ---- Launch ----

/// Records what a launch does.
#[derive(Default)]
struct Server {
    log: RefCell<Vec<String>>,
    options_fail: bool,
    server_fails: bool,
    check_only: bool,
    runner: Option<Result<&'static str, OpenFailure>>,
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
    fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
        assert!(gpu_loaded);
        self.say(format!("completed {}", text(details)));
    }
    fn open_runner(&self, _: &[u8]) -> Result<Vec<u8>, OpenFailure> {
        self.say("open".to_owned());
        match &self.runner {
            None => Ok(Vec::new()),
            Some(opened) => opened.clone().map(|name| name.as_bytes().to_vec()),
        }
    }
}

/// The launch's exit status (`None`: it serves) and its log.
fn start(
    capability: Capability,
    server: Server,
    model: &str,
    default_prompt_name: &str,
) -> (Option<Exit>, Vec<String>) {
    let config = LaunchConfig {
        model: model.as_bytes(),
        model_path: model.as_ref(),
        served_model_names: names(&[]),
        default_prompt_name: default_prompt_name.as_bytes(),
    };
    let exit = launch(capability, &server, config).err();
    (exit, server.log.into_inner())
}

#[test]
fn a_launch_stops_at_the_first_failed_check() {
    let embed = |server, model| start(Capability::Embedding, server, model, "");
    let (exit, log) = embed(Server { options_fail: true, ..Server::default() }, "none");
    assert_eq!((exit, log.len()), (Some(Exit::USAGE), 1));
    let (exit, log) = embed(Server { server_fails: true, ..Server::default() }, "none");
    assert_eq!((exit, log.len()), (Some(Exit::USAGE), 2));
    let (exit, log) = embed(Server { check_only: true, ..Server::default() }, "");
    assert_eq!(exit, Some(Exit::USAGE));
    assert_eq!(log[2], "Error: --model <DIR> is required for embedding server");
    let (exit, log) = embed(Server { check_only: true, ..Server::default() }, "none");
    assert_eq!(
        (exit, &log[..]),
        (Some(Exit::CHECKED), &["options", "prepare embedding"].map(String::from)[..])
    );
}

#[test]
fn a_launch_reports_the_model() {
    let (exit, log) = start(Capability::Embedding, Server::default(), "none", "");
    assert_eq!(exit, None);
    assert_eq!(
        log[2..],
        [
            "started embedding_gemma2 none",
            "open",
            "completed model=embeddinggemma-2 context_tokens=8192"
        ]
    );
    let named = Server { runner: Some(Ok("its-name")), ..Server::default() };
    let (exit, log) = start(Capability::Rerank, named, "none", "");
    assert_eq!(exit, None);
    assert_eq!(
        log[1..],
        ["prepare rerank", "started rerank none", "open", "completed model=its-name"]
    );
}

#[test]
fn a_launch_reports_why_the_model_does_not_load() {
    let refused = || Server {
        runner: Some(Err(OpenFailure::Refused(b"no weights".to_vec()))),
        ..Server::default()
    };
    let threw =
        || Server { runner: Some(Err(OpenFailure::Threw(b"hip".to_vec()))), ..Server::default() };
    for (capability, server, prompt, expected) in [
        (
            Capability::Embedding,
            refused(),
            "",
            "Error enabling EmbeddingGemma 2 service: no weights",
        ),
        (Capability::Embedding, threw(), "", "Error loading EmbeddingGemma 2: hip"),
        (Capability::Rerank, refused(), "", "Error enabling rerank service: no weights"),
        (Capability::Rerank, threw(), "", "Error loading rerank model: hip"),
        (
            Capability::Embedding,
            Server::default(),
            "x",
            "Error enabling EmbeddingGemma 2 service: --default-prompt-name 'x' is not a prompt \
             of this model",
        ),
    ] {
        let (exit, log) = start(capability, server, "none", prompt);
        assert_eq!(exit, Some(Exit::FAILED));
        assert_eq!(log.last().map(String::as_str), Some(expected));
    }
}

#[test]
fn an_unnamed_reranker_is_called_after_its_runner_or_directory() {
    let name = |given: &str, runner: &str, model: &str| {
        text(&rerank_name(given.into(), runner.into(), model.as_bytes()))
    };
    assert_eq!(name("given", "runner", "a/dir"), "given");
    assert_eq!(name("", "runner", "a/dir"), "runner");
    assert_eq!(name("", "", "a/dir"), "dir");
    assert_eq!(name("", "", "dir"), "dir");
    // As std::filesystem::path::filename: a trailing slash names nothing.
    assert_eq!(name("", "", "a/dir/"), "rerank");
    assert_eq!(name("", "", ""), "rerank");
}

// ---- Prompts ----

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("gufo-embed-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn prompts_come_from_the_checkpoint() {
    let dir = TempDir::new("prompts");
    let file = dir.0.join("config_sentence_transformers.json");
    let loaded = |json: &str| {
        std::fs::write(&file, json).unwrap();
        prompts::load(&dir.0).map_err(|error| {
            let error = text(&error);
            error.strip_prefix(&format!("{}: ", file.display())).unwrap_or(&error).to_owned()
        })
    };
    assert_eq!(prompts::load(&dir.0), Ok(Default::default()), "no file");
    let both = loaded(r#"{"default_prompt_name":null,"prompts":{"query":"q: ","document":"d: "}}"#);
    let expected = [("document", "d: "), ("query", "q: ")];
    assert_eq!(both, Ok(expected.map(|(name, prefix)| (name.into(), prefix.into())).into()));
    for none in [r#"{}"#, r#"{"prompts":null}"#, r#"[{"prompts":3}]"#, "7"] {
        assert_eq!(loaded(none), Ok(Default::default()), "{none}");
    }
    for (json, reason) in [
        (r#"{"prompts":["q: "]}"#, "'prompts' must be an object"),
        (r#"{"prompts":{"a":"x","query":3}}"#, "prompt 'query' must be a string"),
        (r#"{"prompts":"#, "JSON parse error: unexpected end of input"),
    ] {
        assert_eq!(loaded(json), Err(reason.to_owned()), "{json}");
    }
}

/// The C++ launcher ended in an uncaught exception here.
#[cfg(unix)]
#[test]
fn a_prompts_file_that_cannot_be_read_is_an_error() {
    let dir = TempDir::new("unreadable");
    let file = dir.0.join("config_sentence_transformers.json");
    std::fs::create_dir(&file).unwrap();
    let error = text(&prompts::load(&dir.0).unwrap_err());
    assert!(error.starts_with(&format!("{}: ", file.display())), "{error}");
}

#[test]
fn a_default_prompt_must_exist() {
    let prompts = |default: &str| Prompts {
        by_name: [(b"query".to_vec(), b"q: ".to_vec())].into(),
        default_name: default.into(),
    };
    let ready = |default| {
        let service = Service::new(Capability::Embedding, names(&[]), prompts(default), Ok(()));
        let ready = service.ready().map_err(text);
        (ready, service)
    };
    assert_eq!(ready("").0, Ok(()));
    assert_eq!(ready("query").0, Ok(()));
    let (error, service) = ready("nope");
    let reason = "--default-prompt-name 'nope' is not a prompt of this model";
    assert_eq!(error, Err(reason.to_owned()));
    let fake = Fake::default();
    assert_eq!(run(&service, &fake), (Outcome::Failed, reason.to_owned()));
    assert_eq!((fake.runs.get(), &requests(&service, "error")[..]), (0, "1"));
}
