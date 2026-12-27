//! The service and its launch with a runner and a server made up here.

use crate::adapters::listings;
use crate::generate::Label;
use crate::launch::{ImageHost, launch};
use crate::pixels::flatten;
use crate::pixels::write_mask;
use crate::{
    Adapter, AdapterInfo, Adapters, Background, Capabilities, Failure, Job, LaunchConfig, Lora,
    Metrics, Model, Pixels, Rendered, Request, Schedule, Service, check, encode_png,
};
use gufo_serve_host::{Exit, LaunchHost, OpenFailure, ServedNames};
use std::cell::{Cell, RefCell};
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

fn request() -> Request<'static> {
    Request {
        prompt: b"a cat",
        negative_prompt: b"",
        width: 64,
        height: 32,
        steps: 0,
        seed: 7,
        background: Background::Auto,
        strength: 1.0,
        guidance_scale: None,
        images: Vec::new(),
        init_image: None,
        mask: None,
        loras: Vec::new(),
    }
}

fn names() -> ServedNames {
    ServedNames { primary: b"painter".to_vec(), aliases: Vec::new() }
}

const EVERYTHING: Capabilities = Capabilities {
    edits: true,
    transparent_background: true,
    guidance: true,
    image_to_image: true,
    inpainting: true,
};

struct FakeModel {
    capabilities: Option<Capabilities>,
    /// The adapter it cannot read.
    refuses: &'static str,
    lines: RefCell<Vec<String>>,
}

impl Model for FakeModel {
    fn capabilities(&self) -> Option<Capabilities> {
        self.capabilities
    }
    fn add_adapter(
        &self,
        adapter: &Adapter,
        schedule: Option<&Schedule>,
    ) -> Result<AdapterInfo, Failure> {
        if let Some(Schedule { sigmas, shift }) = schedule {
            let name = text(&adapter.name);
            self.lines.borrow_mut().push(format!("schedule {name} {sigmas:?} shift={shift}"));
        }
        if adapter.name == self.refuses.as_bytes() {
            return Err(Failure::Failed(b"no adapter".to_vec()));
        }
        Ok(AdapterInfo { format: b"peft".to_vec(), targets: 3, min_rank: 4, max_rank: 8 })
    }
    fn log(&self, line: &[u8]) {
        self.lines.borrow_mut().push(text(line));
    }
}

fn model(capabilities: Option<Capabilities>) -> FakeModel {
    FakeModel { capabilities, refuses: "none", lines: RefCell::default() }
}

fn service(capabilities: Option<Capabilities>) -> Service {
    match Service::new(names(), Adapters::default(), &model(capabilities)) {
        Ok(service) => service,
        Err(failure) => panic!("{failure:?}"),
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn reason(result: Result<(), Failure>) -> String {
    match result {
        Ok(()) => "ok".to_owned(),
        Err(Failure::Invalid(reason)) => text(&reason),
        Err(other) => format!("{other:?}"),
    }
}

/// A runner that paints one 2x1 image per call.
#[derive(Default)]
struct FakeJob {
    /// Polls that answer "no" before one answers "yes".
    polls: Option<Cell<usize>>,
    raises: bool,
    pixels: Vec<u8>,
    runs: RefCell<Vec<(u64, Option<String>)>>,
    pngs: RefCell<Vec<(u64, Vec<u8>)>>,
    lines: RefCell<Vec<String>>,
}

impl Job for FakeJob {
    fn cancelled(&self) -> Result<bool, Failure> {
        let Some(polls) = &self.polls else { return Ok(false) };
        let left = polls.get();
        polls.set(left.saturating_sub(1));
        Ok(left == 0)
    }
    fn run(&self, seed: u64, prompt: Option<&[u8]>) -> Result<Rendered<'_>, Failure> {
        if self.raises {
            return Err(Failure::Unknown);
        }
        self.runs.borrow_mut().push((seed, prompt.map(text)));
        // Leaked: the trait borrows the pixels from the job.
        let bytes = self.pixels.clone().leak();
        let metrics = Metrics {
            steps: 4,
            total_ms: 12.5,
            resident_weight_bytes: 1000 << 20,
            ..Metrics::default()
        };
        Ok(Rendered { image: Pixels { width: 2, height: 1, bytes }, metrics })
    }
    fn image(&self, seed: u64, png: &[u8]) -> Result<(), Failure> {
        self.pngs.borrow_mut().push((seed, png.to_vec()));
        Ok(())
    }
    fn log(&self, line: &[u8]) {
        self.lines.borrow_mut().push(text(line));
    }
}

const LABEL: Label<'_> = Label { request_id: b"r1", mode: b"generate" };

#[test]
fn seeds_advance_and_wrap_below_2_to_the_53() {
    let job = FakeJob { pixels: vec![9; 8], ..FakeJob::default() };
    let request = Request { seed: (1 << 53) - 1, ..request() };
    assert_eq!(service(Some(EVERYTHING)).generate(&request, 3, LABEL, &job), Ok(()));
    let seeds: Vec<_> = job.pngs.borrow().iter().map(|(seed, _)| *seed).collect();
    assert_eq!(seeds, [(1 << 53) - 1, 0, 1]);
    assert_eq!(
        job.lines.borrow()[1],
        "request=r1 event=generated mode=generate seed=0 size=64x32 references=0 steps=4 \
         prompt_ms=0 denoise_ms=0 vae_ms=0 total_ms=12.5 resident_weight_mib=1000"
    );
}

#[test]
fn only_an_opaque_request_is_flattened() {
    let half = [200, 0, 10, 128, 1, 2, 3, 255];
    let mut flat = half;
    flatten(&mut flat);
    for (background, pixels) in
        [(Background::Auto, half), (Background::Transparent, half), (Background::Opaque, flat)]
    {
        let job = FakeJob { pixels: half.to_vec(), ..FakeJob::default() };
        let request = Request { background, ..request() };
        assert_eq!(service(Some(EVERYTHING)).generate(&request, 1, LABEL, &job), Ok(()));
        let expected = encode_png(&Pixels { width: 2, height: 1, bytes: &pixels[..] });
        assert_eq!(Ok(&job.pngs.borrow()[0].1), expected.as_ref(), "{background:?}");
    }
}

/// Every color with every alpha, against the formula in wider integers.
#[test]
fn flattening_is_exact() {
    for alpha in 0..=255_u8 {
        for color in 0..=255_u8 {
            let mut pixel = [color, 0, 255, alpha];
            flatten(&mut pixel);
            let on_white = |c: u8| {
                (u32::from(c) * u32::from(alpha) + 255 * (255 - u32::from(alpha)) + 127) / 255
            };
            assert_eq!(pixel.map(u32::from), [on_white(color), on_white(0), on_white(255), 255]);
        }
    }
}

#[test]
fn a_runner_without_capabilities_gets_the_framed_prompt() {
    let transparent = Request { background: Background::Transparent, ..request() };
    for (capabilities, request, framed) in [
        (None, &transparent, true),
        (None, &request(), false),
        (Some(EVERYTHING), &transparent, false),
    ] {
        let job = FakeJob { pixels: vec![0; 8], ..FakeJob::default() };
        assert!(service(capabilities).run(request, 5, &job).is_ok());
        let expected = framed.then(|| {
            "This is an RGBA image with transparency. a cat The image has alpha channel and the \
             background is transparent."
                .to_owned()
        });
        assert_eq!(*job.runs.borrow(), [(5, expected)]);
    }
}

#[test]
fn a_cancelled_request_does_not_run() {
    let service = service(Some(EVERYTHING));
    let job = FakeJob { polls: Some(Cell::new(0)), pixels: vec![0; 8], ..FakeJob::default() };
    let cancelled = Err(Failure::Cancelled);
    assert_eq!(service.generate(&request(), 1, LABEL, &job), cancelled);
    assert!(job.runs.borrow().is_empty());
    // Between two images of one request.
    let job = FakeJob { polls: Some(Cell::new(1)), pixels: vec![0; 8], ..FakeJob::default() };
    assert_eq!(service.generate(&request(), 2, LABEL, &job), cancelled);
    assert_eq!(job.runs.borrow().len(), 1);
    assert_eq!(service.pending(), 0);
}

#[test]
fn a_raising_runner_leaves_the_model_free() {
    let service = service(Some(EVERYTHING));
    let job = FakeJob { raises: true, ..FakeJob::default() };
    assert_eq!(service.generate(&request(), 1, LABEL, &job), Err(Failure::Unknown));
    assert_eq!(service.pending(), 0);
    let job = FakeJob { pixels: vec![0; 8], ..FakeJob::default() };
    assert_eq!(service.generate(&request(), 1, LABEL, &job), Ok(()));
}

/// Compositing and encoding leave the model to other requests.
#[test]
fn the_model_is_free_while_an_image_is_encoded() {
    struct Encoding<'a>(&'a Service);
    impl Job for Encoding<'_> {
        fn cancelled(&self) -> Result<bool, Failure> {
            Ok(false)
        }
        fn run(&self, _: u64, _: Option<&[u8]>) -> Result<Rendered<'_>, Failure> {
            assert_eq!(self.0.pending(), 1);
            Ok(Rendered {
                image: Pixels { width: 1, height: 1, bytes: vec![0; 4].leak() },
                metrics: Metrics::default(),
            })
        }
        fn image(&self, _: u64, _: &[u8]) -> Result<(), Failure> {
            assert_eq!(self.0.pending(), 0);
            // Leaves at its second poll unless the model is free.
            let polls = Some(Cell::new(1));
            let other = FakeJob { polls, pixels: vec![0; 8], ..FakeJob::default() };
            assert!(self.0.run(&request(), 1, &other).is_ok());
            Ok(())
        }
        fn log(&self, _: &[u8]) {}
    }
    let service = service(Some(EVERYTHING));
    assert_eq!(service.generate(&request(), 2, LABEL, &Encoding(&service)), Ok(()));
}

#[test]
fn an_incomplete_image_is_refused() {
    let job = FakeJob { pixels: vec![0; 7], ..FakeJob::default() };
    let result = service(Some(EVERYTHING)).generate(&request(), 1, LABEL, &job);
    assert_eq!(reason(result), "invalid RGBA image dimensions");
}

/// Several threads: never two on the model, and a client that leaves while it
/// waits.
#[test]
fn one_request_at_a_time() {
    struct Slow<'a> {
        inside: &'a AtomicUsize,
        overlapped: &'a AtomicBool,
    }
    impl Job for Slow<'_> {
        fn cancelled(&self) -> Result<bool, Failure> {
            Ok(false)
        }
        fn run(&self, _: u64, _: Option<&[u8]>) -> Result<Rendered<'_>, Failure> {
            if self.inside.fetch_add(1, Ordering::SeqCst) != 0 {
                self.overlapped.store(true, Ordering::SeqCst);
            }
            std::thread::sleep(Duration::from_millis(1));
            self.inside.fetch_sub(1, Ordering::SeqCst);
            Ok(Rendered {
                image: Pixels { width: 1, height: 1, bytes: vec![0; 4].leak() },
                metrics: Metrics::default(),
            })
        }
        fn image(&self, _: u64, _: &[u8]) -> Result<(), Failure> {
            Ok(())
        }
        fn log(&self, _: &[u8]) {}
    }
    let service = service(Some(EVERYTHING));
    let (inside, overlapped) = (AtomicUsize::new(0), AtomicBool::new(false));
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                start.wait();
                let job = Slow { inside: &inside, overlapped: &overlapped };
                assert_eq!(service.generate(&request(), 5, LABEL, &job), Ok(()));
            });
        }
    });
    assert!(!overlapped.load(Ordering::SeqCst));
    assert_eq!(service.pending(), 0);

    // The model is taken: the waiting request leaves at its third poll.
    let waiter = service.gate.arrive();
    let turn = waiter.enter(|| Ok(false));
    assert!(matches!(turn, Ok(Some(_))));
    let job = FakeJob { polls: Some(Cell::new(2)), ..FakeJob::default() };
    assert!(service.run(&request(), 1, &job).is_err());
    assert!(job.runs.borrow().is_empty());
    assert_eq!(service.pending(), 1);
}

#[test]
fn bounds_hold_at_their_edges() {
    let edge = |change: &dyn Fn(&mut Request<'static>)| {
        let mut request = request();
        change(&mut request);
        reason(check(&request))
    };
    let size = "image size must be multiples of 32, at most 4096 per side and 4.5 megapixels";
    for (width, height, answer) in [
        (32, 32, "ok"),
        (4096, 1152, "ok"),
        (4096, 1184, size),
        (4128, 32, size),
        (0, 32, size),
        (-32, -32, size),
        (48, 32, size),
    ] {
        assert_eq!(edge(&|r| (r.width, r.height) = (width, height)), answer, "{width}x{height}");
    }
    let guidance = "guidance_scale must be from 0 to 100";
    for (scale, answer) in
        [(0.0, "ok"), (100.0, "ok"), (100.1, guidance), (-0.1, guidance), (f32::NAN, guidance)]
    {
        assert_eq!(edge(&|r| r.guidance_scale = Some(scale)), answer, "{scale}");
    }
    let strength = "strength must be from 0.01 to 1";
    assert_eq!(edge(&|r| r.strength = f64::NAN), strength);
    assert_eq!(edge(&|r| r.strength = 0.5), "strength below 1 requires an input image");
    // 32 megapixels for the references together; they share their pixels here.
    let half: &'static [u8] = vec![0; 64 << 20].leak();
    let reference = |height: i32| {
        let bytes = &half[..4 * 4096 * height.unsigned_abs() as usize];
        Pixels { width: 4096, height, bytes }
    };
    let combined = "reference images exceed 32 megapixels combined";
    for (heights, answer) in
        [(vec![4096, 4096], "ok"), (vec![4096, 4096, 1], combined), (vec![1; 10], "ok")]
    {
        let images: Vec<_> = heights.into_iter().map(reference).collect();
        assert_eq!(edge(&|r| r.images = images.clone()), answer);
    }
    let scale = "LoRA scale must be finite and at most 10 in magnitude";
    for (value, answer) in
        [(10.0, "ok"), (-10.0, "ok"), (10.01, scale), (f32::NAN, scale), (f32::INFINITY, scale)]
    {
        assert_eq!(edge(&|r| r.loras = vec![Lora { name: b"a", scale: value }]), answer);
    }
}

#[test]
fn masks_repaint_transparent_or_white_pixels() {
    let rgba = [255, 255, 255, 0, 0, 0, 0, 255, 255, 0, 0, 55];
    let mut mask = [0; 3];
    write_mask(&rgba, true, &mut mask);
    assert_eq!(mask, [255, 0, 200]);
    write_mask(&rgba, false, &mut mask);
    assert_eq!(mask, [255, 0, 76]);
}

fn adapter(name: &str, path: &str) -> Adapter {
    Adapter::new(name.as_bytes(), path.as_bytes())
}

#[test]
fn adapters_are_checked_registered_and_listed() {
    let files = vec![adapter("a", "/x/s.st"), adapter("b", "/y/s.st"), adapter("c", "/y/t.st")];
    let paths: Vec<_> =
        listings(&files).iter().map(|l| (text(&l.path), text(&l.display_path))).collect();
    let expected = [("a/s.st", "/x/s.st"), ("b/s.st", "/y/s.st"), ("t.st", "t.st")];
    assert_eq!(paths, expected.map(|(path, display)| (path.to_owned(), display.to_owned())));

    let defaults = vec![Lora { name: b"b", scale: 0.5 }];
    let adapters = Adapters { files, defaults, schedules: Vec::new() };
    let mut fake = model(Some(EVERYTHING));
    assert!(Service::new(names(), adapters.clone(), &fake).is_ok());
    assert_eq!(
        fake.lines.borrow()[0],
        "event=lora_registered name=a file=s.st format=peft targets=3 rank=4-8"
    );
    fake.refuses = "b";
    assert_eq!(
        Service::new(names(), adapters, &fake).err(),
        Some(Failure::Failed(b"no adapter".to_vec()))
    );

    for (files, defaults, answer) in [
        (vec![adapter("a b", "x")], vec![], "LoRA name 'a b' must be 1-64 of [A-Za-z0-9._-]"),
        (vec![adapter("a", "x"), adapter("a", "y")], vec![], "duplicate --lora name 'a'"),
        (vec![], vec![Lora { name: b"z", scale: 1.0 }], "--lora-default names unknown adapter 'z'"),
    ] {
        assert_eq!(reason(Adapters { files, defaults, schedules: Vec::new() }.check()), answer);
    }
}

#[test]
fn schedules_are_checked_and_reach_their_adapter() {
    let schedule = |name: &str, sigmas: &[f32], shift| {
        (name.as_bytes().to_vec(), Schedule { sigmas: sigmas.to_vec(), shift })
    };
    let with = |schedules| Adapters {
        files: vec![adapter("a", "a.st"), adapter("b", "b.st")],
        defaults: Vec::new(),
        schedules,
    };
    let fake = model(Some(EVERYTHING));
    let fine = with(vec![schedule("b", &[1.0, 0.75, 0.5, 0.25], true)]);
    assert!(Service::new(names(), fine, &fake).is_ok());
    assert_eq!(
        *fake.lines.borrow(),
        [
            "event=lora_registered name=a file=a.st format=peft targets=3 rank=4-8",
            "schedule b [1.0, 0.75, 0.5, 0.25] shift=true",
            "event=lora_registered name=b file=b.st format=peft targets=3 rank=4-8 schedule_steps=4",
        ]
    );

    let two = || schedule("a", &[1.0, 0.5], false);
    assert_eq!(
        reason(with(vec![schedule("z", &[1.0, 0.5], false)]).check()),
        "--lora-sigmas names unknown adapter 'z'"
    );
    assert_eq!(reason(with(vec![two(), two()]).check()), "duplicate --lora-sigmas name 'a'");
    let falling = |count: u8| (0..count).map(|i| 1.0 - f32::from(i) / 200.0).collect::<Vec<_>>();
    assert!(with(vec![schedule("a", &falling(100), false)]).check().is_ok());
    for sigmas in [
        &[][..],
        &[1.0],
        &falling(101),
        &[0.9, 0.5],
        &[1.0, 0.5, 0.5],
        &[1.0, 0.5, 0.0],
        &[1.0, -0.5],
        &[1.0, f32::NAN],
        &[f32::INFINITY, 1.0],
    ] {
        assert_eq!(
            reason(with(vec![schedule("a", sigmas, false)]).check()),
            "--lora-sigmas of 'a' must be 2 to 100 values that decrease from 1 and stay above 0",
            "{sigmas:?}"
        );
    }
}

/// A server that keeps what the launch says, in order.
#[derive(Default)]
struct Server {
    server_fails: bool,
    options_fail: bool,
    check_only: bool,
    log: RefCell<Vec<String>>,
}

impl Server {
    fn say(&self, line: impl Into<String>) {
        self.log.borrow_mut().push(line.into());
    }
}

impl LaunchHost for Server {
    fn parse_provider_options(&self) -> bool {
        self.say("options");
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
        panic!("an image launch opens the model itself")
    }
    fn load_completed(&self, details: &[u8], gpu_loaded: bool) {
        self.say(format!("completed {} {gpu_loaded}", text(details)));
    }
}

struct Opening<'a> {
    server: &'a Server,
    provider: Result<&'static str, Failure>,
    failure: Option<Failure>,
}

impl ImageHost for Opening<'_> {
    type Model = FakeModel;
    fn select_provider(&self) -> Result<Vec<u8>, Failure> {
        self.server.say("select");
        self.provider.clone().map(Into::into)
    }
    fn open_model(&self) -> Result<FakeModel, Failure> {
        self.server.say("open");
        self.failure.clone().map_or_else(|| Ok(model(None)), Err)
    }
}

/// How a launch ended and what it said.
fn start(
    server: &Server,
    (path, name): (&str, &str),
    files: Vec<Adapter>,
    provider: Result<&'static str, Failure>,
    failure: Option<Failure>,
) -> (Result<(), Exit>, Vec<String>) {
    let config = LaunchConfig {
        model: path.as_bytes(),
        names: ServedNames { primary: name.into(), aliases: Vec::new() },
        adapters: Adapters { files, defaults: Vec::new(), schedules: Vec::new() },
        steps_default: 0,
    };
    let result = launch(server, &Opening { server, provider, failure }, config);
    (result.map(|_| ()), server.log.take())
}

#[test]
fn a_launch_serves() {
    let files = || vec![adapter("a", "x")];
    let (result, log) =
        start(&Server::default(), ("/m", "painter"), files(), Ok("qwen-image-21"), None);
    assert_eq!(result, Ok(()));
    assert_eq!(
        log,
        [
            "options",
            "prepare image",
            "select",
            "started qwen_image_21 /m",
            "open",
            "completed model=painter provider=qwen-image-21 weights=mapped upload=on_demand \
             loras=1 true",
        ]
    );
    // Without --served-model-name.
    for (provider, name) in
        [("qwen-image-21", "Qwen-Image-2.1"), ("qwen-image-2.1", "Qwen-Image-2.1"), ("p-q", "p-q")]
    {
        let (_, log) = start(&Server::default(), ("/m", ""), vec![], Ok(provider), None);
        let completed = format!(
            "completed model={name} provider={provider} weights=mapped upload=on_demand true"
        );
        assert_eq!(log.last(), Some(&completed));
    }
}

#[test]
fn a_launch_stops_at_the_first_error() {
    let server = Server::default;
    let bad = || vec![adapter("", "x")];
    let name = "Error: LoRA name '' must be 1-64 of [A-Za-z0-9._-]";
    let no_model = "Error: --model <DIR> is required for image server";
    for (server, path, files, exit, last) in [
        (Server { options_fail: true, ..server() }, "", bad(), Exit::USAGE, "options"),
        (Server { server_fails: true, ..server() }, "", bad(), Exit::USAGE, "prepare image"),
        (Server { check_only: true, ..server() }, "", bad(), Exit::USAGE, no_model),
        (Server { check_only: true, ..server() }, "/m", bad(), Exit::USAGE, name),
        (Server { check_only: true, ..server() }, "/m", vec![], Exit::CHECKED, "prepare image"),
    ] {
        let (result, log) = start(&server, (path, "painter"), files, Ok("p"), None);
        assert_eq!((result, log.last().map(String::as_str)), (Err(exit), Some(last)));
    }
    let no = || b"no".to_vec();
    for (selected, opened, exit, last) in [
        (Some(Failure::Invalid(no())), None, Exit::USAGE, "Error: no"),
        (Some(Failure::Failed(no())), None, Exit::FAILED, "Error loading image model: no"),
        (Some(Failure::Unknown), None, Exit::FAILED, "Error loading image model: unknown failure"),
        // Whatever the load says is no usage error.
        (None, Some(Failure::Invalid(no())), Exit::FAILED, "Error loading image model p: no"),
        (None, Some(Failure::NoGpuMemory(no())), Exit::FAILED, "Error loading image model p: no"),
    ] {
        let provider = selected.map_or(Ok("p"), Err);
        let (result, log) = start(&server(), ("/m", "painter"), vec![], provider, opened);
        assert_eq!((result, log.last().map(String::as_str)), (Err(exit), Some(last)));
    }
}
