//! The bounds and the generation loop against the answers the C++ image
//! service gave to the same requests (recorded.txt, recorded before its port).

use crate::numbers::general;
use crate::{
    Adapter, AdapterInfo, Adapters, Background, Capabilities, Failure, Job, Label, Lora, Metrics,
    Model, Pixels, Rendered, Request, Schedule, Service, check, encode_png,
};
use gufo_crypto::sha256::Sha256;
use gufo_serve_host::ServedNames;
use std::cell::{Cell, RefCell};
use std::fmt::Write;

const RECORDED: &str = include_str!("recorded.txt");
const LAST_SEED: u64 = (1 << 53) - 1;
const LABEL: Label<'_> = Label { request_id: b"r9", mode: b"generate" };
const EVERYTHING: Capabilities = Capabilities {
    edits: true,
    transparent_background: true,
    guidance: true,
    image_to_image: true,
    inpainting: true,
};
const NOTHING: Capabilities = Capabilities {
    edits: false,
    transparent_background: false,
    guidance: false,
    image_to_image: false,
    inpainting: false,
};
const METRICS: Metrics = Metrics {
    prompt_ms: 1.5,
    denoise_ms: 1_234_567.891,
    vae_ms: 0.000_012_345,
    total_ms: 100_000.0,
    lora_ms: 0.1,
    resident_weight_bytes: 3 << 20,
    steps: 8,
    guidance_scale: None,
};

struct FakeModel(Option<Capabilities>);

impl Model for FakeModel {
    fn capabilities(&self) -> Option<Capabilities> {
        self.0
    }
    fn add_adapter(&self, _: &Adapter, _: Option<&Schedule>) -> Result<AdapterInfo, Failure> {
        Ok(AdapterInfo { format: b"peft".to_vec(), targets: 12, min_rank: 4, max_rank: 16 })
    }
    fn log(&self, _: &[u8]) {}
}

fn service(name: &str, capabilities: Option<Capabilities>, adapters: Adapters<'_>) -> Service {
    let names = ServedNames { primary: name.into(), aliases: Vec::new() };
    match Service::new(names, adapters, &FakeModel(capabilities)) {
        Ok(service) => service,
        Err(failure) => panic!("{failure:?}"),
    }
}

/// Test pixels live as long as the program: requests and jobs borrow them.
fn leak(bytes: Vec<u8>) -> &'static mut [u8] {
    bytes.leak()
}

fn picture(width: i32, height: i32, seed: u64) -> Pixels<&'static mut [u8]> {
    let bytes = (0..width.unsigned_abs() * height.unsigned_abs() * 4)
        .map(|i| ((u64::from(i) * 37 + seed) % 256) as u8);
    Pixels { width, height, bytes: leak(bytes.collect()) }
}

fn still(width: i32, height: i32) -> Pixels<&'static [u8]> {
    let Pixels { width, height, bytes } = picture(width, height, 0);
    Pixels { width, height, bytes }
}

fn request(prompt: &'static [u8]) -> Request<'static> {
    Request {
        prompt,
        negative_prompt: b"",
        width: 1024,
        height: 1024,
        steps: 0,
        seed: 0,
        background: Background::Auto,
        strength: 1.0,
        guidance_scale: None,
        images: Vec::new(),
        init_image: None,
        mask: None,
        loras: Vec::new(),
    }
}

fn hash(bytes: &[u8]) -> String {
    let mut sha = Sha256::new();
    let digest = sha.update(bytes).and_then(|()| sha.finish());
    let digest = digest.unwrap_or_else(|_| panic!("a fresh hash is not finished"));
    digest[..8].iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// What the C++ caller threw for a failure; `raised` is the runner's own.
fn outcome(failure: &Failure, raised: &str) -> String {
    match failure {
        Failure::Invalid(reason) => format!("invalid_argument: {}", text(reason)),
        Failure::Failed(reason) => format!("runtime_error: {}", text(reason)),
        Failure::Cancelled => "runtime_error: image request cancelled".to_owned(),
        // Stands for whatever the runner raised.
        _ => raised.to_owned(),
    }
}

/// `out` must be the recorded section, line by line.
fn matches(section: &str, out: &str) {
    let expected = RECORDED
        .split("=== ")
        .find_map(|part| part.strip_prefix(section)?.strip_prefix(" ===\n"))
        .unwrap_or_else(|| panic!("{section} is not recorded"));
    let (mut lines, mut recorded) = (out.lines(), expected.lines());
    for number in 1.. {
        let (line, expected) = (lines.next(), recorded.next());
        assert_eq!(line, expected, "{section}, line {number}");
        if line.is_none() {
            break;
        }
    }
}

// ---- Bounds ----

struct Bounds {
    services: [(&'static str, Service); 3],
    out: String,
}

impl Bounds {
    fn check(&mut self, name: &str, edit: impl FnOnce(&mut Request<'static>)) {
        let mut request = request(b"p");
        edit(&mut request);
        let show = |result: Result<(), Failure>| match result {
            Ok(()) => "ok".to_owned(),
            Err(failure) => outcome(&failure, "raised"),
        };
        let _ = writeln!(self.out, "{name}: {}", show(check(&request)));
        for (id, service) in &self.services {
            let _ = writeln!(self.out, "  {id}: {}", show(service.check(&request)));
        }
    }

    fn masked(&mut self, name: &str, edit: impl FnOnce(&mut Pixels<&'static [u8]>)) {
        self.check(name, |r| {
            r.init_image = Some(still(4, 3));
            let mut mask = Pixels { width: 4, height: 3, bytes: &[1_u8; 12][..] };
            edit(&mut mask);
            r.mask = Some(mask);
        });
    }
}

#[test]
fn bounds_answer_as_recorded() {
    let named = |id, capabilities| (id, service(id, capabilities, Adapters::default()));
    let mut b = Bounds {
        services: [
            named("full", Some(EVERYTHING)),
            named("bare", Some(NOTHING)),
            named("legacy", None),
        ],
        out: String::new(),
    };
    b.check("defaults", |_| {});
    for size in [65536, 65537] {
        let long: &'static [u8] = leak(vec![b'a'; size]);
        b.check("prompt bytes", |r| r.prompt = long);
        b.check("negative bytes", |r| r.negative_prompt = long);
    }
    for (width, height) in [
        (32, 32),
        (31, 32),
        (0, 32),
        (-32, 32),
        (32, 48),
        (4096, 1152),
        (4096, 1184),
        (4128, 32),
        (32, 4128),
        (2400, 1792),
        (i32::MIN, 32),
    ] {
        b.check(&format!("size {width}x{height}"), |r| (r.width, r.height) = (width, height));
    }
    for steps in [-1, 0, 1, 2, 100, 101] {
        b.check(&format!("steps {steps}"), |r| r.steps = steps);
    }
    for count in [1, 10, 11] {
        b.check("references", |r| r.images = vec![still(2, 2); count]);
    }
    let bytes = still(2, 2).bytes;
    let mut reference = |name: &str, width, height, bytes| {
        b.check(name, |r| r.images = vec![Pixels { width, height, bytes }]);
    };
    reference("reference without pixels", 0, 0, &[][..]);
    reference("reference with missing bytes", 2, 2, &bytes[..15]);
    reference("reference with a negative size", -2, -2, bytes);
    reference("reference past the limit", 65536, 65536, &[]);
    let half: &'static [u8] = leak(vec![0; 4096 * 4097 * 4]);
    b.check("references past the limit together", |r| {
        r.images = vec![Pixels { width: 4096, height: 4097, bytes: half }; 2];
    });
    for scale in [0.0, 1.0, 1.5, 100.0, 100.1, -0.5, f32::NAN] {
        b.check("guidance", |r| r.guidance_scale = Some(scale));
    }
    for strength in [0.01, 0.009, 0.5, 1.0, 1.1, f64::NAN] {
        b.check("strength alone", |r| r.strength = strength);
        b.check("strength", |r| {
            r.strength = strength;
            r.init_image = Some(still(4, 4));
        });
    }
    b.check("a bad start image", |r| {
        r.init_image = Some(Pixels { width: 4, height: 4, bytes: &[] });
    });
    b.check("mask alone", |r| {
        r.mask = Some(Pixels { width: 4, height: 3, bytes: &[1; 12] });
    });
    b.masked("mask", |_| {});
    b.masked("mask of another width", |mask| mask.width = 3);
    b.masked("mask of another height", |mask| mask.height = 4);
    b.masked("mask with missing bytes", |mask| mask.bytes = &[1; 11]);
    b.masked("empty mask", |mask| mask.bytes = &[0; 12]);
    b.masked("one pixel", |mask| mask.bytes = &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    b.check("transparent", |r| r.background = Background::Transparent);
    b.check("opaque", |r| r.background = Background::Opaque);
    let lora = |name: &'static [u8], scale| Lora { name, scale };
    b.check("adapter without a name", |r| r.loras = vec![lora(b"", 1.0)]);
    b.check("adapter twice", |r| r.loras = vec![lora(b"a", 1.0), lora(b"a", 2.0)]);
    b.check("adapter scale", |r| r.loras = vec![lora(b"a", 11.0)]);
    b.check("adapter scale order", |r| r.loras = vec![lora(b"a", f32::NAN), lora(b"a", 1.0)]);
    for count in [16, 17] {
        b.check("adapters", |r| {
            r.loras = (0..count).map(|i| lora(leak(format!("l{i}").into()), 1.0)).collect();
        });
    }
    b.check("several problems", |r| {
        r.width = 1;
        r.steps = 1;
        r.strength = 7.0;
        r.background = Background::Transparent;
        r.images = vec![still(2, 2)];
    });
    matches("image request bounds", &b.out);
}

// ---- Generation ----

fn show(request: &Request<'_>, seed: u64, prompt: &[u8]) -> String {
    let mut out = format!(
        "prompt='{}' negative='{}' size={}x{} steps={} seed={seed} background={} strength={} \
         guidance={}",
        text(prompt),
        text(request.negative_prompt),
        request.width,
        request.height,
        request.steps,
        match request.background {
            Background::Auto => 0,
            Background::Opaque => 1,
            Background::Transparent => 2,
        },
        general(request.strength),
        request.guidance_scale.map_or("none".to_owned(), |scale| general(scale.into())),
    );
    let mut picture = |name: &str, image: &Pixels<&[u8]>| {
        let _ = write!(out, " {name}={}x{}:{}", image.width, image.height, hash(image.bytes));
    };
    request.images.iter().for_each(|image| picture("image", image));
    request.init_image.iter().for_each(|image| picture("init", image));
    request.mask.iter().for_each(|mask| picture("mask", mask));
    for lora in &request.loras {
        let _ = write!(out, " lora={}:{}", text(lora.name), general(lora.scale.into()));
    }
    out
}

type Answer<'a> = Box<dyn Fn(u64) -> Result<Rendered<'static>, &'static str> + 'a>;

/// One call: what the runner saw, the images and the log.
struct Traced<'a> {
    request: &'a Request<'a>,
    answer: Answer<'a>,
    /// Polls before the client is gone.
    polls: Option<Cell<usize>>,
    poll_raises: bool,
    raised: Cell<&'static str>,
    seen: RefCell<String>,
    images: RefCell<Vec<String>>,
    log: RefCell<String>,
    last: Cell<Metrics>,
}

impl Job for Traced<'_> {
    fn cancelled(&self) -> Result<bool, Failure> {
        if self.poll_raises {
            self.raised.set("invalid_argument: poll threw");
            return Err(Failure::Unknown);
        }
        let Some(polls) = &self.polls else { return Ok(false) };
        let left = polls.get();
        polls.set(left.saturating_sub(1));
        Ok(left == 0)
    }
    fn run(&self, seed: u64, prompt: Option<&[u8]>) -> Result<Rendered<'_>, Failure> {
        let shown = show(self.request, seed, prompt.unwrap_or(self.request.prompt));
        let _ = writeln!(self.seen.borrow_mut(), "  runner {shown}");
        let rendered = (self.answer)(seed).map_err(|raised| {
            self.raised.set(raised);
            Failure::Unknown
        })?;
        self.last.set(rendered.metrics);
        Ok(rendered)
    }
    fn image(&self, seed: u64, png: &[u8]) -> Result<(), Failure> {
        let Metrics { steps, total_ms, .. } = self.last.get();
        self.images.borrow_mut().push(format!(
            " [seed={seed} png={}:{} steps={steps} total={}]",
            png.len(),
            hash(png),
            general(total_ms)
        ));
        Ok(())
    }
    fn log(&self, line: &[u8]) {
        let _ = writeln!(self.log.borrow_mut(), "  | [INFO] [image] {}", text(line));
    }
}

fn painted(seed: u64, metrics: Metrics) -> Result<Rendered<'static>, &'static str> {
    Ok(Rendered { image: picture(5, 3, seed % 251), metrics })
}

fn small() -> Result<Rendered<'static>, &'static str> {
    Ok(Rendered { image: picture(1, 1, 0), metrics: Metrics::default() })
}

/// Every color and alpha.
fn gradient() -> Result<Rendered<'static>, &'static str> {
    let pixels = (0..=255_u8).flat_map(|alpha| {
        (0..=255_u8).flat_map(move |color| [color, 255 - color, color / 2, alpha])
    });
    let image = Pixels { width: 256, height: 256, bytes: leak(pixels.collect()) };
    Ok(Rendered { image, metrics: METRICS })
}

/// How a call differs from three polls that never cancel and a runner that
/// paints.
struct Call<'a> {
    count: usize,
    mode: &'static [u8],
    polls: Option<usize>,
    poll_raises: bool,
    answer: Answer<'a>,
}

impl Default for Call<'_> {
    fn default() -> Self {
        let answer = Box::new(|seed| painted(seed, METRICS));
        Self { count: 1, mode: LABEL.mode, polls: None, poll_raises: false, answer }
    }
}

struct Transcript(String);

impl Transcript {
    fn run(&mut self, name: &str, service: &Service, request: &Request<'_>, call: Call<'_>) {
        let job = Traced {
            request,
            answer: call.answer,
            polls: call.polls.map(Cell::new),
            poll_raises: call.poll_raises,
            raised: Cell::default(),
            seen: RefCell::default(),
            images: RefCell::default(),
            log: RefCell::default(),
            last: Cell::default(),
        };
        let label = Label { mode: call.mode, ..LABEL };
        let answer = match service.generate(request, call.count, label, &job) {
            Ok(()) => {
                let images = job.images.take();
                format!("{} images{}", images.len(), images.concat())
            }
            Err(failure) => outcome(&failure, job.raised.get()),
        };
        let _ = write!(self.0, "{name}: {answer}\n{}{}", job.seen.take(), job.log.take());
        assert_eq!(service.pending(), 0, "{name}");
    }

    fn plain(&mut self, name: &str, service: &Service, request: &Request<'_>) {
        self.run(name, service, request, Call::default());
    }
}

fn adapters() -> Adapters<'static> {
    let file = |name: &str, path: &str| Adapter::new(name.as_bytes(), path.as_bytes());
    Adapters {
        files: vec![
            file("style", "a/x.safetensors"),
            file("other", "b/x.safetensors"),
            file("solo", "c/y z.safetensors"),
        ],
        defaults: vec![Lora { name: b"style", scale: 0.8 }, Lora { name: b"solo", scale: 0.0 }],
        schedules: Vec::new(),
    }
}

#[test]
fn generation_answers_as_recorded() {
    let service_ = service("one", Some(EVERYTHING), Adapters::default());
    let service = |capabilities, adapters| service("one", capabilities, adapters);
    let adapted = service(Some(EVERYTHING), adapters());
    let plain = &service_;
    let times = |count| Call { count, ..Call::default() };
    let mut t = Transcript(String::new());

    let request = Request { width: 64, height: 96, seed: 7, ..request(b"a cat") };
    t.plain("one", plain, &request);
    t.run("three", plain, &request, times(3));
    t.run("none", plain, &request, times(0));
    t.run("the last seed", plain, &Request { seed: LAST_SEED, ..request.clone() }, times(2));
    let opaque = Request { background: Background::Opaque, ..request.clone() };
    t.run("opaque", plain, &opaque, times(2));
    let gradients = || Call { answer: Box::new(|_| gradient()), ..Call::default() };
    t.run("every alpha, opaque", plain, &opaque, gradients());
    t.run("every alpha", plain, &request, gradients());

    let mut full = Request {
        background: Background::Transparent,
        images: vec![still(2, 2), still(3, 1)],
        init_image: Some(still(4, 3)),
        mask: Some(Pixels { width: 4, height: 3, bytes: &[255; 12] }),
        ..request.clone()
    };
    for strength in [0.6, 1.0, 1.0 / 3.0, 0.01] {
        full.strength = strength;
        t.plain("everything", plain, &full);
    }
    let solo = Lora { name: b"solo", scale: 0.0 };
    full.loras =
        vec![Lora { name: b"style", scale: 0.8 }, solo, Lora { name: b"other", scale: -1.0 / 3.0 }];
    t.plain("adapters", &adapted, &full);
    full.loras = vec![solo];
    t.plain("adapters off", &adapted, &full);
    full.loras.clear();
    t.plain("no adapters", &adapted, &full);
    for scale in [0.0, 1.0, 4.5, 0.1, 1.0 / 3.0, 100.0, 0.001, 0.0001, 0.00012, 1e-10] {
        t.plain("guidance", plain, &Request { guidance_scale: Some(scale), ..request.clone() });
    }
    let measured =
        |metrics| Call { answer: Box::new(move |seed| painted(seed, metrics)), ..Call::default() };
    let guided = Metrics { guidance_scale: Some(2.5), ..METRICS };
    t.run("the runner's guidance", plain, &request, measured(guided));
    for value in [
        0.0,
        -0.0,
        1e-5,
        0.0001,
        0.000_123_456_78,
        123_456.0,
        1_234_567.0,
        999_999.5,
        999_999.4,
        1e21,
        1e100,
        12.5,
        0.1 + 0.2,
        100.0,
        -3.25,
        f64::INFINITY,
    ] {
        let metrics = Metrics { prompt_ms: value, lora_ms: value, ..METRICS };
        t.run("a metric", &adapted, &request, measured(metrics));
    }

    for (name, width, height, len) in
        [("an empty image", 0, 0, 0), ("missing bytes", 2, 2, 4), ("a negative size", -1, -1, 4)]
    {
        let answer = Box::new(move |_| {
            let image = Pixels { width, height, bytes: leak(vec![1; len]) };
            Ok(Rendered { image, metrics: Metrics::default() })
        });
        t.run(name, plain, &request, Call { count: 2, answer, ..Call::default() });
    }
    let too_big = Box::new(|seed| match seed {
        8 => Err("ImageResourceError: too big now"),
        _ => small(),
    });
    let call = Call { count: 3, answer: too_big, ..Call::default() };
    t.run("the second one does not fit", plain, &request, call);
    for (name, raised) in [
        ("a runner that throws", "runtime_error: runner threw"),
        ("a runner that refuses", "invalid_argument: runner refused"),
        ("a runner that throws a number", "something else"),
    ] {
        let call = Call { answer: Box::new(move |_| Err(raised)), ..Call::default() };
        t.run(name, plain, &request, call);
    }
    t.plain("after the failures", plain, &request);

    for (name, count, polls) in [
        ("cancelled before", 2, 0),
        ("cancelled before the second", 3, 1),
        ("polls that never cancel", 1, 9),
    ] {
        t.run(name, plain, &request, Call { count, polls: Some(polls), ..Call::default() });
    }
    let raises = Call { poll_raises: true, ..Call::default() };
    t.run("a poll that throws", plain, &request, raises);

    // A runner without declared capabilities gets the historical framing.
    let legacy = service(None, Adapters::default());
    let edit = |count| Call { count, mode: b"edit", ..Call::default() };
    t.run("transparent without capabilities", &legacy, &full, edit(2));
    t.run("opaque without capabilities", &legacy, &opaque, edit(1));
    let fails = Box::new(|seed| match seed {
        8 => Err("runtime_error: runner threw"),
        _ => small(),
    });
    t.run("a failure with a framed prompt", &legacy, &full, Call { answer: fails, ..edit(2) });
    matches("image generation", &t.0);
}

#[test]
fn encoding_answers_as_recorded() {
    let wide: &'static [u8] = leak(vec![0; 1_000_001 * 4]);
    for (width, height, bytes, recorded) in [
        (6, 5, &*picture(6, 5, 0).bytes, "169 c7b3f91bdaf33d94"),
        (0, 0, &[][..], "invalid_argument: invalid RGBA image dimensions"),
        (2, 2, &[1], "invalid_argument: invalid RGBA image dimensions"),
        // The PNG format's own limit, past the pixel check.
        (1_000_001, 1, wide, "runtime_error: cannot encode output PNG"),
    ] {
        let answer = match encode_png(&Pixels { width, height, bytes }) {
            Ok(png) => format!("{} {}", png.len(), hash(&png)),
            Err(failure) => outcome(&failure, "raised"),
        };
        assert_eq!(answer, recorded, "{width}x{height}");
    }
}
