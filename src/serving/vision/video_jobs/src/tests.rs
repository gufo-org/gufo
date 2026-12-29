//! The service with a host fake: admission, the worker's outcomes,
//! deletion, expiry, recovery and payload release; and the helpers.
//! tests/serving/vision/video_jobs_scenario_test.cpp checks the same
//! behavior from C++ with expected transcripts.

use crate::host::{Generation, Host, HostFailed, LogLevel, Signals, Telemetry};
use crate::model::{self, Output, Parameters};
use crate::service::{Options, Refusal, Refused, Request, Service};
use crate::snapshot::{self, Snapshot, Status};
use crate::storage;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// A temporary directory, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "gufo-video-jobs-{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A prompt that counts its release.
struct Payload {
    released: Arc<AtomicUsize>,
}

impl Drop for Payload {
    fn drop(&mut self) {
        self.released.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Succeed,
    Fail,
}

#[derive(Default)]
struct Gate {
    calls: usize,
    released: usize,
    outcomes: VecDeque<Outcome>,
    /// Reports that blocked, and whether they may go on.
    reports: usize,
    reports_released: bool,
}

struct Fake {
    /// 0: the clock fails.
    now: AtomicI64,
    /// Host callbacks that fail while set.
    id_fails: AtomicBool,
    duration_fails: AtomicBool,
    report_fails: AtomicBool,
    telemetry_fails: AtomicBool,
    references_fail: AtomicBool,
    /// Reports wait for `release_reports` while set.
    report_blocks: AtomicBool,
    /// Generations unwind once released or cancelled while set, leaving
    /// their output.
    generation_panics: AtomicBool,
    /// The worker's next look at the clock unwinds once set.
    worker_clock_panics: AtomicBool,
    /// Logging a job's end unwinds while set.
    finished_log_panics: AtomicBool,
    next_id: AtomicUsize,
    ids: Mutex<VecDeque<Vec<u8>>>,
    gate: Mutex<Gate>,
    changed: Condvar,
    logs: Mutex<Vec<String>>,
    /// The bytes of the references of each generation.
    generated_from: Mutex<Vec<Vec<Vec<u8>>>>,
}

impl Fake {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            now: AtomicI64::new(1_700_000_000),
            id_fails: AtomicBool::new(false),
            duration_fails: AtomicBool::new(false),
            report_fails: AtomicBool::new(false),
            telemetry_fails: AtomicBool::new(false),
            references_fail: AtomicBool::new(false),
            report_blocks: AtomicBool::new(false),
            generation_panics: AtomicBool::new(false),
            worker_clock_panics: AtomicBool::new(false),
            finished_log_panics: AtomicBool::new(false),
            next_id: AtomicUsize::new(0),
            ids: Mutex::new(VecDeque::new()),
            gate: Mutex::new(Gate::default()),
            changed: Condvar::new(),
            logs: Mutex::new(Vec::new()),
            generated_from: Mutex::new(Vec::new()),
        })
    }

    fn wait_calls(&self, calls: usize) {
        let gate = self.gate.lock().unwrap();
        let (_gate, timeout) = self
            .changed
            .wait_timeout_while(gate, Duration::from_secs(10), |gate| gate.calls < calls)
            .unwrap();
        assert!(!timeout.timed_out(), "no generation call {calls}");
    }

    fn wait_reports(&self, reports: usize) {
        let gate = self.gate.lock().unwrap();
        let (_gate, timeout) = self
            .changed
            .wait_timeout_while(gate, Duration::from_secs(10), |gate| gate.reports < reports)
            .unwrap();
        assert!(!timeout.timed_out(), "no report call {reports}");
    }

    fn release_reports(&self) {
        self.gate.lock().unwrap().reports_released = true;
        self.changed.notify_all();
    }

    fn release(&self, outcome: Outcome) {
        let mut gate = self.gate.lock().unwrap();
        gate.outcomes.push_back(outcome);
        gate.released += 1;
        self.changed.notify_all();
    }
}

/// Panics without the hook's message on stderr.
fn unwind() -> ! {
    std::panic::resume_unwind(Box::new("test"))
}

impl Host for Arc<Fake> {
    type Payload = Payload;

    fn now(&self) -> Result<i64, HostFailed> {
        if std::thread::current().name() == Some("video-jobs")
            && self.worker_clock_panics.swap(false, Ordering::SeqCst)
        {
            unwind();
        }
        let now = self.now.load(Ordering::SeqCst);
        if now == 0 { Err(HostFailed) } else { Ok(now) }
    }

    fn new_id(&self) -> Result<Vec<u8>, HostFailed> {
        if self.id_fails.load(Ordering::SeqCst) {
            return Err(HostFailed);
        }
        Ok(self.ids.lock().unwrap().pop_front().unwrap_or_else(|| {
            let next = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
            format!("video_{next:024x}").into_bytes()
        }))
    }

    fn duration_frames(&self, seconds: &str) -> Result<Option<i32>, HostFailed> {
        if self.duration_fails.load(Ordering::SeqCst) {
            return Err(HostFailed);
        }
        Ok(match seconds {
            "1" => Some(22),
            "4.5" => Some(124),
            _ => None,
        })
    }

    fn parameters_json(&self, _: &Payload) -> Result<Vec<u8>, HostFailed> {
        let fails = self.report_fails.load(Ordering::SeqCst);
        if self.report_blocks.load(Ordering::SeqCst) {
            let mut gate = self.gate.lock().unwrap();
            gate.reports += 1;
            self.changed.notify_all();
            let _ = self
                .changed
                .wait_timeout_while(gate, Duration::from_secs(10), |gate| !gate.reports_released)
                .unwrap();
        }
        if fails {
            return Err(HostFailed);
        }
        Ok(b"{\"parameters\":true}".to_vec())
    }

    /// Files that start with "bad" are refused, and the last one says how long
    /// its sound is.
    fn check_references(
        &self,
        _: &mut Payload,
        paths: &[PathBuf],
        seconds: &mut String,
    ) -> Result<Option<String>, HostFailed> {
        if self.references_fail.load(Ordering::SeqCst) {
            return Err(HostFailed);
        }
        if seconds.is_empty() {
            *seconds = fs::read_to_string(paths.last().unwrap()).unwrap();
        }
        let bad = paths.iter().position(|path| fs::read(path).unwrap().starts_with(b"bad"));
        Ok(bad.map(|index| format!("reference {} is bad", index + 1)))
    }

    fn generate(
        &self,
        _: &mut Payload,
        generation: &Generation<'_>,
        signals: &dyn Signals,
    ) -> Result<Telemetry, String> {
        let references = generation.reference_paths.iter().map(|path| fs::read(path).unwrap());
        self.generated_from.lock().unwrap().push(references.collect());
        signals.progress("denoiser", 2, 4);
        let call = {
            let mut gate = self.gate.lock().unwrap();
            gate.calls += 1;
            self.changed.notify_all();
            gate.calls
        };
        let outcome = {
            let mut gate = self.gate.lock().unwrap();
            while gate.released < call && !signals.cancelled() {
                gate = self.changed.wait_timeout(gate, Duration::from_millis(2)).unwrap().0;
            }
            gate.outcomes.pop_front()
        };
        if self.generation_panics.load(Ordering::SeqCst) {
            fs::write(generation.output_path, b"half").unwrap();
            unwind();
        }
        if signals.cancelled() {
            return Err("cancelled".into());
        }
        match outcome {
            Some(Outcome::Fail) => Err("backend said no".into()),
            _ => {
                match generation.frames_directory {
                    Some(frames) => {
                        fs::create_dir_all(frames).unwrap();
                        fs::write(frames.join("frame-0011.ppm"), b"P6").unwrap();
                    }
                    None => fs::write(generation.output_path, b"mp4").unwrap(),
                }
                if self.telemetry_fails.load(Ordering::SeqCst) {
                    return Ok(Telemetry::Unavailable);
                }
                Ok(Telemetry::Report(b"{\"telemetry\":true}".to_vec()))
            }
        }
    }

    fn log(&self, _: LogLevel, text: &str, _: bool) {
        if text.contains("event=finished") && self.finished_log_panics.load(Ordering::SeqCst) {
            unwind();
        }
        self.logs.lock().unwrap().push(text.to_owned());
    }
}

fn video() -> Output {
    Output {
        model: "minimax-h3".into(),
        size: "512x512".into(),
        seconds: "1".into(),
        output_format: "mp4".into(),
        parameters: Parameters {
            preset: "fast-384".into(),
            frames: 22,
            evaluations: 19,
            internal_width: 384,
            internal_height: 384,
            output_width: 512,
            output_height: 512,
            mux: true,
            decode_audio: true,
            selected_frames: 0,
            first_selected_frame: 0,
        },
        seed: 7,
    }
}

fn frame() -> Output {
    let mut output = video();
    output.model = "minimax-h3-dev".into();
    output.size = "256x256".into();
    output.output_format = "ppm".into();
    output.parameters = Parameters {
        preset: "development-256".into(),
        frames: 22,
        evaluations: 4,
        internal_width: 256,
        internal_height: 256,
        output_width: 256,
        output_height: 256,
        mux: false,
        decode_audio: false,
        selected_frames: 1,
        first_selected_frame: 11,
    };
    output
}

struct Fixture {
    host: Arc<Fake>,
    released: Arc<AtomicUsize>,
    service: Option<Service<Arc<Fake>>>,
    root: PathBuf,
    _scratch: Scratch,
}

impl Fixture {
    fn new(name: &str, capacity: usize) -> Self {
        let scratch = Scratch::new(name);
        let root = scratch.0.join("jobs");
        let host = Fake::new();
        let service = Service::new(
            Options { storage_root: root.clone(), queue_capacity: capacity, artifact_ttl: 60 },
            Arc::clone(&host),
        )
        .unwrap();
        let root = fs::canonicalize(root).unwrap();
        Self { host, released: Arc::default(), service: Some(service), root, _scratch: scratch }
    }

    fn service(&self) -> &Service<Arc<Fake>> {
        self.service.as_ref().unwrap()
    }

    fn create_with(&self, output: Output, first_frame: &[u8]) -> Result<Snapshot, Refusal> {
        let payload = Payload { released: Arc::clone(&self.released) };
        self.service()
            .create(Request {
                output,
                frames: (first_frame, &[]),
                references: &[],
                accepted: true,
                payload,
            })
            .map_err(|refused| refused.kind)
    }

    fn create_from(&self, references: &[&'static [u8]]) -> Result<Snapshot, Refused> {
        self.create_like(video(), references)
    }

    fn create_like(
        &self,
        output: Output,
        references: &[&'static [u8]],
    ) -> Result<Snapshot, Refused> {
        let payload = Payload { released: Arc::clone(&self.released) };
        let references: Vec<_> = references.iter().map(|&bytes| Cow::Borrowed(bytes)).collect();
        self.service().create(Request {
            output,
            frames: (&[], &[]),
            references: &references,
            accepted: true,
            payload,
        })
    }

    fn create(&self, output: Output) -> Result<Snapshot, Refusal> {
        self.create_with(output, &[])
    }

    fn finish(&self, id: &str) -> Snapshot {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let job = self.service().get(id.as_bytes()).unwrap();
            if !matches!(job.status, Status::Queued | Status::InProgress) {
                return job;
            }
            assert!(Instant::now() < deadline, "{id} does not finish");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

fn id(number: usize) -> String {
    format!("video_{number:024x}")
}

#[test]
fn ids_names_contracts_and_progress() {
    assert!(model::is_video_id(id(1).as_bytes()));
    for bad in ["video_0001", "video_00000000000000000000000G", "audio_000000000000000000000001"] {
        assert!(!model::is_video_id(bad.as_bytes()), "{bad}");
    }
    assert!(model::is_h3_model("minimax-h3-fullres") && !model::is_h3_model("minimax-h4"));
    assert!(model::matches_output_contract(&video(), Some(22)));
    assert!(model::matches_output_contract(&frame(), Some(22)));
    assert!(!model::matches_output_contract(&video(), Some(23)));
    assert!(!model::matches_output_contract(&video(), None));
    let mut exact = video();
    exact.model = "minimax-h3-exact".into();
    assert!(!model::matches_output_contract(&exact, Some(22)));
    for (model, preset, size, width, height) in [
        ("minimax-h3-turbo", "turbo-512", "512x512", 512, 512),
        ("minimax-h3-turbo-544", "turbo-960x544", "960x544", 960, 544),
        ("minimax-h3-turbo-fullres", "turbo-1344x768", "1344x768", 1344, 768),
    ] {
        let mut turbo = video();
        (turbo.model, turbo.size) = (model.into(), size.into());
        let parameters = &mut turbo.parameters;
        parameters.preset = preset.into();
        (parameters.internal_width, parameters.internal_height) = (width, height);
        (parameters.output_width, parameters.output_height) = (width, height);
        assert!(model::is_h3_model(model) && model::is_turbo_preset(preset.as_bytes()));
        assert!(model::matches_output_contract(&turbo, Some(22)), "{model}");
        turbo.parameters.internal_width -= 64;
        assert!(!model::matches_output_contract(&turbo, Some(22)), "{model}");
        turbo.parameters.internal_width = width;
        turbo.model = "minimax-h3-fast".into();
        assert!(!model::matches_output_contract(&turbo, Some(22)), "{model}");
    }
    assert!(!model::is_turbo_preset(b"exact-512"));
    // The combinations no request can name.
    type Change = (fn() -> Output, fn(&mut Output));
    let changes: [Change; 13] = [
        (video, |o| o.output_format = "MP4".into()),
        (video, |o| o.output_format = "ppm".into()),
        (video, |o| o.size = "512x511".into()),
        (video, |o| o.parameters.output_width = 511),
        (video, |o| o.parameters.output_height = 511),
        (video, |o| o.parameters.mux = false),
        (video, |o| o.parameters.decode_audio = false),
        (video, |o| o.parameters.selected_frames = 1),
        (frame, |o| o.output_format = "mp4".into()),
        (frame, |o| o.size = "512x512".into()),
        (frame, |o| o.parameters.selected_frames = 2),
        (frame, |o| o.parameters.mux = true),
        (frame, |o| o.parameters.decode_audio = true),
    ];
    for (number, (output, change)) in changes.iter().enumerate() {
        let mut changed = output();
        change(&mut changed);
        assert!(!model::matches_output_contract(&changed, Some(22)), "change {number}");
    }
    for (phase, completed, total, percent) in [
        ("inventory", 1, 1, 3),
        ("denoiser", 2, 4, 45),
        ("denoiser", 9, 4, 80),
        ("media", 0, 0, 97),
        ("unknown", 1, 1, 1),
        ("denoiser", i32::MAX, i32::MAX, 80),
    ] {
        assert_eq!(model::progress_percent(phase, completed, total), percent, "{phase}");
    }
    assert_eq!(model::frame_file_name(11), "frame-0011.ppm");
    assert_eq!(model::frame_file_name(-1), "frame-00-1.ppm");
    assert_eq!(model::frame_file_name(12345), "frame-12345.ppm");
}

#[test]
fn snapshots_round_trip_and_recovery_rejects_what_it_cannot_trust() {
    let job = Snapshot {
        id: id(1),
        status: Status::Completed,
        progress: 100,
        created_at: 1_700_000_000,
        completed_at: 1_700_000_001,
        expires_at: 1_700_000_100,
        model: "minimax-h3".into(),
        size: "512x512".into(),
        seconds: "1".into(),
        output_format: "mp4".into(),
        first_frame_sha256: "aa".into(),
        ..Snapshot::default()
    };
    let text = job.to_json().unwrap();
    assert_eq!(
        text,
        format!(
            "{{\"schema\":\"gufo.video-job.v2\",\"id\":\"{}\",\"status\":\"completed\",\
             \"progress\":100,\"created_at\":1700000000,\"completed_at\":1700000001,\
             \"expires_at\":1700000100,\"model\":\"minimax-h3\",\"size\":\"512x512\",\
             \"seconds\":\"1\",\"output_format\":\"mp4\",\"error\":null,\"keyframes\":\
             {{\"first_frame\":{{\"file\":\"first_frame.img\",\"sha256\":\"aa\"}}}}}}\n",
            id(1)
        )
    );
    let known = |seconds: &str| Ok(seconds == "1");
    let now = 1_700_000_000;
    let referenced = Snapshot {
        first_frame_sha256: String::new(),
        reference_sha256: vec!["aa".into(), "bb".into()],
        ..job.clone()
    };
    let member = "\"references\":[{\"file\":\"reference_1.media\",\"sha256\":\"aa\"},\
                  {\"file\":\"reference_2.media\",\"sha256\":\"bb\"}]}\n";
    let stored = referenced.to_json().unwrap();
    assert!(stored.ends_with(member), "{stored}");
    let recovered = snapshot::recover(stored.as_bytes(), &id(1), now, known).unwrap();
    assert_eq!(recovered, Some(referenced));
    let recover =
        |text: &[u8], directory: &str, now| snapshot::recover(text, directory, now, known).unwrap();
    assert_eq!(recover(text.as_bytes(), &id(1), now), Some(job.clone()));
    let v1 = text.replace("gufo.video-job.v2", "gufo.video-job.v1");
    assert!(recover(v1.as_bytes(), &id(1), now).is_some());
    for (from, to) in [
        ("gufo.video-job.v2", "gufo.video-job.v3"),
        ("\"status\":\"completed\"", "\"status\":\"failed\""),
        ("\"progress\":100", "\"progress\":99"),
        ("\"progress\":100", "\"progress\":100.5"),
        ("\"created_at\":1700000000", "\"created_at\":0"),
        ("\"created_at\":1700000000", "\"created_at\":1e30"),
        ("\"completed_at\":1700000001", "\"completed_at\":1699999999"),
        ("\"expires_at\":1700000100", "\"expires_at\":1700000001"),
        ("\"seconds\":\"1\"", "\"seconds\":\"2\""),
        ("\"512x512\"", "\"256x256\""),
        ("\"minimax-h3\"", "\"minimax-h4\""),
    ] {
        let changed = text.replacen(from, to, 1);
        assert!(recover(changed.as_bytes(), &id(1), now).is_none(), "{to}");
    }
    assert!(recover(text.as_bytes(), &id(2), now).is_none());
    assert!(recover(text.as_bytes(), &id(1), 1_700_000_100).is_none());
    for broken in ["", "not json", "[1]"] {
        assert!(recover(broken.as_bytes(), &id(1), now).is_none());
    }
    // A provider that fails fails the call; it is asked only about a job that
    // names itself and a known model.
    let failing = |_: &str| Err(HostFailed);
    assert_eq!(snapshot::recover(text.as_bytes(), &id(1), now, failing), Err(HostFailed));
    assert_eq!(snapshot::recover(text.as_bytes(), &id(2), now, failing), Ok(None));
}

#[test]
fn parameters_reports_carry_the_provenance_of_uploads() {
    let keyframed = Snapshot {
        first_frame_sha256: "aa".into(),
        last_frame_sha256: "bb".into(),
        ..Snapshot::default()
    };
    let report = |job: &Snapshot, text: &str| {
        String::from_utf8(job.parameters_report(text.as_bytes().to_vec()).unwrap()).unwrap()
    };
    let member = "\"keyframes\": {\"first_frame\":{\"file\":\"first_frame.img\",\"sha256\":\"aa\"},\
                  \"last_frame\":{\"file\":\"last_frame.img\",\"sha256\":\"bb\"}}";
    // The provider's bytes stay, the seed's digits too.
    let provider = "{\n  \"seed\": 18446744073709551615,\n  \"selected_frames\": [0, 1]\n}\n";
    assert_eq!(
        report(&keyframed, provider),
        format!(
            "{{\n  \"seed\": 18446744073709551615,\n  \"selected_frames\": [0, 1],\n  {member}\n}}\n"
        )
    );
    assert_eq!(report(&keyframed, "{\"a\":1}"), format!("{{\"a\":1,\n  {member}\n}}"));
    assert_eq!(report(&keyframed, " { } "), format!(" {{\n  {member}\n}} "));
    // Only the last frame: only its member.
    let last = Snapshot { last_frame_sha256: "bb".into(), ..Snapshot::default() };
    assert_eq!(
        report(&last, "{}"),
        "{\n  \"keyframes\": {\"last_frame\":{\"file\":\"last_frame.img\",\"sha256\":\"bb\"}}\n}"
    );
    // The job's provenance replaces a provider member of that name.
    assert_eq!(
        report(&last, "{\"keyframes\":0,\"seed\":1.50}"),
        "{\"seed\":1.50,\"keyframes\":{\"last_frame\":{\"file\":\"last_frame.img\",\"sha256\":\"bb\"}}}\n"
    );
    let referenced = Snapshot { reference_sha256: vec!["cc".into()], ..Snapshot::default() };
    assert_eq!(
        report(&referenced, "{\"a\":1}"),
        "{\"a\":1,\n  \"references\": [{\"file\":\"reference_1.media\",\"sha256\":\"cc\"}]\n}"
    );
    // Without uploads, or for a report that is not an object: unchanged.
    for text in [provider, "{}", "[1]", "not json", "", "{\"a\":1} x"] {
        assert_eq!(report(&Snapshot::default(), text), text);
        if !text.starts_with('{') || text.ends_with('x') {
            assert_eq!(report(&keyframed, text), text);
        }
    }
}

#[test]
fn storage_keeps_content_inside_the_root() {
    let scratch = Scratch::new("storage");
    let root = fs::canonicalize(&scratch.0).unwrap();
    assert!(storage::is_strict_descendant(&root, &root.join("a/b")));
    assert!(!storage::is_strict_descendant(&root, &root));
    assert!(!storage::is_strict_descendant(&root.join("a"), &root.join("ab")));
    let file = root.join("job/output.mp4");
    storage::write_atomic(&file, b"first").unwrap();
    storage::write_atomic(&file, b"second").unwrap();
    assert_eq!(fs::read(&file).unwrap(), b"second");
    assert_eq!(fs::read_dir(root.join("job")).unwrap().count(), 1, "no partial file left");
    assert_eq!(storage::safe_regular_content(&root, &file), Some(6));
    assert_eq!(storage::safe_regular_content(&root, &root.join("job")), None);
    assert_eq!(storage::safe_regular_content(&root, &root.join("missing")), None);
    let outside = Scratch::new("outside");
    fs::write(outside.0.join("secret"), b"secret").unwrap();
    assert_eq!(storage::safe_regular_content(&root.join("job"), &outside.0.join("secret")), None);
    assert_eq!(storage::sha256_hex(b"abc").len(), 64);
    assert!(storage::sha256_hex(b"abc").starts_with("ba7816bf"));
    if cfg!(unix) {
        let error = crate::os::create_directories(&file).unwrap_err();
        assert_eq!(storage::message(&error), "Not a directory");
    }
}

#[cfg(unix)]
#[test]
fn symlinked_content_is_not_served() {
    let scratch = Scratch::new("symlink");
    let root = fs::canonicalize(&scratch.0).unwrap();
    fs::write(root.join("target"), b"x").unwrap();
    std::os::unix::fs::symlink(root.join("target"), root.join("link")).unwrap();
    assert_eq!(storage::safe_regular_content(&root, &root.join("link")), None);
    assert_eq!(storage::safe_regular_content(&root, &root.join("target")), Some(1));
}

#[test]
fn a_job_runs_completes_and_is_deleted() {
    let fixture = Fixture::new("lifecycle", 1);
    let first = fixture.create_with(video(), b"first image").unwrap();
    assert_eq!((first.id.as_str(), first.status), (id(1).as_str(), Status::Queued));
    assert_eq!(first.first_frame_sha256, storage::sha256_hex(b"first image"));
    fixture.host.wait_calls(1);
    let running = fixture.service().get(id(1).as_bytes()).unwrap();
    assert_eq!((running.status, running.progress), (Status::InProgress, 45));
    // One running, one queued: the queue is full.
    assert_eq!(fixture.create(video()).map(|job| job.status), Ok(Status::Queued));
    assert_eq!(fixture.create(video()), Err(Refusal::QueueFull));
    assert_eq!(fixture.released.load(Ordering::SeqCst), 1, "a refused prompt goes at once");
    // A queued job deleted: its prompt and directory go at once.
    assert_eq!(fixture.service().delete(id(2).as_bytes()).unwrap().status, Status::Queued);
    assert_eq!(fixture.released.load(Ordering::SeqCst), 2);
    assert!(!fixture.root.join(id(2)).exists());
    assert_eq!(fixture.service().content(id(1).as_bytes()).unwrap_err().kind, Refusal::NotReady);
    fixture.host.release(Outcome::Succeed);
    let done = fixture.finish(&id(1));
    assert_eq!(
        (done.status, done.progress, done.expires_at),
        (Status::Completed, 100, done.completed_at + 60)
    );
    assert_eq!(fixture.released.load(Ordering::SeqCst), 3, "the running prompt went too");
    let content = fixture.service().content(id(1).as_bytes()).unwrap();
    assert_eq!((content.media_type, content.bytes), ("video/mp4", 3));
    let directory = fixture.root.join(id(1));
    for file in ["job.json", "parameters.json", "telemetry.json", "first_frame.img"] {
        assert!(directory.join(file).is_file(), "{file}");
    }
    assert_eq!(fs::read(directory.join("telemetry.json")).unwrap(), b"{\"telemetry\":true}");
    assert_eq!(
        fs::read_to_string(directory.join("parameters.json")).unwrap(),
        format!(
            "{{\"parameters\":true,\n  \"keyframes\": {{\"first_frame\":{{\"file\":\
             \"first_frame.img\",\"sha256\":\"{}\"}}}}\n}}",
            storage::sha256_hex(b"first image")
        )
    );
    fixture.service().delete(id(1).as_bytes()).unwrap();
    assert!(!directory.exists());
    assert_eq!(fixture.service().get(id(1).as_bytes()).unwrap_err().kind, Refusal::NotFound);
}

#[test]
fn counts_follow_the_queue_and_the_running_job() {
    let fixture = Fixture::new("counts", 2);
    let service = fixture.service();
    assert_eq!(service.counts(), (0, 0));
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    assert_eq!(service.counts(), (0, 1));
    fixture.create(video()).unwrap();
    fixture.create(video()).unwrap();
    assert_eq!(service.counts(), (2, 1));
    // A queued job deleted leaves the count at once.
    service.delete(id(3).as_bytes()).unwrap();
    assert_eq!(service.counts(), (1, 1));
    // The worker takes the next job when the first finishes.
    fixture.host.release(Outcome::Succeed);
    fixture.host.wait_calls(2);
    assert_eq!(service.counts(), (0, 1));
    fixture.host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&id(2)).status, Status::Completed);
    assert_eq!(service.counts(), (0, 0));
}

#[test]
fn a_starting_job_is_always_counted() {
    let fixture = Fixture::new("starting", 1);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    // Every pair of counts a reader without the lock could see, from the
    // queued job to the running one.
    let seen = fixture.service().shared.seen_counts.lock().unwrap().clone();
    let queued = seen.iter().position(|counts| *counts == (1, 0)).unwrap();
    assert!(!seen[queued..].contains(&(0, 0)), "{seen:?}");
    assert_eq!(seen.last(), Some(&(0, 1)));
    fixture.host.release(Outcome::Succeed);
    fixture.finish(&id(1));
}

#[test]
fn a_job_counts_as_running_until_it_is_saved() {
    let fixture = Fixture::new("saving", 1);
    let host = &fixture.host;
    let saved = |number: usize, outcome| {
        fixture.create(video()).unwrap();
        host.wait_calls(number);
        host.release(outcome);
        fixture.finish(&id(number)).status
    };
    assert_eq!(saved(1, Outcome::Succeed), Status::Completed);
    assert_eq!(saved(2, Outcome::Fail), Status::Failed);
    // A job that fails before its generation starts.
    host.report_fails.store(true, Ordering::SeqCst);
    fixture.create(video()).unwrap();
    assert_eq!(fixture.finish(&id(3)).error_code, "storage_error");
    let saving = fixture.service().shared.saving_counts.lock().unwrap().clone();
    let ended: Vec<_> = saving
        .iter()
        .filter(|(status, _)| !matches!(status, Status::Queued | Status::InProgress))
        .collect();
    assert_eq!(ended.len(), 3, "{saving:?}");
    assert!(ended.iter().all(|(_, counts)| *counts == (0, 1)), "{saving:?}");
    assert_eq!(fixture.service().counts(), (0, 0));
}

#[test]
fn a_job_that_cannot_be_saved_leaves_the_count() {
    let fixture = Fixture::new("unsaved", 1);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    // No file can replace a directory that is not empty.
    let metadata = fixture.root.join(id(1)).join("job.json");
    fs::remove_file(&metadata).unwrap();
    fs::create_dir_all(metadata.join("taken")).unwrap();
    fixture.host.release(Outcome::Succeed);
    let failed = fixture.finish(&id(1));
    assert_eq!((failed.status, &*failed.error_code), (Status::Failed, "storage_error"));
    assert_eq!(fixture.service().counts(), (0, 0));
}

#[test]
fn a_panic_while_a_job_ends_leaves_the_count() {
    let fixture = Fixture::new("ending", 1);
    let shared = &fixture.service().shared;
    let mut state = shared.lock();
    state.active = Some(id(9));
    shared.publish_counts(&state);
    assert_eq!(fixture.service().counts(), (0, 1));
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ending = shared.ending(&mut state);
        std::panic::resume_unwind(Box::new("test"));
    }));
    assert!(ended.is_err());
    assert_eq!(state.active, None);
    assert_eq!(fixture.service().counts(), (0, 0));
}

#[test]
fn a_queued_id_without_a_job_leaves_the_count() {
    let fixture = Fixture::new("missing", 1);
    let shared = &fixture.service().shared;
    {
        let mut state = shared.lock();
        state.queue.push_back(id(9));
        shared.publish_counts(&state);
    }
    shared.wake.notify_all();
    let deadline = Instant::now() + Duration::from_secs(10);
    while fixture.service().counts() != (0, 0) {
        assert!(Instant::now() < deadline, "the count keeps an ID that left the queue");
        std::thread::yield_now();
    }
}

#[test]
fn failures_frames_and_expiry() {
    let fixture = Fixture::new("outcomes", 1);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    fixture.host.release(Outcome::Fail);
    let failed = fixture.finish(&id(1));
    assert_eq!(
        (failed.status, failed.error_code.as_str(), failed.progress),
        (Status::Failed, "generation_failed", 45)
    );
    assert!(
        fixture
            .host
            .logs
            .lock()
            .unwrap()
            .iter()
            .any(|line| line.contains("detail=backend said no"))
    );
    fixture.create(frame()).unwrap();
    fixture.host.wait_calls(2);
    fixture.host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&id(2)).status, Status::Completed);
    let content = fixture.service().content(id(2).as_bytes()).unwrap();
    assert_eq!(content.path, fixture.root.join(id(2)).join("output.ppm"));
    assert!(!fixture.root.join(id(2)).join("frames").exists());
    // Without keyframes, the provider's report as it wrote it.
    assert_eq!(
        fs::read(fixture.root.join(id(2)).join("parameters.json")).unwrap(),
        b"{\"parameters\":true}"
    );
    // Expired at the TTL: the next call sweeps it.
    fixture.host.now.fetch_add(60, Ordering::SeqCst);
    assert_eq!(fixture.service().get(id(2).as_bytes()).unwrap_err().kind, Refusal::NotFound);
    assert!(!fixture.root.join(id(2)).exists());
}

#[test]
fn a_clock_that_fails_admits_nothing() {
    let fixture = Fixture::new("clock", 1);
    fixture.host.now.store(0, Ordering::SeqCst);
    assert_eq!(fixture.create(video()), Err(Refusal::Internal));
    assert_eq!(fixture.released.load(Ordering::SeqCst), 1);
    assert_eq!(fs::read_dir(&fixture.root).unwrap().count(), 0);
    fixture.host.now.store(1_700_000_000, Ordering::SeqCst);
    // The failed call took ID 1.
    assert_eq!(fixture.create(video()).unwrap().id, id(2));
}

#[test]
fn admission_refuses_bad_requests_and_ids() {
    let fixture = Fixture::new("admission", 8);
    let refuse = |output: Output, accepted: bool| {
        let payload = Payload { released: Arc::clone(&fixture.released) };
        fixture
            .service()
            .create(Request { output, frames: (&[], &[]), references: &[], accepted, payload })
            .unwrap_err()
    };
    assert_eq!(refuse(video(), false).kind, Refusal::Invalid);
    let mut webm = video();
    webm.output_format = "webm".into();
    assert_eq!(refuse(webm, true).message, "invalid MiniMax H3 video job request");
    fixture.host.ids.lock().unwrap().extend([b"video_1".to_vec(), id(5).into_bytes()]);
    fs::create_dir(fixture.root.join(id(5))).unwrap();
    assert_eq!(refuse(video(), true).message, "video job ID factory returned an invalid ID");
    assert_eq!(refuse(video(), true).message, "video job destination already exists");
    assert_eq!(fixture.released.load(Ordering::SeqCst), 4);
}

#[test]
fn references_are_staged_checked_and_followed() {
    let fixture = Fixture::new("references", 1);
    let refused = fixture.create_from(&[b"good", b"bad clip"]).unwrap_err();
    let message = "reference 2 is bad".to_owned();
    assert_eq!(refused, Refused { kind: Refusal::References, message });
    fixture.host.references_fail.store(true, Ordering::SeqCst);
    assert_eq!(fixture.create_from(&[b"good"]).unwrap_err().kind, Refusal::Internal);
    fixture.host.references_fail.store(false, Ordering::SeqCst);
    assert_eq!(fs::read_dir(&fixture.root).unwrap().count(), 0, "refused files go at once");
    assert_eq!(fixture.released.load(Ordering::SeqCst), 2);

    let files: [&[u8]; 3] = [b"one", b"two", b"one"];
    let job = fixture.create_from(&files).unwrap();
    assert_eq!(job.reference_sha256, files.map(storage::sha256_hex));
    fixture.host.wait_calls(1);
    fixture.create(video()).unwrap();
    // A full queue refuses before it writes anything.
    assert_eq!(fixture.create_from(&[b"bad"]).unwrap_err().kind, Refusal::QueueFull);
    assert_eq!(fs::read_dir(&fixture.root).unwrap().count(), 2);
    fixture.host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&id(3)).status, Status::Completed);
    assert_eq!(fixture.host.generated_from.lock().unwrap()[0], files);
    let directory = fixture.root.join(id(3));
    assert_eq!(fs::read(directory.join("reference_2.media")).unwrap(), b"two");
    let report = fs::read_to_string(directory.join("parameters.json")).unwrap();
    assert!(report.contains("\"references\": [{\"file\":\"reference_1.media\""), "{report}");
    fixture.service().delete(id(3).as_bytes()).unwrap();
    assert!(!directory.exists());
    fixture.host.release(Outcome::Succeed);
}

#[test]
fn a_job_without_seconds_takes_the_length_of_its_references() {
    let fixture = Fixture::new("length", 2);
    let open = || Output { seconds: String::new(), ..video() };
    // The sound names a length no video can have, or there is none to follow.
    assert_eq!(fixture.create_like(open(), &[b"a", b"9"]).unwrap_err().kind, Refusal::Invalid);
    assert_eq!(fixture.create_like(open(), &[]).unwrap_err().kind, Refusal::Invalid);
    assert_eq!(fs::read_dir(&fixture.root).unwrap().count(), 0);

    let job = fixture.create_like(open(), &[b"a", b"4.5"]).unwrap();
    assert_eq!(job.seconds, "4.5");
    fixture.host.wait_calls(1);
    let started = fixture.host.logs.lock().unwrap().iter().any(|line| line.contains("frames=124"));
    assert!(started, "the worker sees the new length");
    fixture.host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&job.id).seconds, "4.5");
    // A named length stays.
    assert_eq!(fixture.create_from(&[b"4.5"]).unwrap().seconds, "1");
    fixture.host.release(Outcome::Succeed);
}

#[test]
fn stopping_cancels_the_running_job_and_releases_the_queued_ones() {
    let mut fixture = Fixture::new("stop", 4);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    fixture.create(video()).unwrap();
    fixture.service = None;
    assert_eq!(fixture.released.load(Ordering::SeqCst), 2);
    let cancelled = fs::read_to_string(fixture.root.join(id(1)).join("job.json")).unwrap();
    assert!(cancelled.contains("\"status\":\"cancelled\""), "{cancelled}");
    let queued = fs::read_to_string(fixture.root.join(id(2)).join("job.json")).unwrap();
    assert!(queued.contains("\"status\":\"queued\""), "{queued}");
}

#[test]
fn restart_recovers_completed_jobs_only() {
    let fixture = Fixture::new("recovery", 1);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    fixture.host.release(Outcome::Succeed);
    fixture.finish(&id(1));
    fs::write(fixture.root.join(id(1)).join("job.json.gufo-partial-1-2"), b"partial").unwrap();
    let broken = fixture.root.join(id(9));
    fs::create_dir(&broken).unwrap();
    fs::write(broken.join("job.json"), b"not json").unwrap();
    fs::create_dir(fixture.root.join("not-a-job")).unwrap();
    let host = Fake::new();
    let restarted = Service::new(
        Options { storage_root: fixture.root.clone(), queue_capacity: 1, artifact_ttl: 60 },
        Arc::clone(&host),
    )
    .unwrap();
    assert_eq!(
        restarted.get(id(1).as_bytes()).unwrap(),
        fixture.service().get(id(1).as_bytes()).unwrap()
    );
    assert!(restarted.content(id(1).as_bytes()).is_ok());
    assert!(!fixture.root.join(id(1)).join("job.json.gufo-partial-1-2").exists());
    assert!(!broken.exists());
    assert!(fixture.root.join("not-a-job").exists());
}

#[test]
fn storage_that_is_not_a_directory_fails_to_start() {
    let scratch = Scratch::new("file-root");
    let root: &Path = &scratch.0.join("file");
    fs::write(root, b"file").unwrap();
    let error = Service::new(
        Options { storage_root: root.to_path_buf(), queue_capacity: 1, artifact_ttl: 60 },
        Fake::new(),
    )
    .err()
    .unwrap();
    assert!(error.starts_with("cannot create video job storage: "), "{error}");
    for (capacity, ttl) in [(0, 60), (1, 0)] {
        let error = Service::new(
            Options {
                storage_root: scratch.0.join("jobs"),
                queue_capacity: capacity,
                artifact_ttl: ttl,
            },
            Fake::new(),
        )
        .err()
        .unwrap();
        assert_eq!(error, "invalid MiniMax H3 video job configuration");
    }
}

#[test]
fn a_failed_clock_leaves_lookups_and_deletions_without_effect() {
    let fixture = Fixture::new("clock-calls", 1);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    fixture.host.release(Outcome::Succeed);
    fixture.finish(&id(1));
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(2);
    fixture.create(video()).unwrap();
    // One completed, one running, one queued; then the clock fails.
    fixture.host.now.store(0, Ordering::SeqCst);
    for job in [id(1), id(2), id(3)] {
        let id = job.as_bytes();
        assert_eq!(fixture.service().delete(id).unwrap_err().kind, Refusal::Internal);
        assert_eq!(fixture.service().get(id).unwrap_err().kind, Refusal::Internal);
        assert_eq!(fixture.service().content(id).unwrap_err().kind, Refusal::Internal);
        assert!(fixture.root.join(&job).join("job.json").exists(), "{job}");
    }
    assert_eq!(fixture.released.load(Ordering::SeqCst), 1, "only the first prompt went");
    fixture.host.now.store(1_700_000_000, Ordering::SeqCst);
    assert_eq!(fixture.service().get(id(1).as_bytes()).unwrap().status, Status::Completed);
    assert!(fixture.service().content(id(1).as_bytes()).is_ok());
    assert_eq!(fixture.service().get(id(2).as_bytes()).unwrap().status, Status::InProgress);
    assert_eq!(fixture.service().get(id(3).as_bytes()).unwrap().status, Status::Queued);
    fixture.host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&id(2)).status, Status::Completed);
}

#[test]
fn a_report_or_telemetry_the_host_cannot_hand_over_fails_the_job() {
    let mut fixture = Fixture::new("reports", 1);
    fixture.host.report_fails.store(true, Ordering::SeqCst);
    fixture.create(video()).unwrap();
    let failed = fixture.finish(&id(1));
    assert_eq!(
        (failed.status, failed.error_code.as_str(), failed.error_message.as_str()),
        (Status::Failed, "storage_error", "cannot persist video job parameters")
    );
    assert_eq!(fixture.host.gate.lock().unwrap().calls, 0, "no generation ran");
    assert!(!fixture.root.join(id(1)).join("parameters.json").exists());
    assert_eq!(fixture.released.load(Ordering::SeqCst), 1);
    // The next job runs; its telemetry does not arrive.
    fixture.host.report_fails.store(false, Ordering::SeqCst);
    fixture.host.telemetry_fails.store(true, Ordering::SeqCst);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    fixture.host.release(Outcome::Succeed);
    let failed = fixture.finish(&id(2));
    assert_eq!(
        (failed.status, failed.error_message.as_str()),
        (Status::Failed, "cannot persist video job telemetry")
    );
    // An ID the host cannot make admits nothing.
    fixture.host.id_fails.store(true, Ordering::SeqCst);
    assert_eq!(fixture.create(video()), Err(Refusal::Internal));
    // The worker removes the output after the failure shows: stopped, it is done.
    fixture.service = None;
    assert!(!fixture.root.join(id(2)).join("output.mp4").exists());
    assert!(fixture.root.join(id(2)).join("job.json").is_file());
}

#[test]
fn a_job_deleted_while_its_report_fails_leaves_nothing() {
    let fixture = Fixture::new("report-deleted", 1);
    fixture.host.report_fails.store(true, Ordering::SeqCst);
    fixture.host.report_blocks.store(true, Ordering::SeqCst);
    fixture.create_with(video(), b"first image").unwrap();
    fixture.host.wait_reports(1);
    let directory = fixture.root.join(id(1));
    assert!(directory.join("first_frame.img").is_file());
    let deleted = fixture.service().delete(id(1).as_bytes()).unwrap();
    assert_eq!(deleted.status, Status::InProgress);
    assert_eq!(fixture.service().get(id(1).as_bytes()).unwrap_err().kind, Refusal::NotFound);
    fixture.host.report_fails.store(false, Ordering::SeqCst);
    fixture.host.report_blocks.store(false, Ordering::SeqCst);
    fixture.host.release_reports();
    // The worker starts the next job once it is done with the deleted one.
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    assert!(!directory.exists());
    assert_eq!(fixture.released.load(Ordering::SeqCst), 1);
    fixture.host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&id(2)).status, Status::Completed);
}

#[test]
fn recovery_stops_when_the_provider_fails_and_keeps_every_job() {
    let fixture = Fixture::new("provider", 1);
    for number in 1..=3 {
        fixture.create(video()).unwrap();
        fixture.host.wait_calls(number);
        fixture.host.release(Outcome::Succeed);
        fixture.finish(&id(number));
    }
    let restart = |host: &Arc<Fake>| {
        Service::new(
            Options { storage_root: fixture.root.clone(), queue_capacity: 1, artifact_ttl: 60 },
            Arc::clone(host),
        )
    };
    // Broken jobs, which go once every job is judged.
    let broken = [7, 8, 9].map(|number| fixture.root.join(id(number)));
    for directory in &broken {
        fs::create_dir(directory).unwrap();
        fs::write(directory.join("job.json"), b"{}").unwrap();
    }
    let host = Fake::new();
    host.duration_fails.store(true, Ordering::SeqCst);
    let error = restart(&host).err().unwrap();
    assert_eq!(error, "cannot check the stored video jobs: the video provider failed");
    for number in 1..=3 {
        assert!(fixture.root.join(id(number)).join("job.json").exists(), "job {number}");
    }
    for directory in &broken {
        assert!(directory.exists(), "{}", directory.display());
    }
    host.duration_fails.store(false, Ordering::SeqCst);
    let restarted = restart(&host).unwrap();
    for number in 1..=3 {
        assert_eq!(restarted.get(id(number).as_bytes()).unwrap().status, Status::Completed);
    }
    for directory in &broken {
        assert!(!directory.exists(), "{}", directory.display());
    }
    // A duration the provider cannot judge at admission admits nothing.
    host.duration_fails.store(true, Ordering::SeqCst);
    let payload = Payload { released: Arc::clone(&fixture.released) };
    let request =
        Request { output: video(), frames: (&[], &[]), references: &[], accepted: true, payload };
    assert_eq!(restarted.create(request).unwrap_err().kind, Refusal::Internal);
}

#[test]
fn the_worker_finishes_on_system_time_when_the_clock_fails() {
    let fixture = Fixture::new("worker-clock", 1);
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(1);
    fixture.host.now.store(0, Ordering::SeqCst);
    fixture.host.release(Outcome::Succeed);
    let job = fixture.root.join(id(1)).join("job.json");
    let deadline = Instant::now() + Duration::from_secs(10);
    while !fs::read_to_string(&job).unwrap_or_default().contains("\"completed\"") {
        assert!(Instant::now() < deadline, "the job does not finish");
        std::thread::sleep(Duration::from_millis(2));
    }
    fixture.host.now.store(1_700_000_000, Ordering::SeqCst);
    let finished = fixture.service().get(id(1).as_bytes()).unwrap();
    let system =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
            as i64;
    assert_eq!(finished.status, Status::Completed);
    assert!((system - finished.completed_at).abs() < 60, "{}", finished.completed_at);
}

// A panic on the worker fails the job it ran and the worker goes on: otherwise
// the job stays in progress and the queue stuck.
#[test]
fn a_panic_fails_the_running_job_and_the_worker_goes_on() {
    let fixture = Fixture::new("panic", 1);
    let host = &fixture.host;
    host.generation_panics.store(true, Ordering::SeqCst);
    fixture.create(video()).unwrap();
    host.wait_calls(1);
    fixture.create(video()).unwrap();
    host.release(Outcome::Succeed);
    // The next job runs. By then the failed one is persisted, its prompt
    // wiped and its output gone.
    host.wait_calls(2);
    let failed = fixture.service().get(id(1).as_bytes()).unwrap();
    assert_eq!(
        (failed.status, &*failed.error_code, failed.progress),
        (Status::Failed, "generation_failed", 45)
    );
    assert_eq!(failed.expires_at, failed.completed_at + 60);
    assert_eq!(fixture.released.load(Ordering::SeqCst), 1);
    assert_eq!(fixture.service().counts(), (0, 1));
    let stored = |number| fs::read_to_string(fixture.root.join(id(number)).join("job.json"));
    assert!(!fixture.root.join(id(1)).join("output.mp4").exists());
    assert!(stored(1).unwrap().contains("\"status\":\"failed\""));
    assert!(host.logs.lock().unwrap().contains(&format!("job={} event=worker_panicked", id(1))));

    // Finishing a job can panic too, after its output is in place.
    fixture.create(video()).unwrap();
    host.generation_panics.store(false, Ordering::SeqCst);
    host.worker_clock_panics.store(true, Ordering::SeqCst);
    host.release(Outcome::Succeed);
    host.wait_calls(3);
    let failed = fixture.service().get(id(2).as_bytes()).unwrap();
    assert_eq!((failed.status, &*failed.error_code), (Status::Failed, "generation_failed"));
    assert!(!fixture.root.join(id(2)).join("output.mp4").exists());
    assert!(stored(2).unwrap().contains("\"status\":\"failed\""));

    host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&id(3)).status, Status::Completed);
    assert_eq!(fixture.service().counts(), (0, 0));
}

#[test]
fn a_job_deleted_before_its_generation_panics_leaves_nothing() {
    let fixture = Fixture::new("panic-deleted", 1);
    fixture.host.generation_panics.store(true, Ordering::SeqCst);
    fixture.create_with(video(), b"first image").unwrap();
    fixture.host.wait_calls(1);
    fixture.service().delete(id(1).as_bytes()).unwrap();
    // The worker starts the next job once it is done with the deleted one.
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(2);
    assert!(!fixture.root.join(id(1)).exists());
    assert_eq!(fixture.service().get(id(1).as_bytes()).unwrap_err().kind, Refusal::NotFound);
    assert_eq!(fixture.released.load(Ordering::SeqCst), 1);
    fixture.service().delete(id(2).as_bytes()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while fixture.service().counts() != (0, 0) {
        assert!(Instant::now() < deadline, "the deleted job still counts");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_panic_after_a_job_ended_changes_nothing() {
    let fixture = Fixture::new("panic-ended", 1);
    fixture.host.finished_log_panics.store(true, Ordering::SeqCst);
    fixture.create(video()).unwrap();
    fixture.host.release(Outcome::Succeed);
    assert_eq!(fixture.finish(&id(1)).status, Status::Completed);
    // The worker starts the next job once it is done with the first.
    fixture.create(video()).unwrap();
    fixture.host.wait_calls(2);
    let ended = fixture.service().get(id(1).as_bytes()).unwrap();
    assert_eq!((ended.status, ended.progress), (Status::Completed, 100));
    assert_eq!(fixture.service().content(id(1).as_bytes()).unwrap().bytes, 3);
}
