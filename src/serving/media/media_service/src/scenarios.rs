//! Fixed scenarios through the job store, the jobs and the FFmpeg calls, with
//! runners, a codec and programs made up here. The text they print is compared
//! with `media_jobs.golden`, which was recorded from the C++ service that this
//! crate replaced. The runners themselves and the processes stay in C++:
//! `tests/serving/media/media_scenario_test.cpp` covers those.

use super::{
    JobTask, LIMITS, ModelLock, Payload, Refused, Waiting, lock, random_suffix, refused, text,
};
use crate::audio::{AudioJob, AudioResult, AudioRunner, run_audio};
use crate::ffmpeg::{self, Programs};
use crate::frames::{
    Frame, FrameBounds, FrameRunner, Scheduled, TargetRate, run_interpolate, run_upscale,
    upscale_image,
};
use crate::jobs::{self, NewJob, Refusal, Running, Store};
use crate::number::general;
use crate::object::{ObjectResult, ObjectRunner, run_object};
use crate::wav::{self, Samples};
use crate::work::{Codec, DecodeOptions, INPUT_VIDEO, Limits, Member, Stop, Task, VideoInfo, fail};
use gufo_crypto::sha256::Sha256;
use gufo_json::{Numbers, Object, Value, dump};
use std::cell::{Cell, RefCell};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

const LIMIT: Duration = Duration::from_secs(20);

/// What a scenario printed.
type Log = Arc<Mutex<String>>;

macro_rules! say {
    ($log:expr, $($text:tt)*) => {
        writeln!(lock(&$log), $($text)*).unwrap()
    };
}

/// A directory of its own, removed when dropped.
struct Base(PathBuf);

impl Base {
    fn new(name: &str) -> Self {
        let name = format!("gufo-media-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Base {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Compares what a scenario printed with its section of the golden file.
fn compare(section: &str, log: &Log) {
    let golden = include_str!("../../../../../tests/serving/media/media_jobs.golden");
    let start = format!("=== {section} ===\n");
    let expected = golden.split_once(&start).expect(section).1;
    let expected = expected.split("\n=== ").next().unwrap().trim_end();
    // What a runner finds in its output is C++, and in the C++ test.
    let expected = expected.replace(" output=0:0", "").replace(" output=0", "");
    let got = lock(log);
    for (line, (got, expected)) in got.lines().zip(expected.lines()).enumerate() {
        assert_eq!(got, expected, "line {} of {section}", line + 1);
    }
    assert_eq!(got.lines().count(), expected.lines().count(), "lines of {section}");
}

fn name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// The names in `directory`, sorted, each after a space.
fn list(directory: &Path) -> String {
    let Ok(entries) = fs::read_dir(directory) else { return " (gone)".to_owned() };
    let mut names: Vec<_> = entries.map(|entry| name(&entry.unwrap().path())).collect();
    names.sort();
    names.iter().map(|name| format!(" {name}")).collect()
}

fn hash(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(bytes).unwrap();
    hex(&hash.finish().unwrap()[..8])
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn utf8(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn json(object: Object) -> String {
    dump(&Value::Object(object), Numbers::Canonical).unwrap()
}

fn raised(reason: &str) -> Stop {
    Stop::Raised { reason: reason.into(), is_invalid: false }
}

type Body = Box<dyn FnOnce(&JobTask<'_>) -> Result<(), Stop> + Send>;

/// The job of a test: `payload` keeps its public fields.
struct Planned {
    body: Mutex<Option<Body>>,
    payload: Payload,
}

/// Runs the bodies as the service's worker runs its work.
struct Host {
    /// The system's clock when unset.
    now: Option<Arc<AtomicI64>>,
    lines: Log,
}

impl jobs::Host for Host {
    type Payload = Planned;
    fn now(&self) -> i64 {
        self.now.as_ref().map_or_else(
            || {
                let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap();
                i64::try_from(now.as_secs()).unwrap()
            },
            |now| now.load(Ordering::Relaxed),
        )
    }
    fn run(&self, planned: &Planned, running: &Running<'_>) -> Result<(), Vec<u8>> {
        let body = lock(&planned.body).take().unwrap();
        body(&JobTask { running, payload: &planned.payload }).map_err(Stop::into_reason)
    }
    fn log(&self, warning: bool, line: &[u8]) {
        assert!(!warning);
        say!(self.lines, "  | [INFO] [media] {}", utf8(line));
    }
}

struct Jobs {
    store: Store<Host>,
    root: PathBuf,
    now: Arc<AtomicI64>,
    lines: Log,
    made: Cell<u32>,
}

type Stage<'a> = &'a dyn Fn(&Path) -> Result<(), Vec<u8>>;

const NO_STAGE: Stage<'static> = &|_| Ok(());

fn nothing(_: &JobTask<'_>) -> Result<(), Stop> {
    Ok(())
}

impl Jobs {
    fn new(root: PathBuf, capacity: usize) -> Self {
        fs::create_dir_all(&root).unwrap();
        // The service locks the root with this file before it makes a store.
        fs::write(root.join(".lock"), "").unwrap();
        let (now, lines) = (Arc::new(AtomicI64::new(1000)), Log::default());
        let host = Host { now: Some(Arc::clone(&now)), lines: Arc::clone(&lines) };
        let store = Store::new(host, root.clone(), capacity, 10).unwrap();
        Self { store, root, now, lines, made: Cell::new(0) }
    }

    /// Creates a job and shows what its creation returned.
    fn create(
        &self,
        id: &str,
        stage: Stage<'_>,
        metadata: Object,
        body: impl FnOnce(&JobTask<'_>) -> Result<(), Stop> + Send + 'static,
    ) -> String {
        let id = format!("job_{id}").into_bytes();
        let created = create(&self.store, &id, b"model", stage, metadata, Box::new(body));
        let shown = |code: &str, id: &[u8], refusal| {
            format!("{code} '{}' no job", utf8(&refused(id, refusal).message))
        };
        match created {
            Ok(created) => created,
            Err(refusal @ Refusal::QueueFull) => shown("queue_full", &id, refusal),
            Err(refusal @ Refusal::Exists) => shown("exists", &id, refusal),
            Err(Refusal::Stage(reason)) => format!("stage_failed '{}' no job", utf8(&reason)),
            Err(Refusal::Io(_)) => "io_error".to_owned(),
            Err(refusal) => panic!("{refusal:?}"),
        }
    }

    fn plain(&self, id: &str) -> String {
        self.create(id, NO_STAGE, Object::new(), nothing)
    }

    /// Creates a job with the next of the store's own IDs.
    fn next(&self, body: impl FnOnce(&JobTask<'_>) -> Result<(), Stop> + Send + 'static) -> String {
        self.made.set(self.made.get() + 1);
        self.create(&format!("made{}", self.made.get()), NO_STAGE, Object::new(), body)
    }

    fn counts(&self) -> String {
        let (queued, running) = self.store.counts();
        format!("queued={queued} running={running}")
    }

    fn get(&self, id: &str) -> String {
        self.store.get(id.as_bytes()).map_or_else(|| "none".to_owned(), |job| show(&job, false))
    }

    fn end(&self, id: &str) -> String {
        end(&self.store, id.as_bytes(), false)
    }

    fn file(&self, id: &str, name: &str) -> String {
        match self.store.file(id.as_bytes(), name.as_bytes()) {
            Ok((path, media_type, bytes)) => {
                let path = path.strip_prefix(&self.root).unwrap().display().to_string();
                format!("ok {} {} {bytes}", path.replace('\\', "/"), utf8(&media_type))
            }
            Err(Refusal::NotFound) => "not_found".to_owned(),
            Err(Refusal::NotReady) => "not_ready".to_owned(),
            Err(Refusal::Io(_)) => "io_error".to_owned(),
            Err(refusal) => panic!("{refusal:?}"),
        }
    }

    fn delete(&self, id: &str) -> u8 {
        // The route looks for the job first.
        let id = id.as_bytes();
        (self.store.get(id).is_some() && self.store.delete(id).is_some()).into()
    }

    fn list(&self, id: &str) -> String {
        list(&self.root.join(id))
    }
}

fn create(
    store: &Store<Host>,
    id: &[u8],
    model: &[u8],
    stage: Stage<'_>,
    metadata: Object,
    body: Body,
) -> Result<String, Refusal> {
    let payload = Payload { work: Mutex::new(None), metadata: Mutex::new(metadata) };
    let job = NewJob {
        id: id.to_vec(),
        kind: b"object".to_vec(),
        model: model.to_vec(),
        payload: Planned { body: Mutex::new(Some(body)), payload },
    };
    store.create(job, stage, |job| {
        let metadata = json(job.payload.payload.metadata());
        format!("ok '' {} created={} metadata={metadata}", utf8(&job.id), job.created_at)
    })
}

/// `real_clock` hides the times and keeps the TTL.
fn show(job: &jobs::Job<Planned>, real_clock: bool) -> String {
    let record = job.record();
    let mut out = format!(
        "{} model={} {} phase='{}' {}/{}",
        utf8(&job.id),
        utf8(&job.model),
        utf8(record.status.name()),
        utf8(&record.phase),
        record.completed,
        record.total
    );
    let (created, completed, expires) = (job.created_at, record.completed_at, record.expires_at);
    if real_clock {
        let (is_created, is_completed) = (u8::from(created > 0), u8::from(completed >= created));
        let ttl = expires - completed;
        write!(out, " created={is_created} completed={is_completed} ttl={ttl}").unwrap();
    } else {
        write!(out, " created={created} completed={completed} expires={expires}").unwrap();
    }
    // Without a code the reply has no error.
    if !record.error_code.is_empty() {
        let (code, message) = (utf8(&record.error_code), utf8(&record.error_message));
        write!(out, " error={code} '{message}'").unwrap();
    }
    let files: String = record.files.keys().map(|name| format!(" {}", utf8(name))).collect();
    let metadata = json(job.payload.payload.metadata());
    out + &format!(" metadata={metadata} files=[{files} ]")
}

/// The job once it ended. Its log line is written by then: the last look takes
/// the store's lock, which the worker holds until it logged.
fn end(store: &Store<Host>, id: &[u8], real_clock: bool) -> String {
    let job = store.wait(id, LIMIT, || false).expect("a job");
    assert!(job.record().status.is_terminal());
    show(&store.get(id).unwrap(), real_clock)
}

/// Holds work until it is opened.
fn gate() -> (impl Fn() + Send, Receiver<()>, Sender<()>) {
    let ((entered, on_enter), (open, on_open)) = (channel(), channel());
    let enter = move || {
        entered.send(()).unwrap();
        on_open.recv_timeout(LIMIT).unwrap();
    };
    (enter, on_enter, open)
}

fn object<const N: usize>(members: [(&str, Value); N]) -> Object {
    let mut object = Object::new();
    for (name, value) in members {
        object.push(name.to_owned(), value).unwrap();
    }
    object
}

#[test]
fn jobs_and_their_failures() {
    let (base, log) = (Base::new("jobs"), Log::default());
    let jobs = Jobs::new(base.0.join("store"), 4);
    let (root, counts) = (list(&jobs.root), jobs.counts());
    say!(log, "ready=1 error='' {counts} root:{root}");
    // What the worker saw; printed once the job ended.
    let (notes, now, root) = (Log::default(), Arc::clone(&jobs.now), jobs.root.clone());
    let seen = Arc::clone(&notes);
    let metadata = object([("seed", super::number(1.0)), ("name", text(b"a"))]);
    lock(&log).push_str("create: ");
    let stage = |directory: &Path| {
        fs::write(directory.join("input"), "staged").unwrap();
        say!(log, "stage: files:{} {}", list(directory), jobs.counts());
        Ok(())
    };
    let created = jobs.create("one", &stage, metadata, move |task| {
        let directory = task.directory();
        let within = directory.strip_prefix(root).unwrap().display();
        let (cancelled, files) = (u8::from(task.cancelled()), list(directory));
        say!(seen, "work: in {within} cancelled={cancelled} files:{files} error=''");
        now.store(1005, Ordering::Relaxed);
        say!(seen, "progress={}", u8::from(task.progress("step", 1, 4)));
        fs::write(directory.join("content"), "the content").unwrap();
        fs::write(directory.join("unpublished"), "x").unwrap();
        fs::create_dir_all(directory.join("scratch/deep")).unwrap();
        fs::write(directory.join("scratch/deep/file"), "x").unwrap();
        let added = Member::Json(Value::Array(Vec::new()));
        task.set_metadata(&[("seed", Member::Number(2.0)), ("added", added)]);
        task.publish("content", "text/first");
        task.publish("content", "text/plain");
        task.publish("absent", "text/none");
        task.set_error_code("unused");
        Ok(())
    });
    say!(log, "{created}");
    let ended = jobs.end("job_one");
    lock(&log).push_str(&lock(&notes));
    say!(log, "end: {ended}\nkept:{}", jobs.list("job_one"));
    for name in ["content", "absent", "unpublished", ""] {
        say!(log, "file '{name}': {}", jobs.file("job_one", name));
    }
    say!(log, "file of no job: {}", jobs.file("job_two", "content"));
    say!(log, "the same ID: {}", jobs.plain("one"));

    // The work goes once it returned: it can hold a decoded upload.
    let held = Arc::new(1);
    let input = Arc::downgrade(&held);
    jobs.create("held", NO_STAGE, Object::new(), move |_| {
        assert_eq!(*held, 1);
        Ok(())
    });
    jobs.end("job_held");
    say!(log, "its input is freed: {}", u8::from(input.upgrade().is_none()));
    assert_eq!(jobs.delete("job_held"), 1);

    // Failures.
    let created = jobs.next(|task| {
        task.publish("content", "text/plain");
        fs::write(task.file("content"), "partial").unwrap();
        fail("the reason")
    });
    say!(log, "metadata that is no object: {created}");
    say!(log, "failed: {}\nkept:{}", jobs.end("job_made1"), jobs.list("job_made1"));
    say!(log, "file: {}", jobs.file("job_made1", "content"));
    let fails = |name: &str, code: &'static [&'static str], stop: Stop| {
        jobs.next(move |task| {
            code.iter().for_each(|code| task.set_error_code(code));
            Err(stop)
        });
        say!(log, "{name}: {}", jobs.end(&format!("job_made{}", jobs.made.get())));
    };
    fails("no reason", &[], Stop::Failed(Vec::new()));
    fails("a code", &["first", "invalid_input"], Stop::Failed(b"bad video".to_vec()));
    fails("an empty code", &[""], Stop::Failed(Vec::new()));
    fails("throws", &[], raised("thrown"));
    fails("throws nothing known", &[], raised("unknown failure"));
    fails("throws an empty message", &[], raised(""));
    let refuse = |directory: &Path| {
        fs::write(directory.join("input"), "x").unwrap();
        Err(b"no space".to_vec())
    };
    say!(log, "refused stage: {}", jobs.create("stage", &refuse, Object::new(), nothing));
    say!(log, "its directory:{}", jobs.list("job_stage"));
    let threw = |_: &Path| Err(b"stage threw".to_vec());
    say!(log, "stage that throws: {}", jobs.create("stage", &threw, Object::new(), nothing));
    say!(log, "after both: {}", jobs.counts());
    fs::create_dir(jobs.root.join("job_foreign")).unwrap();
    say!(log, "a directory of the same name: {}", jobs.plain("foreign"));
    say!(log, "an ID below no directory: {}", u8::from(jobs.plain("missing/below") == "io_error"));
    let (root, lines) = (jobs.root.clone(), Arc::clone(&jobs.lines));
    drop(jobs);
    lock(&log).push_str(&lock(&lines));
    say!(log, "after the store:{}", list(&root));
    compare("jobs", &log);
}

#[test]
fn queue_and_cancellation() {
    let (base, log) = (Base::new("queue"), Log::default());
    let jobs = Jobs::new(base.0.join("queue"), 2);
    let (enter, entered, open) = gate();
    let notes = Log::default();
    let seen = Arc::clone(&notes);
    jobs.create("a", NO_STAGE, Object::new(), move |task| {
        task.progress("half", 1, 2);
        fs::write(task.file("content"), "x").unwrap();
        task.publish("content", "text/plain");
        enter();
        let (cancelled, progress) = (task.cancelled(), task.progress("late", 2, 2));
        let files = list(task.directory());
        let (cancelled, progress) = (u8::from(cancelled), u8::from(progress));
        say!(seen, "running job: cancelled={cancelled} progress={progress} directory:{files}");
        Ok(())
    });
    entered.recv_timeout(LIMIT).unwrap();
    say!(log, "running: {}\n{}", jobs.get("job_a"), jobs.counts());
    say!(log, "file of a running job: {}", jobs.file("job_a", "content"));
    say!(log, "b: {}", jobs.plain("b"));
    say!(log, "c: {}", jobs.plain("c"));
    say!(log, "file of a queued job: {}", jobs.file("job_b", "content"));
    let staged = Cell::new(0);
    let count = |_: &Path| {
        staged.set(staged.get() + 1);
        Ok(())
    };
    let refused = jobs.create("d", &count, Object::new(), nothing);
    say!(log, "d: {refused} staged={} directory:{}", staged.get(), jobs.list("job_d"));
    // An ID the store holds is reported only when the queue has room.
    say!(log, "b again: {}", jobs.plain("b"));
    let deleted = jobs.delete("job_b");
    say!(log, "delete b: {deleted} {} directory:{}", jobs.counts(), jobs.list("job_b"));
    say!(log, "delete b again: {}", jobs.delete("job_b"));
    // The queue filled while the input was staged.
    let fill = |_: &Path| {
        say!(log, "filled while staging: b with room: {}", jobs.plain("b"));
        Ok(())
    };
    let refused = jobs.create("e", &fill, Object::new(), nothing);
    say!(log, "{refused} directory:{}", jobs.list("job_e"));

    // The running job goes from the list now and from the disk later.
    let deleted = jobs.delete("job_a");
    say!(log, "delete a: {deleted} {} directory:{}", jobs.counts(), jobs.list("job_a"));
    say!(log, "get a: {}", jobs.get("job_a"));
    let refused = jobs.plain("a");
    say!(log, "a while its files remain: {}", refused.split(' ').next().unwrap());
    open.send(()).unwrap();
    let ended = jobs.end("job_c");
    let notes = lock(&notes).clone();
    say!(log, "{notes}c: {ended}");
    say!(log, "b: {}", jobs.end("job_b"));
    let saw = u8::from(notes.contains("cancelled=1"));
    say!(log, "saw the cancellation={saw} a:{} {}", jobs.list("job_a"), jobs.counts());
    // A deleted job's ID is free once its files are gone.
    say!(log, "a: {}", jobs.plain("a"));
    say!(log, "a: {}", jobs.end("job_a"));
    lock(&log).push_str(&lock(&jobs.lines));
    compare("queue and cancellation", &log);
}

#[test]
fn expiry() {
    let (base, log) = (Base::new("expiry"), Log::default());
    let jobs = Jobs::new(base.0.join("expiry"), 4);
    for id in ["a", "b", "c", "d", "e"] {
        jobs.create(id, NO_STAGE, Object::new(), |task| {
            fs::write(task.file("content"), "x").unwrap();
            task.publish("content", "text/plain");
            Ok(())
        });
        jobs.end(&format!("job_{id}"));
        jobs.now.fetch_add(1, Ordering::Relaxed);
    }
    let at = |now| jobs.now.store(now, Ordering::Relaxed);
    // Their times are 1000 to 1004, the TTL 10 s. Every request sweeps.
    at(1009);
    say!(log, "before: {}", jobs.get("job_a"));
    at(1010);
    let got = jobs.get("job_a");
    say!(log, "get at the expiry: {got}{}", jobs.list("job_a"));
    at(1011);
    let got = jobs.file("job_b", "content");
    say!(log, "file at the expiry: {got}{}", jobs.list("job_b"));
    at(1012);
    say!(log, "create on an expired ID: {}", jobs.plain("c"));
    say!(log, "the new c: {}", jobs.end("job_c"));
    at(1014);
    let deleted = jobs.delete("job_e");
    say!(log, "delete at the expiry: {deleted}{}", jobs.list("job_e"));
    compare("expiry", &log);
}

#[test]
fn shutdown() {
    let (base, log) = (Base::new("shutdown"), Log::default());
    let root = base.0.join("shutdown");
    let jobs = Jobs::new(root.clone(), 4);
    let (enter, entered, open) = gate();
    jobs.create("running", NO_STAGE, Object::new(), move |task| {
        enter();
        while task.progress("poll", 0, 0) {
            std::thread::yield_now();
        }
        fs::write(task.file("partial"), "x").unwrap();
        fail("stopped by the server")
    });
    entered.recv_timeout(LIMIT).unwrap();
    let held = Arc::new(());
    let (released, ran) = (Arc::downgrade(&held), Arc::clone(&log));
    jobs.create("queued", NO_STAGE, Object::new(), move |_| {
        let _held = held;
        say!(ran, "a queued job ran");
        Ok(())
    });
    let is_released = || u8::from(released.upgrade().is_none());
    say!(log, "before: {} released={}", jobs.counts(), is_released());
    open.send(()).unwrap();
    let lines = Arc::clone(&jobs.lines);
    drop(jobs);
    say!(log, "released={} root:{}", is_released(), list(&root));
    say!(log, "running:{}", list(&root.join("job_running")));
    say!(log, "queued:{}", list(&root.join("job_queued")));
    lock(&log).push_str(&lock(&lines));

    // The next store removes what a store marked, and nothing else.
    fs::create_dir(root.join("job_foreign")).unwrap();
    fs::write(root.join("job_foreign/file"), "x").unwrap();
    fs::write(root.join("file"), "x").unwrap();
    fs::create_dir_all(root.join("job_marker_directory/.gufo-media-job")).unwrap();
    fs::write(root.join("job_marker_directory/.gufo-media-job/x"), "x").unwrap();
    let jobs = Jobs::new(root, 4);
    say!(log, "the next store:{}", list(&jobs.root));
    compare("shutdown", &log);
}

#[test]
fn random_ids() {
    let (base, log) = (Base::new("random"), Log::default());
    let host = Host { now: None, lines: Log::default() };
    let store = Store::new(host, base.0.clone(), 4, 3600).unwrap();
    let mut ids = Vec::new();
    for _ in 0..3 {
        let id = [b"audio_", &random_suffix()[..]].concat();
        create(&store, &id, b"m", NO_STAGE, Object::new(), Box::new(nothing)).unwrap();
        let digits = id.strip_prefix(b"audio_").unwrap();
        let is_hex = digits.iter().all(|digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f'));
        write!(lock(&log), "{}", u8::from(digits.len() == 24 && is_hex)).unwrap();
        end(&store, &id, true);
        ids.push(id);
    }
    let distinct = ids[0] != ids[1] && ids[0] != ids[2] && ids[1] != ids[2];
    let shown = end(&store, &ids[0], true);
    say!(log, " distinct={} {}", u8::from(distinct), &shown[30..]);
    compare("random IDs", &log);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn wav_files() {
    let log = Log::default();
    let encoded = |data: &[f32], sample_rate, channels, float32| {
        let mut out = Vec::new();
        let samples = Samples { data, sample_rate, channels };
        // A failed encoding leaves nothing.
        wav::write(&mut out, &samples, float32).map_or_else(|_| Vec::new(), |()| out)
    };
    let wav = |name: &str, sample_rate, channels, samples: &[f32]| {
        let shown = [false, true].map(|float32| {
            let bytes = encoded(samples, sample_rate, channels, float32);
            format!(" {} {}", bytes.len(), hex(&bytes[..bytes.len().min(80)]))
        });
        say!(log, "{name}:{}", shown.concat());
    };
    let small = 1.0 / 65534.0;
    let samples = [0.0, -0.0, 1.0, -1.0, 1.5, -7.0, 0.5, -0.5, small, -small, 0.1, 1e-40];
    wav("mono", 48000, 1, &samples);
    wav("stereo", 44100, 2, &samples);
    wav("eight channels", 192_000, 8, &[0.25; 8]);
    wav("empty", 48000, 2, &[]);
    wav("no channels", 48000, 0, &samples);
    wav("nine channels", 48000, 9, &[0.0; 9]);
    wav("no rate", 0, 1, &samples);
    wav("half a frame", 48000, 2, &[0.0; 3]);
    wav("not a number", 48000, 1, &[0.0, f32::NAN]);
    wav("infinite", 48000, 1, &[f32::INFINITY]);
    // Rounding over the whole range, away from zero at halves.
    let ramp: Vec<f32> = (-70000..=70000).map(|i| i as f32 / 65534.0).collect();
    for float32 in [false, true] {
        say!(log, "ramp: {}", hash(&encoded(&ramp, 16000, 1, float32)));
    }
    compare("WAV", &log);
}

/// A codec that writes the frames it is given and records every call.
struct FakeCodec {
    log: Log,
    limits: Limits,
    info: VideoInfo,
    /// Values of the decoded frames; fewer than in `info` end early.
    frames: Vec<u8>,
    fault: &'static str,
}

const INFO: VideoInfo = VideoInfo { width: 2, height: 1, fps: 10.0, frames: 3, has_audio: true };

impl FakeCodec {
    fn new(log: &Log) -> Self {
        let frames = vec![10, 20, 30];
        Self { log: Arc::clone(log), limits: LIMITS, info: INFO, frames, fault: "" }
    }
}

fn pixels(width: i32, height: i32) -> usize {
    usize::try_from(width * height).unwrap()
}

impl Codec for FakeCodec {
    fn limits(&self) -> Limits {
        self.limits
    }
    fn decode(&self, input: &Path, options: &DecodeOptions, raw: &Path) -> Result<VideoInfo, Stop> {
        let DecodeOptions { fps, max_width, max_height, limits } = options;
        let Limits { max_frames, max_frame_pixels, max_total_pixels } = limits;
        say!(
            self.log,
            "  decode {} -> {} fps={} max={max_width}x{max_height} \
             limits={max_frames},{max_frame_pixels},{max_total_pixels}",
            name(input),
            name(raw),
            general(*fps)
        );
        match self.fault {
            "decode" => return fail("not a video"),
            "decode throws" => return Err(raised("the codec threw")),
            _ => {}
        }
        let bytes = pixels(self.info.width, self.info.height) * 4;
        let frames: Vec<_> = self.frames.iter().flat_map(|&value| vec![value; bytes]).collect();
        fs::write(raw, frames).unwrap();
        Ok(self.info)
    }
    fn encode(
        &self,
        raw: &Path,
        (width, height): (i32, i32),
        fps: f64,
        audio_source: Option<&Path>,
        output: &Path,
    ) -> Result<(), Stop> {
        let bytes = fs::read(raw).unwrap();
        let frames = bytes.chunks_exact(pixels(width, height) * 4);
        let frames: String = frames.map(|frame| format!(" {}", frame[0])).collect();
        say!(
            self.log,
            "  encode {} {width}x{height} fps={} audio='{}' -> {} frames:{frames} of {} files:{}",
            name(raw),
            general(fps),
            audio_source.map(name).unwrap_or_default(),
            name(output),
            bytes.len(),
            list(output.parent().unwrap())
        );
        if self.fault == "encode" {
            return fail("ffmpeg exited with status 1");
        }
        fs::write(output, format!("MP4 {}", hash(&bytes))).unwrap();
        Ok(())
    }
    fn replace_audio(&self, video: &Path, wav: &Path, output: &Path) -> Result<(), Stop> {
        let bytes = fs::metadata(wav).unwrap().len();
        let (video, wav, to) = (name(video), name(wav), name(output));
        say!(self.log, "  replace audio of {video} by {wav} {bytes} -> {to}");
        if self.fault == "encode" {
            return fail("ffmpeg exited with status 1");
        }
        fs::write(output, "MP4 with audio").unwrap();
        Ok(())
    }
}

/// A store whose jobs run on the runners below, one after the other.
struct Runs {
    log: Log,
    store: Store<Host>,
    turn: Arc<ModelLock>,
    model: &'static str,
    number: Cell<u32>,
    _base: Base,
}

impl Runs {
    fn new(section: &str, model: &'static str) -> Self {
        let base = Base::new(section);
        let host = Host { now: None, lines: Log::default() };
        let store = Store::new(host, base.0.clone(), 4, 60).unwrap();
        let (log, turn) = (Log::default(), Arc::default());
        Self { log, store, turn, model, number: Cell::new(0), _base: base }
    }

    fn start(&self, has_video: bool, body: Body) -> Vec<u8> {
        self.number.set(self.number.get() + 1);
        let id = format!("job_{}", self.number.get()).into_bytes();
        let stage = |directory: &Path| {
            if has_video {
                fs::write(directory.join(INPUT_VIDEO), "upload").unwrap();
            }
            Ok(())
        };
        create(&self.store, &id, self.model.as_bytes(), &stage, Object::new(), body).unwrap();
        id
    }

    /// Creates the job, waits for it and records it with what it left.
    fn run(&self, name: &str, has_video: bool, body: Body) {
        say!(self.log, "{name}:");
        let id = self.start(has_video, body);
        let shown = end(&self.store, &id, true);
        say!(self.log, "  {}", shown.split_once(' ').unwrap().1);
        let files = self.store.get(&id).unwrap().record().files.clone();
        for file in files.keys() {
            let (path, media_type, count) = self.store.file(&id, file).unwrap();
            let bytes = fs::read(path).unwrap();
            let content = if bytes.len() < 60 && !bytes.starts_with(b"RIFF") {
                let shown = |byte: &u8| if (b' '..=b'~').contains(byte) { *byte } else { b'.' };
                utf8(&bytes.iter().map(shown).collect::<Vec<_>>())
            } else {
                hash(&bytes)
            };
            say!(self.log, "  {}: {} {count} {content}", utf8(file), utf8(&media_type));
        }
    }
}

/// What an audio runner of a test answers.
#[derive(Clone)]
struct Song {
    samples: Vec<f32>,
    sample_rate: u32,
    channels: u32,
    score: &'static str,
    truncated: bool,
    seed: Option<u64>,
    telemetry: &'static str,
    /// Instead of an answer.
    stop: Option<Stop>,
}

struct FakeAudio<'a> {
    log: Log,
    task: &'a JobTask<'a>,
    song: Song,
    seconds: f64,
    plan_only: bool,
    refuses: bool,
    size: (i32, i32),
    frames: Vec<Vec<u8>>,
    fps: Option<f64>,
}

impl AudioRunner for FakeAudio<'_> {
    fn add_frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        self.size = (width, height);
        self.frames.push(vec![0; pixels(width, height) * 4]);
        Ok(self.frames.last_mut().unwrap())
    }
    fn end_video(&mut self, fps: f64, frames: usize) -> Result<(), Stop> {
        self.frames.truncate(frames);
        self.fps = Some(fps);
        Ok(())
    }
    fn set_duration(&mut self, seconds: f64) -> Result<(), Stop> {
        if seconds > 30.0 {
            return fail("duration must be at most 30.000000 seconds");
        }
        self.seconds = seconds;
        if self.refuses {
            let frames = self.frames.len();
            say!(self.log, "  validate duration={} frames={frames}", general(seconds));
            return fail("not this one");
        }
        Ok(())
    }
    fn generate(&mut self) -> Result<AudioResult<'_>, Stop> {
        let mut line = format!(
            "  generate kind=0 prompt='a song' duration={} plan={}",
            general(self.seconds),
            u8::from(self.plan_only)
        );
        if let Some(fps) = self.fps {
            write!(line, " video={}fps", general(fps)).unwrap();
            for frame in &self.frames {
                write!(line, " {}x{}:{}", self.size.0, self.size.1, hash(frame)).unwrap();
            }
        }
        say!(self.log, "{line}");
        if let Some(stop) = &self.song.stop {
            return Err(stop.clone());
        }
        let progress = u8::from(self.task.progress("sing", 3, 4));
        say!(self.log, "  progress={progress} cancelled={}", u8::from(self.task.cancelled()));
        let Song { samples, sample_rate, channels, score, truncated, seed, telemetry, .. } =
            &self.song;
        Ok(AudioResult {
            samples: Samples { data: samples, sample_rate: *sample_rate, channels: *channels },
            score: score.as_bytes(),
            score_format: if score.is_empty() { b"" } else { b"abc" },
            truncated: *truncated,
            seed: *seed,
            telemetry: telemetry.as_bytes(),
        })
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn audio_jobs() {
    let runs = Runs::new("audio", "fake-audio");
    let song = Song {
        samples: vec![0.25; 3000],
        sample_rate: 1000,
        channels: 2,
        score: "",
        truncated: false,
        seed: None,
        telemetry: "",
        stop: None,
    };
    let plain = AudioJob {
        video_input: false,
        fps: 4.0,
        max_width: 64,
        max_height: 32,
        duration_from_video: false,
        plan_only: false,
        mp4: false,
        float32: false,
        sample_rate: 1000,
        channels: 2,
    };
    let codec = RefCell::new(FakeCodec::new(&runs.log));
    let refuses = Cell::new(false);
    let run = |name: &str, seconds: f64, job: AudioJob, song: Song| {
        let (log, turn, refuses) = (Arc::clone(&runs.log), Arc::clone(&runs.turn), refuses.get());
        let codec = FakeCodec {
            log: Arc::clone(&log),
            frames: codec.borrow().frames.clone(),
            ..*codec.borrow()
        };
        let has_video = job.video_input;
        let body = move |task: &JobTask<'_>| {
            let (size, frames, plan_only) = ((0, 0), Vec::new(), job.plan_only);
            let mut runner =
                FakeAudio { log, task, song, seconds, plan_only, refuses, size, frames, fps: None };
            run_audio(task, &codec, &mut runner, &Waiting { model: &turn, cancelled: None }, &job)
        };
        runs.run(name, has_video, Box::new(body));
    };
    let with = |name: &str, change: &dyn Fn(&mut AudioJob, &mut Song)| {
        let (mut job, mut song) = (AudioJob { ..plain }, song.clone());
        change(&mut job, &mut song);
        run(name, 1.5, job, song);
    };
    with("wav", &|_, _| {});
    with("float wav", &|job, _| job.float32 = true);
    with("score, seed and telemetry", &|_, song| {
        song.score = "X:1\nK:C\n";
        song.truncated = true;
        song.seed = Some(u64::MAX);
        song.telemetry = r#"{"b":1,"a":{"x":[1.5,null]},"b":2}"#;
    });
    with("telemetry that is no object", &|_, song| song.telemetry = "[1]");
    with("broken telemetry", &|_, song| song.telemetry = r#"{"a":"#);
    with("rate and channels of the runner", &|_, song| {
        (song.sample_rate, song.channels, song.seed) = (0, 0, Some(7));
    });
    with("another rate", &|_, song| song.sample_rate = 48000);
    with("plan only", &|job, song| {
        job.plan_only = true;
        song.score = "X:1\n";
        song.seed = Some(5);
        song.telemetry = r#"{"steps":3}"#;
    });
    with("plan only without a score", &|job, _| job.plan_only = true);
    with("no samples", &|_, song| song.samples.clear());
    with("half a frame", &|_, song| song.samples.truncate(2_999));
    with("other channels", &|_, song| song.channels = 1);
    with("a rate too high", &|_, song| song.sample_rate = 192_001);
    with("not a number", &|_, song| {
        song.score = "kept?";
        song.samples[7] = f32::NAN;
    });

    let video = |job: &mut AudioJob, _: &mut Song| {
        (job.video_input, job.duration_from_video) = (true, true);
    };
    let mp4 = |job: &mut AudioJob, song: &mut Song| {
        video(job, song);
        job.mp4 = true;
    };
    with("video", &video);
    run("video with a duration", 2.0, AudioJob { video_input: true, ..plain }, song.clone());
    with("mp4", &mp4);
    codec.borrow_mut().fault = "encode";
    with("a failed encode", &|job, song| {
        mp4(job, song);
        song.score = "X:1\n";
    });
    codec.borrow_mut().fault = "decode";
    with("a failed decode", &video);
    codec.borrow_mut().fault = "decode throws";
    with("a decode that throws", &video);
    codec.borrow_mut().fault = "";
    codec.borrow_mut().frames.pop();
    with("a video that ends early", &video);
    codec.borrow_mut().frames.push(30);
    codec.borrow_mut().info.fps = 0.05;
    with("a video too long", &video);
    codec.borrow_mut().info.fps = 10.0;
    refuses.set(true);
    with("a video the runner refuses", &video);
    refuses.set(false);
    with("a failed generation", &|_, song| song.stop = Some(Stop::Failed(b"out of memory".into())));
    with("a failure without a reason", &|_, song| song.stop = Some(Stop::Failed(Vec::new())));
    with("a runner that throws", &|_, song| song.stop = Some(raised("the runner threw")));
    compare("audio jobs", &runs.log);
}

/// Upscales a frame to its value and interpolates between two values.
struct FakeFrames<'a> {
    log: Log,
    cancelled: &'a dyn Fn() -> bool,
    options: &'static str,
    /// What fails, by call, or a wrong answer.
    fault: &'static str,
    on_frame: Option<Box<dyn Fn() + Send>>,
    size: (i32, i32),
    current: Vec<u8>,
    previous: Vec<u8>,
    made: Vec<Vec<u8>>,
}

impl<'a> FakeFrames<'a> {
    fn new(log: &Log, options: &'static str, cancelled: &'a dyn Fn() -> bool) -> Self {
        Self {
            log: Arc::clone(log),
            cancelled,
            options,
            fault: "",
            on_frame: None,
            size: (0, 0),
            current: Vec::new(),
            previous: Vec::new(),
            made: Vec::new(),
        }
    }

    /// Fails as told, else spoils the size as told.
    fn answer(&self, call: &str, size: (i32, i32)) -> Result<(i32, i32), Stop> {
        if let Some(on_frame) = &self.on_frame {
            on_frame();
        }
        match self.fault {
            fault if fault == call => fail("no memory"),
            fault if fault.strip_suffix(" without a reason") == Some(call) => fail(""),
            "size" => Ok((size.0 + 1, size.1)),
            _ => Ok(size),
        }
    }
}

impl FrameRunner for FakeFrames<'_> {
    fn frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        self.size = (width, height);
        self.current.resize(pixels(width, height) * 4, 0);
        Ok(&mut self.current)
    }
    fn advance(&mut self) {
        std::mem::swap(&mut self.current, &mut self.previous);
    }
    fn prepare(&mut self, width: i32, height: i32) -> Result<(), Stop> {
        say!(self.log, "  prepare {width}x{height}{}", self.options);
        match self.fault {
            "prepare" => fail("cannot plan"),
            "prepare without a reason" => fail(""),
            _ => Ok(()),
        }
    }
    fn upscale(&mut self, factor: i32) -> Result<Frame<'_>, Stop> {
        let (value, cancelled) = (self.current[0], u8::from((self.cancelled)()));
        say!(self.log, "  upscale {value} x{factor} cancelled={cancelled}");
        let size = (self.size.0 * factor, self.size.1 * factor);
        let (width, height) = self.answer("upscale", size)?;
        if self.fault == "throw" {
            return Err(raised("the runner threw"));
        }
        let short = usize::from(self.fault == "bytes");
        self.made = vec![vec![value; pixels(width, height) * 4 - short]];
        Ok(Frame { width, height, rgba: &self.made[0] })
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn interpolate(&mut self, times: &[f32]) -> Result<Vec<Frame<'_>>, Stop> {
        let (first, second) = (self.previous[0], self.current[0]);
        let at: String = times.iter().map(|&t| format!(" {}", general(f64::from(t)))).collect();
        say!(self.log, "  interpolate {first}..{second} at{at}");
        let (width, height) = self.answer("interpolate", self.size)?;
        let (from, to) = (f32::from(first), f32::from(second));
        let bytes = self.previous.len() - usize::from(self.fault == "bytes");
        let between = |time: &f32| vec![(from + time * (to - from)).round() as u8; bytes];
        self.made = times.iter().map(between).collect();
        if self.fault == "count" {
            self.made.pop();
        }
        Ok(self.made.iter().map(|rgba| Frame { width, height, rgba }).collect())
    }
    /// As `InterpolationSchedule` of the extension API.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    fn schedule(&mut self, frames: u64, source: f64, target: f64) -> Result<Vec<Scheduled>, Stop> {
        const EPSILON: f64 = 1e-6;
        let (step, last) = (source / target, frames as f64 - 1.0);
        let positions = (0..).map(|k| f64::from(k) * step);
        let entry = |position: f64| {
            let index = (position + EPSILON).floor();
            let time = position - index;
            let is_copy = time < EPSILON || index >= last;
            let time = if is_copy { 0.0 } else { time as f32 };
            Scheduled { index: index.min(last) as usize, time }
        };
        Ok(positions.take_while(|position| *position <= last + EPSILON).map(entry).collect())
    }
}

#[derive(Clone, Copy)]
enum Change {
    Upscale(i32),
    Interpolate(f64, f64),
}

impl Runs {
    fn frames(&self, name: &str, codec: &FakeCodec, fault: &'static str, change: Change) {
        let body = self.frame_work(codec, fault, change, None);
        self.run(name, true, body);
    }

    fn frame_work(
        &self,
        codec: &FakeCodec,
        fault: &'static str,
        change: Change,
        on_frame: Option<Box<dyn Fn() + Send>>,
    ) -> Body {
        let (log, turn) = (Arc::clone(&self.log), Arc::clone(&self.turn));
        let codec = FakeCodec { log: Arc::clone(&log), frames: codec.frames.clone(), ..*codec };
        // The model with limits and the held one take no options.
        let is_full = codec.limits == LIMITS;
        let options = if is_full && on_frame.is_none() { " denoise=3" } else { "" };
        let bounds = if is_full {
            FrameBounds { max_width: 64, max_height: 48, max_times: 2 }
        } else {
            FrameBounds { max_width: 0, max_height: 0, max_times: 0 }
        };
        Box::new(move |task| {
            let cancelled = || task.cancelled();
            let mut runner =
                FakeFrames { fault, on_frame, ..FakeFrames::new(&log, options, &cancelled) };
            let turn = Waiting { model: &turn, cancelled: None };
            match change {
                Change::Upscale(factor) => {
                    run_upscale(task, &codec, &mut runner, &turn, &bounds, factor)
                }
                Change::Interpolate(fps, multiplier) => {
                    let rate = TargetRate { fps, multiplier };
                    run_interpolate(task, &codec, &mut runner, &turn, &bounds, &rate)
                }
            }
        })
    }

    fn image(
        &self,
        fault: &'static str,
        options: &'static str,
        (size, value, factor): ((i32, i32), u8, i32),
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> String {
        let mut runner = FakeFrames { fault, ..FakeFrames::new(&self.log, options, &|| false) };
        runner.frame(size.0, size.1).unwrap().fill(value);
        let turn = Waiting { model: &self.turn, cancelled: Some(cancelled) };
        match upscale_image(&mut runner, &turn, size, factor) {
            Ok(made) => format!("{}x{} {}", made.width, made.height, made.rgba.len()),
            Err(stop) => format!("runtime_error: {}", utf8(&stop.into_reason())),
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn frame_jobs() {
    use Change::{Interpolate, Upscale};
    let runs = Runs::new("frames", "fake-frames");
    let codec = FakeCodec::new(&runs.log);
    let both = |name: &str, codec: &FakeCodec, fault: &'static str| {
        runs.frames(&format!("upscale: {name}"), codec, fault, Upscale(2));
        runs.frames(&format!("interpolate: {name}"), codec, fault, Interpolate(0.0, 2.0));
    };
    let with = |name: &str, change: &dyn Fn(&mut FakeCodec)| {
        let mut codec = FakeCodec::new(&runs.log);
        change(&mut codec);
        both(name, &codec, "");
    };
    runs.frames("upscale", &codec, "", Upscale(2));
    runs.frames("upscale by 4", &codec, "", Upscale(4));
    for (name, fps, multiplier) in [
        ("20 fps", 20.0, 0.0),
        ("25 fps", 25.0, 0.0),
        ("2x", 0.0, 2.0),
        ("4x", 0.0, 4.0),
        ("2.5x", 0.0, 2.5),
        ("the source rate", 10.0, 0.0),
        ("below the source rate", 5.0, 0.0),
        ("neither", 0.0, 0.0),
        ("241 fps", 241.0, 0.0),
        ("240 fps", 240.0, 0.0),
        ("not a number", f64::NAN, 2.0),
    ] {
        runs.frames(name, &codec, "", Interpolate(fps, multiplier));
    }
    with("no audio", &|codec| codec.info.has_audio = false);
    with("a fractional rate", &|codec| codec.info.fps = 30000.0 / 1001.0);
    with("too wide", &|codec| codec.info.width = 65);
    with("too high", &|codec| codec.info.height = 49);
    with("no decoded frames", &|codec| {
        codec.info = VideoInfo { width: 64, height: 48, frames: 3601, ..INFO };
        codec.frames.clear();
    });
    with("frames that end early", &|codec| codec.frames.truncate(2));
    with("one frame", &|codec| codec.info.frames = 1);
    let mut empty = FakeCodec::new(&runs.log);
    empty.info.frames = 0;
    runs.frames("upscale: zero frames", &empty, "", Upscale(2));
    for fault in ["decode", "encode", "decode throws"] {
        with(fault, &|codec| codec.fault = fault);
    }
    for fault in [
        "prepare",
        "prepare without a reason",
        "upscale",
        "upscale without a reason",
        "interpolate",
        "size",
        "bytes",
        "count",
        "throw",
    ] {
        both(fault, &codec, fault);
    }

    // Output limits.
    let mut limited = FakeCodec::new(&runs.log);
    limited.limits = Limits { max_frames: 3, max_frame_pixels: 8, max_total_pixels: 40 };
    runs.frames("frames at the limit", &limited, "", Upscale(2));
    runs.frames("frames too large", &limited, "", Upscale(3));
    runs.frames("a video at the limit", &limited, "", Interpolate(90.0, 0.0));
    runs.frames("a video too large", &limited, "", Interpolate(100.0, 0.0));
    runs.frames("too many frames", &limited, "", Interpolate(130.0, 0.0));

    // Cancelled between two frames.
    let (enter, entered, open) = gate();
    let work = runs.frame_work(&codec, "", Upscale(2), Some(Box::new(enter)));
    let log = Arc::clone(&runs.log);
    let id = runs.start(
        true,
        Box::new(move |task| {
            let result = work(task);
            let reason =
                result.clone().map_or_else(|stop| utf8(&stop.into_reason()), |()| "".into());
            // The recorded job had no staged video.
            let files = list(task.directory()).replace(" input-video", "");
            let ok = u8::from(result.is_ok());
            say!(log, "cancelled upscale: ok={ok} {reason} files:{files}");
            result
        }),
    );
    entered.recv_timeout(LIMIT).unwrap();
    // An image request waits for the runner until its client goes.
    let polls = AtomicU32::new(0);
    let left = || polls.fetch_add(1, Ordering::Relaxed) == 2;
    let answer = runs.image("", "", ((1, 1), 1, 2), &left);
    say!(runs.log, "an image behind the video: {answer}");
    assert!(runs.store.delete(&id).is_some());
    open.send(()).unwrap();
    while runs.store.counts() != (0, 0) {
        std::thread::yield_now();
    }

    let image = |name: &str, fault: &'static str| {
        lock(&runs.log).push_str(&format!("{name}: "));
        let answer = runs.image(fault, " denoise=3", ((2, 1), 9, 4), &|| false);
        say!(runs.log, "{answer}");
    };
    image("image", "");
    runs.image("", "", ((1, 1), 1, 2), &|| false);
    for fault in [
        "prepare",
        "prepare without a reason",
        "upscale",
        "upscale without a reason",
        "size",
        "bytes",
        "throw",
    ] {
        image(fault, fault);
    }
    compare("frame jobs", &runs.log);
}

struct FakeObject<'a> {
    log: Log,
    format: &'static str,
    task: &'a JobTask<'a>,
    /// Else the first answer, which reports its progress.
    answer: Option<Result<Vec<u8>, Stop>>,
}

impl ObjectRunner for FakeObject<'_> {
    fn generate(&mut self) -> Result<ObjectResult<'_>, Stop> {
        say!(self.log, "  generate prompt='chair' format={} steps=4 faces=9", self.format);
        let Some(answer) = &self.answer else {
            self.task.progress("mesh", 1, 1);
            return Ok(ObjectResult { data: b"gl\0\xff", seed: None, telemetry: b"" });
        };
        let data = answer.as_deref().map_err(Clone::clone)?;
        if data.len() < 2 {
            return Ok(ObjectResult { data, seed: None, telemetry: b"" });
        }
        say!(self.log, "  cancelled={}", u8::from(self.task.cancelled()));
        Ok(ObjectResult { data, seed: Some(11), telemetry: br#"{"faces":12}"# })
    }
}

#[test]
fn object_jobs() {
    let runs = Runs::new("objects", "default");
    say!(runs.log, "model={}", runs.model);
    let run = |name: &str, format: &'static str, answer: Option<Result<Vec<u8>, Stop>>| {
        let (log, turn) = (Arc::clone(&runs.log), Arc::clone(&runs.turn));
        let body = move |task: &JobTask<'_>| {
            let mut runner = FakeObject { log, format, task, answer };
            let turn = Waiting { model: &turn, cancelled: None };
            run_object(task, &mut runner, &turn, format.as_bytes())
        };
        runs.run(name, false, Box::new(body));
    };
    let mesh = || Some(Ok(vec![7; 100_000]));
    run("glb", "glb", None);
    run("stl with a seed", "stl", mesh());
    for format in ["gltf", "obj", "GLB", ""] {
        run(&format!("format '{format}'"), format, mesh());
    }
    run("no data", "", Some(Ok(Vec::new())));
    run("a failure", "", Some(fail("no mesh")));
    compare("object jobs", &runs.log);
}

/// Programs that record their arguments and answer what they are told.
struct FakePrograms<'a> {
    calls: RefCell<String>,
    probe: Result<&'a [u8], &'a str>,
    output: Vec<u8>,
    ended: Result<i32, &'a str>,
}

fn programs<'a>(probe: Result<&'a [u8], &'a str>, bytes: usize) -> FakePrograms<'a> {
    FakePrograms { calls: RefCell::default(), probe, output: vec![b'x'; bytes], ended: Ok(0) }
}

impl FakePrograms<'_> {
    fn record(&self, program: &str, arguments: &[&[u8]]) {
        let arguments: String = arguments.iter().map(|text| format!(" [{}]", utf8(text))).collect();
        writeln!(self.calls.borrow_mut(), "{program}{arguments}").unwrap();
    }
}

impl Programs for FakePrograms<'_> {
    fn ffmpeg(&self, arguments: &[&[u8]]) -> Result<i32, Stop> {
        let status = self.ended.or_else(fail)?;
        self.record("ffmpeg", arguments);
        if status == 0 {
            fs::write(crate::os::path(arguments.last().unwrap()), &self.output).unwrap();
        }
        Ok(status)
    }
    fn ffprobe(&self, arguments: &[&[u8]]) -> Result<Vec<u8>, Stop> {
        if self.ended.is_ok() {
            self.record("ffprobe", arguments);
        }
        self.probe.map(<[u8]>::to_vec).or_else(fail)
    }
}

/// `text` without the scratch directory.
fn clean(text: &str, base: &Base) -> String {
    text.replace(&base.0.display().to_string(), "<base>").replace('\\', "/")
}

fn stream(width: i32, height: i32, rate: &str, more: &str) -> String {
    format!(
        r#"{{"streams":[{{"codec_type":"video","width":{width},"height":{height},"avg_frame_rate":"{rate}"{more}}}]}}"#
    )
}

#[test]
#[allow(clippy::too_many_lines)]
fn ffmpeg_calls() {
    const FRAME: usize = 4 * 2 * 4;
    const DEFAULTS: DecodeOptions =
        DecodeOptions { fps: 0.0, max_width: 0, max_height: 0, limits: LIMITS };
    let (base, log) = (Base::new("ffmpeg"), Log::default());
    let (input, raw) = (base.0.join("in put.mp4"), base.0.join("raw"));
    let decode_with = |name: &str, programs: &FakePrograms<'_>, options: DecodeOptions| {
        let _ = fs::remove_file(&raw);
        let none = VideoInfo { width: 0, height: 0, fps: 0.0, frames: 0, has_audio: false };
        let decoded = ffmpeg::decode(programs, &input, &options, &raw);
        let ok = u8::from(decoded.is_ok());
        let (info, reason) = match decoded {
            Ok(info) => (info, Vec::new()),
            Err(stop) => (none, stop.into_reason()),
        };
        let VideoInfo { width, height, fps, frames, has_audio } = info;
        let (fps, audio, reason) = (general(fps), u8::from(has_audio), utf8(&reason));
        say!(
            log,
            "{name}: {ok} {width}x{height} fps={fps} frames={frames} audio={audio} '{reason}'"
        );
        lock(&log).push_str(&clean(&programs.calls.borrow(), &base));
    };
    let decode = |name: &str, probe: &str, bytes, options| {
        decode_with(name, &programs(Ok(probe.as_bytes()), bytes), options);
    };
    let plain = |name: &str, probe: &str| decode(name, probe, FRAME, DEFAULTS);

    decode("plain", &stream(4, 2, "25/1", ""), 3 * FRAME, DEFAULTS);
    plain(
        "audio first",
        r#"{"streams":[{"codec_type":"audio"},{"codec_type":"video",
             "width":4,"height":2,"avg_frame_rate":"30000/1001"},
             {"codec_type":"video","width":9,"height":9,
             "avg_frame_rate":"1/1"}]}"#,
    );
    let small = DecodeOptions { fps: 12.5, max_width: 2, max_height: 9, ..DEFAULTS };
    decode("a sampled rate and a smaller size", &stream(4, 2, "25", ""), 2 * 8, small);
    let lower = DecodeOptions { max_width: 100, max_height: 10, ..DEFAULTS };
    decode("a lower height", &stream(101, 51, "25", ""), 20 * 10 * 4, lower);
    let thin = DecodeOptions { max_width: 1, ..DEFAULTS };
    decode("a size below one", &stream(1000, 1, "25", ""), 4, thin);
    plain("the nominal rate", &stream(4, 2, "0/0", r#","r_frame_rate":"24/1""#));
    for rate in [
        "0/0", "", "x", "25x", "25/", "/2", "-5", "25/-1", "1e1", " 25", "+25", "nan", "inf",
        "0.1", "0.09", "1000", "1000.5", "1/10", "0x10",
    ] {
        plain(&format!("rate '{rate}'"), &stream(4, 2, rate, ""));
    }
    for rotation in ["90", "-90", "180", "270", "89.6", "\"90\"", "null", "45"] {
        let more = format!(r#","side_data_list":[{{"rotation":{rotation}}}]"#);
        plain(&format!("rotation {rotation}"), &stream(4, 2, "25", &more));
    }
    let twice = r#","side_data_list":[{"rotation":90},{},{"rotation":-90}]"#;
    plain("rotated twice", &stream(4, 2, "25", twice));
    plain("no width", r#"{"streams":[{"codec_type":"video","height":2,"avg_frame_rate":"25"}]}"#);
    plain(
        "text sizes",
        r#"{"streams":[{"codec_type":"video","width":"4","height":2,"avg_frame_rate":"25"}]}"#,
    );
    plain("a negative width", &stream(-4, 2, "25", ""));
    plain(
        "a rate that is a number",
        r#"{"streams":[{"codec_type":"video","width":4,"height":2,"avg_frame_rate":25}]}"#,
    );
    plain("only audio", r#"{"streams":[{"codec_type":"audio"}]}"#);
    plain("no streams", "{}");
    plain("streams that are no list", r#"{"streams":5}"#);
    plain(
        "a stream that is no object",
        r#"{"streams":[5,{"codec_type":"video","width":4,"height":2,"avg_frame_rate":"25"}]}"#,
    );
    plain("an answer that is no object", "[]");
    plain("a broken answer", "{");
    plain("an empty answer", "");
    let probe = stream(4, 2, "25", "");
    decode("no frames", &probe, 0, DEFAULTS);
    decode("half a frame", &probe, FRAME + 1, DEFAULTS);
    let limits = Limits { max_frames: 3, max_frame_pixels: 8, max_total_pixels: 16 };
    let limited = DecodeOptions { limits, ..DEFAULTS };
    decode("at the limits", &probe, 2 * FRAME, limited);
    decode("too many frames", &probe, 3 * FRAME, limited);
    decode("frames too large", &stream(3, 3, "25", ""), FRAME, limited);
    let limits = Limits { max_total_pixels: 7, ..limits };
    decode("no whole frame allowed", &probe, FRAME, DecodeOptions { limits, ..DEFAULTS });
    // C++ reads the answer, up to 1 MiB, and says how a program failed.
    let long = probe.clone() + &" ".repeat((1 << 20) - 200);
    plain("a long answer", &long);
    let failed = |reason| programs(Err(reason), FRAME);
    let too_long = failed("media inspection output exceeded 1 MiB");
    decode_with("too long an answer", &too_long, DEFAULTS);
    decode_with("a failed probe", &failed("<self> exited with status 3"), DEFAULTS);
    let ends = |ended| FakePrograms { ended, ..programs(Ok(probe.as_bytes()), FRAME) };
    decode_with("a failed decode", &ends(Ok(4)), DEFAULTS);

    let run = |name: &str, programs: &FakePrograms<'_>, result: Result<(), Stop>| {
        let ok = u8::from(result.is_ok());
        let reason = result.map_or_else(Stop::into_reason, |()| Vec::new());
        say!(log, "{name}: {ok} '{}'", utf8(&reason));
        lock(&log).push_str(&clean(&programs.calls.borrow(), &base));
    };
    let output = base.0.join("out");
    let encode = |name: &str, ended, size, fps, audio: Option<&Path>| {
        let programs = ends(ended);
        run(name, &programs, ffmpeg::encode(&programs, &raw, size, fps, audio, &output));
    };
    let replace = |name: &str, ended| {
        let programs = ends(ended);
        let wav = base.0.join("audio.wav");
        run(name, &programs, ffmpeg::replace_audio(&programs, &input, &wav, &output));
    };
    encode("a failed encode", Ok(4), (4, 2), 25.0, None);
    replace("a failed audio change", Ok(4));
    encode("encode", Ok(0), (4, 2), 25.0, None);
    for fps in
        [30000.0 / 1001.0, 1.0 / 3.0, 0.1, 100_000.0, 1_234_567.0, 59.94005994, 2.0 / 3.0, 0.00001]
    {
        encode("encode with audio", Ok(0), (5, 3), fps, Some(&input));
    }
    replace("change the audio", Ok(0));
    // The recorded reasons were cut after 40 characters.
    encode("no ffmpeg", Err("cannot start <b"), (4, 2), 25.0, None);
    let missing = FakePrograms { ended: Err(""), ..failed("cannot start <") };
    let reason = ffmpeg::decode(&missing, &input, &DEFAULTS, &raw).map(|_| ());
    run("no ffprobe", &missing, reason);
    compare("ffmpeg", &log);
}

#[test]
fn a_refused_job_says_why() {
    let refused = |refusal| {
        let Refused { status, message, code, .. } = refused(b"audio_1", refusal);
        format!("{status} {code} {}", utf8(&message))
    };
    assert_eq!(refused(Refusal::QueueFull), "429 queue_full the media job queue is full");
    assert_eq!(refused(Refusal::Exists), "409 job_exists job audio_1 already exists");
    assert_eq!(refused(Refusal::Stage(b"no space".into())), "400 invalid_request no space");
    let reason = "503 storage_unavailable cannot create the job directory: no space";
    assert_eq!(refused(Refusal::Io("no space".to_owned())), reason);
}
