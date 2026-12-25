//! The service with a clock, a runner and a codec made up here.

use crate::audio::{AudioJob, AudioResult, AudioRunner, run_audio};
use crate::ffmpeg::{self, Programs};
use crate::frames::{
    Frame, FrameBounds, FrameRunner, Scheduled, TargetRate, run_interpolate, run_upscale,
};
use crate::jobs::{Host, Job, NewJob, Refusal, Running, Status, Store};
use crate::wav::Samples;
use crate::work::{Codec, DecodeOptions, Limits, Member, Stop, Task, Turn, VideoInfo, fail};
use std::cell::{Cell, RefCell};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// A directory of its own, removed when dropped.
struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = format!(
            "gufo-media-service-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn names(&self) -> Vec<String> {
        names(&self.0)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn names(path: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(path)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

type Work = Box<dyn Fn(&Running<'_>) -> Result<(), Vec<u8>> + Send + Sync>;

struct Clock {
    now: Arc<AtomicI64>,
    lines: Arc<Mutex<Vec<String>>>,
}

impl Host for Clock {
    type Payload = Work;
    fn now(&self) -> i64 {
        self.now.load(Ordering::Relaxed)
    }
    fn run(&self, payload: &Work, run: &Running<'_>) -> Result<(), Vec<u8>> {
        payload(run)
    }
    fn log(&self, _: bool, text: &[u8]) {
        self.lines.lock().unwrap().push(String::from_utf8_lossy(text).into_owned());
    }
}

struct Jobs {
    store: Store<Clock>,
    now: Arc<AtomicI64>,
    root: Directory,
}

impl Jobs {
    fn new(queue_capacity: usize) -> Self {
        let root = Directory::new();
        let now = Arc::new(AtomicI64::new(100));
        let host = Clock { now: Arc::clone(&now), lines: Arc::default() };
        let store = Store::new(host, root.0.clone(), queue_capacity, 10).unwrap();
        Self { store, now, root }
    }

    fn create(&self, id: &str, work: Work) -> Result<Status, Refusal> {
        let job =
            NewJob { id: id.into(), kind: b"k".to_vec(), model: b"m".to_vec(), payload: work };
        self.store.create(job, |_| Ok(()), |job| job.record().status)
    }

    fn end(&self, id: &str) -> Arc<Job<Work>> {
        self.store.wait(id.as_bytes(), Duration::from_secs(20), || false).unwrap()
    }

    fn until(&self, done: impl Fn() -> bool) {
        let start = Instant::now();
        while !done() {
            assert!(start.elapsed() < Duration::from_secs(20));
            std::thread::yield_now();
        }
    }
}

/// Work that reports it started and ends when told to.
fn held() -> (Work, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (started, on_start) = mpsc::channel();
    let (finish, on_finish) = mpsc::channel();
    let (started, on_finish) = (Mutex::new(started), Mutex::new(on_finish));
    let work = move |run: &Running<'_>| {
        fs::write(run.directory.join("frames"), "raw").unwrap();
        started.lock().unwrap().send(()).unwrap();
        on_finish.lock().unwrap().recv().map_err(|_| b"gone".to_vec())
    };
    (Box::new(work), on_start, finish)
}

#[test]
fn a_job_publishes_its_files_and_expires() {
    let jobs = Jobs::new(1);
    let work = |run: &Running<'_>| {
        fs::write(run.directory.join("content"), "song").unwrap();
        fs::write(run.directory.join("raw"), "frames").unwrap();
        run.publish(b"content", b"audio/wav");
        Ok(())
    };
    assert_eq!(jobs.create("a", Box::new(work)), Ok(Status::Queued));
    assert_eq!(jobs.end("a").record().status, Status::Completed);
    let (path, media_type, bytes) = jobs.store.file(b"a", b"content").unwrap();
    assert_eq!((fs::read(path).unwrap(), bytes), (b"song".to_vec(), 4));
    assert_eq!(media_type, b"audio/wav");
    assert_eq!(jobs.store.file(b"a", b"raw"), Err(Refusal::NotFound));
    assert_eq!(names(&jobs.root.0.join("a")), [".gufo-media-job", "content"]);
    jobs.now.store(109, Ordering::Relaxed);
    assert!(jobs.store.get(b"a").is_some());
    jobs.now.store(110, Ordering::Relaxed);
    assert!(jobs.store.get(b"a").is_none());
    assert!(jobs.root.names().is_empty());
}

#[test]
fn a_deleted_running_job_keeps_its_id_until_its_files_are_gone() {
    let jobs = Jobs::new(2);
    let (work, started, finish) = held();
    jobs.create("a", work).unwrap();
    started.recv().unwrap();
    assert_eq!(jobs.store.counts(), (0, 1));
    assert_eq!(jobs.store.delete(b"a").unwrap().record().status, Status::InProgress);
    assert!(jobs.store.get(b"a").is_none());
    assert_eq!(jobs.create("a", Box::new(|_| Ok(()))), Err(Refusal::Exists));
    assert_eq!(jobs.store.counts(), (0, 1));
    finish.send(()).unwrap();
    jobs.until(|| jobs.store.counts() == (0, 0));
    assert!(jobs.root.names().is_empty());
    jobs.create("a", Box::new(|_| Ok(()))).unwrap();
    assert_eq!(jobs.end("a").record().status, Status::Completed);
}

#[test]
fn the_queue_is_bounded_and_ends_with_the_store() {
    let jobs = Jobs::new(1);
    let (start, started) = mpsc::channel();
    let start = Mutex::new(start);
    // Ends once the worker was told to stop.
    let work = move |run: &Running<'_>| {
        start.lock().unwrap().send(()).unwrap();
        let start = Instant::now();
        while !run.cancelled() {
            assert!(start.elapsed() < Duration::from_secs(20));
            std::thread::yield_now();
        }
        Ok(())
    };
    jobs.create("a", Box::new(work)).unwrap();
    started.recv().unwrap();
    // The worker's end would hide a panic.
    let queued_ran = Arc::new(AtomicBool::new(false));
    let ran = Arc::clone(&queued_ran);
    let work = move |_: &Running<'_>| {
        ran.store(true, Ordering::Relaxed);
        Ok(())
    };
    jobs.create("b", Box::new(work)).unwrap();
    assert_eq!(jobs.create("c", Box::new(|_| Ok(()))), Err(Refusal::QueueFull));
    assert_eq!(jobs.store.counts(), (1, 1));
    assert_eq!(jobs.root.names(), ["a", "b"]);
    let a = jobs.store.get(b"a").unwrap();
    let Jobs { store, root: _root, .. } = jobs;
    drop(store);
    assert_eq!(a.record().status, Status::Cancelled);
    assert!(!queued_ran.load(Ordering::Relaxed));
}

#[test]
fn a_runner_has_the_stack_of_a_cpp_thread() {
    #[inline(never)]
    fn frame() -> u8 {
        std::hint::black_box([1u8; 3 << 20])[1]
    }
    let jobs = Jobs::new(1);
    jobs.create("a", Box::new(|_| if frame() == 1 { Ok(()) } else { Err(Vec::new()) })).unwrap();
    assert_eq!(jobs.end("a").record().status, Status::Completed);
}

#[test]
fn a_wait_ends_with_its_time_or_when_told() {
    let jobs = Jobs::new(1);
    let (work, started, finish) = held();
    jobs.create("a", work).unwrap();
    started.recv().unwrap();
    let wait = |timeout, stop: bool| {
        jobs.store.wait(b"a", timeout, || stop).map(|job| job.record().status)
    };
    assert_eq!(wait(Duration::ZERO, false), Some(Status::InProgress));
    assert_eq!(wait(Duration::from_millis(5), false), Some(Status::InProgress));
    assert_eq!(wait(Duration::MAX, true), Some(Status::InProgress));
    finish.send(()).unwrap();
    assert_eq!(wait(Duration::MAX, false), Some(Status::Completed));
    assert!(jobs.store.wait(b"b", Duration::MAX, || false).is_none());
}

#[test]
fn a_wait_asks_until_told_to_stop_and_ends_with_a_deleted_job() {
    let jobs = Jobs::new(1);
    let (work, started, finish) = held();
    jobs.create("a", work).unwrap();
    started.recv().unwrap();
    let polls = Cell::new(0);
    let third = || polls.replace(polls.get() + 1) == 2;
    let job = jobs.store.wait(b"a", Duration::from_secs(20), third).unwrap();
    assert_eq!((job.record().status, polls.get()), (Status::InProgress, 3));
    std::thread::scope(|scope| {
        let (asked, on_ask) = mpsc::channel();
        let store = &jobs.store;
        let waiting = scope.spawn(move || {
            store.wait(b"a", Duration::from_secs(20), || asked.send(()).is_err()).is_none()
        });
        on_ask.recv().unwrap();
        jobs.store.delete(b"a").unwrap();
        // The job still runs.
        assert!(waiting.join().unwrap());
        finish.send(()).unwrap();
    });
}

#[test]
fn a_start_removes_only_what_a_store_marked() {
    let root = Directory::new();
    for name in ["old", "other"] {
        fs::create_dir(root.0.join(name)).unwrap();
    }
    fs::write(root.0.join("old/.gufo-media-job"), "").unwrap();
    let host = Clock { now: Arc::default(), lines: Arc::default() };
    drop(Store::new(host, root.0.clone(), 1, 1).unwrap());
    assert_eq!(root.names(), ["other"]);
}

fn raised() -> Stop {
    Stop::Raised { reason: b"thrown".to_vec(), is_invalid: false }
}

/// A task without a store.
struct FakeTask {
    directory: Directory,
    cancel_at: Option<u64>,
    code: RefCell<String>,
    published: RefCell<Vec<String>>,
    metadata: RefCell<Vec<(String, Member)>>,
}

impl FakeTask {
    fn new() -> Self {
        Self {
            directory: Directory::new(),
            cancel_at: None,
            code: RefCell::default(),
            published: RefCell::default(),
            metadata: RefCell::default(),
        }
    }
}

impl Task for FakeTask {
    fn directory(&self) -> &Path {
        &self.directory.0
    }
    fn cancelled(&self) -> bool {
        false
    }
    fn progress(&self, phase: &str, completed: u64, _: u64) -> bool {
        phase == "decode" || self.cancel_at != Some(completed)
    }
    fn publish(&self, name: &str, media_type: &str) {
        self.published.borrow_mut().push(format!("{name} {media_type}"));
    }
    fn set_error_code(&self, code: &str) {
        code.clone_into(&mut self.code.borrow_mut());
    }
    fn set_metadata(&self, members: &[(&str, Member)]) {
        self.metadata
            .borrow_mut()
            .extend(members.iter().map(|(name, value)| ((*name).to_owned(), value.clone())));
    }
}

/// Decodes to `frames` frames of one pixel, whose bytes are their number, and
/// "encodes" by copying the raw file.
struct FakeCodec {
    frames: u64,
    decoded: Result<(), Stop>,
}

impl Codec for FakeCodec {
    fn limits(&self) -> Limits {
        Limits { max_frames: 100, max_frame_pixels: 64, max_total_pixels: 1000 }
    }
    fn decode(&self, _: &Path, _: &DecodeOptions, raw: &Path) -> Result<VideoInfo, Stop> {
        self.decoded.clone()?;
        let bytes: Vec<u8> = (0..self.frames).flat_map(|frame| [(frame * 10) as u8; 4]).collect();
        fs::write(raw, bytes).unwrap();
        Ok(VideoInfo { width: 1, height: 1, fps: 10.0, frames: self.frames, has_audio: false })
    }
    fn encode(
        &self,
        raw: &Path,
        _: (i32, i32),
        _: f64,
        _: Option<&Path>,
        output: &Path,
    ) -> Result<(), Stop> {
        fs::copy(raw, output).unwrap();
        Ok(())
    }
    fn replace_audio(&self, _: &Path, wav: &Path, output: &Path) -> Result<(), Stop> {
        fs::copy(wav, output).unwrap();
        Ok(())
    }
}

/// Counts how often it is held; must be free again at the end.
#[derive(Default)]
struct FakeTurn {
    held: Cell<bool>,
    taken: Cell<u32>,
}

impl Turn for FakeTurn {
    fn lock(&self) -> bool {
        assert!(!self.held.replace(true));
        self.taken.set(self.taken.get() + 1);
        true
    }
    fn unlock(&self) {
        assert!(self.held.replace(false));
    }
}

#[derive(Default)]
struct FakeFrames {
    current: Vec<u8>,
    previous: Vec<u8>,
    made: Vec<Vec<u8>>,
    calls: Vec<usize>,
    raise: bool,
}

impl FrameRunner for FakeFrames {
    fn frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop> {
        self.current.resize((width * height * 4) as usize, 0);
        Ok(&mut self.current)
    }
    fn advance(&mut self) {
        std::mem::swap(&mut self.current, &mut self.previous);
    }
    fn prepare(&mut self, _: i32, _: i32) -> Result<(), Stop> {
        if self.raise { Err(raised()) } else { Ok(()) }
    }
    fn upscale(&mut self, factor: i32) -> Result<Frame<'_>, Stop> {
        self.made = vec![self.current.repeat((factor * factor) as usize)];
        Ok(Frame { width: factor, height: factor, rgba: &self.made[0] })
    }
    fn interpolate(&mut self, times: &[f32]) -> Result<Vec<Frame<'_>>, Stop> {
        self.calls.push(times.len());
        let (from, to) = (f32::from(self.previous[0]), f32::from(self.current[0]));
        let between = |time: &f32| vec![(from + (to - from) * time).round() as u8; 4];
        self.made = times.iter().map(between).collect();
        Ok(self.made.iter().map(|rgba| Frame { width: 1, height: 1, rgba }).collect())
    }
    fn schedule(&mut self, frames: u64, source: f64, target: f64) -> Result<Vec<Scheduled>, Stop> {
        let steps = (target / source) as usize;
        let last = (frames as usize - 1) * steps;
        let entry = |k| Scheduled { index: k / steps, time: (k % steps) as f32 / steps as f32 };
        Ok((0..=last).map(entry).collect())
    }
}

/// The first byte of each frame in the content.
fn content(task: &FakeTask, bytes: usize) -> Vec<u8> {
    fs::read(task.file("content")).unwrap().chunks(bytes).map(|frame| frame[0]).collect()
}

#[test]
fn interpolation_keeps_the_order_and_splits_the_calls() {
    let (task, turn, mut runner) = (FakeTask::new(), FakeTurn::default(), FakeFrames::default());
    let codec = FakeCodec { frames: 3, decoded: Ok(()) };
    let bounds = FrameBounds { max_times: 2, ..FrameBounds::default() };
    let rate = TargetRate { fps: 0.0, multiplier: 5.0 };
    run_interpolate(&task, &codec, &mut runner, &turn, &bounds, &rate).unwrap();
    assert_eq!(content(&task, 4), [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]);
    assert_eq!(runner.calls, [2, 2, 2, 2]);
    assert_eq!(names(task.directory()), ["content"]);
    assert_eq!(*task.published.borrow(), ["content video/mp4"]);
    assert!(!turn.held.get() && turn.taken.get() == 1);
}

#[test]
fn a_target_rate_must_rise_within_the_ceiling() {
    let codec = FakeCodec { frames: 3, decoded: Ok(()) };
    for (fps, multiplier, reason) in [
        (10.0, 0.0, "must exceed the source rate of 10.000000 fps"),
        (0.0, f64::NAN, "must exceed the source rate"),
        (0.0, 24.1, "241.000000 fps is above 240 fps"),
    ] {
        let task = FakeTask::new();
        let rate = TargetRate { fps, multiplier };
        let (turn, bounds) = (FakeTurn::default(), FrameBounds::default());
        let mut runner = FakeFrames::default();
        let Err(Stop::Failed(text)) =
            run_interpolate(&task, &codec, &mut runner, &turn, &bounds, &rate)
        else {
            panic!("{reason}")
        };
        assert!(String::from_utf8(text).unwrap().contains(reason));
        assert_eq!(*task.code.borrow(), "invalid_input");
        assert_eq!(turn.taken.get(), 0);
    }
}

#[test]
fn an_interpolation_is_bounded_by_eight_times_the_frames() {
    let rate = TargetRate { fps: 100.0, multiplier: 0.0 };
    for (frames, fits) in [(80, true), (81, false)] {
        let (task, turn) = (FakeTask::new(), FakeTurn::default());
        let codec = FakeCodec { frames, decoded: Ok(()) };
        let mut runner = FakeFrames::default();
        let bounds = FrameBounds::default();
        let result = run_interpolate(&task, &codec, &mut runner, &turn, &bounds, &rate);
        let expected = if fits { Ok(()) } else { fail("the output video would be too large") };
        assert_eq!(result, expected);
    }
}

fn upscale(task: &FakeTask, codec: &FakeCodec, runner: &mut FakeFrames) -> Result<(), Stop> {
    let turn = FakeTurn::default();
    let result = run_upscale(task, codec, runner, &turn, &FrameBounds::default(), 2);
    assert!(!turn.held.get());
    result
}

#[test]
fn an_upscale_ends_early_without_keeping_the_runner() {
    let codec = FakeCodec { frames: 3, decoded: Ok(()) };
    let task = FakeTask::new();
    upscale(&task, &codec, &mut FakeFrames::default()).unwrap();
    assert_eq!(content(&task, 16), [0, 10, 20]);
    let task = FakeTask { cancel_at: Some(1), ..FakeTask::new() };
    assert_eq!(upscale(&task, &codec, &mut FakeFrames::default()), fail("the job was cancelled"));
    let mut raising = FakeFrames { raise: true, ..FakeFrames::default() };
    let task = FakeTask::new();
    assert_eq!(upscale(&task, &codec, &mut raising), Err(raised()));
    assert_eq!(*task.code.borrow(), "");
}

#[test]
fn only_a_refused_video_is_the_clients_fault() {
    for (decoded, code) in [(fail("no video"), "invalid_input"), (Err(raised()), "")] {
        let task = FakeTask::new();
        let codec = FakeCodec { frames: 1, decoded: decoded.clone() };
        assert_eq!(upscale(&task, &codec, &mut FakeFrames::default()), decoded);
        assert_eq!(*task.code.borrow(), code);
    }
}

struct FakeAudio {
    samples: Vec<f32>,
    frames: Vec<[u8; 4]>,
    seconds: Option<f64>,
}

impl AudioRunner for FakeAudio {
    fn add_frame(&mut self, _: i32, _: i32) -> Result<&mut [u8], Stop> {
        self.frames.push([0; 4]);
        Ok(self.frames.last_mut().unwrap())
    }
    fn end_video(&mut self, _: f64, frames: usize) -> Result<(), Stop> {
        self.frames.truncate(frames);
        Ok(())
    }
    fn set_duration(&mut self, seconds: f64) -> Result<(), Stop> {
        self.seconds = Some(seconds);
        if seconds > 1.0 { fail("too long") } else { Ok(()) }
    }
    fn generate(&mut self) -> Result<AudioResult<'_>, Stop> {
        let samples = Samples { data: &self.samples, sample_rate: 0, channels: 0 };
        Ok(AudioResult {
            samples,
            score: b"",
            score_format: b"",
            truncated: false,
            seed: Some(3),
            telemetry: b"",
        })
    }
}

const AUDIO: AudioJob = AudioJob {
    video_input: true,
    fps: 0.0,
    max_width: 0,
    max_height: 0,
    duration_from_video: true,
    plan_only: false,
    mp4: false,
    float32: false,
    sample_rate: 4,
    channels: 2,
};

fn audio(task: &FakeTask, frames: u64, samples: &[f32]) -> (Result<(), Stop>, FakeAudio) {
    let mut runner = FakeAudio { samples: samples.to_vec(), frames: Vec::new(), seconds: None };
    let codec = FakeCodec { frames, decoded: Ok(()) };
    let result = run_audio(task, &codec, &mut runner, &FakeTurn::default(), &AUDIO);
    (result, runner)
}

#[test]
fn audio_follows_its_video() {
    let task = FakeTask::new();
    let (result, runner) = audio(&task, 5, &[0.0; 4]);
    result.unwrap();
    assert_eq!(runner.seconds, Some(0.5));
    assert_eq!(runner.frames, [[0; 4], [10; 4], [20; 4], [30; 4], [40; 4]]);
    assert_eq!(names(task.directory()), ["content"]);
    assert_eq!(fs::read(task.file("content")).unwrap().len(), 44 + 8);
    assert!(task.metadata.borrow().contains(&("seconds".to_owned(), Member::Number(0.5))));

    let task = FakeTask::new();
    let (result, _) = audio(&task, 20, &[0.0; 4]);
    assert_eq!(result, fail("the video is 2.000000 seconds long: too long"));
    assert_eq!(*task.code.borrow(), "invalid_input");
}

#[test]
fn audio_that_is_not_whole_or_finite_fails() {
    for samples in [&[][..], &[0.0; 3], &[0.0, f32::NAN]] {
        let task = FakeTask::new();
        assert!(matches!(audio(&task, 1, samples).0, Err(Stop::Failed(_))));
        assert!(task.published.borrow().is_empty() && task.metadata.borrow().is_empty());
    }
}

struct FakePrograms {
    probe: &'static str,
    raw: PathBuf,
    frames: usize,
}

impl Programs for FakePrograms {
    fn ffmpeg(&self, _: &[&[u8]]) -> Result<i32, Stop> {
        fs::write(&self.raw, vec![0; self.frames * 4]).unwrap();
        Ok(0)
    }
    fn ffprobe(&self, _: &[&[u8]]) -> Result<Vec<u8>, Stop> {
        Ok(self.probe.into())
    }
}

#[test]
fn a_decode_is_bounded_by_what_came_out() {
    let directory = Directory::new();
    let raw = directory.0.join("raw");
    let probe = r#"{"streams":[{"codec_type":"audio"},{"codec_type":"video","width":1,"height":1,"avg_frame_rate":"25"}]}"#;
    let limits = Limits { max_frames: 9, max_frame_pixels: 1, max_total_pixels: 3 };
    let options = DecodeOptions { fps: 0.0, max_width: 0, max_height: 0, limits };
    let decode = |probe, frames| {
        let programs = FakePrograms { probe, raw: raw.clone(), frames };
        ffmpeg::decode(&programs, Path::new("in"), &options, &raw)
            .map_err(|stop| String::from_utf8(stop.into_reason()).unwrap())
    };
    let info = VideoInfo { width: 1, height: 1, fps: 25.0, frames: 3, has_audio: true };
    assert_eq!(decode(probe, 3), Ok(info));
    assert_eq!(decode(probe, 4).unwrap_err(), "the video has more than 3 frames at this size");
    assert_eq!(decode(probe, 0).unwrap_err(), "the video decoded to no whole frames");
    assert_eq!(decode("[", 3).unwrap_err(), "the video cannot be read");
}
