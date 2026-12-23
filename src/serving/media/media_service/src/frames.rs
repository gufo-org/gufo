//! The frame jobs: a video upscaled or interpolated, and one upscaled image.

use crate::number;
use crate::work::{
    CANCELLED, Codec, DecodeOptions, FrameReader, FrameWriter, Held, Limits, Member, Stop, Task,
    Turn, VideoInfo, decode_input, discard, encode_content, fail, frame_bytes,
};
use std::path::PathBuf;

/// A multiplier meets the same ceiling as a requested rate.
const MAX_TARGET_FPS: f64 = 240.0;
const WRONG_SIZE: &str = "the model returned a frame of the wrong size";

/// What a frame runner accepts; 0 means no bound.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameBounds {
    pub max_width: i32,
    pub max_height: i32,
    /// Frames between two source frames that one call makes.
    pub max_times: i32,
}

/// A frame the C++ side keeps.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    pub width: i32,
    pub height: i32,
    pub rgba: &'a [u8],
}

impl Frame<'_> {
    fn has_size(&self, (width, height): (i32, i32)) -> bool {
        (self.width, self.height) == (width, height)
            && frame_bytes(width, height) == Some(self.rgba.len())
    }
}

/// An output frame: source frame `index`, or a time in (0, 1) after it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scheduled {
    pub index: usize,
    pub time: f32,
}

/// A frame runner with its request, and the source frames it works on.
pub trait FrameRunner {
    /// The bytes of the current source frame, for the reader to fill.
    fn frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop>;
    /// The current frame becomes the previous one.
    fn advance(&mut self);
    fn prepare(&mut self, width: i32, height: i32) -> Result<(), Stop>;
    /// The current frame, scaled.
    fn upscale(&mut self, factor: i32) -> Result<Frame<'_>, Stop>;
    /// The frames at `times` between the previous and the current one.
    fn interpolate(&mut self, times: &[f32]) -> Result<Vec<Frame<'_>>, Stop>;
    /// The output frames of a conversion.
    fn schedule(
        &mut self,
        frames: u64,
        source_fps: f64,
        target: f64,
    ) -> Result<Vec<Scheduled>, Stop>;
}

struct Source {
    info: VideoInfo,
    raw: PathBuf,
}

/// Decodes the staged video and checks it against the runner's bounds.
fn decode(
    task: &impl Task,
    codec: &impl Codec,
    bounds: &FrameBounds,
    limits: Limits,
) -> Result<Source, Stop> {
    let raw = task.file("input.rgba");
    let options = DecodeOptions { fps: 0.0, max_width: 0, max_height: 0, limits };
    let info = decode_input(task, codec, &options, &raw)?;
    if (bounds.max_width > 0 && info.width > bounds.max_width)
        || (bounds.max_height > 0 && info.height > bounds.max_height)
    {
        return task.reject(format!(
            "the video is {}x{}; this model accepts at most {}x{}",
            info.width, info.height, bounds.max_width, bounds.max_height
        ));
    }
    Ok(Source { info, raw })
}

fn check_output(
    task: &impl Task,
    limits: &Limits,
    (width, height): (u64, u64),
    frames: u64,
) -> Result<(), Stop> {
    let pixels = width.saturating_mul(height);
    if pixels > limits.max_frame_pixels {
        return task.reject("the output frames would be too large");
    }
    if frames > limits.max_frames.saturating_mul(8)
        || pixels.saturating_mul(frames) > limits.max_total_pixels
    {
        return task.reject("the output video would be too large");
    }
    Ok(())
}

/// A side of a video; one that is not positive fails every limit.
fn side(value: i32) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

pub fn run_upscale(
    task: &impl Task,
    codec: &impl Codec,
    runner: &mut impl FrameRunner,
    turn: &impl Turn,
    bounds: &FrameBounds,
    factor: i32,
) -> Result<(), Stop> {
    let limits = codec.limits();
    let Source { info, raw: input } = decode(task, codec, bounds, limits)?;
    let output = task.file("output.rgba");
    let (width, height) = (
        side(info.width).saturating_mul(side(factor)),
        side(info.height).saturating_mul(side(factor)),
    );
    check_output(task, &limits, (width, height), info.frames)?;
    // Both fit: a side is at most the pixels of a frame, which are bounded.
    let size =
        (i32::try_from(width).unwrap_or(i32::MAX), i32::try_from(height).unwrap_or(i32::MAX));
    {
        let _held = Held::take(turn, CANCELLED)?;
        runner.prepare(info.width, info.height)?;
        let mut reader = FrameReader::open(&input);
        let mut writer = FrameWriter::create(&output, "cannot write upscaled frames");
        for index in 0..info.frames {
            if !task.progress("upscale", index, info.frames) {
                return fail(CANCELLED);
            }
            if !reader.next(runner.frame(info.width, info.height)?) {
                return fail("the decoded video ended early");
            }
            let upscaled = runner.upscale(factor)?;
            if !upscaled.has_size(size) {
                return fail(WRONG_SIZE);
            }
            writer.write(upscaled.rgba)?;
        }
        writer.finish()?;
    }
    discard(&input);
    encode_content(task, codec, &output, size, info.fps, &info, info.frames)?;
    task.set_metadata(&[
        ("size", Member::text(format!("{width}x{height}"))),
        ("frames", Member::Number(info.frames as f64)),
        ("fps", Member::Number(info.fps)),
    ]);
    Ok(())
}

/// The rate of the output: `fps`, or `multiplier` times the source's when
/// `fps` is 0.
#[derive(Debug, Clone, Copy)]
pub struct TargetRate {
    pub fps: f64,
    pub multiplier: f64,
}

pub fn run_interpolate(
    task: &impl Task,
    codec: &impl Codec,
    runner: &mut impl FrameRunner,
    turn: &impl Turn,
    bounds: &FrameBounds,
    rate: &TargetRate,
) -> Result<(), Stop> {
    let limits = codec.limits();
    let Source { info, raw: input } = decode(task, codec, bounds, limits)?;
    let output = task.file("output.rgba");
    let target = if rate.fps > 0.0 { rate.fps } else { info.fps * rate.multiplier };
    if target.is_nan() || target <= info.fps {
        return task.reject(format!(
            "the target frame rate must exceed the source rate of {} fps",
            number::fixed(info.fps)
        ));
    }
    if target > MAX_TARGET_FPS {
        return task.reject(format!(
            "the target frame rate {} fps is above 240 fps",
            number::fixed(target)
        ));
    }
    // Bounds the output before the schedule, which holds one entry per frame.
    // No source frames count as too many.
    let intervals = info.frames.checked_sub(1).unwrap_or(u64::MAX);
    let estimate = (intervals as f64 * target / info.fps).floor() + 2.0;
    let size = (info.width, info.height);
    check_output(task, &limits, (side(size.0), side(size.1)), estimate as u64)?;
    let schedule = runner.schedule(info.frames, info.fps, target)?;
    let total = schedule.len() as u64;
    {
        let _held = Held::take(turn, CANCELLED)?;
        runner.prepare(size.0, size.1)?;
        let writer = FrameWriter::create(&output, "cannot write interpolated frames");
        interpolate(task, runner, FrameReader::open(&input), writer, size, bounds, &schedule)?;
    }
    discard(&input);
    encode_content(task, codec, &output, size, target, &info, total)?;
    task.set_metadata(&[
        ("size", Member::text(format!("{}x{}", size.0, size.1))),
        ("frames", Member::Number(schedule.len() as f64)),
        ("source_frames", Member::Number(info.frames as f64)),
        ("fps", Member::Number(target)),
        ("source_fps", Member::Number(info.fps)),
    ]);
    Ok(())
}

/// Writes the frames of `schedule`, which holds them in order.
fn interpolate(
    task: &impl Task,
    runner: &mut impl FrameRunner,
    mut reader: FrameReader,
    mut writer: FrameWriter,
    size: (i32, i32),
    bounds: &FrameBounds,
    schedule: &[Scheduled],
) -> Result<(), Stop> {
    const ENDED: &str = "the decoded video ended early";
    if !reader.next(runner.frame(size.0, size.1)?) {
        return fail("the decoded video is empty");
    }
    // The current frame is source frame `loaded - 1`.
    let mut loaded = 1;
    let mut position = 0;
    while let Some(&Scheduled { index, time }) = schedule.get(position) {
        while loaded <= index {
            if !reader.next(runner.frame(size.0, size.1)?) {
                return fail(ENDED);
            }
            loaded += 1;
        }
        if !task.progress("interpolate", position as u64, schedule.len() as u64) {
            return fail(CANCELLED);
        }
        if time == 0.0 {
            writer.write(runner.frame(size.0, size.1)?)?;
            position += 1;
            continue;
        }
        // The frames between `index` and the one after it.
        runner.advance();
        if !reader.next(runner.frame(size.0, size.1)?) {
            return fail(ENDED);
        }
        loaded += 1;
        let times: Vec<f32> = schedule[position..]
            .iter()
            .take_while(|entry| entry.index == index && entry.time > 0.0)
            .map(|entry| entry.time)
            .collect();
        if times.is_empty() {
            return fail("the frame schedule is invalid");
        }
        let at_once = usize::try_from(bounds.max_times).ok().filter(|&count| count > 0);
        for times in times.chunks(at_once.unwrap_or(times.len())) {
            let produced = runner.interpolate(times)?;
            if produced.len() != times.len() {
                return fail("the model returned the wrong number of frames");
            }
            for frame in produced {
                if !frame.has_size(size) {
                    return fail(WRONG_SIZE);
                }
                writer.write(frame.rgba)?;
            }
        }
        position += times.len();
    }
    writer.finish()
}

/// Scales one image, the current frame of `runner`, which keeps the output.
pub fn upscale_image(
    runner: &mut impl FrameRunner,
    turn: &impl Turn,
    (width, height): (i32, i32),
    factor: i32,
) -> Result<(), Stop> {
    let _held = Held::take(turn, "the request was cancelled")?;
    let named = |stop| match stop {
        Stop::Failed(reason) if reason.is_empty() => Stop::Failed(b"upscaling failed".to_vec()),
        stop => stop,
    };
    runner.prepare(width, height).map_err(named)?;
    let output = runner.upscale(factor).map_err(named)?;
    let size = width.checked_mul(factor).zip(height.checked_mul(factor));
    if size.is_some_and(|size| output.has_size(size)) {
        Ok(())
    } else {
        fail("the model returned an image of the wrong size")
    }
}
