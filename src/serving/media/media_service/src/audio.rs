//! An audio job: the video it follows, the runner, and the WAV, score or MP4
//! it leaves.

use crate::number;
use crate::wav::{self, Samples, WavError};
use crate::work::{
    CANCELLED, CONTENT, Codec, DecodeOptions, FrameReader, Held, INPUT_VIDEO, Member, SCORE, Stop,
    Task, Turn, decode_input, discard, fail, frame_bytes, write_file,
};
use std::fs;

/// A video conditioning an audio job is held in memory: at most 1 GiB of
/// frames.
const MAX_VIDEO_PIXELS: u64 = 256 << 20;
const MAX_SAMPLE_RATE: u32 = 192_000;
const TEXT: &str = "text/plain; charset=utf-8";

#[derive(Debug, Clone, Copy)]
pub struct AudioJob {
    /// A video was staged; it is sampled at `fps` within the size.
    pub video_input: bool,
    pub fps: f64,
    pub max_width: i32,
    pub max_height: i32,
    /// The request takes its duration from the video.
    pub duration_from_video: bool,
    pub plan_only: bool,
    /// Puts the audio into the video instead of returning a WAV file.
    pub mp4: bool,
    pub float32: bool,
    /// The runner's own, for a result that has none.
    pub sample_rate: u32,
    pub channels: u32,
}

/// What a runner made.
#[derive(Debug, Clone, Copy)]
pub struct AudioResult<'a> {
    pub samples: Samples<'a>,
    pub score: &'a [u8],
    pub score_format: &'a [u8],
    pub truncated: bool,
    pub seed: Option<u64>,
    /// A JSON object, or empty.
    pub telemetry: &'a [u8],
}

/// An audio runner and its request.
pub trait AudioRunner {
    /// Appends a frame to the request's video.
    fn add_frame(&mut self, width: i32, height: i32) -> Result<&mut [u8], Stop>;
    /// Ends the video, which keeps its first `frames` frames.
    fn end_video(&mut self, fps: f64, frames: usize) -> Result<(), Stop>;
    fn set_duration(&mut self, seconds: f64) -> Result<(), Stop>;
    fn generate(&mut self) -> Result<AudioResult<'_>, Stop>;
}

/// Hands the staged video to the request.
fn load_video(
    task: &impl Task,
    codec: &impl Codec,
    runner: &mut impl AudioRunner,
    job: &AudioJob,
) -> Result<(), Stop> {
    let raw = task.file("video.rgba");
    let mut limits = codec.limits();
    limits.max_total_pixels = limits.max_total_pixels.min(MAX_VIDEO_PIXELS);
    let options = DecodeOptions {
        fps: job.fps,
        max_width: job.max_width,
        max_height: job.max_height,
        limits,
    };
    let info = decode_input(task, codec, &options, &raw)?;
    let mut reader = FrameReader::open(&raw);
    let mut frames = 0;
    while (frames as u64) < info.frames
        && frame_bytes(info.width, info.height).is_some()
        && reader.next(runner.add_frame(info.width, info.height)?)
    {
        frames += 1;
    }
    runner.end_video(info.fps, frames)?;
    drop(reader);
    discard(&raw);
    // The request was validated before the length was known, so the derived
    // duration meets the same bounds now.
    if job.duration_from_video {
        let seconds = info.frames as f64 / info.fps;
        match runner.set_duration(seconds) {
            Err(Stop::Failed(reason)) => {
                let length = format!("the video is {} seconds long: ", number::fixed(seconds));
                return task.reject([length.as_bytes(), &reason].concat());
            }
            result => result?,
        }
    }
    Ok(())
}

fn write_wav(
    task: &impl Task,
    name: &str,
    samples: &Samples<'_>,
    float32: bool,
) -> Result<(), Stop> {
    let written = fs::File::create(task.file(name))
        .map_err(WavError::from)
        .and_then(|mut file| wav::write(&mut file, samples, float32));
    match written {
        Ok(()) => Ok(()),
        Err(WavError::Unsupported) => {
            fail("the model returned non-finite audio or audio too long for WAV")
        }
        Err(WavError::Write) => fail(format!("cannot write {name}")),
    }
}

pub fn run_audio(
    task: &impl Task,
    codec: &impl Codec,
    runner: &mut impl AudioRunner,
    turn: &impl Turn,
    job: &AudioJob,
) -> Result<(), Stop> {
    if job.video_input {
        load_video(task, codec, runner, job)?;
    }
    let result = {
        let _held = Held::take(turn, CANCELLED)?;
        if task.cancelled() {
            return fail(CANCELLED);
        }
        runner.generate()?
    };
    let finish = if result.truncated { "truncated" } else { "complete" };
    let mut metadata = vec![("finish", Member::text(finish))];
    if let Some(seed) = result.seed {
        metadata.push(("seed", Member::Number(seed as f64)));
    }
    if !result.score.is_empty() {
        write_file(task, SCORE, result.score)?;
        task.publish(SCORE, TEXT);
        metadata.push(("score_format", Member::text(result.score_format)));
    }
    if job.plan_only {
        if result.score.is_empty() {
            return fail("the model returned no score");
        }
        write_file(task, CONTENT, result.score)?;
        task.publish(CONTENT, TEXT);
        task.set_metadata(&metadata);
        task.set_telemetry(result.telemetry);
        return Ok(());
    }
    let mut samples = result.samples;
    if samples.sample_rate == 0 {
        samples.sample_rate = job.sample_rate;
    }
    if samples.channels == 0 {
        samples.channels = job.channels;
    }
    if samples.channels != job.channels
        || samples.data.is_empty()
        || samples.channels == 0
        || !samples.data.len().is_multiple_of(samples.channels as usize)
        || samples.sample_rate > MAX_SAMPLE_RATE
    {
        return fail("the model returned invalid audio");
    }
    let seconds =
        samples.data.len() as f64 / f64::from(samples.channels) / f64::from(samples.sample_rate);
    metadata.push(("sample_rate", Member::Number(f64::from(samples.sample_rate))));
    metadata.push(("channels", Member::Number(f64::from(samples.channels))));
    metadata.push(("seconds", Member::Number(seconds)));
    if job.mp4 {
        const SOUND: &str = "audio.wav";
        write_wav(task, SOUND, &samples, job.float32)?;
        if !task.progress("encode", 0, 0) {
            return fail("");
        }
        codec.replace_audio(&task.file(INPUT_VIDEO), &task.file(SOUND), &task.file(CONTENT))?;
        task.publish(CONTENT, "video/mp4");
    } else {
        write_wav(task, CONTENT, &samples, job.float32)?;
        task.publish(CONTENT, "audio/wav");
    }
    task.set_metadata(&metadata);
    task.set_telemetry(result.telemetry);
    Ok(())
}
