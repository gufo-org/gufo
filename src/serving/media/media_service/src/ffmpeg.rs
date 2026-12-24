//! Video files through the `ffmpeg` and `ffprobe` programs, which C++ runs.

use crate::number;
use crate::os;
use crate::work::{DecodeOptions, Stop, VideoInfo, fail};
use gufo_json::{Limits, Value, access, parse_value};
use std::path::Path;

/// Rates outside these are corrupt or adversarial headers; they would turn a
/// short clip into millions of scheduled frames.
const MIN_FPS: f64 = 0.1;
const MAX_FPS: f64 = 1000.0;

/// Runs the two programs with arguments in UTF-8, or native bytes on POSIX.
pub trait Programs {
    /// FFmpeg's exit status, or why it did not run.
    fn ffmpeg(&self, arguments: &[&[u8]]) -> Result<i32, Stop>;
    /// What FFprobe printed, or why it failed.
    fn ffprobe(&self, arguments: &[&[u8]]) -> Result<Vec<u8>, Stop>;
}

/// Names a failure; what a program raised stays as it is.
fn prefixed(prefix: &str, stop: Stop) -> Stop {
    match stop {
        Stop::Failed(reason) => Stop::Failed([prefix.as_bytes(), &reason].concat()),
        raised @ Stop::Raised { .. } => raised,
    }
}

fn run(programs: &impl Programs, arguments: &[&[u8]]) -> Result<(), Stop> {
    match programs.ffmpeg(arguments) {
        Ok(0) => Ok(()),
        Ok(status) => fail(format!("ffmpeg exited with status {status}")),
        Err(stop) => Err(prefixed("ffmpeg is not available: ", stop)),
    }
}

/// "30000/1001" or "25"; 0 for anything else.
fn parse_rate(text: &str) -> f64 {
    match text.split_once('/') {
        None => number::parse(text),
        Some((numerator, denominator)) => match number::parse(denominator) {
            denominator if denominator > 0.0 => number::parse(numerator) / denominator,
            _ => 0.0,
        },
    }
}

struct Probed {
    width: i32,
    height: i32,
    fps: f64,
    has_audio: bool,
}

/// The size, turned as the stream's rotation says, and the rate of a video
/// stream.
fn read_stream(stream: &Value) -> (i32, i32, f64) {
    // Truncated: a corrupt size fails the checks on it.
    let mut width = access::member_size(stream, "width") as i32;
    let mut height = access::member_size(stream, "height") as i32;
    let mut fps = parse_rate(access::member_str(stream, "avg_frame_rate"));
    if fps.is_nan() || fps <= 0.0 {
        fps = parse_rate(access::member_str(stream, "r_frame_rate"));
    }
    let side_data = stream.get("side_data_list").and_then(Value::as_array).unwrap_or_default();
    for entry in side_data {
        let rotation = entry.get("rotation").map_or(0.0, access::as_double);
        if rotation.abs().round() as i64 % 180 == 90 {
            std::mem::swap(&mut width, &mut height);
        }
    }
    (width, height, fps)
}

fn probe(programs: &impl Programs, input: &Path) -> Result<Probed, Stop> {
    let output = programs
        .ffprobe(&[
            b"-v",
            b"error",
            b"-show_entries",
            b"stream=codec_type,width,height,avg_frame_rate,r_frame_rate:\
              stream_side_data=rotation",
            b"-of",
            b"json",
            os::bytes(input),
        ])
        .map_err(|stop| prefixed("the video cannot be read: ", stop))?;
    let root = parse_value(&output, Limits::NONE).or_else(|_| fail("the video cannot be read"))?;
    let streams = root.get("streams").and_then(Value::as_array).unwrap_or_default();
    let of_type =
        |kind| streams.iter().find(move |stream| access::member_str(*stream, "codec_type") == kind);
    let (width, height, fps) = of_type("video").map_or((0, 0, 0.0), read_stream);
    if width <= 0 || height <= 0 || fps.is_nan() || fps <= 0.0 {
        return fail("the upload has no readable video stream");
    }
    if !(MIN_FPS..=MAX_FPS).contains(&fps) {
        return fail("the video frame rate must be between 0.1 and 1000 fps");
    }
    Ok(Probed { width, height, fps, has_audio: of_type("audio").is_some() })
}

/// Decodes the first video stream of `input` into packed RGBA frames.
pub fn decode(
    programs: &impl Programs,
    input: &Path,
    options: &DecodeOptions,
    raw: &Path,
) -> Result<VideoInfo, Stop> {
    let probed = probe(programs, input)?;
    let mut scale = 1.0f64;
    for (side, bound) in [(probed.width, options.max_width), (probed.height, options.max_height)] {
        if bound > 0 && side > bound {
            scale = scale.min(f64::from(bound) / f64::from(side));
        }
    }
    let scaled = |side: i32| ((f64::from(side) * scale).round() as i32).max(1);
    let (width, height) = (scaled(probed.width), scaled(probed.height));
    let fps = if options.fps > 0.0 { options.fps } else { probed.fps };
    let pixels = u64::from(width.unsigned_abs()) * u64::from(height.unsigned_abs());
    // The total also bounds the frames, so the raw file stays within it
    // however long the clip is.
    let limits = &options.limits;
    let max_frames = limits.max_frames.min(limits.max_total_pixels / pixels);
    if pixels > limits.max_frame_pixels || max_frames == 0 {
        return fail("the video frames are too large");
    }
    // No estimate from the probed length: containers disagree on it (MKV and
    // WebM report the longest track, or none), so a short clip with a long
    // audio track would be refused. `-frames:v` and the check after decoding
    // bound the work instead.
    // Always resampled: without the filter a variable-rate source comes out
    // at its nominal rate, with duplicated frames that no longer match the
    // reported rate or the audio track.
    let filters = format!("fps={},scale={width}:{height}:flags=lanczos", number::general(fps));
    let count = max_frames.saturating_add(1).to_string();
    run(
        programs,
        &[
            b"-nostdin",
            b"-v",
            b"error",
            b"-y",
            b"-i",
            os::bytes(input),
            b"-map",
            b"0:v:0",
            b"-vf",
            filters.as_bytes(),
            b"-frames:v",
            count.as_bytes(),
            b"-f",
            b"rawvideo",
            b"-pix_fmt",
            b"rgba",
            os::bytes(raw),
        ],
    )?;
    let bytes = std::fs::metadata(raw)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map_or(0, |metadata| metadata.len());
    let frame_bytes = pixels * 4;
    if bytes == 0 || !bytes.is_multiple_of(frame_bytes) {
        return fail("the video decoded to no whole frames");
    }
    let frames = bytes / frame_bytes;
    if frames > max_frames {
        return fail(format!("the video has more than {max_frames} frames at this size"));
    }
    Ok(VideoInfo { width, height, fps, frames, has_audio: probed.has_audio })
}

/// Encodes packed RGBA frames as an H.264 MP4, with the first audio stream of
/// `audio_source`.
pub fn encode(
    programs: &impl Programs,
    raw: &Path,
    (width, height): (i32, i32),
    fps: f64,
    audio_source: Option<&Path>,
    output: &Path,
) -> Result<(), Stop> {
    let size = format!("{width}x{height}");
    let rate = number::general(fps);
    let mut arguments: Vec<&[u8]> = vec![
        b"-nostdin",
        b"-v",
        b"error",
        b"-y",
        b"-f",
        b"rawvideo",
        b"-pix_fmt",
        b"rgba",
        b"-s",
        size.as_bytes(),
        b"-framerate",
        rate.as_bytes(),
        b"-i",
        os::bytes(raw),
    ];
    if let Some(source) = audio_source {
        arguments.extend_from_slice(&[
            b"-i",
            os::bytes(source),
            b"-map",
            b"0:v:0",
            b"-map",
            b"1:a:0?",
            b"-c:a",
            b"aac",
            b"-b:a",
            b"192k",
        ]);
    }
    // H.264 in 4:2:0 needs even dimensions; pad one edge pixel when odd.
    arguments.extend_from_slice(&[
        b"-vf",
        b"pad=ceil(iw/2)*2:ceil(ih/2)*2",
        b"-c:v",
        b"libx264",
        b"-preset",
        b"fast",
        b"-crf",
        b"18",
        b"-pix_fmt",
        b"yuv420p",
        b"-movflags",
        b"+faststart",
        b"-f",
        b"mp4",
        os::bytes(output),
    ]);
    run(programs, &arguments)
}

/// Writes `video` with its audio replaced by `wav`, trimmed to the shorter of
/// the two.
pub fn replace_audio(
    programs: &impl Programs,
    video: &Path,
    wav: &Path,
    output: &Path,
) -> Result<(), Stop> {
    run(
        programs,
        &[
            b"-nostdin",
            b"-v",
            b"error",
            b"-y",
            b"-i",
            os::bytes(video),
            b"-i",
            os::bytes(wav),
            b"-map",
            b"0:v:0",
            b"-map",
            b"1:a:0",
            b"-c:v",
            b"copy",
            b"-c:a",
            b"aac",
            b"-b:a",
            b"192k",
            b"-shortest",
            b"-movflags",
            b"+faststart",
            b"-f",
            b"mp4",
            os::bytes(output),
        ],
    )
}
