//! What the jobs of every capability share: the job as its work sees it, the
//! video codec, the runner's turn and the files a job writes.

use crate::os;
use gufo_json::{Value, parse_value};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Why a job's work, or a callback it made, has no result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stop {
    /// The reason, empty when the runner gave none.
    Failed(Vec<u8>),
    /// A callback threw; `is_invalid` when the exception blames the request.
    Raised { reason: Vec<u8>, is_invalid: bool },
}

impl Stop {
    pub fn into_reason(self) -> Vec<u8> {
        let (Self::Failed(reason) | Self::Raised { reason, .. }) = self;
        reason
    }
}

pub fn fail<T>(reason: impl Into<Vec<u8>>) -> Result<T, Stop> {
    Err(Stop::Failed(reason.into()))
}

pub const CANCELLED: &str = "the job was cancelled";
pub const INVALID_INPUT: &str = "invalid_input";
/// What `GET /{id}/content` returns.
pub const CONTENT: &str = "content";
pub const SCORE: &str = "score";
/// The staged input video.
pub const INPUT_VIDEO: &str = "input-video";

/// A metadata member's value.
#[derive(Debug, Clone, PartialEq)]
pub enum Member {
    Text(Vec<u8>),
    Number(f64),
    Json(Value),
}

impl Member {
    pub fn text(text: impl Into<Vec<u8>>) -> Self {
        Self::Text(text.into())
    }
}

/// The job whose work runs.
pub trait Task {
    fn directory(&self) -> &Path;
    fn cancelled(&self) -> bool;
    /// Returns false once the job is cancelled.
    fn progress(&self, phase: &str, completed: u64, total: u64) -> bool;
    fn publish(&self, name: &str, media_type: &str);
    fn set_error_code(&self, code: &str);
    fn set_metadata(&self, members: &[(&str, Member)]);

    /// Adds what a runner measured, when it is a JSON object.
    fn set_telemetry(&self, json: &[u8]) {
        if let Ok(value @ Value::Object(_)) = parse_value(json, gufo_json::Limits::NONE) {
            self.set_metadata(&[("telemetry", Member::Json(value))]);
        }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.directory().join(name)
    }

    /// Fails the job for something the client can fix.
    fn reject<T>(&self, reason: impl Into<Vec<u8>>) -> Result<T, Stop>
    where
        Self: Sized,
    {
        self.set_error_code(INVALID_INPUT);
        fail(reason)
    }
}

/// The runner serves one job or request at a time.
pub trait Turn {
    /// Waits for the runner; false when the request was cancelled meanwhile.
    fn lock(&self) -> bool;
    fn unlock(&self);
}

/// The runner's turn, given up when dropped.
pub struct Held<'a, T: Turn + ?Sized>(&'a T);

impl<'a, T: Turn + ?Sized> Held<'a, T> {
    pub fn take(turn: &'a T, reason: &str) -> Result<Self, Stop> {
        if turn.lock() { Ok(Self(turn)) } else { fail(reason) }
    }
}

impl<T: Turn + ?Sized> Drop for Held<'_, T> {
    fn drop(&mut self) {
        self.0.unlock();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_frames: u64,
    /// Width times height of one decoded or produced frame.
    pub max_frame_pixels: u64,
    /// Frames times pixels over a whole video.
    pub max_total_pixels: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeOptions {
    /// 0 keeps the source rate.
    pub fps: f64,
    /// Scale down to fit, keeping the aspect ratio; 0 leaves that axis.
    pub max_width: i32,
    pub max_height: i32,
    pub limits: Limits,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoInfo {
    pub width: i32,
    pub height: i32,
    pub fps: f64,
    pub frames: u64,
    pub has_audio: bool,
}

/// Video files to and from files of packed RGBA frames.
pub trait Codec {
    fn limits(&self) -> Limits;
    fn decode(&self, input: &Path, options: &DecodeOptions, raw: &Path) -> Result<VideoInfo, Stop>;
    fn encode(
        &self,
        raw: &Path,
        size: (i32, i32),
        fps: f64,
        audio_source: Option<&Path>,
        output: &Path,
    ) -> Result<(), Stop>;
    fn replace_audio(&self, video: &Path, wav: &Path, output: &Path) -> Result<(), Stop>;
}

/// Decodes the staged video into `raw`. An unreadable or oversized one is the
/// client's to fix.
pub fn decode_input(
    task: &impl Task,
    codec: &impl Codec,
    options: &DecodeOptions,
    raw: &Path,
) -> Result<VideoInfo, Stop> {
    if !task.progress("decode", 0, 0) {
        return fail(CANCELLED);
    }
    let decoded = codec.decode(&task.file(INPUT_VIDEO), options, raw);
    if let Err(Stop::Failed(_)) = decoded {
        task.set_error_code(INVALID_INPUT);
    }
    decoded
}

/// The bytes of an RGBA frame, `None` for a size that is not positive.
pub fn frame_bytes(width: i32, height: i32) -> Option<usize> {
    let (width, height) = (usize::try_from(width).ok()?, usize::try_from(height).ok()?);
    width.checked_mul(height)?.checked_mul(4).filter(|&bytes| bytes > 0)
}

/// Reads packed frames in order.
pub struct FrameReader(Option<fs::File>);

impl FrameReader {
    /// A file that cannot be opened reads as an empty one.
    pub fn open(path: &Path) -> Self {
        Self(fs::File::open(path).ok())
    }

    /// Fills `frame`; false at the end or on a short frame.
    pub fn next(&mut self, frame: &mut [u8]) -> bool {
        self.0.as_mut().is_some_and(|file| file.read_exact(frame).is_ok())
    }
}

/// Writes packed frames in order.
pub struct FrameWriter {
    file: Option<fs::File>,
    failure: &'static str,
}

impl FrameWriter {
    /// Every call fails with `failure` once the file cannot be written.
    pub fn create(path: &Path, failure: &'static str) -> Self {
        Self { file: fs::File::create(path).ok(), failure }
    }

    pub fn write(&mut self, frame: &[u8]) -> Result<(), Stop> {
        if self.file.as_mut().is_some_and(|file| file.write_all(frame).is_ok()) {
            Ok(())
        } else {
            fail(self.failure)
        }
    }

    pub fn finish(self) -> Result<(), Stop> {
        if self.file.is_some() { Ok(()) } else { fail(self.failure) }
    }
}

/// Writes one of the job's files.
pub fn write_file(task: &impl Task, name: &str, contents: &[u8]) -> Result<(), Stop> {
    fs::write(task.file(name), contents).or_else(|_| fail(format!("cannot write {name}")))
}

/// Removes a file the job no longer needs; the job's end removes it as well.
pub fn discard(path: &Path) {
    let _ = os::remove_all(path);
}

/// Encodes `raw` as the job's content, with the sound of the staged video.
pub fn encode_content(
    task: &impl Task,
    codec: &impl Codec,
    raw: &Path,
    size: (i32, i32),
    fps: f64,
    source: &VideoInfo,
    frames: u64,
) -> Result<(), Stop> {
    if !task.progress("encode", frames, frames) {
        return fail("");
    }
    let sound = source.has_audio.then(|| task.file(INPUT_VIDEO));
    codec.encode(raw, size, fps, sound.as_deref(), &task.file(CONTENT))?;
    discard(raw);
    task.publish(CONTENT, "video/mp4");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{FrameWriter, Stop};
    use std::fs;

    #[test]
    fn a_frame_that_cannot_be_written_fails() {
        // A handle for reading fails every write, as a full disk does.
        let path = std::env::temp_dir().join(format!("gufo-frame-writer-{}", std::process::id()));
        fs::write(&path, "").unwrap();
        let mut writer = FrameWriter { file: fs::File::open(&path).ok(), failure: "cannot write" };
        assert!(writer.file.is_some());
        assert_eq!(writer.write(&[1; 4]), Err(Stop::Failed(b"cannot write".to_vec())));
        fs::remove_file(&path).unwrap();
    }
}
