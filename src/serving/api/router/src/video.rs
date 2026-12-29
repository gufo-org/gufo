//! The MiniMax H3 video routes: jobs, and the videos they make.

use crate::app::Call;
use crate::form::concat;
use crate::host::{Host, Raised};
use crate::json;
use crate::memory;
use crate::reply::Answer;
use gufo_video_jobs::{
    Content, GufoVideoJobs, Job, Refusal, Refused, Snapshot, is_h3_model, is_turbo_preset,
};
use gufo_video_request::{Accepted, Attachment, Failure, Outcome, decode};
use std::borrow::Cow;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::RangeInclusive;

const JOBS: &str = "/v1/videos";

/// As `kMaxEncodedImageBytes` in C++.
const MAX_ENCODED_IMAGE: usize = 20 << 20;

fn error(status: u16, message: &[u8], code: &'static str) -> Result<Answer, Raised> {
    Answer::error_from(status, message, "invalid_request_error", code)
}

fn no_job() -> Result<Answer, Raised> {
    error(404, b"video job not found", "video_not_found")
}

fn wrong_method() -> Result<Answer, Raised> {
    error(405, b"method is not allowed", "method_not_allowed")
}

fn unavailable() -> Result<Answer, Raised> {
    error(503, b"video content is unavailable", "video_content_unavailable")
}

// ---- A job ----

fn job_json(job: &Snapshot) -> Result<Vec<u8>, Raised> {
    json::object(|o| {
        let time = |seconds: i64| match seconds {
            1.. => Cow::Owned(seconds.to_string()),
            _ => Cow::Borrowed("null"),
        };
        o.key("id").string(job.id.as_bytes());
        o.key("object").string(b"video");
        o.key("schema").string(b"gufo.video-api.v1");
        o.key("created_at").raw(job.created_at.to_string().as_bytes());
        o.key("status").string(job.status.name().as_bytes());
        o.key("progress").raw(job.progress.to_string().as_bytes());
        o.key("model").string(job.model.as_bytes());
        o.key("size").string(job.size.as_bytes());
        o.key("seconds").string(job.seconds.as_bytes());
        o.key("output_format").string(job.output_format.as_bytes());
        o.key("completed_at").raw(time(job.completed_at).as_bytes());
        o.key("expires_at").raw(time(job.expires_at).as_bytes());
        if job.error_code.is_empty() {
            o.key("error").raw(b"null");
        } else {
            o.key("error").object(|e| {
                e.key("code").string(job.error_code.as_bytes());
                e.key("message").string(job.error_message.as_bytes());
            });
        }
    })
}

/// What a lookup answers a job the store refused. A host that failed raises,
/// as its exception did.
fn no_such_job(refused: Refused) -> Result<Answer, Raised> {
    match refused.kind {
        Refusal::Internal => Err(Raised(refused.message.into_bytes())),
        _ => no_job(),
    }
}

fn job_answer(status: u16, job: &Snapshot) -> Result<Answer, Raised> {
    let (id, state) = (&job.id, job.status.name());
    let details =
        memory::text(format_args!("job={id} state={state} model={} size={}", job.model, job.size))?;
    Ok(Answer { status, details, ..Answer::ok(job_json(job)?) })
}

fn delete(video: &GufoVideoJobs, id: &str) -> Result<Answer, Raised> {
    let job = match video.delete(id.as_bytes()) {
        Ok(job) => job,
        Err(refused) => return no_such_job(refused),
    };
    Ok(Answer::ok(json::object(|o| {
        o.key("id").string(job.id.as_bytes());
        o.key("object").string(b"video.deleted");
        o.key("deleted").bool(true);
    })?))
}

// ---- Its content ----

/// The bytes a `Range` header asks for, of `len`; `None` when it asks for more
/// than one range, for none of the bytes, or for something else.
pub fn byte_range(header: &[u8], len: u64) -> Option<RangeInclusive<u64>> {
    let number = |digits: &str| {
        let plain = digits.bytes().all(|byte| byte.is_ascii_digit());
        digits.parse::<u64>().ok().filter(|_| plain)
    };
    let end = len.checked_sub(1)?;
    let (unit, range) = header.split_at_checked(6)?;
    if !unit.eq_ignore_ascii_case(b"bytes=") {
        return None;
    }
    let (first, last) = std::str::from_utf8(range).ok()?.split_once('-')?;
    if first.is_empty() {
        let suffix = number(last).filter(|&suffix| suffix > 0)?;
        return Some(len.saturating_sub(suffix)..=end);
    }
    let first = number(first).filter(|first| *first < len)?;
    let last = if last.is_empty() { end } else { number(last)? };
    (last >= first).then(|| first..=last.min(end))
}

/// The bytes from `start` on, or `None` when the file has fewer than `len`.
pub fn read_part(content: &Content, start: u64, len: u64) -> Result<Option<Vec<u8>>, Raised> {
    let mut part = Vec::new();
    let size = usize::try_from(len).map_err(|_| memory::no_memory())?;
    part.try_reserve_exact(size).map_err(|_| memory::no_memory())?;
    let read = File::open(&content.path).and_then(|mut file| {
        file.seek(SeekFrom::Start(start))?;
        file.take(len).read_to_end(&mut part)
    });
    Ok(read.is_ok_and(|count| count == size).then_some(part))
}

fn content(video: &GufoVideoJobs, call: &Call<'_>, id: &str) -> Result<Answer, Raised> {
    let content = match video.content(id.as_bytes()) {
        Ok(content) => content,
        Err(refused) => {
            return match refused.kind {
                Refusal::NotFound | Refusal::Internal => no_such_job(refused),
                Refusal::NotReady => error(409, b"video content is not ready", "video_not_ready"),
                _ => unavailable(),
            };
        }
    };
    let total = content.bytes;
    let asked = call.header("range");
    let range = byte_range(asked, total);
    if range.is_none() && !asked.is_empty() {
        let mut answer = error(416, b"invalid byte range", "invalid_range")?;
        answer.headers.push(("Content-Range", format!("bytes */{total}").into_bytes()));
        answer.headers.push(("Accept-Ranges", b"bytes".to_vec()));
        return Ok(answer);
    }
    let (start, len) = range.as_ref().map_or((0, total), |r| (*r.start(), r.end() - r.start() + 1));
    let Some(body) = read_part(&content, start, len)? else { return unavailable() };
    let suffix = if content.media_type == "video/mp4" { "mp4" } else { "ppm" };
    let name = memory::text(format_args!("attachment; filename=\"{id}.{suffix}\""))?;
    let mut headers = vec![
        ("Content-Type", content.media_type.into()),
        ("Accept-Ranges", b"bytes".to_vec()),
        ("Content-Disposition", name),
    ];
    if let Some(range) = &range {
        let part = format!("bytes {}-{}/{total}", range.start(), range.end());
        headers.push(("Content-Range", part.into_bytes()));
    }
    let status = if range.is_some() { 206 } else { 200 };
    Ok(Answer { status, headers, ..Answer::ok(body) })
}

// ---- A new job ----

/// Why a request makes no job.
enum Stop {
    /// Status 400, with a code and a message.
    Refused(&'static str, Cow<'static, [u8]>),
    Raised(Raised),
}

impl From<Raised> for Stop {
    fn from(raised: Raised) -> Self {
        Self::Raised(raised)
    }
}

impl From<gufo_video_jobs::Raised> for Stop {
    fn from(raised: gufo_video_jobs::Raised) -> Self {
        Self::Raised(raised.into())
    }
}

fn refuse<T>(code: &'static str, message: impl Into<Cow<'static, [u8]>>) -> Result<T, Stop> {
    Err(Stop::Refused(code, message.into()))
}

/// Queues what the decoder accepted.
struct Queue<'a> {
    video: &'a GufoVideoJobs,
    /// The reply, once the decoder has nothing more to refuse.
    answer: Option<Result<Answer, Raised>>,
    raised: Option<Raised>,
}

impl Queue<'_> {
    fn stop<T>(&mut self, raised: Raised) -> Outcome<T> {
        self.raised = Some(raised);
        Err(Failure::Stopped)
    }

    /// The bytes of a keyframe that decodes as an image; empty without one.
    fn keyframe<'b>(&self, field: &str, frame: Attachment<'b>) -> Result<Cow<'b, [u8]>, Stop> {
        let refuse = |problem: &str| {
            refuse("invalid_frame_image", concat(&[b"'", field.as_bytes(), problem.as_bytes()])?)
        };
        let bytes = match frame {
            Attachment::None => return Ok(Cow::Borrowed(&[])),
            Attachment::Upload(bytes) => Cow::Borrowed(bytes),
            // Never fetched from elsewhere on the client's behalf.
            Attachment::DataUrl(url) => match self.video.provider().read_image_url(url)? {
                Some(bytes) => Cow::Owned(bytes),
                None => {
                    let problem = "' could not be read; provide an image data URL or file upload";
                    return refuse(problem);
                }
            },
            Attachment::Invalid => {
                return refuse("' must be a base64 image data URL or file upload");
            }
        };
        if bytes.is_empty() || bytes.len() > MAX_ENCODED_IMAGE {
            return refuse("' is empty or exceeds the encoded image limit");
        }
        if !self.video.provider().is_image(&bytes) {
            return refuse("' is not a decodable PNG, JPEG, or WebP image");
        }
        Ok(bytes)
    }

    /// The bytes of the references. The service has the model check them.
    fn references<'b>(&self, files: &[Attachment<'b>]) -> Result<Vec<Cow<'b, [u8]>>, Stop> {
        let mut references = Vec::new();
        references.try_reserve_exact(files.len()).map_err(|_| memory::no_memory())?;
        for (index, file) in files.iter().enumerate() {
            let bytes = match *file {
                Attachment::Upload(bytes) => Some(Cow::Borrowed(bytes)),
                Attachment::DataUrl(url) => {
                    self.video.provider().read_reference_url(url)?.map(Cow::Owned)
                }
                Attachment::None | Attachment::Invalid => None,
            };
            let Some(bytes) = bytes.filter(|bytes| !bytes.is_empty()) else {
                let message = memory::text(format_args!(
                    "reference {} must be a file upload or a base64 data URL of an image, video \
                     or audio file",
                    index + 1
                ))?;
                return refuse("invalid_references", message);
            };
            references.push(bytes);
        }
        Ok(references)
    }

    fn create(&self, request: &Accepted<'_>) -> Result<Answer, Stop> {
        let mut parameters = match self.video.provider().preset(request.preset)? {
            Ok(parameters) => parameters,
            Err(reason) => return refuse("invalid_preset", reason),
        };
        if is_turbo_preset(&parameters.preset) && !self.video.has_loras() {
            let message = b"the turbo presets need a LoRA; start the server with --lora";
            return refuse("invalid_preset", &message[..]);
        }
        // A length left to the references is the service's to find; until then
        // the preset's stands in.
        let frames = request.frames.or(request.duration_frames);
        parameters.frames = frames.unwrap_or(parameters.frames);
        parameters.evaluations = request.steps.unwrap_or(parameters.evaluations);
        parameters.aspect_ratio = memory::copy(request.aspect_ratio)?;
        let format = |message: &'static str| refuse("invalid_output_format", message.as_bytes());
        match request.output_format {
            b"ppm" => {
                if parameters.preset != b"development-256" || request.size != b"256x256" {
                    return format("PPM output requires preset 'dev' and size '256x256'");
                }
                if request.duration_frames.is_none() {
                    return format("PPM output requires 'seconds'");
                }
                let middle = parameters.frames / 2;
                parameters.selected_frames = vec![request.selected_frame.unwrap_or(middle)];
            }
            b"mp4" => {
                if !parameters.mux || request.selected_frame.is_some() {
                    return format(
                        "MP4 output requires a supported preset, duration, and \
                         resolution combination",
                    );
                }
            }
            _ => return format("'gufo.output_format' must be 'mp4' or 'ppm'"),
        }
        if let Err(reason) = self.video.provider().validate(&parameters)? {
            return refuse("invalid_frames", reason);
        }
        if request.frames.is_some() && request.frames != request.duration_frames {
            let message = b"'gufo.frames' must match the aligned 'seconds' duration";
            return refuse("invalid_frames", &message[..]);
        }
        let first_frame = self.keyframe("first_frame", request.first_frame)?;
        let last_frame = self.keyframe("last_frame", request.last_frame)?;
        let references = self.references(&request.references)?;
        let job = Job {
            model: request.model,
            size: request.size,
            seconds: request.seconds,
            output_format: request.output_format,
            seed: request.seed,
            first_frame: &first_frame,
            last_frame: &last_frame,
            references: &references,
        };
        let refused = match self.video.create(&job, request.prompt, &parameters)? {
            Ok(job) => {
                let mut answer = job_answer(202, &job)?;
                answer.headers.push(("Location", format!("{JOBS}/{}", job.id).into_bytes()));
                return Ok(answer);
            }
            Err(refused) => refused,
        };
        let message = refused.message.as_bytes();
        Ok(match refused.kind {
            Refusal::QueueFull => {
                let mut answer = error(429, message, "video_queue_full")?;
                answer.headers.push(("Retry-After", b"1".to_vec()));
                answer
            }
            Refusal::References => error(400, message, "invalid_references")?,
            Refusal::IoError => error(503, message, "video_service_unavailable")?,
            Refusal::Internal => return Err(Raised(refused.message.into_bytes()).into()),
            _ => error(400, message, "invalid_video_request")?,
        })
    }
}

impl gufo_video_request::Host for Queue<'_> {
    fn is_alias(&mut self, name: &[u8]) -> Outcome<bool> {
        let known = std::str::from_utf8(name).is_ok_and(is_h3_model);
        Ok(!known && self.video.aliases().iter().any(|alias| alias == name))
    }

    fn duration_frames(&mut self, seconds: &[u8]) -> Outcome<Result<i32, Vec<u8>>> {
        self.video.provider().duration_frames(seconds).or_else(|raised| self.stop(raised.into()))
    }

    fn accept(&mut self, request: &Accepted<'_>) -> Outcome<()> {
        self.answer = Some(match self.create(request) {
            Ok(answer) => Ok(answer),
            Err(Stop::Refused(code, message)) => error(400, &message, code),
            Err(Stop::Raised(raised)) => Err(raised),
        });
        Ok(())
    }
}

fn create(video: &GufoVideoJobs, call: &Call<'_>) -> Result<Answer, Raised> {
    let mut queue = Queue { video, answer: None, raised: None };
    let failed = |what: &str| Err(Raised(what.as_bytes().to_vec()));
    match decode(call.content_type(), call.body, &mut queue) {
        Ok(()) => queue.answer.unwrap_or_else(|| failed("video request decoder failed")),
        Err(Failure::Rejected(status, code, message)) => {
            error(u16::try_from(status).unwrap_or(400), &message, code)
        }
        Err(Failure::NoMemory) => Err(memory::no_memory()),
        Err(Failure::MultipartInternal) => failed("Rust multipart parser failed internally"),
        Err(Failure::Stopped | Failure::Internal) => {
            queue.raised.map_or_else(|| failed("video request decoder failed"), Err)
        }
    }
}

/// `/v1/videos` and what is under it.
pub fn video(host: &Host, call: &Call<'_>) -> Result<Answer, Raised> {
    let Some(video) = host.video() else {
        let message = b"MiniMax H3 video service is not configured";
        return Ok(Answer::error(503, message, "server_error", "video_service_unavailable"));
    };
    if call.path == JOBS {
        return if call.method == "POST" { create(video, call) } else { wrong_method() };
    }
    let rest = call.path.strip_prefix("/v1/videos/").unwrap_or_default();
    let (id, wants_content) =
        rest.strip_suffix("/content").map_or((rest, false), |job| (job, true));
    if id.is_empty() || id.contains('/') {
        return no_job();
    }
    match (call.method, wants_content) {
        ("GET", true) => content(video, call, id),
        ("GET", false) => {
            video.get(id.as_bytes()).map_or_else(no_such_job, |job| job_answer(200, &job))
        }
        ("DELETE", false) => delete(video, id),
        _ => wrong_method(),
    }
}
